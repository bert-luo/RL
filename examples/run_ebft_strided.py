"""Option-2 block-parallel strided EBFT driver.

Flow per training step:
  1. Sample a micro-batch of packed sequences (each exactly prompt_len tokens)
  2. generate_strided_blocks → packed generated sequences
  3. get_causal_block_features on original doc tokens → GT features [B, num_blocks, D]
     (standard causal forward pass; GT tokens have full document prefix as context,
      matching OpenRLHF behaviour)
  4. get_strided_features on gen_out → gen features [B*n, num_blocks, D]
  5. Rearrange features into (doc×block) groups → feature_matching_rewards_and_metrics
  6. Compute per-block advantages (RLOO or raw rewards)
  7. prepare_for_training → train_strided (REINFORCE + optional CE loss) → prepare_for_lp_inference
  8. Log metrics to console / W&B / TensorBoard

Data loading matches OpenRLHF's QADataset / pack_to_fixed_chunks behaviour:
  - Tokenize all q+a pairs (with EOS separator between docs)
  - Concatenate into one flat token stream
  - Slice into non-overlapping prompt_len-token chunks
  - anchor_offset = context_length (blocks span the full chunk, no per-doc offset)

Run:
  uv run python examples/run_ebft_strided.py
  uv run python examples/run_ebft_strided.py ebft_strided.max_steps=5
  uv run python examples/run_ebft_strided.py \\
      policy.model_name=/path/to/model data.max_docs=500
"""

import argparse
import os
import pprint

import torch
from datasets import load_dataset
from omegaconf import OmegaConf

from nemo_rl.algorithms.ebft import (
    compute_rloo_advantages,
    feature_matching_rewards_and_metrics,
    num_blocks_for_doc,
)

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster, init_ray
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import Logger, get_next_experiment_dir

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CONFIG = os.path.join(_THIS_DIR, "configs", "ebft_strided.yaml")


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _load_and_pack_docs(
    cfg: dict,
    tokenizer,
    prompt_len: int,
) -> list[list[int]]:
    """Load OpenCodeInstruct docs and pack them into fixed-length prompt_len-token chunks.

    Matches OpenRLHF's QADataset / pack_to_fixed_chunks behaviour:
      - Tokenize each (question, answer) pair
      - Insert EOS token between consecutive docs
      - Concatenate into one flat stream
      - Slice into non-overlapping prompt_len-token chunks (drop the final partial chunk)

    anchor_offset is context_length (NOT question_len), so blocks span the full
    chunk (positions context_length … prompt_len-gen_len), matching ORL's constant
    num_blocks = (prompt_len - gen_len - context_len) // stride + 1.
    """
    data_cfg = cfg["data"]
    raw = load_dataset(data_cfg["dataset_name"], split=data_cfg["split"])
    if data_cfg.get("max_docs") is not None:
        raw = raw.select(range(min(data_cfg["max_docs"], len(raw))))

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    flat_ids: list[int] = []
    for row in raw:
        q_ids = tokenizer.encode(row["question"], add_special_tokens=False)
        a_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
        flat_ids.extend(q_ids + a_ids)
        if eos_id is not None:
            flat_ids.append(eos_id)

    chunks = [
        flat_ids[i : i + prompt_len]
        for i in range(0, len(flat_ids) - prompt_len + 1, prompt_len)
    ]

    print(
        f"Packed {len(raw)} docs ({len(flat_ids)} tokens) into "
        f"{len(chunks)} chunks of {prompt_len} tokens (split={data_cfg['split']})"
    )
    return chunks


def _batch_iter(docs: list[list[int]], batch_size: int):
    """Yield ``[B, T]`` tensors from a flat list of fixed-length token chunks."""
    for i in range(0, len(docs) - batch_size + 1, batch_size):
        yield torch.tensor(docs[i : i + batch_size], dtype=torch.long)


# ---------------------------------------------------------------------------
# Reward helper
# ---------------------------------------------------------------------------


def _compute_block_rewards(
    gen_features: torch.Tensor,
    gt_features: torch.Tensor,
    n: int,
    alignment_coef: float,
    diversity_coef: float,
    use_whitening: bool,
) -> tuple[torch.Tensor, dict]:
    """Compute per-(sample, block) rewards from gen/GT feature tensors.

    Args:
        gen_features: ``[B*n, num_blocks, D]`` generated features.
        gt_features:  ``[B, num_blocks, D]`` ground-truth features.
        n: samples per document (``n_samples_per_prompt``).

    Returns:
        ``(rewards_2d [B*n, num_blocks], metrics_dict)``
    """
    B_n, nb, D = gen_features.shape
    B = B_n // n
    assert gt_features.shape == (B, nb, D), f"{gt_features.shape} vs ({B},{nb},{D})"

    # Rearrange into (doc × block) groups of n contiguous samples each:
    #   [B*n, nb, D] → [B, n, nb, D] → [B, nb, n, D] → [B*nb*n, D]
    gen_flat = (
        gen_features.view(B, n, nb, D).permute(0, 2, 1, 3).reshape(B * nb * n, D)
    )
    # GT: [B, nb, D] → [B*nb, D]  (feature_matching_rewards_and_metrics repeats internally)
    gt_flat = gt_features.reshape(B * nb, D)

    rewards_flat, metrics = feature_matching_rewards_and_metrics(
        gen_features=gen_flat,
        gt_features_per_group=gt_flat,
        num_samples_per_prompt=n,
        alignment_coef=alignment_coef,
        diversity_coef=diversity_coef,
        use_whitening=use_whitening,
    )  # rewards_flat: [B*nb*n]

    # Rearrange back to [B*n, nb]:
    #   [B*nb*n] → [B, nb, n] → [B, n, nb] → [B*n, nb]
    rewards_2d = (
        rewards_flat.view(B, nb, n).permute(0, 2, 1).reshape(B * n, nb)
    )
    return rewards_2d, metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Block-parallel strided EBFT")
    parser.add_argument("--config", type=str, default=_DEFAULT_CONFIG)
    return parser.parse_known_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    register_omegaconf_resolvers()
    args, overrides = parse_args()

    config = load_config(args.config)
    if overrides:
        config = parse_hydra_overrides(config, overrides)
    config = OmegaConf.to_container(config, resolve=True)

    print("Final config:")
    pprint.pprint(config)

    ebft_cfg = config["ebft_strided"]
    stride = ebft_cfg["stride"]
    context_length = ebft_cfg["context_length"]
    gen_len = ebft_cfg["gen_len"]
    prompt_len = ebft_cfg["prompt_len"]
    n = ebft_cfg["n_samples_per_prompt"]
    temperature = ebft_cfg["temperature"]
    top_p = ebft_cfg["top_p"]
    feature_layers = ebft_cfg["feature_layers"]
    embed_method = ebft_cfg["embed_method"]
    alignment_coef = ebft_cfg["alignment_coef"]
    diversity_coef = ebft_cfg["diversity_coef"]
    use_whitening = ebft_cfg["use_whitening"]
    advantage_estimator = ebft_cfg.get("advantage_estimator", "rloo")
    ce_coef = float(ebft_cfg.get("ce_coef", 0.0))
    max_steps = ebft_cfg["max_steps"]
    start_step = ebft_cfg.get("start_step", 0)
    log_every = ebft_cfg["log_every"]
    save_every = ebft_cfg["save_every"]

    num_blocks = num_blocks_for_doc(prompt_len, context_length, stride, gen_len)
    assert num_blocks >= 1, (
        f"prompt_len={prompt_len} is too short for ctx={context_length} "
        f"stride={stride} gen_len={gen_len}"
    )
    print(f"Strided layout: prompt_len={prompt_len} num_blocks={num_blocks} "
          f"gen_len={gen_len} stride={stride} ctx={context_length} "
          f"(ORL-matching: anchor_offset=context_length, blocks span full chunk)")

    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    print(f"Log dir: {config['logger']['log_dir']}")

    init_ray()

    tokenizer = get_tokenizer(config["policy"]["tokenizer"])
    config["policy"]["generation"] = configure_generation_config(
        config["policy"]["generation"], tokenizer
    )

    cluster = RayVirtualCluster(
        name="ebft_strided",
        bundle_ct_per_node_list=[config["cluster"]["gpus_per_node"]]
        * config["cluster"]["num_nodes"],
        use_gpus=True,
        num_gpus_per_node=config["cluster"]["gpus_per_node"],
        max_colocated_worker_groups=1,
    )

    policy = Policy(
        cluster=cluster,
        config=config["policy"],
        tokenizer=tokenizer,
        init_reference_model=False,
    )

    logger = Logger(config["logger"])
    ckpt_cfg = config["checkpointing"]

    docs = _load_and_pack_docs(config, tokenizer, prompt_len)
    assert docs, f"No packed chunks produced — prompt_len={prompt_len} may be too large for the dataset."

    batch_size = config["policy"]["train_global_batch_size"]
    # We generate n samples per doc, so expand the raw batch size accordingly
    doc_batch_size = max(1, batch_size // n)

    # anchor_offset is fixed at context_length (matching ORL), so num_blocks is constant.
    # Blocks span positions context_length … prompt_len-gen_len across the full packed chunk.
    anchor_offset = context_length
    batch_num_blocks = num_blocks_for_doc(
        prompt_len, context_length, stride, gen_len, anchor_offset=anchor_offset
    )
    assert batch_num_blocks >= 1, (
        f"prompt_len={prompt_len} is too short for ctx={context_length} "
        f"stride={stride} gen_len={gen_len}"
    )
    print(f"Fixed anchor_offset={anchor_offset}, num_blocks={batch_num_blocks} "
          f"(matches ORL: blocks span full {prompt_len}-token chunk)")

    policy.prepare_for_lp_inference()

    global_step = start_step
    steps_to_skip = start_step
    epoch = 0
    while global_step < max_steps:
        epoch += 1
        for doc_batch in _batch_iter(docs, doc_batch_size):
            if global_step >= max_steps:
                break
            if steps_to_skip > 0:
                steps_to_skip -= 1
                continue

            B = doc_batch.shape[0]
            # Expand documents n times: [B, T] → [B*n, T]
            docs_expanded = doc_batch.repeat_interleave(n, dim=0)  # [B*n, prompt_len]

            prompt_ids = docs_expanded
            prompt_lengths = torch.full((B * n,), prompt_len, dtype=torch.int32)
            prompt_data = BatchedDataDict(
                {"input_ids": prompt_ids, "input_lengths": prompt_lengths}
            )

            # ----------------------------------------------------------------
            # 1. Generate strided blocks (blocks start at anchor_offset)
            # ----------------------------------------------------------------
            gen_out = policy.generate_strided_blocks(
                prompt_data,
                stride=stride,
                context_length=context_length,
                gen_len=gen_len,
                temperature=temperature,
                anchor_offset=anchor_offset,
            )
            actual_num_blocks = int(gen_out["num_blocks"].flatten()[0].item())
            actual_prompt_len = int(gen_out["prompt_len"].flatten()[0].item())
            assert actual_num_blocks == batch_num_blocks, (
                f"expected {batch_num_blocks} blocks, got {actual_num_blocks}"
            )

            # ----------------------------------------------------------------
            # 2. GT features via causal forward pass on original document tokens.
            #    anchor_offset=context_length → extraction spans the full packed chunk.
            # ----------------------------------------------------------------
            doc_data = BatchedDataDict({"input_ids": doc_batch})
            gt_out = policy.get_causal_block_features(
                doc_data,
                context_length=context_length,
                stride=stride,
                gen_len=gen_len,
                num_blocks=actual_num_blocks,
                feature_layers=feature_layers,
                embed_method=embed_method,
                anchor_offset=anchor_offset,
            )
            gt_features = gt_out["features"]  # [B, num_blocks, D]

            # ----------------------------------------------------------------
            # 3. Gen features from generated sequences
            # ----------------------------------------------------------------
            gen_feat_out = policy.get_strided_features(
                gen_out,
                stride=stride,
                context_length=context_length,
                gen_len=gen_len,
                feature_layers=feature_layers,
                embed_method=embed_method,
                anchor_offset=anchor_offset,
            )
            gen_features = gen_feat_out["features"]  # [B*n, num_blocks, D]

            # ----------------------------------------------------------------
            # 4. Rewards and advantages
            # ----------------------------------------------------------------
            rewards_2d, reward_metrics = _compute_block_rewards(
                gen_features.float(),
                gt_features.float(),
                n=n,
                alignment_coef=alignment_coef,
                diversity_coef=diversity_coef,
                use_whitening=use_whitening,
            )  # [B*n, num_blocks]

            if advantage_estimator == "rloo":
                advantages_2d = compute_rloo_advantages(rewards_2d, n_samples_per_prompt=n)
            else:
                advantages_2d = rewards_2d

            # ----------------------------------------------------------------
            # 5. Training step
            # ----------------------------------------------------------------
            train_data = BatchedDataDict(
                {
                    "full_sequences": gen_out["full_sequences"],
                    "rewards": advantages_2d,
                    "num_blocks": gen_out["num_blocks"],
                    "prompt_len": gen_out["prompt_len"],
                }
            )

            policy.prepare_for_training()
            try:
                metrics_list = policy.train_strided(
                    train_data,
                    stride=stride,
                    context_length=context_length,
                    gen_len=gen_len,
                    anchor_offset=anchor_offset,
                    ce_coef=ce_coef,
                    doc_input_ids=doc_batch if ce_coef > 0.0 else None,
                )
            finally:
                policy.prepare_for_lp_inference()

            global_step += 1

            # ----------------------------------------------------------------
            # 6. Logging
            # ----------------------------------------------------------------
            if global_step % log_every == 0:
                m = metrics_list[0] if metrics_list else {}
                adv_mean = float(advantages_2d.mean())
                adv_std = float(advantages_2d.std())
                log_dict = {
                    "train/loss": m.get("loss"),
                    "train/ce_loss": m.get("ce_loss"),
                    "train/grad_norm": m.get("grad_norm"),
                    "train/lr": m.get("lr"),
                    "train/num_blocks": actual_num_blocks,
                    "train/anchor_offset": anchor_offset,
                    "train/advantage_mean": adv_mean,
                    "train/advantage_std": adv_std,
                    **reward_metrics,
                }
                logger.log_metrics(log_dict, step=global_step)
                ce_str = f"  ce={m.get('ce_loss', 0):.4f}" if ce_coef > 0.0 else ""
                print(
                    f"[step {global_step:5d}] loss={m.get('loss', float('nan')):.4f}"
                    f"{ce_str}  "
                    f"grad_norm={m.get('grad_norm', float('nan')):.4f}  "
                    f"lr={m.get('lr', 0):.2e}  "
                    f"align={reward_metrics.get('ebft/alignment', 0):.4f}  "
                    f"diversity={reward_metrics.get('ebft/diversity', 0):.4f}",
                    flush=True,
                )

            # ----------------------------------------------------------------
            # 7. Checkpointing
            # ----------------------------------------------------------------
            if (
                ckpt_cfg.get("enabled", False)
                and global_step % save_every == 0
            ):
                ckpt_dir = os.path.join(
                    ckpt_cfg["checkpoint_dir"], f"step_{global_step:06d}"
                )
                os.makedirs(ckpt_dir, exist_ok=True)
                policy.save_checkpoint(
                    weights_path=os.path.join(ckpt_dir, "weights"),
                    optimizer_path=os.path.join(ckpt_dir, "optimizer"),
                    tokenizer_path=ckpt_dir,
                    checkpointing_cfg=ckpt_cfg,
                )
                print(f"Saved checkpoint to {ckpt_dir}")

        print(f"Epoch {epoch} complete (global_step={global_step})")

    policy.shutdown()
    cluster.shutdown()
    print(f"Training complete after {global_step} steps.")


if __name__ == "__main__":
    main()
