"""2-step smoke integration test for the Option-2 strided EBFT pipeline.

Flow per step:
  generate_strided_blocks → get_strided_features → feature_matching_rewards
  → train_strided

Uses the real Qwen2.5-1.5B model; expects 1 GPU.

Run:
  srun ... python -m pytest tests/integration/test_ebft_strided_smoke.py -v -s
"""

import math

import pytest
import torch

from nemo_rl.algorithms.ebft import feature_matching_rewards
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.policy.lm_policy import Policy

MODEL_PATH = (
    "/mnt/data/models/hf_model_dir/hub/models--Qwen--Qwen2.5-1.5B"
    "/snapshots/8faed761d45a263340a0528343f099c05c9a4323"
)

STRIDE = 64
CONTEXT_LENGTH = 64
GEN_LEN = 4
FEATURE_LAYERS = [0.5, 1.0]
EMBED_METHOD = "last_token"
ALIGNMENT_COEF = 1.0
DIVERSITY_COEF = 1.0
NUM_SAMPLES_PER_PROMPT = 1
TEMPERATURE = 0.7

# prompt length must satisfy: num_blocks = (prompt_len - gen_len - context_length)//stride + 1 >= 1
# minimum: prompt_len = context_length + gen_len + 1 = 64 + 4 + 1 = 69 → gives 1 block
# Use 200 for 2 blocks: (200 - 4 - 64)//64 + 1 = 132//64 + 1 = 2 + 1 = 3 blocks
PROMPT_LEN = 200
BATCH_SIZE = 2


def make_policy_config(model_path):
    return {
        "model_name": model_path,
        "tokenizer": {"name": model_path},
        "generation_batch_size": BATCH_SIZE,
        "train_global_batch_size": BATCH_SIZE,
        "train_micro_batch_size": BATCH_SIZE,
        "logprob_batch_size": BATCH_SIZE,
        "learning_rate": 1e-5,
        "precision": "bfloat16",
        "offload_optimizer_for_logprob": False,
        "max_grad_norm": 1.0,
        "generation": {
            "backend": "hf",
            "temperature": TEMPERATURE,
            "top_p": 1.0,
            "top_k": None,
            "max_new_tokens": 64,
            "stop_token_ids": None,
            "stop_strings": None,
            "colocated": {
                "enabled": True,
                "resources": {"gpus_per_node": None, "num_nodes": None},
            },
        },
        "dtensor_cfg": {
            "_v2": True,
            "enabled": True,
            "cpu_offload": False,
            "sequence_parallel": False,
            "activation_checkpointing": False,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "custom_parallel_plan": None,
        },
        "dynamic_batching": {
            "enabled": False,
            "train_mb_tokens": 4096,
            "logprob_mb_tokens": 4096,
            "sequence_length_round": 4,
        },
        "sequence_packing": {"enabled": False, "train_mb_tokens": 4096},
        "optimizer": {
            "name": "torch.optim.AdamW",
            "kwargs": {
                "lr": 1e-5,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "foreach": False,
                "fused": False,
            },
        },
        "scheduler": {
            "name": "torch.optim.lr_scheduler.CosineAnnealingLR",
            "kwargs": {"T_max": 100},
        },
    }


@pytest.fixture(scope="module")
def cluster():
    c = RayVirtualCluster(
        name="ebft_smoke",
        bundle_ct_per_node_list=[1],
        use_gpus=True,
        num_gpus_per_node=1,
        max_colocated_worker_groups=1,
    )
    yield c
    c.shutdown()


@pytest.fixture(scope="module")
def policy(cluster):
    from nemo_rl.models.generation import configure_generation_config

    config = make_policy_config(MODEL_PATH)
    tokenizer = get_tokenizer(config["tokenizer"])
    config["generation"] = configure_generation_config(config["generation"], tokenizer)
    p = Policy(
        cluster=cluster,
        config=config,
        tokenizer=tokenizer,
        init_reference_model=False,
    )
    p.prepare_for_lp_inference()
    yield p
    p.shutdown()


@pytest.mark.timeout(600)
def test_ebft_strided_2step(policy):
    """End-to-end 2-step EBFT strided loop: generate → features → rewards → train."""
    torch.manual_seed(0)

    # Synthetic prompt batch (random token IDs in vocab range)
    input_ids = torch.randint(1, 10000, (BATCH_SIZE, PROMPT_LEN))
    input_lengths = torch.full((BATCH_SIZE,), PROMPT_LEN, dtype=torch.int32)
    prompt_data = BatchedDataDict({
        "input_ids": input_ids,
        "input_lengths": input_lengths,
    })

    # Ground-truth features: we use a fixed random vector as a proxy (normally
    # these would come from a frozen reference model run on gold completions).
    # Shape: [B, num_blocks, feature_dim] — we'll get feature_dim from step 1.

    losses = []

    for step_idx in range(2):
        # --- Generation ---
        gen_out = policy.generate_strided_blocks(
            prompt_data,
            stride=STRIDE,
            context_length=CONTEXT_LENGTH,
            gen_len=GEN_LEN,
            temperature=TEMPERATURE,
        )
        num_blocks = int(gen_out["num_blocks"].item())
        prompt_len = int(gen_out["prompt_len"].item())
        assert num_blocks > 0, f"step {step_idx}: no blocks generated"

        # --- Feature extraction ---
        feat_out = policy.get_strided_features(
            gen_out,
            stride=STRIDE,
            context_length=CONTEXT_LENGTH,
            gen_len=GEN_LEN,
            feature_layers=FEATURE_LAYERS,
            embed_method=EMBED_METHOD,
        )
        gen_features = feat_out["features"]  # [B, num_blocks, feature_dim]
        feature_dim = gen_features.shape[-1]

        # Build fixed ground-truth features (same every step — they're synthetic)
        torch.manual_seed(42)
        gt_features_raw = torch.randn(BATCH_SIZE, num_blocks, feature_dim)
        gt_features = torch.nn.functional.normalize(gt_features_raw, p=2, dim=-1)

        # --- Reward computation ---
        # feature_matching_rewards expects [batch, dim]; flatten over blocks
        gen_flat = gen_features.view(BATCH_SIZE * num_blocks, feature_dim)
        gt_flat = gt_features.view(BATCH_SIZE * num_blocks, feature_dim)
        rewards_flat = feature_matching_rewards(
            gen_features=gen_flat,
            gt_features=gt_flat,
            num_samples_per_prompt=NUM_SAMPLES_PER_PROMPT,
            alignment_coef=ALIGNMENT_COEF,
            diversity_coef=DIVERSITY_COEF,
        )  # [B * num_blocks]
        rewards = rewards_flat.view(BATCH_SIZE, num_blocks)  # [B, num_blocks]

        # --- Training step ---
        train_data = BatchedDataDict({
            "full_sequences": gen_out["full_sequences"],
            "rewards": rewards,
            "num_blocks": gen_out["num_blocks"],
            "prompt_len": gen_out["prompt_len"],
        })

        policy.prepare_for_training()
        try:
            metrics_list = policy.train_strided(
                train_data,
                stride=STRIDE,
                context_length=CONTEXT_LENGTH,
                gen_len=GEN_LEN,
                whiten_rewards=True,
            )
        finally:
            policy.prepare_for_lp_inference()

        assert metrics_list, f"step {step_idx}: empty metrics"
        m = metrics_list[0]
        assert math.isfinite(m["loss"]), f"step {step_idx}: loss={m['loss']}"
        assert math.isfinite(m["grad_norm"]), f"step {step_idx}: grad_norm={m['grad_norm']}"
        assert m["lr"] > 0, f"step {step_idx}: lr={m['lr']}"
        losses.append(m["loss"])
        print(
            f"[step {step_idx}] num_blocks={num_blocks} feature_dim={feature_dim} "
            f"loss={m['loss']:.4f} grad_norm={m['grad_norm']:.4f} lr={m['lr']:.2e}",
            flush=True,
        )

    print(f"losses over 2 steps: {losses}", flush=True)
    # Both losses should be finite — we don't require a specific direction
    # since rewards are random; just verify the pipeline runs end-to-end.
    assert all(math.isfinite(l) for l in losses), f"non-finite loss in {losses}"
