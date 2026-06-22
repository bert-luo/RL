# Energy-Based Fine-Tuning (EBFT) — Design & Implementation Plan

**Status:** Phases A + B + C COMPLETE and **dynamically validated** on Qwen2.5-
1.5B/OpenCodeInstruct (structured smoke: 2 GRPO steps, both v1+v2 extractors;
strided smoke: 2 GRPO steps over windowed data). Committed checkpoint: tag
`ebft-progress` → `613bba8f` (kept off `HEAD`, which stays at the container
commit `db8a0ef43` so dev-mode runs; re-commit/rebase for the upstream PR).
Phase D Axolotl parity run (D4) **COMPLETED** (SLURM job 48081, exit 0, ~26.5h,
final ckpt step 12500). **Phase E — Option-2 block-parallel strided
implementation** COMPLETE; GT causal bug fixed (2026-06-16); 8-GPU parity
run live (SLURM job 49108). See §Option-2 below.

**Phase E progress as of 2026-06-16:**

| Step | What | Status |
|---|---|---|
| E1 | Pure builders + CPU unit tests (mask, positions, strided windows) | ✅ done — 19/19 green |
| E2 | `generate_strided_blocks` worker method + `assert_strided_mask_isolation` | ✅ done |
| E3 | `get_strided_features` worker + `lm_policy` dispatch | ✅ done — unit test green |
| E4 | `train_strided` worker + `lm_policy` dispatch | ✅ done — unit test green |
| E5 | `run_ebft_strided.py` driver + `ebft_strided.yaml` config | ✅ done |
| E5-smoke | 2-step integration test on Qwen2.5-1.5B (real GPU, 1 GPU) | ✅ passed |
| E5-smoke-8gpu | 5-step integration test on Qwen2.5-1.5B (8-GPU, dp_size=8) | ✅ passed (SLURM jobs 48879, 49105, 49106 — note: sacct shows FAILED/exit-15 but this is Ray head SIGTERM during cleanup, driver exit=0 "Training complete after 5 steps.") |
| E6 | 8-GPU 2-epoch parity run (global batch 64, 12500 steps) | 🔄 RUNNING — SLURM job 49108 (GT causal fix B4; raw-doc anchor; prior: 49026 cancelled ~2480, 48900 bad config path, 48880 cancelled ~2340) |
| E6-B5 | Same run with anchor_offset=question_len (blocks in answer span) | 🔄 RUNNING — SLURM job 49123 (launched in parallel with 49108 for comparison) |
| E7 | DCP→HF conversion → HumanEval pass@{1,4,16} | ⬜ TODO |

## Phase D status (overnight run)

- **D1 (short validation):** done — 50 strided GRPO steps, stable, reward
  computed (flat `Avg Reward` at lr 1e-6 is expected; GRPO learns from
  group-relative advantages, real signal is HumanEval).
- **D2 (parity run):** job 47864 manually cancelled (scancel) at step 2138/3000
  while healthy; last checkpoint `step_2000`. RESUMED as SLURM job 48082 (same
  config, `--resume-from .../47864/checkpoints/step_2000`, continues 2000→3000).
  Note: `save_optimizer=false`, so resume reloads weights only and reinits the
  optimizer — negligible at constant lr 1e-6. Original launch — SLURM job 47864, `run_ebft.py` +
  `ebft-strided.yaml`, overrides `max_num_steps=3000 num_prompts_per_step=16
  train_global_batch_size=64 +data.train.max_windows_per_doc=8
  checkpointing.enabled=true metric_name=null save_period=500
  save_optimizer=false cluster.gpus_per_node=1`. ~2.5 steps/min (~19h for 3000),
  so it produces checkpoints every 500 steps under
  `experiments/ebft_strided_parity/47864/checkpoints/` (evaluable mid-run).
  Two config gotchas fixed: `checkpointing.keep_top_k` must be int (not null);
  validation must be fully off (`val_period=0`).
- **D3 (HumanEval, morning):** convert a checkpoint DCP→HF (adapter
  `dcp_to_hf_nemo_rl.sh` / `convert_weights.sh`), then run HumanEval pass@1/4/16
  via `/mnt/home/albert/inf2-evals/nemo-evals` (Evaluator bigcode/code-gen).
  Target (paper Table 1, Qwen2.5-1.5B): base 0.484/0.424 → EBFT 0.548/0.510.
- **D4 (Axolotl cross-run):** UNBLOCKED + smoke-validated (job 48020, exit 0).
  - **Container:** `/mnt/data/images/axolotl-0.16.2-ebft-cu130.sqsh` — built via
    `enroot import docker://axolotlai/axolotl:main-20260425-py3.11-cu128-2.9.1`
    (matches this checkout's `0.16.2.dev0`; the image already ships the EBFT
    trainers, but we mount the local checkout over `/workspace/axolotl` to use
    our exact config/transform). The nightly's torch is actually 2.11.0+cu130
    while its torchvision is +cu128 (ABI mismatch → `torchvision::nms does not
    exist`, cascading through transformers); fixed by uninstalling torchvision
    (not needed for text EBFT) via a pyxis `--container-writable --container-save`
    fixup. `enroot import`'s layer flatten must run on a **compute node**
    (login node lacks the privilege → `enroot-aufs2ovlfs: Operation not permitted`).
  - **Launch:** `examples/ebft/launch_ebft_axolotl.sh` (self-submits sbatch →
    pyxis srun, single B200, in-process `python` launcher). Two gotchas baked in:
    (1) axolotl forwards stray CLI flags to the accelerate launcher, so overrides
    are merged into a per-job derived YAML, not passed as `--flag`; (2) accelerate
    `PartialState` sees the SLURM env and attempts an env:// rendezvous, so single-
    process `MASTER_ADDR/PORT/WORLD_SIZE/RANK/LOCAL_RANK` are set explicitly.
  - **Parity config:** `examples/ebft/qwen2.5-1.5b-ebft-strided-structured-parity.yaml`
    — §7 hparams on `sjelassi/opencode-instruct_100k_200tok` (full train, 2 ep,
    constant+3% warmup, global batch 64 = 16 docs × 4 samples on 1 GPU).
  - **`sequence_len` matters a lot:** axolotl derives `num_blocks` from `seq_len`,
    not real content length, so padding to 2048 on this ~200-tok data made ~230
    blocks/doc (~90% over padding) → ~3.5s/doc (~56s/optimizer-step, ~8 days for
    2 ep) AND padding blocks contaminated the reward (flat `align`≈0.85). Measured
    prompt+answer p99=548/max=787, so `seq_len=512` (fits 98.6%) cuts to ~42
    blocks/doc → ~0.45s/doc (~7s/step, ~24h for 2 ep) and a clean reward (`align`
    ~0.9–1.3, `divers` ~0.1–0.23). ~8× faster + more faithful.
  - **Run it:** `cd /mnt/home/albert/other/axolotl && examples/ebft/launch_ebft_axolotl.sh`
  - **Crash + fix (job 48038):** first parity run died at step 91/12500 with
    `RuntimeError: element 0 of tensors does not require grad`. Root cause: a doc
    whose prompt exceeded the 512 truncation (`anchor_offset=519 > seq_len=512`)
    made `num_blocks <= 0`, and the too-short-batch guard in
    `strided.py:compute_loss` returned `dummy_loss = input_ids.float().mean()*0.0`
    — a non-leaf int→float cast with no grad path, so `.backward()` crashed.
    Fix: route the zero loss through a trainable parameter
    (`next(p for p in model.parameters() if p.requires_grad).sum()*0.0`) so the
    batch is skipped with a valid (zero) gradient. Recurs ~1% of batches, so the
    guard must produce a grad-carrying loss.
  - **Parity run COMPLETED:** SLURM job 48081 (hpc-mid, 1×B200, 48h),
    exit 0, ~26.5h wall-clock. Final checkpoint at step 12500 under
    `experiments/ebft_axolotl_parity/48081/checkpoint-{11000,11500,12000,12500}`.
    Healthy step logs: `align ~0.9–1.3`, `divers ~0.1–0.23`, `blocks ~40–48`,
    ~0.45s/doc.
  - **Reference runtime:** paper reports EBFT on Qwen2.5-1.5B took ~36h on 2×
    H100 80GB (OpenRLHF/Ray/DeepSpeed backend). B200≫H100 80GB so our 1×B200
    run is already competitive.
  - **Multi-GPU scaling (if needed):** data-parallel scales near-linearly since
    the compute is per-doc (13 forward passes, tiny all-reduce for 1.5B). To hit
    12–16h: 2×B200 suffices (~12h). To hit 3–4h: 8×B200 (single node). Adjust
    `gradient_accumulation_steps = 16/G` to keep global batch = 64. Axolotl
    multi-GPU: trainer has explicit 2-GPU branch (feature net on `cuda:(rank+1)%G`
    — no-grad, just placement). Launch path: switch to `LAUNCHER=accelerate` +
    FSDP config, or `torchrun`; single-node easiest first step. Gotcha: if each
    DDP rank sees all GPUs, feature-net placement causes cross-rank GPU contention;
    set `CUDA_VISIBLE_DEVICES` per local rank to isolate. Smoke with `max_steps=4`
    before committing to a full multi-GPU run.
  - **Parity caveat (context window):** axolotl's strided mask conditions block
    *k* on the **full prefix `[0:anchor_k]`** (`in_context = kv_idx < block_idx*
    stride + ctx`, no lower bound — `strided.py:_strided_mask_mod`), i.e. a
    *growing* context, NOT the fixed `[anchor−ctx:anchor]` window assumed by the
    Phase-C Option-1 equivalence argument below. So axolotl ≈ Option 2 (the
    deferred faithful path), and the "strided = pure compute-packing" claim in §3
    does not strictly hold against it. Reconcile against the OpenRLHF reference
    `build_strided_attention_mask_and_positions` before trusting a head-to-head
    HumanEval delta.

## Launch crib (dev-mode runs)

Progress lives on tag `ebft-progress`; `HEAD` is reset to the container commit
`db8a0ef43` so dev-mode's version check passes (re-commit/rebase for the PR).
Runs: `WANDB_API_KEY`/`HF_TOKEN` sourced from `inf2-training/.env` (HF_API_KEY →
HF_TOKEN); `launch_nemo_rl.sh --dev-mode` force-enables wandb. Feature extractor
needs `tensor_parallel_size=1` + sequence_packing off; the env's 1 GPU + the
training cluster must fit the node (`cluster.gpus_per_node` ≤ physical − 1).

**Backends:** `get_features` is implemented on **both** DTensor workers — v1
(`dtensor_policy_worker.py`) and v2/automodel (`dtensor_policy_worker_v2.py`,
via an `output_hidden_states` flag added to `model_forward`). v1 is covered by a
GPU unit test (`use_v2=False`) and a smoke run; v2 is validated by a smoke run
with `dtensor_cfg._v2: true` (the `use_v2=True` unit-test param runs in CI under
`uv run --extra automodel`, since the driver venv lacks `nemo_automodel`). The
exemplar `ebft.yaml` uses the default `_v2: true`.

**Smoke-run fixes (config/wiring; core logic unchanged):** (1) disable
validation via `val_period=0` when no val set; (2) size the training cluster so
training+vLLM + the 1-GPU extractor fit (`cluster.gpus_per_node`); (3) env reads
`num_samples_per_prompt` from its `ebft` config block (not per-sample metadata);
(4) extractor `dtensor_cfg._v2: false`; (5) extractor policy block needs
`offload_optimizer_for_logprob` and `reward_model_cfg.enabled: false`. (1)+(2)
are run-time choices; (3)–(5) are baked into the env code / `ebft.yaml`.

**B3 wiring landed:** `feature_matching` in `ENV_REGISTRY`;
`opencode_instruct_ebft_processor` in `PROCESSOR_REGISTRY`;
`OpenCodeInstructEBFTDataset` as `OpenCodeInstruct` in `DATASET_REGISTRY`;
`examples/run_ebft.py` (thin delegate to `run_grpo.py`);
`examples/configs/ebft.yaml` (inherits `grpo_math_1B.yaml`; EBFT knobs under
`env.feature_matching.ebft.*`).
**Branch:** `ebft` (based on `db8a0ef43`, the commit baked into
`/mnt/data/images/nemo-rl-gemma4-db8a0ef4.sqsh`)
**Owner:** albert@inflection.ai
**Last updated:** 2026-06-16

### Bug E6-B4: GT features computed in strided format instead of causal (found 2026-06-16)

**Symptom:** NeMo-RL `align` ~0.20 (cosine_sim ~0.20) vs Axolotl/OpenRLHF effective
cosine_sim 0.45–0.65 — a persistent 2–3× gap that survived all earlier fixes.

**Root cause:** `run_ebft_strided.py` built `gold_full_seqs` by placing the GT document
tokens into the *strided generated positions* and ran `get_strided_features` on that
packed sequence. The GT tokens could only attend to their strided context window (not the
full causal prefix), producing low-information, weakly-discriminative feature vectors.

**Reference behaviour (OpenRLHF `critic.py`, Axolotl `strided.py`):** Both extract GT
features from the *original prompt positions* via a **standard causal forward pass** on
the document tokens. For each block k the GT embedding is the hidden state at position
`context_length + k*stride + (gen_len−1)` in the causal output, giving each GT token the
full document prefix as context.

**Fix (2026-06-16):**
- Added `get_causal_block_features` worker method to
  `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py`: runs a plain causal
  forward pass on the raw prompt tokens and extracts hidden states at anchor positions.
- Added dispatch `Policy.get_causal_block_features` to
  `nemo_rl/models/policy/lm_policy.py`.
- Updated `examples/run_ebft_strided.py`: removed `_build_gold_full_seqs`, replaced
  GT feature extraction (step 2) with `policy.get_causal_block_features(doc_data, ...)`.
- Job 49026 cancelled; smoke re-run as jobs 49105 + 49106 — both completed "Training complete after 5 steps." (SLURM marks FAILED due to Ray head cleanup SIGTERM, not a real failure).
- E6 launched as job 49108 with B4 fix. align ~0.22–0.35 (better than pre-B4 ~0.20 but still ~2× below Axolotl reference of cosine_sim 0.45–0.70).

### Bug E6-B5: Strided blocks placed in question span instead of answer span (found 2026-06-17)

**Symptom:** NeMo-RL align (cosine_sim) ~0.22–0.35 vs Axolotl cosine_sim 0.45–0.70 at step 0 — a persistent 2× gap that survived the B4 GT-causal fix.

**Root cause:** NeMo-RL used ``context_length=8`` as the fixed anchor_offset (block start position) for all docs. The first strided block starts at document position 8 — deep inside the question. Axolotl D4 uses **structured data** (separate question/answer labels), detects the answer start via ``labels != -100``, and sets ``anchor_offset = max_prompt_len_in_batch``, placing all blocks within the answer/completion span. Code–completions in the answer region are much easier for the model to predict → higher GT/gen cosine similarity → more informative reward signal.

**Reference (Axolotl ``strided.py`` lines 589–617):**
```python
if "prompt_length" in inputs or ("labels" in inputs and ...):
    anchor_offset = max_prompt_len + ebft_min_completion_prefix
else:
    anchor_offset = ctx_len   # raw-document fallback
```

**Fix (2026-06-17):**
- ``_load_and_tokenize_docs`` now returns ``(token_ids, question_len)`` pairs.
- ``_batch_iter`` yields ``(doc_batch, batch_qlens)`` pairs.
- Per-batch: ``anchor_offset = max(max(batch_qlens), context_length)`` — blocks start right after the longest question in the batch (matching Axolotl's structured-data logic).
- ``anchor_offset`` threaded through ``generate_strided_blocks``, ``get_causal_block_features``, and ``train_strided`` all the way down to the mask builder in ``ebft.py``.
- ``num_blocks`` now varies per batch; ``train/anchor_offset`` logged to W&B.

**Position formula (last_token, matching Axolotl):**
  GT pos for block k = `context_length + k * stride + (gen_len − 1)`
  → slides a window of size `gen_len` with step `stride` over the doc tokens
     starting from `context_length`, taking the last token of each window.

**Per-layer normalization note:** Both NeMo-RL and Axolotl use per-layer L2-norm before
concat (matching each other but differing from OpenRLHF's concat-then-norm). Kept as-is
since Axolotl already validates the training signal and we want NeMo-RL ↔ Axolotl parity
first before considering alignment with the original OpenRLHF norm convention.

**Whitening note — NeMo-RL vs OpenRLHF differ significantly:**

| Aspect | NeMo-RL (`ebft.py`) | OpenRLHF (`embedding_utils.py`) |
|---|---|---|
| Axis whitened | Feature space (D×D covariance) | Sample space (N×N Gram, via SVD) |
| Scope | One global transform for the whole batch | Per prompt group independently |
| Method | Eigendecomposition of feature covariance | SVD of the N×D sample matrix → `W = U diag(1/S) U^T` |
| Post-whitening L2 norm | Yes | No (`normalize=False`) |
| Input shape | Pooled `[B, D]` | Unflattened `(num_prompts, n_samples, num_blocks, seq_len, num_features, hidden)` |

NeMo-RL's ZCA decorrelates **feature dimensions** globally (removes correlations in the D-dim feature space). OpenRLHF's ZCA makes the **n_samples within each prompt group** approximately orthonormal (whitening in sample space, applied per-group). These solve different problems — the paper only says "optional whitening (ZCA on features) ≈ optimizing χ² divergence" without specifying which axis; the per-group sample-space variant is an OpenRLHF implementation choice not documented in the paper.

**Bug E6-B7 (whitening): FIXED (2026-06-21).** NeMo-RL was using global feature-space ZCA (D×D covariance eigendecomposition, one transform for the whole batch) instead of OpenRLHF's per-group sample-space ZCA (SVD of the [n, D] gen matrix per prompt group, making the n samples within each group approximately orthonormal). Replaced `compute_whitening_transform`/`apply_whitening` with `_whiten_per_group` in `nemo_rl/algorithms/ebft.py`. Committed at `9aa5fbcb`. Parity run 49619 (`ebft_strided_parity_whitening`) launched (8-GPU, 2-epoch, fresh from base). Step-10 metrics: `align=0.5886` — in the Axolotl reference range (0.45–0.70). ✅

**Bug E6-B8 (whitening rank-deficiency): FIXED (2026-06-22).** `_whiten_per_group` applied a truncated whitening transform (zeroing small singular values) to rank-deficient groups. When n=4 rollouts are near-duplicate (rank-1 SVD), this collapses all 4 samples to parallel vectors after L2-norm, driving diversity → 2 (maximum) instead of → 0 — the opposite of intent. Observable symptom in run 49619: diversity rose from 0.47 at step 10 to 0.74 at step 12500, compared to ORL's stable 0.14. Fix: detect groups where effective rank < n (`above_tol.all(dim=-1)`) and fall back to the original L2-normed features for those groups, matching ORL's behavior (raw cosine_sim ≈ 0.14 mean for ~25% rank-deficient groups). Committed at `3e5c28f4`. Parity run 49689 (`ebft_strided_parity_whitening2`) launched (8-GPU, fresh from base). 🔄 RUNNING

### Phase E launch crib (Option-2 block-parallel strided)

Full E6 parity run (8-GPU, 2 epochs, global batch 64):
```bash
cd /mnt/home/albert/inf2-training
source .env
./inf2_training/scripts/launch_nemo_rl.sh \
  --container nemo-rl-gemma4-db8a0ef4.sqsh \
  --recipe examples/run_ebft_strided.py \
  --config examples/configs/ebft_strided.yaml \
  --experiment ebft_strided_parity \
  --nodes 1 --gpus-per-node 8 --dev-mode
```
NOTE: `--config` path is relative to the container workdir `/opt/nemo-rl` (not the host).
Checkpoints land under `/mnt/home/albert/inf2-training/experiments/ebft_strided_parity/<JOB_ID>/checkpoints/step_{N}/`.

Smoke (5 steps, verifies multi-GPU wiring):
```bash
bash inf2_training/scripts/launch_nemo_rl.sh \
  --recipe examples/run_ebft_strided.py \
  --config 3rdparty/nemo-rl/examples/configs/ebft_strided.yaml \
  --args "ebft_strided.max_steps=5 data.max_docs=500" \
  --nodes 1 --gpus-per-node 8 --dev-mode
```

**Bugs fixed during 8-GPU smoke (2026-06-15):**

1. **Missing logger config keys** (`ebft_strided.yaml`): Container's `Logger.__init__`
   checks `swanlab_enabled` (line 916), `mlflow_enabled` (line 930), and
   `monitor_gpus` (line 940) — all absent from the initial minimal logger block.
   Fix: added `swanlab_enabled: false`, `mlflow_enabled: false`, `monitor_gpus: false`
   to the `logger:` section (smoke jobs 48374 → 48877 → 48878).

2. **Multi-GPU scalar extraction — `.item()` on `[dp_size]` tensor:** With
   `dp_size=8`, `generate_strided_blocks` dispatches via `run_all_workers_sharded_data`
   and `BatchedDataDict.from_batches()` stacks each worker's scalar `num_blocks`
   and `prompt_len` into a `[8]` tensor. `.item()` requires a scalar/single-element
   tensor → `RuntimeError: a Tensor with 8 elements cannot be converted to Scalar`.
   Fix: replaced `.item()` with `.flatten()[0].item()` in three places:
   - `run_ebft_strided.py` line ~295: `gen_out["num_blocks"]` / `gen_out["prompt_len"]`
   - `lm_policy.py` `get_strided_features`: same two fields before worker dispatch
   - `lm_policy.py` `train_strided`: same two fields before worker dispatch
   (smoke job 48878 → 48879, passed 5 steps)

**Bug fixed during E6 metric analysis (2026-06-15) — cancelled job 48880, relaunched as 48900:**

3. **Per-layer feature normalization missing in `get_strided_features` (and `pool_features`):**
   Comparing E6 metrics (job 48880, steps 1–2340) to the Axolotl D4 reference showed
   `align` ~0.15–0.32 (logged cosine-sim) vs Axolotl ~0.45–0.65 (accounting for
   Axolotl's 2× logging scale). Root cause: `get_strided_features` concatenated raw
   per-layer hidden states then applied a single L2-norm to the concatenated vector.
   Axolotl (and the OpenRLHF reference critic `hidden_state_method=concat`) normalizes
   each layer separately before concatenating, so every layer contributes equally to
   the feature direction regardless of activation magnitude. With Qwen2.5-1.5B's layers
   having very different activation scales, the dominant-magnitude layer was hijacking
   the post-concat unit vector, artificially suppressing measured cosine similarity.
   Fix: added `blk_feat = F.normalize(blk_feat, p=2, dim=-1)` inside the layer loop
   in `get_strided_features` (`dtensor_policy_worker_v2.py`) and the same per-layer
   normalization in `pool_features` (`algorithms/ebft.py`) for consistency.
   Job 48880 cancelled at step ~2340 (trained on incorrect rewards); relaunched as 48900.

---

## 1. Goal

Add **Energy-Based Fine-Tuning (EBFT)** to NeMo-RL as a runnable recipe, built on
the existing GRPO machinery, and eventually contribute it upstream to
NVIDIA-NeMo/RL.

EBFT is the method from **"Matching Features, Not Tokens: Energy-Based
Fine-Tuning of Language Models"** ([arXiv 2603.12248](https://arxiv.org/abs/2603.12248),
project page <https://energy-based-fine-tuning.github.io/>). It replaces a task
verifier/reward with a **feature-matching reward**: on-policy completions are
rewarded for matching the feature statistics of a ground-truth completion, as
measured by a frozen feature extractor. It is reward-free (no verifier, no unit
tests) yet reported to match or exceed RLVR on downstream accuracy.

References used to ground this work:
- Paper: <https://arxiv.org/abs/2603.12248>
- Reference implementation (OpenRLHF): <https://github.com/sjelassi/ebft_openrlhf>
- Downstream productization (Axolotl): structured/strided EBFT config surface

---

## 2. The algorithm

Per generated sample `ŷ` (in a prompt group of size `n`, with ground truth `y`):

```
r(ŷ) = alignment_coef · 2·φ(ŷ)·φ(y)
     − diversity_coef  · 2·φ(ŷ)·( (1/(n−1)) · Σ_{j≠i} φ(ŷ_j) )
```

- `φ` = a **frozen feature extractor** (a frozen copy of the policy), producing a
  pooled, L2-normalized vector from intermediate hidden states.
- **Alignment** term pulls each completion toward the ground-truth features.
- **Diversity** term is a leave-one-out estimate over the *other* on-policy
  samples of the same prompt. It is **not** a variance-reduction baseline — it
  comes from the gradient of the feature moment-matching objective
  `‖E_θ[φ(ŷ)] − φ(y)‖²` and prevents mode collapse.
- Optionally `+ γ·L_CE` (cross-entropy on ground-truth tokens) added in the loss.
- Optional **whitening** (ZCA on features) ≈ optimizing χ² (≈ KL) divergence.

### Two key design facts (resolved during review)

1. **Group-relative advantage is retained, not omitted.** The per-sample reward
   above (a scalar) is fed into GRPO's standard `grpo`/`rloo` advantage baseline.
   The diversity term (reward level) and the GRPO baseline (estimator-variance
   level) are distinct operations at different stages; both being "leave-one-out"
   is intentional and does not double-count. The reference's `EBFTPolicyLoss` is
   vanilla clipped PG (`-ratio · advantages`); normalization lives upstream in
   advantage computation, exactly like GRPO.

2. **Generation and feature extraction are separate model passes.** vLLM is used
   only to produce completion *tokens* (structured mode); the hidden states for
   `φ` come from a **separate frozen-model forward pass** over the completed
   sequences (the reference's "critic"). vLLM never needs to emit hidden states.
   This mirrors how GRPO already generates with vLLM then recomputes logprobs on
   the training worker.

---

## 3. Architectural decision: GRPO env + feature worker (v1)

**EBFT structured-mode = GRPO with the verifier reward swapped for the
feature-matching reward.** NeMo-RL's GRPO loop is reward-source-agnostic
(rewards come from `EnvironmentInterface.step()` returning a `[B]` tensor), and
the frozen-model-scoring pattern already exists (`RewardModelEnvironment`).

Chosen approach (confirmed with owner):
- **Reuse `grpo_train` verbatim.** No new algorithm loop, no fork.
- Add a frozen-feature-extractor capability to the policy worker
  (`get_features`) and a `FeatureMatchingEnvironment` that returns the EBFT
  reward.
- The **recipe + YAML** is the user-facing surface; the **env + worker** are the
  reusable building blocks that power-users compose (e.g. EBFT reward alongside a
  verifier reward).

Alternatives considered and rejected for v1: a first-class `ebft.py` algorithm
(more code, defer), and faithfully porting the OpenRLHF actor/critic structure
(largest effort, includes strided mode).

### API / config surface

We **borrow the published EBFT vocabulary** (paper-/Axolotl-faithful names) but
**not Axolotl's architecture** (no flat `rl: ebft` selector, no plugin model —
those are alien to NeMo-RL's recipe + `MasterConfig` dispatch). Knobs are nested
under the component that owns them, per NeMo-RL config conventions:

```yaml
env:
  feature_matching:
    feature_model_name: ${policy.model_name}   # frozen copy of init policy
    feature_layers: [0.25, 0.5, 0.75]          # fractional transformer depths
    embed_method: last_token                    # last_token | mean_pooling
    use_whitening: false                        # SVD/ZCA feature whitening
    alignment_coef: 1.0
    diversity_coef: 1.0
    resources: {num_nodes: 1, gpus_per_node: 1}
loss_fn:
  ce_coef: 0.0                                  # γ·L_CE auxiliary (phase 2)
grpo: {...}                                     # generation/advantage reused
```

Config classes follow v2 conventions: **`pydantic.BaseModel`** with
`extra="allow"`, defaults on the field (see `FeatureMatchingRewardConfig` in
`nemo_rl/algorithms/ebft.py`).

---

## 4. Components & files

| Component | Path | Status |
|---|---|---|
| Pure feature-matching math + reward/metrics + config | `nemo_rl/algorithms/ebft.py` | ✅ done, tested |
| Unit tests (CPU-only) | `tests/unit/algorithms/test_ebft.py` | ✅ 13/13 green |
| `get_features` worker method (DTensor) | `nemo_rl/models/policy/workers/dtensor_policy_worker.py` | ✅ done (GPU test written, not yet run) |
| Interface plumbing (`FeaturesOutputSpec`, `Policy.get_features`) | `nemo_rl/models/policy/interfaces.py`, `lm_policy.py` | ✅ done, import-validated |
| `FeatureMatchingEnvironment` | `nemo_rl/environments/feature_matching_environment.py` | ✅ done (CPU reward core tested) |
| Env registry entry | `nemo_rl/distributed/ray_actor_environment_registry.py` | ✅ done |
| GPU integration test (`get_features`) | `tests/unit/models/policy/test_dtensor_worker.py` | ✅ passed on GPU (v1 DTensor); caught + fixed a `batch_size` KeyError |
| OpenCodeInstruct EBFT processor | `nemo_rl/data/processors.py` (`opencode_instruct_ebft_processor`) | ✅ done (recipe wiring pending in B3) |
| OpenCodeInstruct data transform | `nemo_rl/data/` (TBD) + inf2 adapter | ⬜ pending |
| Recipe | `examples/run_ebft.py` (+ inf2 `run_ebft.py`) | ⬜ pending |
| Exemplar config | `examples/configs/ebft.yaml` (+ inf2 `configs/ebft/*.yaml`) | ⬜ pending |

The pure math in `ebft.py` is intentionally framework-free (only `torch` +
`pydantic`) so it is CPU-unit-testable and importable from both the worker
(pooling) and the environment (reward). No import cycle: `algorithms.ebft`
imports nothing from `models/`.

---

## 5. Plan (ordered phases)

Both EBFT modes share the same feature-matching reward and feature extractor
(Phase A); they differ only in how completions are generated. **Strided mode is
in scope, not deferred** — it is the configuration the paper uses for its
Qwen2.5-1.5B / OpenCodeInstruct result, so it is required for parity (see §7).
Structured mode (Phase B) is sequenced first because it is the quickest path to a
runnable EBFT and validates the shared reward end-to-end on real generations
before we take on the larger strided generation path.

### Phase A — Shared feature-matching core
- **A1 — pure math + config.** `nemo_rl/algorithms/ebft.py` + CPU unit tests.
  ✅ **done, 11/11 green.**
- **A2 — `get_features` worker method** *(the one novel model capability; used by
  BOTH modes).*
  - `dtensor_policy_worker.py`: add `get_features(data, feature_layers,
    embed_method) -> BatchedDataDict({"features": [B, D]})`. Forward under
    `no_grad` with `output_hidden_states=True`; call
    `ebft.pool_features(outputs.hidden_states, input_lengths, ...)`. Model after
    the existing `score()` method (same microbatch / attention-mask /
    `unshard_fsdp2` scaffolding; `score()` already touches
    `outputs.last_hidden_state`).
  - Plumb through `interfaces.py` (`PolicyInterface`) and `lm_policy.py`
    (`Policy.get_features` dispatch).
  - Megatron worker: implement for parity, or `NotImplementedError` + gate to
    DTensor initially.
  - **Tests:** GPU-marked integration test (forward needs a GPU); pooling math
    already covered by `test_ebft.py`.

### Phase B — Structured mode (vLLM + GRPO) — quickest runnable EBFT
- **B1 — `FeatureMatchingEnvironment` + registry.**
  - `@ray.remote` class implementing `EnvironmentInterface` (`# pragma: no cover`
    per testing conventions). Model on `RewardModelEnvironment`.
  - `__init__`: build frozen feature `Policy(init_optimizer=False,
    init_reference_model=False)`; cache ground-truth features; optionally compute
    a whitening transform via `ebft.compute_whitening_transform`.
  - `step(message_logs, metadata)`: extract `φ(ŷ)` from rollouts and `φ(y)` from
    `metadata["ground_truth_text"]`; call `ebft.feature_matching_rewards(...)`
    with contiguous group size `n`; return `EnvironmentReturn(rewards=[B],
    terminateds=all-True, ...)`. Emit `ebft/alignment`, `ebft/diversity`,
    `ebft/cfm_loss`.
  - Register `"feature_matching"` in `ray_actor_environment_registry.py`.
  - **Tests:** unit-test `step` reward wiring with a *fake* feature policy (CPU)
    to cover grouping / expansion / metrics.
- **B2 — structured OpenCodeInstruct transform.** `question → prompt`,
  `answer → metadata["ground_truth_text"]`; stamp group size `n`. Ground truth
  goes into env metadata, **not** loss labels.
- **B3 — structured recipe + exemplar config.** `examples/run_ebft.py` (reuses
  GRPO setup, wires `task_to_env → FeatureMatchingEnvironment`);
  `examples/configs/ebft.yaml` (Qwen2.5-1.5B, schema §3); inf2 mirror
  `inf2_training/nemo_rl_adapter/run_ebft.py` + `configs/ebft/qwen2.5-1.5b.yaml`.

### Phase C — Strided mode (parity-critical)

**Preferred path: Option 1 — windowed data-prep + standard generation.**
CORRECTION (verified against `build_strided_attention_mask_and_positions`, raw
source): a block conditions on a **GROWING prefix `[0 : k*stride + context_length]`**
within its document — there is **no lower bound**, NOT a fixed `[anchor−ctx:anchor]`
window (an earlier summary misread this). Blocks are still **isolated from each
other**, so generating each *full prefix* `document[:end_k]` as an independent
prompt is distributionally equivalent to the packed block-parallel forward — the
data-transform approach holds, but the prompt must be the growing prefix, not a
fixed window. (This is why axolotl ≈ this same growing-prefix scheme; see §D4.)

- **C1 — strided/`pretrain_mode` processor (growing-prefix).** Slice each
  document into rows: `prompt = document[:end_k]`, `end_k = context_length +
  k*stride`; `ground_truth = document[end_k : end_k+generate_max_len]`. Reuse
  vLLM generation (`max_new_tokens = generate_max_len = 8`), GRPO, and
  `FeatureMatchingEnvironment` unchanged (Qwen2.5 base ⇒ no-chat-template
  tokenizer ⇒ effectively raw concat). Implemented in
  `ebft.strided_windows` + `OpenCodeInstructStridedEBFTDataset`. `max_total_
  sequence_length` bumped to 256 (prefixes grow to ~full doc length). **Tests:**
  `strided_windows` growing-prefix unit tests (16/16) + a dataset windowing
  check confirming prefixes grow by `stride`.
- **C2 — strided recipe + config.** `examples/configs/ebft-strided.yaml` mapping
  `qa_code.yaml` parity hyperparameters (§7): `stride=8`, `ctx=8`,
  `generate_max_len=8`, `n_samples_per_prompt=4`, `advantage_estimator=rloo`,
  `ce_coef=0.03`, `use_whitening=true`.

**Fallback: Option 2 — faithful flex_attention block-parallel** (only if Option 1
throughput is inadequate; at `ctx=8` this is mostly kernel-launch savings). Port
the custom 4D mask, add a `generate_strided_blocks` worker method
(`attn_implementation=flex_attention`), and a custom strided rollout loop that
bypasses `policy_generation`/vLLM. Invasive (new worker gen method + rollout path
outside `grpo_train`); kept as an optimization, not the parity path.

Cost/caveat of Option 1: overlapping windows are re-encoded and duplicated as
separate rows — trivial at `ctx=8`/`gen=8` (~16 tokens/sample). This is an
efficiency loss vs. the paper's packing, not a signal difference.

### Phase D — Parity run + evaluation (gated on A–C)
- **D1 — baselines + EBFT run.** Qwen2.5-1.5B on
  `sjelassi/opencode-instruct_100k_200tok` (100k, 2 epochs) with the §7
  hyperparameters; also run/obtain SFT + base for comparison.
- **D2 — HumanEval eval.** greedy + pass@{1,4,16} vs paper Table 1; record in the
  research ledger.

### Phase E — Polish / follow-ups
- `ce_coef` auxiliary NLL term in the clipped-PG loss (compose `NLLLossFn`, as
  `DPOLossFn` composes its SFT term).
- Whitening polish; Megatron-backend `get_features`; additional `embed_method`s
  (`concat`).

---

## 6. Dev & test workflow

- **Run in dev mode** (mounts local checkout into the container):
  ```bash
  ./inf2_training/scripts/launch_nemo_rl.sh \
    --container nemo-rl-gemma4-db8a0ef4.sqsh \
    --recipe run_ebft.py --config configs/ebft/qwen2.5-1.5b.yaml \
    --experiment ebft_dev --nodes 1 --gpus-per-node 8 --dev-mode
  ```
  `--dev-mode` **requires** local HEAD == the container's commit. We therefore
  develop on `db8a0ef43` (matches the gemma4 sqsh) and **rebase onto
  `origin/main` only at PR time** (currently 1 commit of drift → trivial).
- **Run unit tests in-container** (no local GPU/torch on the login node) via a
  short `srun` on an idle node:
  ```bash
  srun -A cw-sup -p hpc-low --gres=gpu:1 --time=00:15:00 --no-container-mount-home \
    --container-image=/mnt/data/images/nemo-rl-gemma4-db8a0ef4.sqsh \
    --container-mounts=<checkout>:/workspace/nemo-rl-dev \
    --container-workdir=/opt/nemo-rl \
    bash -lc 'PYTHONPATH=/workspace/nemo-rl-dev uv run --no-sync \
      python -m pytest /workspace/nemo-rl-dev/tests/unit/algorithms/test_ebft.py -q'
  ```
  The baked venv has pytest, py 3.13.13, torch 2.11.0+cu130.
- **Branch hygiene:** two unrelated pre-existing edits in the checkout
  (`dtensor_policy_worker.py` buffer-broadcast fix, `parallelize.py`) are kept
  out of EBFT commits by staging only EBFT files.
- **Methodology (TDD):** tests are written before/with each module. Execution is
  batched into occasional in-container `srun` runs because each cluster
  round-trip is expensive; the GPU-dependent worker pass is covered by a marked
  integration test rather than CPU unit CI.

---

## 7. Parity status & target (IMPORTANT)

**The paper's headline result uses strided mode, so strided mode is required for
parity and is in scope (Phase C).** Confirmed from the paper (§experiments:
*"strided block-parallel decoding scheme … rollout horizon of only 8 tokens"*)
and the reference config `qa_code.yaml` (`stride: 8`, `context_max_len: 8`,
`generate_max_len: 8`, `pretrain_mode: true`, no vLLM).

Structured mode (Phase B) **cannot reproduce Table 1** — it is built first to
validate the shared reward/extractor end-to-end on real generations, not as the
parity configuration. The **parity run (Phase D) uses strided mode** on the
hyperparameters below. The run is gated on Phases A–C landing and tested; no
training job is launched before then.

**Target — HumanEval, Qwen2.5-1.5B (paper Table 1, Q&A Coding):**

| Method | Greedy | Pass@1 | Pass@4 | Pass@16 |
|---|---|---|---|---|
| Base | 0.484 | 0.424 | 0.606 | 0.715 |
| SFT | 0.483 | 0.455 | 0.617 | 0.728 |
| RLVR | 0.535 | 0.510 | 0.660 | 0.752 |
| **EBFT** | **0.548** | **0.510** | 0.659 | **0.771** |

**Reference hyperparameters** (`sjelassi/ebft_openrlhf`, `qa_code.yaml` /
`run_ebft_example.sh`):
- Base & feature extractor: `Qwen/Qwen2.5-1.5B`
- Dataset: `sjelassi/opencode-instruct_100k_200tok` (100k train)
- 2 epochs, lr `1e-6`, constant schedule w/ 3% warmup
- `n_samples_per_prompt=4`, temp `0.6`–`1.0`, top_p `1.0`
- train_batch_size `64`, rollout_batch_size `16`
- strided horizon `8`; eval `generate_max_len=512`
- `embed_method=last_token`, `hidden_state_method=concat`
- `alignment_coef=1.0`, `diversity_coef=0.5`, `ce_coef=0.03`
- `use_whitening=true`, `advantage_estimator=rloo`

Note: deltas are small (base→EBFT greedy +0.064; pass@1 +0.086; EBFT≈RLVR on
pass@1), so faithful replication is sensitive to the exact (strided) setup.

---

## Option-2 Block-Parallel Strided EBFT (Phase E)

All blocks are generated in **one forward pass** using a custom 4D attention mask
`[B, 1, S, S]`. No iterative decoding — the full `num_blocks × gen_len` token
grid is populated in a single `model(**inputs)` call.

### Layout

```
[prompt_tokens (prompt_len)] [step0_blk0, step0_blk1, ..., step0_blkN]
                              [step1_blk0, step1_blk1, ..., step1_blkN]
                              ...
                              [step{G-1}_blk0, ..., step{G-1}_blkN]
```
Total seq len = `prompt_len + num_blocks * gen_len`.

`num_blocks = (prompt_len - gen_len - context_length) // stride + 1`

With defaults (`prompt_len=200, ctx=8, stride=8, gen_len=8`) → **24 blocks**.

### Key design decisions

- **Policy-as-reference**: GT features are extracted from the policy itself (not a
  separate frozen model), keeping the worker count to 1.
- **Scalars out of sharded data**: `num_blocks` and `prompt_len` are passed as
  `common_kwargs` (not in the sharded `BatchedDataDict`) to avoid a batch-size
  mismatch in `shard_by_batch_size`.
- **Log-prob source positions**: step 0 uses `ctx + blk*stride - 1` (last prompt
  token before first generated token); step `s > 0` uses
  `prompt_len + (s-1)*num_blocks + blk` (the previously generated token for that
  block).
- **Reward groups**: each `(doc, block)` pair is a group of `n_samples_per_prompt`
  contiguous rows. Features are rearranged `[B*n, nb, D] → [B*nb*n, D]` before
  calling `feature_matching_rewards_and_metrics`.

### New files

| File | Purpose |
|---|---|
| `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py` | `generate_strided_blocks`, `assert_strided_mask_isolation`, `get_strided_features`, `train_strided` methods |
| `nemo_rl/models/policy/lm_policy.py` | `generate_strided_blocks`, `get_strided_features`, `train_strided` dispatch |
| `nemo_rl/algorithms/ebft.py` | `build_strided_attention_mask`, `build_strided_position_ids`, `num_blocks_for_doc`, `StridedEBFTConfig` |
| `examples/run_ebft_strided.py` | Standalone training driver (no GRPO framework) |
| `examples/configs/ebft_strided.yaml` | Config with §7 defaults |
| `tests/unit/models/policy/test_dtensor_worker_v2.py` | Unit tests (5/5 green including `get_strided_features` + `train_strided`) |
| `tests/integration/test_ebft_strided_smoke.py` | 2-step integration test on Qwen2.5-1.5B (**passed**) |

### Smoke test result (2026-06-13)

```
[step 0] num_blocks=3 feature_dim=3072 loss=-0.0319 grad_norm=163.9555 lr=1.00e-05
```
(STRIDE=64, CTX=64, GEN_LEN=4, BATCH=2, Qwen2.5-1.5B, 1 GPU)

### Remaining TODOs

- **E6 — 8-GPU parity run**: `ebft_strided.yaml` defaults (`stride=8, ctx=8,
  gen_len=8, prompt_len=200, n_samples=4, temp=0.6, lr=1e-5`); global batch 64;
  2 epochs on `sjelassi/opencode-instruct_100k_200tok`.
  Need: multi-GPU smoke first (`max_steps=5, gpus_per_node=8`), then full run
  (~24h on 1×B200, or ~3h on 8×B200).
- **E7 — HumanEval**: DCP→HF (`dcp_to_hf_nemo_rl.sh`), then
  `inf2-evals HumanEval pass@{1,4,16}`. Target: greedy 0.548 / pass@1 0.510.
- **CE aux loss**: `ce_coef=0.03` term not yet in `train_strided` (marked TODO in
  driver). Compose via `NLLLossFn` or accumulate in the worker.
- **Checkpoint resume**: `run_ebft_strided.py` loads from scratch; add
  `--resume-from` for interrupted runs.

---

## 8. Upstream contribution notes

- Conventional-commit PR title; NVIDIA copyright headers on new `.py`/`.sh`
  (not test files per the `copyright` skill, though existing test files carry
  them — we match the existing convention).
- New user-facing config → `BaseModel` w/ `extra="allow"`, defaults on field;
  reflect in exemplar YAML; update `tests/unit/reference_configs` if a covered
  exemplar changes (`config-conventions` skill).
- `@ray.remote` classes get `# pragma: no cover` (`testing` skill).
- Develop on the container-matched commit; rebase onto `origin/main` for the PR.
