# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Energy-based fine-tuning (EBFT) feature-matching math.

EBFT ("Matching Features, Not Tokens", https://arxiv.org/abs/2603.12248) replaces
a task verifier with a reward that pulls on-policy completions toward the feature
statistics of a ground-truth completion, as measured by a frozen feature
extractor. Structured-mode EBFT is GRPO with this reward in place of the
environment's correctness signal.

This module holds the *pure* tensor functions only -- no model, Ray, or GPU
dependency -- so the reward math is unit-testable on CPU. Two consumers use it:

  * the policy worker's ``get_features`` pass, via :func:`pool_features`, to turn
    a model's intermediate hidden states into a per-sequence feature vector; and
  * :class:`~nemo_rl.environments.feature_matching_environment.FeatureMatchingEnvironment`,
    via :func:`feature_matching_rewards`, to score rollouts.

The per-sample reward follows the reference implementation
(https://github.com/sjelassi/ebft_openrlhf)::

    r(y_hat) = alignment_coef * 2 * <phi(y_hat), phi(y)>
             - diversity_coef * 2 * <phi(y_hat), mean_{j != i} phi(y_hat_j)>

The diversity term is a leave-one-out estimate over the other on-policy samples
of the same prompt; it arises from the gradient of the feature moment-matching
objective and is distinct from (and applied before) GRPO's group-relative
advantage baseline.
"""

import torch
from pydantic import BaseModel

# Token-pooling strategies supported by :func:`pool_features`. The paper reports
# last-token features outperform mean-pooled ones; both are provided.
EMBED_METHODS = ("last_token", "mean_pooling")


class FeatureMatchingRewardConfig(BaseModel, extra="allow"):
    """User-facing knobs for the EBFT feature-matching reward.

    Naming follows the published EBFT hyperparameters (and the Axolotl surface)
    so configs transfer. Resource/model wiring for the frozen extractor lives on
    the environment config, not here.
    """

    # Frozen feature-extractor model (typically a frozen copy of the init
    # policy, e.g. the base model). Resource/policy wiring for it lives on the
    # environment config alongside this block.
    feature_model_name: str
    # GRPO group size n; MUST equal grpo.num_generations_per_prompt. Needed for
    # the leave-one-out diversity term, which groups the contiguous batch by n.
    num_samples_per_prompt: int = 4
    # Fractional transformer-layer depths at which to extract features, e.g.
    # [0.25, 0.5, 0.75]. Each is mapped to a 1-indexed layer by
    # :func:`resolve_feature_layers` and the per-layer pooled vectors are
    # concatenated.
    feature_layers: list[float] = [0.25, 0.5, 0.75]
    # Token pooling strategy; one of EMBED_METHODS.
    embed_method: str = "last_token"
    # If True, whiten features (decorrelate to identity covariance) before
    # scoring, approximately optimizing a chi^2 (~KL) divergence.
    use_whitening: bool = False
    # Weight on the alignment-to-ground-truth term.
    alignment_coef: float = 1.0
    # Weight on the leave-one-out diversity penalty (anti mode-collapse).
    diversity_coef: float = 1.0


def strided_windows(
    token_ids: list[int],
    stride: int,
    context_length: int,
    generate_max_len: int,
) -> list[tuple[list[int], list[int]]]:
    """Slice a token sequence into ``(growing_prefix, continuation)`` pairs.

    Implements EBFT strided mode as a data transformation (the preferred
    approach; see ``docs/design-docs/ebft.md`` §5 Phase C). Block ``k`` has
    boundary ``end_k = context_length + k*stride``; its prompt is the **full
    preceding prefix** ``token_ids[:end_k]`` and its ground-truth continuation is
    the next ``generate_max_len`` tokens. This matches the reference
    ``build_strided_attention_mask_and_positions``
    (https://github.com/sjelassi/ebft_openrlhf), where a block attends to
    ``[0 : k*stride + context_length]`` (a *growing* prefix, NOT a fixed window).
    Because the reference's block-parallel mask isolates blocks from each other,
    generating each prefix as an independent prompt is distributionally
    equivalent to the packed strided forward — so EBFT strided reduces to
    structured EBFT over growing-prefix windowed data.

    Returns an empty list if the sequence is shorter than
    ``context_length + generate_max_len``.
    """
    windows = []
    boundary = context_length
    num_tokens = len(token_ids)
    while boundary + generate_max_len <= num_tokens:
        prompt = token_ids[:boundary]
        continuation = token_ids[boundary : boundary + generate_max_len]
        windows.append((prompt, continuation))
        boundary += stride
    return windows


class StridedEBFTConfig(BaseModel, extra="allow"):
    """Hyperparameters for the Option-2 block-parallel strided EBFT recipe.

    All defaults match the paper §7 parity configuration
    (Qwen2.5-1.5B / OpenCodeInstruct, stride=8 / ctx=8 / gen=8).
    """

    stride: int = 8
    context_length: int = 8
    generate_max_len: int = 8
    n_samples_per_prompt: int = 4
    temperature: float = 0.6
    top_p: float = 1.0
    advantage_estimator: str = "rloo"
    alignment_coef: float = 1.0
    diversity_coef: float = 0.5
    ce_coef: float = 0.03
    use_whitening: bool = True


def num_blocks_for_doc(
    seq_len: int,
    context_length: int,
    stride: int,
    gen_len: int,
    anchor_offset: "int | None" = None,
) -> int:
    """Number of strided blocks that fit in a document.

    Matches Axolotl ``strided.py`` line 619::

        num_blocks = (seq_len - gen_len - anchor_offset) // stride + 1

    ``anchor_offset`` is the position of the first block anchor (where blocks
    start in the document).  For raw-document data it equals ``context_length``
    (default); for structured Q+A data it equals the question length so that
    blocks fall entirely within the answer/completion span.
    Returns <= 0 when the document is too short; callers must zero-grad skip.
    """
    offset = anchor_offset if anchor_offset is not None else context_length
    return (seq_len - gen_len - offset) // stride + 1


def build_strided_position_ids(
    prompt_len: int,
    num_blocks: int,
    gen_steps: int,
    stride: int,
    context_length: int,
    device: "torch.device",
    batch_size: int = 1,
    anchor_offset: "int | None" = None,
) -> "torch.Tensor":
    """Build position IDs for the block-parallel packed sequence.

    Layout: ``[prompt tokens | gen_step_0 block_0..N | gen_step_1 block_0..N | ...]``.
    Prompt tokens keep their absolute positions ``[0, prompt_len)``.
    The generated token at ``(gen_step, block_idx)`` gets position
    ``anchor_offset + block_idx * stride + gen_step``, matching Axolotl
    ``build_strided_position_ids``.

    Args:
        prompt_len: number of prompt (prefix) tokens.
        num_blocks: number of strided blocks.
        gen_steps: generation tokens per block (= ``generate_max_len``).
        stride: distance between consecutive block anchor points.
        context_length: context window size (used as anchor_offset when
            anchor_offset is None).
        device: target device.
        batch_size: batch dimension (broadcast constant).
        anchor_offset: position of the first block anchor.  Defaults to
            ``context_length`` (raw-document mode).  Pass the question
            length for structured Q+A data (blocks in the answer span).

    Returns:
        ``[batch_size, prompt_len + num_blocks * gen_steps]`` long tensor.
    """
    offset = anchor_offset if anchor_offset is not None else context_length
    full_len = prompt_len + num_blocks * gen_steps
    position_ids = torch.empty((batch_size, full_len), dtype=torch.long, device=device)
    position_ids[:, :prompt_len] = torch.arange(prompt_len, device=device)
    block_starts = torch.arange(num_blocks, device=device) * stride + offset
    for gen_step in range(gen_steps):
        start = prompt_len + gen_step * num_blocks
        position_ids[:, start : start + num_blocks] = block_starts + gen_step
    return position_ids


def build_strided_dense_mask_and_positions(
    prompt_len: int,
    num_blocks: int,
    gen_steps: int,
    stride: int,
    context_length: int,
    device: "torch.device",
    batch_size: int = 1,
    dtype: "torch.dtype | None" = None,
    anchor_offset: "int | None" = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Build the dense 4D additive attention mask and strided position IDs.

    The mask is ``[batch_size, 1, S, S]`` where
    ``S = prompt_len + num_blocks * gen_steps``.  Entries are ``0.0``
    (attend) or ``finfo(dtype).min`` (mask). The pattern implements Axolotl's
    ``build_strided_dense_mask_and_positions`` (v1 mechanism):

    * Prompt region: lower-triangular causal.
    * Generated token at ``(gen_step, block_idx)`` attends to:
      - its context window in the prompt: positions ``< anchor_offset + block_idx * stride``
      - itself
      - earlier positions in the same block (same ``block_idx``, smaller ``gen_step``)

    Meant to be passed directly to HF SDPA via
    ``model(input_ids, attention_mask=mask, position_ids=pos_ids)``,
    bypassing the Automodel wrapper which overwrites these fields.

    Args:
        prompt_len: number of prompt tokens.
        num_blocks: number of strided blocks.
        gen_steps: generation tokens per block (= ``generate_max_len``).
        stride: distance between consecutive block anchors.
        context_length: context window size; used as anchor_offset when
            anchor_offset is None.
        device: target device.
        batch_size: batch dimension.
        dtype: float dtype for the mask (default ``torch.bfloat16``).
        anchor_offset: position of the first block anchor.  Defaults to
            ``context_length`` (raw-document mode).  Pass the question
            length for structured Q+A data (blocks in the answer span).

    Returns:
        ``(mask [B, 1, S, S], position_ids [B, S])``.
    """
    offset = anchor_offset if anchor_offset is not None else context_length
    if dtype is None:
        dtype = torch.bfloat16
    full_len = prompt_len + num_blocks * gen_steps
    min_val = torch.finfo(dtype).min
    mask = torch.full((batch_size, 1, full_len, full_len), min_val, dtype=dtype, device=device)

    # Prompt: standard causal
    causal = torch.tril(torch.ones(prompt_len, prompt_len, dtype=torch.bool, device=device))
    mask[:, :, :prompt_len, :prompt_len].masked_fill_(causal.unsqueeze(0).unsqueeze(0), 0.0)

    # Generated region
    for gen_step in range(gen_steps):
        for block_idx in range(num_blocks):
            gen_pos = prompt_len + gen_step * num_blocks + block_idx
            ctx_end = block_idx * stride + offset
            # context window
            mask[:, 0, gen_pos, :ctx_end] = 0.0
            # self
            mask[:, 0, gen_pos, gen_pos] = 0.0
            # same-block predecessors
            for prev_step in range(gen_step):
                prev_pos = prompt_len + prev_step * num_blocks + block_idx
                mask[:, 0, gen_pos, prev_pos] = 0.0

    position_ids = build_strided_position_ids(
        prompt_len, num_blocks, gen_steps, stride, context_length, device, batch_size,
        anchor_offset=anchor_offset,
    )
    return mask, position_ids


def resolve_feature_layers(
    fractions: list[float], num_transformer_layers: int
) -> list[int]:
    """Map fractional depths in (0, 1] to 1-indexed transformer-layer indices.

    Index 0 of a model's ``hidden_states`` tuple is the embedding output; the
    transformer layers are 1..num_transformer_layers. Indices are rounded and
    clamped into ``[1, num_transformer_layers]`` so the embedding layer is never
    selected and out-of-range fractions saturate at the final layer.
    """
    indices = []
    for fraction in fractions:
        idx = round(fraction * num_transformer_layers)
        idx = max(1, min(num_transformer_layers, idx))
        indices.append(idx)
    return indices


def pool_features(
    hidden_states: tuple[torch.Tensor, ...],
    input_lengths: torch.Tensor,
    feature_layers: list[float],
    embed_method: str,
) -> torch.Tensor:
    """Pool a model's hidden states into one L2-normalized vector per sequence.

    Args:
        hidden_states: tuple of length ``num_transformer_layers + 1``; entry 0 is
            the embedding output and entries 1.. are transformer-layer outputs,
            each shaped ``[batch, seq, hidden]`` (HuggingFace
            ``output_hidden_states=True`` convention).
        input_lengths: ``[batch]`` valid (unpadded) length per sequence, assuming
            right padding.
        feature_layers: fractional depths to extract; see
            :func:`resolve_feature_layers`.
        embed_method: token pooling strategy, one of :data:`EMBED_METHODS`.

    Returns:
        ``[batch, hidden * len(feature_layers)]`` L2-normalized features (so a dot
        product between two feature vectors equals their cosine similarity).
    """
    if embed_method not in EMBED_METHODS:
        raise NotImplementedError(
            f"embed_method={embed_method!r} is not supported; "
            f"expected one of {EMBED_METHODS}"
        )

    num_transformer_layers = len(hidden_states) - 1
    layer_indices = resolve_feature_layers(feature_layers, num_transformer_layers)
    input_lengths = input_lengths.to(torch.long)

    per_layer = []
    for layer_idx in layer_indices:
        layer = hidden_states[layer_idx]  # [B, S, H]
        if embed_method == "last_token":
            batch_size, _, _ = layer.shape
            last_idx = (input_lengths - 1).clamp(min=0)
            pooled = layer[torch.arange(batch_size, device=layer.device), last_idx]
        else:  # mean_pooling
            _, seq_len, _ = layer.shape
            positions = torch.arange(seq_len, device=layer.device)
            mask = (positions[None, :] < input_lengths[:, None]).to(layer.dtype)
            mask = mask.unsqueeze(-1)  # [B, S, 1]
            summed = (layer * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        # Normalize per layer before concat so each layer contributes equally to
        # the feature direction regardless of activation magnitude.
        # Matches the reference critic (hidden_state_method=concat in OpenRLHF/Axolotl).
        per_layer.append(torch.nn.functional.normalize(pooled, p=2, dim=-1))

    features = torch.cat(per_layer, dim=-1)
    return torch.nn.functional.normalize(features, p=2, dim=-1)


def compute_alignment_rewards(
    gen_features: torch.Tensor, gt_features: torch.Tensor
) -> torch.Tensor:
    """Alignment reward ``2 * <phi(y_hat), phi(y)>`` per sample.

    Both inputs are ``[batch, dim]`` and expected to be L2-normalized, so this is
    twice the cosine similarity between each generated sample and its
    (per-sample-aligned) ground-truth feature vector.
    """
    return 2.0 * (gen_features * gt_features).sum(dim=-1)


def compute_diversity_rewards(
    gen_features: torch.Tensor, num_samples_per_prompt: int
) -> torch.Tensor:
    """Leave-one-out diversity penalty per sample.

    Samples are assumed grouped contiguously by prompt (GRPO's
    ``repeat_interleave`` layout): rows ``[0, n)`` are one prompt's samples, etc.
    For sample ``i`` the term is ``2 * <phi(y_hat_i), mean_{j != i} phi(y_hat_j)>``
    over the other samples of the same prompt. Returns zeros when
    ``num_samples_per_prompt == 1`` (no "others" to diverge from).
    """
    batch_size, dim = gen_features.shape
    if num_samples_per_prompt <= 1:
        return torch.zeros(batch_size, device=gen_features.device)

    num_groups = batch_size // num_samples_per_prompt
    grouped = gen_features.view(num_groups, num_samples_per_prompt, dim)
    group_sum = grouped.sum(dim=1, keepdim=True)  # [G, 1, H]
    leave_one_out_mean = (group_sum - grouped) / (num_samples_per_prompt - 1)
    diversity = 2.0 * (grouped * leave_one_out_mean).sum(dim=-1)  # [G, n]
    return diversity.reshape(batch_size)


def feature_matching_rewards(
    gen_features: torch.Tensor,
    gt_features: torch.Tensor,
    num_samples_per_prompt: int,
    alignment_coef: float,
    diversity_coef: float,
) -> torch.Tensor:
    """Combine alignment and leave-one-out diversity into the EBFT reward.

    ``gt_features`` is per-sample-aligned ``[batch, dim]`` (the caller repeats a
    prompt's single ground-truth feature across that prompt's samples).
    """
    alignment = compute_alignment_rewards(gen_features, gt_features)
    diversity = compute_diversity_rewards(gen_features, num_samples_per_prompt)
    return alignment_coef * alignment - diversity_coef * diversity


def _whiten_per_group(
    gen_features: torch.Tensor,
    gt_features_per_group: torch.Tensor,
    n: int,
    whiten_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group sample-space ZCA matching OpenRLHF's whiten_embeddings_batched.

    For each prompt group g, computes W_g = (X_g X_g^T)^{-1/2} via SVD of the
    [n, D] gen matrix and applies W_g to both gen and the GT (expanded to n
    copies). The result is L2-normalized so the downstream dot-product reward
    functions behave as cosine similarities, consistent with the paper.

    On SVD failure falls back to returning the original (already L2-normed)
    features with GT expanded to match the sample layout.
    """
    G_n, D = gen_features.shape
    G = G_n // n

    X = gen_features.view(G, n, D).float()
    X_gt = gt_features_per_group.float().unsqueeze(1).expand(G, n, D).contiguous()

    try:
        U, S, _ = torch.linalg.svd(X, full_matrices=False)  # U: [G,n,n], S: [G,n]
    except Exception:
        gt_exp = gt_features_per_group.repeat_interleave(n, dim=0)
        return gen_features, gt_exp

    Smax = S.max(dim=-1, keepdim=True).values  # [G, 1]
    above_tol = S > whiten_tol * Smax           # [G, n] bool
    inv_S = torch.where(above_tol, 1.0 / (S + 1e-12), torch.zeros_like(S))
    W = (U * inv_S.unsqueeze(-2)) @ U.transpose(-1, -2)  # [G, n, n]

    Xw = torch.bmm(W, X)         # [G, n, D]
    Xw_gt = torch.bmm(W, X_gt)   # [G, n, D]

    # For rank-deficient groups (effective rank < n), fall back to the original
    # L2-normed features instead of applying the truncated projection. Truncated
    # whitening collapses near-duplicate samples onto a shared subspace, making
    # them parallel after L2-norm (diversity → 2) — the opposite of intent.
    # ORL falls back to unwhitened for these groups, keeping diversity at the
    # raw cosine_sim level (~0.14 mean) rather than driving it toward 2.
    full_rank = above_tol.all(dim=-1)              # [G] — True where rank == n
    full_rank_3d = full_rank.view(G, 1, 1)         # broadcast over [G, n, D]
    Xw    = torch.where(full_rank_3d, Xw, X)
    Xw_gt = torch.where(full_rank_3d, Xw_gt, X_gt)

    gen_out = torch.nn.functional.normalize(
        Xw.to(gen_features.dtype).reshape(G_n, D), p=2, dim=-1
    )
    gt_out = torch.nn.functional.normalize(
        Xw_gt.to(gt_features_per_group.dtype).reshape(G_n, D), p=2, dim=-1
    )
    return gen_out, gt_out


def feature_matching_rewards_and_metrics(
    gen_features: torch.Tensor,
    gt_features_per_group: torch.Tensor,
    num_samples_per_prompt: int,
    alignment_coef: float,
    diversity_coef: float,
    use_whitening: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Assemble the per-sample EBFT reward and monitoring metrics.

    This is the framework-free core the environment calls once it has features:
    optional whitening, ground-truth expansion to the per-sample group layout,
    the alignment/diversity reward, and the health metrics.

    Args:
        gen_features: ``[B, dim]`` features of the generated samples, grouped
            contiguously by prompt (GRPO ``repeat_interleave`` layout).
        gt_features_per_group: ``[G, dim]`` one ground-truth feature per prompt,
            where ``B == G * num_samples_per_prompt``.
        num_samples_per_prompt: group size ``n``.
        alignment_coef, diversity_coef: reward term weights.
        use_whitening: if True, apply per-group sample-space ZCA (matching
            OpenRLHF) before scoring — makes the n gen samples within each
            prompt group approximately orthonormal.

    Returns:
        ``(rewards [B], metrics)`` where metrics carries ``ebft/alignment``
        (mean cosine to ground truth), ``ebft/diversity`` (mean leave-one-out
        similarity), ``ebft/cfm_loss`` (conditional feature-matching loss
        ``mean_G ||mean_n φ(ŷ) − φ(y)||²``), and ``ebft/reward_mean``.
    """
    if use_whitening:
        gen_features, gt_features = _whiten_per_group(
            gen_features, gt_features_per_group, num_samples_per_prompt
        )
    else:
        gt_features = expand_ground_truth_features(
            gt_features_per_group, num_samples_per_prompt
        )

    alignment = compute_alignment_rewards(gen_features, gt_features)
    diversity = compute_diversity_rewards(gen_features, num_samples_per_prompt)
    rewards = alignment_coef * alignment - diversity_coef * diversity

    num_groups = gt_features_per_group.shape[0]
    dim = gen_features.shape[1]
    mean_gen = gen_features.view(num_groups, num_samples_per_prompt, dim).mean(dim=1)
    gt_for_cfm = (
        gt_features.view(num_groups, num_samples_per_prompt, dim).mean(dim=1)
        if use_whitening
        else gt_features_per_group
    )
    cfm_loss = ((mean_gen - gt_for_cfm) ** 2).sum(dim=-1).mean()
    metrics = {
        "ebft/alignment": float((alignment / 2.0).mean()),
        "ebft/diversity": float((diversity / 2.0).mean()),
        "ebft/cfm_loss": float(cfm_loss),
        "ebft/reward_mean": float(rewards.mean()),
    }
    return rewards, metrics


def expand_ground_truth_features(
    gt_features: torch.Tensor, num_samples_per_prompt: int
) -> torch.Tensor:
    """Repeat per-prompt ground-truth features to per-sample layout.

    Maps ``[G, dim]`` to ``[G * n, dim]`` matching GRPO's contiguous group
    layout (``repeat_interleave``).
    """
    return gt_features.repeat_interleave(num_samples_per_prompt, dim=0)


def compute_rloo_advantages(
    rewards: torch.Tensor,
    n_samples_per_prompt: int,
) -> torch.Tensor:
    """REINFORCE Leave-One-Out (RLOO) advantage estimation.

    For each sample i, the advantage is ``reward_i − mean(rewards_{j≠i})``,
    where the mean is taken over the ``n_samples_per_prompt − 1`` other samples
    that share the same prompt.  When ``n_samples_per_prompt == 1`` there are no
    "others", so advantages equal rewards (no baseline subtraction).

    Args:
        rewards: ``[B * n, num_blocks]`` reward tensor in GRPO repeat-interleave
            layout (contiguous groups of ``n`` samples per prompt).
        n_samples_per_prompt: group size ``n``.

    Returns:
        ``[B * n, num_blocks]`` advantage tensor.
    """
    B_n, num_blocks = rewards.shape
    n = n_samples_per_prompt
    if n <= 1:
        return rewards.clone()
    B = B_n // n
    grouped = rewards.view(B, n, num_blocks)
    group_sum = grouped.sum(dim=1, keepdim=True)          # [B, 1, num_blocks]
    loo_mean = (group_sum - grouped) / (n - 1)            # [B, n, num_blocks]
    advantages = grouped - loo_mean                        # [B, n, num_blocks]
    return advantages.view(B_n, num_blocks)
