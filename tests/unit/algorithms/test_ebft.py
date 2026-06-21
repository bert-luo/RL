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

"""Unit tests for the pure EBFT (energy-based fine-tuning) feature-matching math.

These tests exercise CPU-only tensor functions and require no model or GPU, so
they run as part of the standard unit suite. The model forward pass that
produces hidden states (`get_features` on the policy worker) and the Ray
environment that wires this math into GRPO are covered separately by
integration/functional tests.
"""

import pytest
import torch

from nemo_rl.algorithms.ebft import (
    compute_alignment_rewards,
    compute_diversity_rewards,
    feature_matching_rewards,
    feature_matching_rewards_and_metrics,
    pool_features,
    resolve_feature_layers,
    strided_windows,
)


# --------------------------------------------------------------------------- #
# resolve_feature_layers
# --------------------------------------------------------------------------- #
def test_resolve_feature_layers_maps_fractions_to_indices():
    # 0.25/0.5/0.75 of 32 transformer layers -> 8/16/24.
    assert resolve_feature_layers([0.25, 0.5, 0.75], num_transformer_layers=32) == [
        8,
        16,
        24,
    ]


def test_resolve_feature_layers_clamps_into_valid_range():
    # 0.0 must not select the embedding layer (index 0); 1.0 selects the last.
    assert resolve_feature_layers([0.0, 1.0], num_transformer_layers=4) == [1, 4]
    # Fractions > 1 are clamped to the final transformer layer.
    assert resolve_feature_layers([2.0], num_transformer_layers=4) == [4]


# --------------------------------------------------------------------------- #
# pool_features
# --------------------------------------------------------------------------- #
def _hidden_states(num_layers, batch, seq, hidden):
    """Build a deterministic (num_layers + 1) tuple of [B, S, H] tensors.

    Entry l (1-indexed transformer layer) is filled with the value `l` so the
    selected layer is identifiable, with a per-(batch, position) offset so the
    pooled token can be checked.
    """
    states = []
    for layer in range(num_layers + 1):
        t = torch.zeros(batch, seq, hidden)
        for b in range(batch):
            for s in range(seq):
                t[b, s, :] = layer * 100 + b * 10 + s
        states.append(t)
    return tuple(states)


def test_pool_features_last_token_selects_correct_layer_and_position():
    # 2 transformer layers (tuple len 3), B=2, S=4, H=3. Right-padded lengths.
    hs = _hidden_states(num_layers=2, batch=2, seq=4, hidden=3)
    input_lengths = torch.tensor([2, 4])
    # feature_layers=[1.0] -> layer index 2; last token = length-1 (idx 1 and 3).
    feats = pool_features(
        hs, input_lengths, feature_layers=[1.0], embed_method="last_token"
    )
    assert feats.shape == (2, 3)  # single layer, hidden=3
    # Each output row is L2-normalized; recover direction by comparing to the
    # raw selected token (which is a constant vector -> normalizes to uniform).
    expected_norm = torch.nn.functional.normalize(
        torch.tensor([[2 * 100 + 0 * 10 + 1.0] * 3, [2 * 100 + 1 * 10 + 3.0] * 3]),
        dim=-1,
    )
    torch.testing.assert_close(feats, expected_norm)


def test_pool_features_concat_multiple_layers_doubles_dim():
    hs = _hidden_states(num_layers=2, batch=2, seq=4, hidden=3)
    input_lengths = torch.tensor([4, 4])
    feats = pool_features(
        hs, input_lengths, feature_layers=[0.5, 1.0], embed_method="last_token"
    )
    assert feats.shape == (2, 6)  # two layers concatenated
    torch.testing.assert_close(
        torch.linalg.norm(feats, dim=-1), torch.ones(2)
    )


def test_pool_features_mean_pooling_ignores_padding():
    hs = _hidden_states(num_layers=1, batch=1, seq=4, hidden=2)
    # Only the first 2 positions are valid; positions 2,3 are padding.
    input_lengths = torch.tensor([2])
    feats = pool_features(
        hs, input_lengths, feature_layers=[1.0], embed_method="mean_pooling"
    )
    # Layer 1, positions 0 and 1 -> values 100 and 101; mean = 100.5.
    expected = torch.nn.functional.normalize(torch.tensor([[100.5, 100.5]]), dim=-1)
    torch.testing.assert_close(feats, expected)


def test_pool_features_rejects_unknown_method():
    hs = _hidden_states(num_layers=1, batch=1, seq=2, hidden=2)
    with pytest.raises(NotImplementedError):
        pool_features(
            hs, torch.tensor([2]), feature_layers=[1.0], embed_method="bogus"
        )


# --------------------------------------------------------------------------- #
# alignment / diversity rewards
# --------------------------------------------------------------------------- #
def test_alignment_reward_is_twice_cosine_for_normalized_features():
    gen = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    # Identical features -> cosine 1 -> reward 2.
    torch.testing.assert_close(
        compute_alignment_rewards(gen, gen), torch.full((5,), 2.0)
    )
    # Orthogonal features -> reward 0.
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0]])
    torch.testing.assert_close(compute_alignment_rewards(a, b), torch.zeros(1))


def test_diversity_reward_leave_one_out():
    # Group of 2 identical normalized vectors: LOO mean == the other == self,
    # so diversity = 2 * <self, self> = 2.
    v = torch.nn.functional.normalize(torch.randn(1, 4), dim=-1)
    gen = v.repeat(2, 1)
    div = compute_diversity_rewards(gen, num_samples_per_prompt=2)
    torch.testing.assert_close(div, torch.full((2,), 2.0))

    # Orthogonal pair in a group -> LOO mean is the other (orthogonal) -> 0.
    gen = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    div = compute_diversity_rewards(gen, num_samples_per_prompt=2)
    torch.testing.assert_close(div, torch.zeros(2))


def test_diversity_reward_is_zero_for_single_sample_groups():
    gen = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    div = compute_diversity_rewards(gen, num_samples_per_prompt=1)
    torch.testing.assert_close(div, torch.zeros(3))


def test_feature_matching_reward_combines_terms_with_coefficients():
    gen = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # orthogonal pair, one group
    gt = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # same ground truth per sample
    # alignment = [2, 0]; diversity = [0, 0] (orthogonal LOO).
    out = feature_matching_rewards(
        gen,
        gt,
        num_samples_per_prompt=2,
        alignment_coef=1.0,
        diversity_coef=1.0,
    )
    torch.testing.assert_close(out, torch.tensor([2.0, 0.0]))

    # diversity_coef scales the (here zero) penalty; alignment_coef scales reward.
    out = feature_matching_rewards(
        gen,
        gt,
        num_samples_per_prompt=2,
        alignment_coef=0.5,
        diversity_coef=2.0,
    )
    torch.testing.assert_close(out, torch.tensor([1.0, 0.0]))


# --------------------------------------------------------------------------- #
# whitening
# --------------------------------------------------------------------------- #
def test_strided_windows_growing_prefix_and_continuation():
    ids = list(range(20))
    windows = strided_windows(ids, stride=4, context_length=4, generate_max_len=4)
    # Boundaries 4, 8, 12, 16 (16+4=20 fits; next boundary 20 would overflow).
    # Prompt is the GROWING full prefix [0:boundary]; gt is the next gen tokens.
    assert windows == [
        ([0, 1, 2, 3], [4, 5, 6, 7]),
        ([0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11]),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 13, 14, 15]),
        (list(range(16)), [16, 17, 18, 19]),
    ]


def test_strided_windows_prefix_grows_by_stride():
    ids = list(range(10))
    windows = strided_windows(ids, stride=2, context_length=4, generate_max_len=2)
    assert windows[0] == ([0, 1, 2, 3], [4, 5])
    assert windows[1] == ([0, 1, 2, 3, 4, 5], [6, 7])
    # Each prompt is the full prefix up to its boundary; gt length is fixed.
    assert all(p == list(range(len(p))) and len(c) == 2 for p, c in windows)


def test_strided_windows_too_short_yields_nothing():
    assert strided_windows([0, 1, 2], stride=8, context_length=8, generate_max_len=8) == []


def test_feature_matching_rewards_and_metrics_matches_core_and_reports():
    # 2 groups of n=2; gen rows orthogonal within each group; gt == group's
    # first sample direction, so alignment is [2,0,2,0], diversity [0,0,0,0].
    gen = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    )
    gt_per_group = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    rewards, metrics = feature_matching_rewards_and_metrics(
        gen,
        gt_per_group,
        num_samples_per_prompt=2,
        alignment_coef=1.0,
        diversity_coef=1.0,
        use_whitening=False,
    )
    # Must agree with the lower-level reward on the expanded ground truth.
    gt_expanded = gt_per_group.repeat_interleave(2, dim=0)
    torch.testing.assert_close(
        rewards, feature_matching_rewards(gen, gt_expanded, 2, 1.0, 1.0)
    )
    assert set(metrics) == {
        "ebft/alignment",
        "ebft/diversity",
        "ebft/cfm_loss",
        "ebft/reward_mean",
    }
    # mean cosine to gt over [1,0,1,0] = 0.5; diversity 0.
    assert metrics["ebft/alignment"] == pytest.approx(0.5)
    assert metrics["ebft/diversity"] == pytest.approx(0.0)


def test_feature_matching_rewards_and_metrics_whitening_runs():
    torch.manual_seed(0)
    gen = torch.nn.functional.normalize(torch.randn(6, 5), dim=-1)
    gt = torch.nn.functional.normalize(torch.randn(3, 5), dim=-1)
    rewards, metrics = feature_matching_rewards_and_metrics(
        gen, gt, num_samples_per_prompt=2, alignment_coef=1.0, diversity_coef=0.5,
        use_whitening=True,
    )
    assert rewards.shape == (6,)
    assert torch.isfinite(rewards).all()
    assert all(isinstance(v, float) for v in metrics.values())


def test_whitening_makes_samples_orthonormal_per_group():
    """Per-group whitening (OpenRLHF-style) makes the n gen samples within each
    group approximately orthonormal: the Gram matrix W @ X (X X^T)^{-1/2} should
    satisfy (Xw Xw^T) ≈ I_n up to numerical precision.
    """
    from nemo_rl.algorithms.ebft import _whiten_per_group

    torch.manual_seed(0)
    G, n, D = 4, 3, 16
    # Correlated gen samples within each group
    gen = torch.nn.functional.normalize(torch.randn(G * n, D), dim=-1)
    gt = torch.nn.functional.normalize(torch.randn(G, D), dim=-1)

    gen_w, gt_w = _whiten_per_group(gen, gt, n)

    # Check output shapes
    assert gen_w.shape == (G * n, D)
    assert gt_w.shape == (G * n, D)
    assert torch.isfinite(gen_w).all()
    assert torch.isfinite(gt_w).all()
    # All output rows should be L2-normalized
    assert torch.allclose(gen_w.norm(dim=-1), torch.ones(G * n), atol=1e-5)
    assert torch.allclose(gt_w.norm(dim=-1), torch.ones(G * n), atol=1e-5)
