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

"""CPU unit tests for Option-2 block-parallel strided EBFT primitives.

These tests exercise pure tensor functions only (no model, no GPU) and run as
part of the standard unit suite.  The reference ground truth comes from Axolotl
``strided.py:build_strided_dense_mask_and_positions`` and
``build_strided_position_ids``.
"""

import math

import pytest
import torch

from nemo_rl.algorithms.ebft import (
    StridedEBFTConfig,
    build_strided_dense_mask_and_positions,
    build_strided_position_ids,
    num_blocks_for_doc,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Paper §7 parity params
STRIDE = 8
CTX = 8
GEN = 8

# Small document: prompt_len=CTX (anchor_0=CTX), 3 blocks, gen_steps=GEN
PROMPT_LEN = 16  # longer than CTX so the prompt region is non-trivial
NUM_BLOCKS = 3
GEN_STEPS = GEN


def _full_len(prompt_len=PROMPT_LEN, num_blocks=NUM_BLOCKS, gen_steps=GEN_STEPS):
    return prompt_len + num_blocks * gen_steps


# ---------------------------------------------------------------------------
# StridedEBFTConfig
# ---------------------------------------------------------------------------


def test_strided_ebft_config_defaults():
    cfg = StridedEBFTConfig()
    assert cfg.stride == 8
    assert cfg.context_length == 8
    assert cfg.generate_max_len == 8
    assert cfg.n_samples_per_prompt == 4
    assert cfg.ce_coef == 0.03


def test_strided_ebft_config_override():
    cfg = StridedEBFTConfig(stride=16, context_length=16, generate_max_len=16)
    assert cfg.stride == 16


# ---------------------------------------------------------------------------
# num_blocks_for_doc
# ---------------------------------------------------------------------------


def test_num_blocks_formula_matches_axolotl():
    # Axolotl: num_blocks = (seq_len - gen_len - anchor_offset) // stride + 1
    # anchor_offset == context_length for raw docs
    for seq_len in [32, 64, 100, 512]:
        expected = (seq_len - GEN - CTX) // STRIDE + 1
        assert num_blocks_for_doc(seq_len, CTX, STRIDE, GEN) == expected, seq_len


def test_num_blocks_returns_nonpositive_for_short_doc():
    # seq_len < context_length + gen_len → skip guard must fire
    assert num_blocks_for_doc(CTX + GEN - 1, CTX, STRIDE, GEN) <= 0


def test_num_blocks_exact_boundary():
    # seq_len == context_length + gen_len → exactly 1 block
    assert num_blocks_for_doc(CTX + GEN, CTX, STRIDE, GEN) == 1


# ---------------------------------------------------------------------------
# build_strided_position_ids
# ---------------------------------------------------------------------------


def test_position_ids_shape():
    pos = build_strided_position_ids(PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"))
    assert pos.shape == (1, _full_len())


def test_position_ids_prompt_region_is_arange():
    pos = build_strided_position_ids(PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"))
    assert (pos[0, :PROMPT_LEN] == torch.arange(PROMPT_LEN)).all()


def test_position_ids_generated_region_matches_formula():
    """Each generated token at (gen_step, block_idx) should have position
    context_length + block_idx * stride + gen_step."""
    pos = build_strided_position_ids(PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"))
    for gen_step in range(GEN_STEPS):
        for block_idx in range(NUM_BLOCKS):
            flat_pos = PROMPT_LEN + gen_step * NUM_BLOCKS + block_idx
            expected = CTX + block_idx * STRIDE + gen_step
            assert pos[0, flat_pos].item() == expected, (
                f"gen_step={gen_step} block={block_idx}: got {pos[0, flat_pos].item()}, want {expected}"
            )


def test_position_ids_batch_dim():
    pos = build_strided_position_ids(PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), batch_size=4)
    assert pos.shape == (4, _full_len())
    # All rows identical (broadcast constant)
    assert (pos[0] == pos[1]).all()
    assert (pos[0] == pos[3]).all()


# ---------------------------------------------------------------------------
# build_strided_dense_mask_and_positions
# ---------------------------------------------------------------------------


def test_mask_shape():
    mask, pos = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu")
    )
    S = _full_len()
    assert mask.shape == (1, 1, S, S)
    assert pos.shape == (1, S)


def test_mask_dtype():
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    assert mask.dtype == torch.float32


def test_mask_initialized_to_neginf_by_default():
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    min_val = torch.finfo(torch.float32).min
    # Upper-triangular prompt region should be masked
    assert mask[0, 0, 0, 1].item() == min_val


def test_mask_prompt_region_is_causal():
    """Lower-triangular of the prompt region must be 0; upper must be min."""
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    min_val = torch.finfo(torch.float32).min
    prompt_block = mask[0, 0, :PROMPT_LEN, :PROMPT_LEN]
    # lower-tri (including diagonal) = 0
    lower = torch.tril(torch.ones(PROMPT_LEN, PROMPT_LEN, dtype=torch.bool))
    assert (prompt_block[lower] == 0.0).all()
    # strictly upper-tri = min_val
    upper = ~lower
    assert (prompt_block[upper] == min_val).all()


def test_mask_generated_token_attends_to_context_window():
    """gen_pos at (gen_step=0, block_idx=1) should attend to positions < CTX + 1*STRIDE."""
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    block_idx = 1
    gen_step = 0
    gen_pos = PROMPT_LEN + gen_step * NUM_BLOCKS + block_idx
    ctx_end = CTX + block_idx * STRIDE

    assert (mask[0, 0, gen_pos, :ctx_end] == 0.0).all(), "context window should be unmasked"
    # positions ctx_end .. prompt_len-1 should be masked (but not self)
    if ctx_end < PROMPT_LEN:
        assert (mask[0, 0, gen_pos, ctx_end:PROMPT_LEN] != 0.0).all(), "beyond context should be masked"


def test_mask_generated_token_attends_to_self():
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    for gen_step in range(GEN_STEPS):
        for block_idx in range(NUM_BLOCKS):
            gen_pos = PROMPT_LEN + gen_step * NUM_BLOCKS + block_idx
            assert mask[0, 0, gen_pos, gen_pos].item() == 0.0, (
                f"gen_step={gen_step} block={block_idx}: self-attention masked"
            )


def test_mask_generated_token_attends_to_same_block_predecessors():
    """A token at (gen_step=2, block=1) should see (gen_step=0, block=1) and (gen_step=1, block=1)."""
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    block_idx = 1
    q_step = 2
    q_pos = PROMPT_LEN + q_step * NUM_BLOCKS + block_idx
    for prev_step in range(q_step):
        prev_pos = PROMPT_LEN + prev_step * NUM_BLOCKS + block_idx
        assert mask[0, 0, q_pos, prev_pos].item() == 0.0, (
            f"q_step={q_step} should attend to prev_step={prev_step} same block"
        )


def test_mask_generated_token_does_not_attend_to_other_blocks():
    """A token at (gen_step=1, block=0) must NOT see (gen_step=0, block=1)."""
    mask, _ = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    min_val = torch.finfo(torch.float32).min
    q_pos = PROMPT_LEN + 1 * NUM_BLOCKS + 0  # gen_step=1, block=0
    other_pos = PROMPT_LEN + 0 * NUM_BLOCKS + 1  # gen_step=0, block=1
    assert mask[0, 0, q_pos, other_pos].item() == min_val, (
        "cross-block attention should be masked"
    )


def test_mask_position_ids_consistent():
    """Returned position_ids must equal build_strided_position_ids directly."""
    mask, pos = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu")
    )
    expected_pos = build_strided_position_ids(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu")
    )
    assert (pos == expected_pos).all()


# ---------------------------------------------------------------------------
# Axolotl byte-for-byte parity (stride=8, ctx=8, gen=8, prompt=16, blocks=3)
# ---------------------------------------------------------------------------


def _axolotl_reference_mask_and_pos(
    prompt_len, num_blocks, gen_steps, stride, context_length, dtype=torch.float32
):
    """Direct port of Axolotl build_strided_dense_mask_and_positions for reference."""
    full_len = prompt_len + num_blocks * gen_steps
    min_val = torch.finfo(dtype).min
    mask = torch.full((1, 1, full_len, full_len), min_val, dtype=dtype)

    # Prompt: causal
    for i in range(prompt_len):
        for j in range(i + 1):
            mask[0, 0, i, j] = 0.0

    # Generated
    for gen_step in range(gen_steps):
        for block_idx in range(num_blocks):
            gen_pos = prompt_len + gen_step * num_blocks + block_idx
            ctx_end = block_idx * stride + context_length
            mask[0, 0, gen_pos, :ctx_end] = 0.0
            mask[0, 0, gen_pos, gen_pos] = 0.0
            for prev_step in range(gen_step):
                prev_pos = prompt_len + prev_step * num_blocks + block_idx
                mask[0, 0, gen_pos, prev_pos] = 0.0

    # Position ids
    full_len = prompt_len + num_blocks * gen_steps
    pos = torch.zeros(1, full_len, dtype=torch.long)
    pos[0, :prompt_len] = torch.arange(prompt_len)
    for gen_step in range(gen_steps):
        for block_idx in range(num_blocks):
            flat = prompt_len + gen_step * num_blocks + block_idx
            pos[0, flat] = context_length + block_idx * stride + gen_step

    return mask, pos


def test_mask_matches_axolotl_reference():
    """NeMo-RL mask must be byte-for-byte identical to the Axolotl reference."""
    ref_mask, ref_pos = _axolotl_reference_mask_and_pos(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, dtype=torch.float32
    )
    our_mask, our_pos = build_strided_dense_mask_and_positions(
        PROMPT_LEN, NUM_BLOCKS, GEN_STEPS, STRIDE, CTX, torch.device("cpu"), dtype=torch.float32
    )
    assert torch.allclose(our_mask[0], ref_mask[0], atol=0.0), "mask mismatch vs Axolotl"
    assert (our_pos == ref_pos).all(), "position_ids mismatch vs Axolotl"
