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

from typing import Any, Optional

from datasets import load_dataset
from transformers import AutoTokenizer

from nemo_rl.algorithms.ebft import strided_windows
from nemo_rl.data.datasets.raw_dataset import RawDataset


class OpenCodeInstructEBFTDataset(RawDataset):
    """OpenCodeInstruct for EBFT (structured mode).

    Wraps ``sjelassi/opencode-instruct_100k_200tok`` (the EBFT paper's
    preprocessed 100k subset; columns ``question`` / ``answer`` / ``unit_tests``
    / ``source``). The ``question`` becomes the prompt and the ``answer`` becomes
    the reference completion whose features the EBFT reward matches; pair this
    with ``processor: opencode_instruct_ebft_processor`` and
    ``env_name: feature_matching``.
    """

    def __init__(self, split: str = "train", **kwargs: Any):
        self.task_name = "feature_matching"
        self.dataset = load_dataset("sjelassi/opencode-instruct_100k_200tok")[split]
        self.dataset = self.dataset.map(
            self.format_data,
            remove_columns=self.dataset.column_names,
        )

    def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "question": data["question"],
            "answer": data["answer"],
            "task_name": self.task_name,
        }


class OpenCodeInstructStridedEBFTDataset(RawDataset):
    """OpenCodeInstruct sliced into strided windows for EBFT (strided mode).

    Implements the paper's strided setup as a data transformation (see
    ``docs/design-docs/ebft.md`` §5 Phase C, Option 1). Each ``question + answer``
    document is tokenized and sliced by :func:`nemo_rl.algorithms.ebft.strided_windows`
    into ``(context_window, continuation)`` pairs, re-emitted in the same
    ``question`` / ``answer`` schema as the structured dataset so the EBFT
    processor, environment, and recipe are reused unchanged. With the base
    model's no-chat-template tokenizer, the windows are effectively raw-text
    continuations (``pretrain_mode``).

    Args:
        split: HF split expression (supports slicing, e.g. ``train[:50]``).
        tokenizer_name: tokenizer used for token-level windowing (match the
            policy/feature-extractor model).
        stride / context_length / generate_max_len: windowing in tokens
            (8/8/8 for paper parity).
        max_windows_per_doc: cap windows per document (use for quick runs).
    """

    def __init__(
        self,
        split: str = "train",
        tokenizer_name: str = "Qwen/Qwen2.5-1.5B",
        stride: int = 8,
        context_length: int = 8,
        generate_max_len: int = 8,
        max_windows_per_doc: Optional[int] = None,
        max_docs: Optional[int] = None,
        **kwargs: Any,
    ):
        self.task_name = "feature_matching"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        raw = load_dataset("sjelassi/opencode-instruct_100k_200tok", split=split)
        if max_docs is not None:
            raw = raw.select(range(min(max_docs, len(raw))))

        def expand(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
            prompts, answers, tasks = [], [], []
            for question, answer in zip(batch["question"], batch["answer"]):
                token_ids = tokenizer(
                    f"{question}\n{answer}", add_special_tokens=False
                )["input_ids"]
                windows = strided_windows(
                    token_ids, stride, context_length, generate_max_len
                )
                if max_windows_per_doc is not None:
                    windows = windows[:max_windows_per_doc]
                for prompt_ids, continuation_ids in windows:
                    prompts.append(tokenizer.decode(prompt_ids))
                    answers.append(tokenizer.decode(continuation_ids))
                    tasks.append(self.task_name)
            return {"question": prompts, "answer": answers, "task_name": tasks}

        self.dataset = raw.map(
            expand, batched=True, remove_columns=raw.column_names
        )
