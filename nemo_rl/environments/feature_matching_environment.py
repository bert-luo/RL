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

"""EBFT feature-matching environment (structured mode).

Drop-in GRPO environment whose reward is the EBFT feature-matching reward instead
of a task verifier. For each generated completion it extracts pooled hidden-state
features via a frozen feature-extractor :class:`Policy` and scores them against
the ground-truth completion's features (alignment) while discouraging collapse
within a prompt's samples (leave-one-out diversity). The reward math lives in
:mod:`nemo_rl.algorithms.ebft`; this class is the Ray/IO glue.

Assumptions (structured mode v1): the frozen extractor runs on DTensor with
``tensor_parallel_size == 1`` (features must be unsharded along the hidden dim),
and ``step`` receives the full prompt-grouped batch (GRPO ``repeat_interleave``
layout) so the leave-one-out diversity term can be computed per group.
"""

import os
from typing import Any, Dict, List, Tuple, TypedDict

import ray
import torch

from nemo_rl.algorithms.ebft import feature_matching_rewards_and_metrics
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.interfaces import LLMMessageLogType, TaskDataSpec
from nemo_rl.data.llm_message_utils import (
    batched_message_log_to_flat_message,
    get_formatted_message_log,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES, RayVirtualCluster
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn
from nemo_rl.models.generation.interfaces import GenerationDatumSpec
from nemo_rl.models.policy.lm_policy import Policy


class FeatureMatchingMetadata(TypedDict):
    """Per-sample metadata consumed by the feature-matching environment.

    Attributes:
        ground_truth_text: the reference completion whose features the generated
            samples are pulled toward.
    """

    ground_truth_text: str


@ray.remote  # pragma: no cover
class FeatureMatchingEnvironment(EnvironmentInterface[FeatureMatchingMetadata]):
    """GRPO environment that rewards matching a frozen extractor's features.

    The config is a policy-shaped dict (used to build the frozen extractor
    :class:`Policy`) carrying an additional ``ebft`` block of EBFT knobs (see
    :class:`nemo_rl.algorithms.ebft.FeatureMatchingRewardConfig`) and a
    ``resources`` block. ``tensor_parallel_size`` must be 1.
    """

    DEFAULT_PY_EXECUTABLE = PY_EXECUTABLES.BASE

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        fm = config["ebft"]
        self.feature_layers = fm["feature_layers"]
        self.embed_method = fm["embed_method"]
        self.use_whitening = fm["use_whitening"]
        self.alignment_coef = fm["alignment_coef"]
        self.diversity_coef = fm["diversity_coef"]
        # GRPO group size n (= grpo.num_generations_per_prompt); global, not
        # per-sample, so it lives on the config rather than in step() metadata.
        self.num_samples_per_prompt = int(fm["num_samples_per_prompt"])

        assert config["dtensor_cfg"]["enabled"], (
            "FeatureMatchingEnvironment currently supports only the DTensor backend."
        )
        assert config["dtensor_cfg"]["tensor_parallel_size"] == 1, (
            "FeatureMatchingEnvironment requires tensor_parallel_size == 1 so "
            "hidden-state features are not sharded along the hidden dim."
        )

        self.task_data_spec = TaskDataSpec(task_name="feature_matching_env")
        self._last_metrics: Dict[str, float] = {}

        # Let Ray fully control GPU allocation for the frozen extractor.
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        self.virtual_cluster = RayVirtualCluster(
            name="ebft_feature_extractor_cluster",
            bundle_ct_per_node_list=[config["resources"]["gpus_per_node"]]
            * config["resources"]["num_nodes"],
            use_gpus=True,
            num_gpus_per_node=config["resources"]["gpus_per_node"],
            max_colocated_worker_groups=1,
        )
        self.tokenizer = get_tokenizer(config["tokenizer"])
        # Frozen extractor: no optimizer, no reference model, weights stay fixed.
        self.feature_policy = Policy(
            cluster=self.virtual_cluster,
            config=config,
            tokenizer=self.tokenizer,
            name_prefix="ebft_feature_extractor",
            init_optimizer=False,
            init_reference_model=False,
            weights_path=config.get("checkpoint_path", None),
        )

    def _extract_features(
        self, message_logs: List[LLMMessageLogType]
    ) -> torch.Tensor:
        """Tokenize conversations and return pooled features ``[len, dim]``."""
        tokenized = [
            get_formatted_message_log(
                message_log,
                tokenizer=self.tokenizer,
                task_data_spec=self.task_data_spec,
                add_bos_token=True,
                add_eos_token=True,
                add_generation_prompt=False,
            )
            for message_log in message_logs
        ]
        cat_and_padded, input_lengths = batched_message_log_to_flat_message(
            tokenized,
            pad_value_dict={"token_ids": self.tokenizer.pad_token_id},
        )
        data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": cat_and_padded["token_ids"],
                "input_lengths": input_lengths,
            }
        )
        return self.feature_policy.get_features(
            data, self.feature_layers, self.embed_method
        )["features"]

    def step(
        self,
        message_log_batch: List[LLMMessageLogType],
        metadata: List[FeatureMatchingMetadata],
    ) -> EnvironmentReturn[FeatureMatchingMetadata]:
        """Score a prompt-grouped batch with the EBFT feature-matching reward."""
        num_samples_per_prompt = self.num_samples_per_prompt

        # Features of the generated completions (full prompt + response).
        gen_features = self._extract_features(message_log_batch)

        # One ground-truth feature per prompt: rebuild the prompt (drop the
        # generated assistant turn) and append the reference completion. Only the
        # group representative (every n-th sample) is needed.
        gt_message_logs = []
        for i in range(0, len(message_log_batch), num_samples_per_prompt):
            prompt = [m for m in message_log_batch[i] if m["role"] != "assistant"]
            gt_turn = {"role": "assistant", "content": metadata[i]["ground_truth_text"]}
            gt_message_logs.append(prompt + [gt_turn])
        gt_features_per_group = self._extract_features(gt_message_logs)

        rewards, self._last_metrics = feature_matching_rewards_and_metrics(
            gen_features,
            gt_features_per_group,
            num_samples_per_prompt,
            self.alignment_coef,
            self.diversity_coef,
            self.use_whitening,
        )

        observations = [
            {"role": "environment", "content": f"Environment: {float(r)}"}
            for r in rewards
        ]
        next_stop_strings = [None] * len(message_log_batch)
        answers = [
            "".join(
                str(m["content"]) for m in conversation if m["role"] == "assistant"
            )
            for conversation in message_log_batch
        ]
        return EnvironmentReturn(
            observations=observations,
            metadata=metadata,
            next_stop_strings=next_stop_strings,
            rewards=rewards.cpu(),
            terminateds=torch.ones(len(message_log_batch), dtype=torch.bool),
            answers=answers,
        )

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> Tuple[BatchedDataDict, dict]:
        """Return the batch unchanged plus the last step's EBFT metrics."""
        return batch, dict(self._last_metrics)

    def shutdown(self) -> None:
        if getattr(self, "feature_policy", None) is not None:
            try:
                self.feature_policy.shutdown()
            finally:
                self.feature_policy = None
        if getattr(self, "virtual_cluster", None) is not None:
            try:
                self.virtual_cluster.shutdown()
            finally:
                self.virtual_cluster = None

    def __del__(self) -> None:
        self.shutdown()
