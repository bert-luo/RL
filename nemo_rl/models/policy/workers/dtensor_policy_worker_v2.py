# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import contextlib
import gc
import warnings
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Generator, Optional

import ray
import torch
from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.distributed.cp_utils import (
    create_context_parallel_ctx,
)
from nemo_automodel.components.distributed.cp_utils import (
    get_train_context as get_train_context_automodel,
)
from nemo_automodel.components.distributed.tensor_utils import (
    get_cpu_state_dict,
    to_local_if_dtensor,
)
from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm
from torch import nn
from torch.distributed.tensor import DTensor

from nemo_rl.algorithms.ebft import (
    build_strided_dense_mask_and_positions,
    num_blocks_for_doc,
    pool_features,
    resolve_feature_layers,
)
from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.checkpoint import AutomodelCheckpointManager
from nemo_rl.models.automodel.data import (
    check_sequence_dim,
    get_microbatch_iterator,
    process_global_batch,
)
from nemo_rl.models.automodel.setup import (
    setup_distributed,
    setup_model_and_optimizer,
    setup_reference_model_state,
    validate_and_prepare_config,
)
from nemo_rl.models.automodel.train import (
    LogprobsPostProcessor,
    LossPostProcessor,
    ScorePostProcessor,
    TopkLogitsPostProcessor,
    aggregate_training_statistics,
    automodel_forward_backward,
    forward_with_post_processing_fn,
    model_forward,
)
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.interfaces import (
    ColocatablePolicyInterface,
    FeaturesOutputSpec,
    LogprobOutputSpec,
    ScoreOutputSpec,
)
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker
from nemo_rl.models.policy.workers.patches import (
    apply_transformer_engine_patch,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.packed_tensor import packed_broadcast_producer


def dtensor_params_generator(
    model: nn.Module, target_dtype: torch.dtype
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Generator that yields (name, tensor) pairs, converting DTensors to local tensors and adapting to HF format.

    Args:
        model: The model whose parameters to generate.
        target_dtype: The dtype to convert tensors to.
        peft_config: Optional LoRA config for filtering which layers to merge.

    Yields:
        Tuples of (fully_qualified_name, tensor) where tensors are converted to target dtype and made contiguous.
    """
    module_map = dict(model.named_modules())
    for name, tensor in model.state_dict().items():
        if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"):
            continue
        full_tensor = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        merged_tensor = _maybe_merge_lora_weight(module_map, name, full_tensor)

        adapted_fqn_tensors = _maybe_adapt_tensor_to_hf(model, name, merged_tensor)
        for adapted_fqn, adapted_tensor in adapted_fqn_tensors:
            # Convert to target dtype
            yield (
                adapted_fqn,
                adapted_tensor.to(target_dtype, non_blocking=True).contiguous(),
            )
            del adapted_tensor
        del adapted_fqn_tensors
        del merged_tensor
        del full_tensor


@torch.no_grad()
def _maybe_merge_lora_weight(
    module_map: dict[str, nn.Module],
    fqn: str,
    tensor: torch.Tensor,
) -> torch.Tensor:
    if not fqn.endswith(".weight"):
        return tensor
    module_name = fqn[: -len(".weight")]
    module = module_map.get(module_name)
    if not isinstance(module, LinearLoRA):
        return tensor
    if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
        return tensor

    lora_a = (
        module.lora_A.weight.full_tensor()
        if isinstance(module.lora_A.weight, DTensor)
        else module.lora_A.weight
    )
    lora_b = (
        module.lora_B.weight.full_tensor()
        if isinstance(module.lora_B.weight, DTensor)
        else module.lora_B.weight
    )
    lora_a = lora_a.to(device=tensor.device, dtype=tensor.dtype)
    lora_b = lora_b.to(device=tensor.device, dtype=tensor.dtype)
    scale = getattr(module, "scale", None)

    if scale is None and hasattr(module, "alpha") and hasattr(module, "dim"):
        scale = module.alpha / module.dim
    if scale is None:
        scale = 1.0

    return tensor + torch.matmul(lora_b, lora_a) * scale


def _maybe_adapt_tensor_to_hf(
    model_part: nn.Module, fqn: str, tensor: torch.Tensor, quantization: bool = False
) -> list[tuple[str, torch.Tensor]]:
    adapter = getattr(model_part, "state_dict_adapter", None)
    if adapter:
        return adapter.convert_single_tensor_to_hf(
            fqn,
            tensor,
            exclude_key_regex=r".*_extra_state.*",
            quantization=quantization,
        )
    return [(fqn, tensor)]


@contextlib.contextmanager
def get_train_context(
    cp_size: int,
    cp_mesh: Any,
    cp_buffers: list,
    sequence_dim: int,
    dtype: torch.dtype,
    autocast_enabled: bool = True,
) -> Generator[None, None, None]:
    """Create combined context manager for training with context parallel and autocast."""
    with contextlib.ExitStack() as stack:
        context_parallel_ctx = None
        if cp_size > 1:
            # Create context parallel context
            context_parallel_ctx = create_context_parallel_ctx(
                cp_mesh=cp_mesh,
                cp_buffers=cp_buffers,
                cp_seq_dims=[sequence_dim] * len(cp_buffers),
                cp_no_restore_buffers=set(cp_buffers),
            )

        stack.enter_context(
            get_train_context_automodel(False, False, context_parallel_ctx)()
        )
        if autocast_enabled:
            stack.enter_context(torch.autocast(device_type="cuda", dtype=dtype))
        yield


# Classes with @ray.remote can't be inherited from, so we split the implementation out.
# This is useful when using worker extension classes.
class DTensorPolicyWorkerV2Impl(
    TQWorkerMixin, AbstractPolicyWorker, ColocatablePolicyInterface
):
    def __repr__(self) -> str:
        """Customizes the actor's prefix in the Ray logs.

        This makes it easier to identify which worker is producing specific log messages.
        """
        if torch.distributed.is_initialized():
            return f"{self.__class__.__qualname__}[rank={torch.distributed.get_rank()}]"
        else:
            return f"{self.__class__.__qualname__}"

    def _get_replica_group(self) -> Optional[Any]:
        """Replica group = flattened (cp, tp) sub-mesh — see V1 worker."""
        return self.device_mesh[("cp", "tp")]._flatten().get_group()

    def _local_coords(self) -> dict[str, int]:
        return {
            "tensor_parallel": self.device_mesh["tp"].get_local_rank(),
            "context_parallel": self.device_mesh["cp"].get_local_rank(),
        }

    def __init__(
        self,
        config: PolicyConfig,
        weights_path: Optional[str] = None,
        optimizer_path: Optional[str] = None,
        init_optimizer: bool = True,
        init_reference_model: bool = True,
        **kwargs: Any,
    ):
        """Initialize the DTensorPolicyWorkerV2."""
        # Apply TE patch until TE is upgraded to 2.10.0
        apply_transformer_engine_patch()

        # Store configuration
        self.cfg = config

        # Reconstruct tokenizer/processor locally to avoid pickling across
        # incompatible transformers versions (v4 head node → v5 worker).
        from nemo_rl.models.automodel.setup import get_tokenizer

        use_processor = config["tokenizer"].get("use_processor", False)
        result = get_tokenizer(config["tokenizer"], get_processor=use_processor)
        if use_processor:
            self.processor = result
            self.tokenizer = result.tokenizer
        else:
            self.tokenizer = result
            self.processor = None
        self.is_vlm = self.processor is not None
        self.lora_enabled = (
            config["dtensor_cfg"].get("lora_cfg", {}).get("enabled", False)
        )

        print(f"Initializing DTensorPolicyWorkerV2 with is_vlm={self.is_vlm}")

        # Initialize checkpoint manager
        self.checkpoint_manager: Optional[AutomodelCheckpointManager] = None

        # Validate configuration and prepare runtime settings
        runtime_config = validate_and_prepare_config(
            config=config,
            processor=self.processor,
            rank=0,  # Temporary, will be updated after distributed init
        )

        # Set up distributed environment (returns DistributedContext)
        distributed_context = setup_distributed(
            config=config,
            runtime_config=runtime_config,
        )
        # Set instance attributes from distributed context
        self.rank = torch.distributed.get_rank()
        self.device_mesh = distributed_context.device_mesh
        self.dp_cp_mesh = self.device_mesh["dp_cp"]
        self.dp_mesh = self.device_mesh["dp"]
        self.tp_mesh = self.device_mesh["tp"]
        self.cp_mesh = self.device_mesh["cp"]
        self.moe_mesh = distributed_context.moe_mesh
        self.dp_size = distributed_context.dp_size
        self.tp_size = distributed_context.tp_size
        self.cp_size = distributed_context.cp_size

        # Initialize checkpoint manager now that distributed is set up
        self._init_checkpoint_manager(
            config_updates={
                "model_repo_id": config["model_name"],
                "dequantize_base_checkpoint": config.get(
                    "dequantize_base_checkpoint", False
                ),
                "is_peft": self.lora_enabled,
                "is_async": True,
            },
        )

        # Set up model and optimizer
        model_and_optimizer_state = setup_model_and_optimizer(
            config=config,
            tokenizer=self.tokenizer,
            runtime_config=runtime_config,
            distributed_context=distributed_context,
            checkpoint_manager=self.checkpoint_manager,
            is_vlm=self.is_vlm,
            init_optimizer=init_optimizer,
            weights_path=weights_path,
            optimizer_path=optimizer_path,
        )

        # Set instance attributes from model and optimizer state (tuple unpacking)
        (
            self.model,
            self.optimizer,
            self.scheduler,
            self.is_hf_model,
            self.is_moe_model,
            self._is_reward_model,  # Note: using underscore prefix for internal naming
            self.model_class,
            self.model_config,
            self.peft_config,
            self.autocast_enabled,
        ) = model_and_optimizer_state

        # Initialize reference model if requested
        self.reference_model_state_dict = None
        if init_reference_model:
            self.reference_model_state_dict = setup_reference_model_state(self.model)

        # Set instance attributes from runtime config (tuple unpacking)
        (
            self.model_class,  # Already set above, but includes in tuple for completeness
            self.model_config,  # Already set above, but includes in tuple for completeness
            self.hf_config_overrides,
            self.allow_flash_attn_args,
            self.attn_impl,
            self.dtype,
            self.enable_seq_packing,
            self.max_grad_norm,
            self.cpu_offload,
            self.offload_optimizer_for_logprob,
            self.is_generation_colocated,
            self.sampling_params,
            _runtime_is_reward_model,  # Duplicate, already set as _is_reward_model
        ) = runtime_config

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/train")
    def train(
        self,
        data: BatchedDataDict[Any],
        loss_fn: LossFunction,
        eval_mode: bool = False,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> dict[str, Any]:
        """Train the policy on a batch of data with a given loss function."""
        if gbs is None:
            gbs = self.cfg["train_global_batch_size"]
        if mbs is None:
            mbs = self.cfg["train_micro_batch_size"]
        local_gbs = gbs // self.dp_size
        total_dataset_size = torch.tensor(data.size, device="cuda")
        torch.distributed.all_reduce(
            total_dataset_size,
            op=torch.distributed.ReduceOp.SUM,
            group=self.dp_mesh.get_group(),
        )
        num_global_batches = int(total_dataset_size.item()) // gbs

        # Validate sequence dimension
        sequence_dim, _ = check_sequence_dim(data)

        if eval_mode:
            ctx: AbstractContextManager[Any] = torch.no_grad()
            self.model.eval()
        else:
            ctx = nullcontext()
            # Ensure model is in training mode
            self.model.train()

        # Create loss post-processor
        loss_post_processor = LossPostProcessor(
            loss_fn=loss_fn,
            cfg=self.cfg,
            device_mesh=self.device_mesh,
            cp_mesh=self.cp_mesh,
            tp_mesh=self.tp_mesh,
            cp_size=self.cp_size,
            dp_size=self.dp_size,
            enable_seq_packing=self.enable_seq_packing,
            sampling_params=self.sampling_params,
        )

        # Create train context factory
        def train_context_fn(processed_inputs):
            return get_train_context(
                cp_size=self.cp_size,
                cp_mesh=self.cp_mesh,
                cp_buffers=processed_inputs.cp_buffers,
                sequence_dim=sequence_dim,
                dtype=self.dtype,
                autocast_enabled=self.autocast_enabled,
            )

        # Setup cache clearing callback if configured
        empty_cache_steps = self.cfg.get("dtensor_cfg", {}).get(
            "clear_cache_every_n_steps"
        )
        if empty_cache_steps:
            warnings.warn(
                f"Emptying cache every {empty_cache_steps} microbatches; doing so unnecessarily would incur a large performance overhead.",
            )

        def on_microbatch_start(mb_idx):
            if empty_cache_steps and mb_idx % empty_cache_steps == 0:
                torch.cuda.empty_cache()

        with ctx:
            # Get data from batch and move to device
            data = data.to("cuda")

            losses = []
            all_mb_metrics = []
            for gb_idx in range(num_global_batches):
                # Process global batch and compute normalization factors
                gb_result = process_global_batch(
                    data,
                    loss_fn,
                    self.dp_mesh.get_group(),
                    batch_idx=gb_idx,
                    batch_size=local_gbs,
                )
                batch = gb_result["batch"]
                global_valid_seqs = gb_result["global_valid_seqs"]
                global_valid_toks = gb_result["global_valid_toks"]

                self.optimizer.zero_grad()

                # Get microbatch iterator based on batching strategy
                processed_iterator, iterator_len = get_microbatch_iterator(
                    batch,
                    self.cfg,
                    mbs,
                    self.dp_mesh,
                    tokenizer=self.tokenizer,
                    cp_size=self.cp_size,
                )

                # Use automodel_forward_backward for the training loop
                mb_results = automodel_forward_backward(
                    model=self.model,
                    data_iterator=processed_iterator,
                    post_processing_fn=loss_post_processor,
                    forward_only=eval_mode,
                    is_reward_model=self._is_reward_model,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                    global_valid_seqs=global_valid_seqs,
                    global_valid_toks=global_valid_toks,
                    sampling_params=self.sampling_params,
                    sequence_dim=sequence_dim,
                    dp_size=self.dp_size,
                    cp_size=self.cp_size,
                    num_global_batches=num_global_batches,
                    train_context_fn=train_context_fn,
                    num_valid_microbatches=iterator_len,
                    on_microbatch_start=on_microbatch_start,
                )

                # Extract losses and metrics from results
                mb_losses = []
                for mb_idx, (loss, loss_metrics) in enumerate(mb_results):
                    # Only process valid (non-dummy) batches for metrics
                    if mb_idx < iterator_len:
                        num_valid_samples = loss_metrics["num_valid_samples"]
                        loss_metrics["lr"] = self.optimizer.param_groups[0]["lr"]
                        loss_metrics["global_valid_seqs"] = global_valid_seqs.item()
                        loss_metrics["global_valid_toks"] = global_valid_toks.item()

                        if num_valid_samples > 0:
                            mb_losses.append(loss.item())
                            all_mb_metrics.append(loss_metrics)

                grad_norm: Optional[float | torch.Tensor] = None
                if not eval_mode:
                    grad_norm = scale_grads_and_clip_grad_norm(
                        self.max_grad_norm,
                        [self.model],
                        norm_type=2.0,
                        pp_enabled=False,
                        device_mesh=self.device_mesh,
                        moe_mesh=self.moe_mesh,
                        ep_axis_name="ep"
                        if self.moe_mesh is not None
                        and "ep" in self.moe_mesh.mesh_dim_names
                        else None,
                        pp_axis_name=None,
                        foreach=True,
                        num_label_tokens=1,
                        dp_group_size=self.dp_size * self.cp_size,
                    )
                    grad_norm = torch.tensor(
                        grad_norm, device="cpu", dtype=torch.float32
                    )

                    # Update parameters
                    self.optimizer.step()

                losses.append(torch.tensor(mb_losses).sum().item())

            # release gradient memory before rollouts
            self.optimizer.zero_grad()
            # increment scheduler after all batches in rollout are processed
            if not eval_mode:
                self.scheduler.step()
            # dynamic batch and sequence dims causes alot of fragmentation, so clear
            # the memory allocator before moving on
            torch.cuda.empty_cache()

            # Aggregate training statistics across microbatches and ranks
            metrics = aggregate_training_statistics(
                losses=losses,
                all_mb_metrics=all_mb_metrics,
                grad_norm=grad_norm,
                dp_group=self.dp_mesh.get_group(),
                dtype=self.dtype,
            )

            return metrics

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/get_logprobs")
    def get_logprobs(
        self, data: BatchedDataDict[Any], micro_batch_size: Optional[int] = None
    ) -> BatchedDataDict[LogprobOutputSpec]:
        """Get the logprobs of the model for a batch of data.

        Uses the configured logprob_batch_size to do microbatching.

        Input data is assumed to be right-padded. The method internally converts to
        left-padded format for computation, and returns outputs in right-padded format.

        Returns:
          a BatchedDataDict with key "logprobs" and shape [batch_size, sequence_length].
          We use the convention that the logprob of the first token is 0 so that the sequence length is maintained.
          The logprob of input token i is specified at position i in the output logprobs tensor.
        """
        logprob_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg["logprob_batch_size"]
        )

        # Validate sequence dimension
        sequence_dim, seq_dim_size = check_sequence_dim(data)

        all_log_probs = []
        self.model.eval()

        # Create logprobs post-processor
        logprobs_post_processor = LogprobsPostProcessor(
            cfg=self.cfg,
            device_mesh=self.device_mesh,
            cp_mesh=self.cp_mesh,
            tp_mesh=self.tp_mesh,
            cp_size=self.cp_size,
            enable_seq_packing=self.enable_seq_packing,
            sampling_params=self.sampling_params,
        )

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                logprob_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
                cp_size=self.cp_size,
            )

            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs

                with get_train_context(
                    cp_size=self.cp_size,
                    cp_mesh=self.cp_mesh,
                    cp_buffers=processed_inputs.cp_buffers,
                    sequence_dim=sequence_dim,
                    dtype=self.dtype,
                    autocast_enabled=self.autocast_enabled,
                ):
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    token_logprobs, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        post_processing_fn=logprobs_post_processor,
                        processed_mb=processed_mb,
                        is_reward_model=False,
                        allow_flash_attn_args=self.allow_flash_attn_args,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the logprobs for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                all_log_probs.append(token_logprobs)

        # Concatenate all batches
        return_data = BatchedDataDict[LogprobOutputSpec]()

        all_log_probs_padded = []
        for lp in all_log_probs:
            padding_needed = seq_dim_size - lp.shape[1]
            if padding_needed > 0:
                lp = torch.nn.functional.pad(
                    lp, (0, padding_needed), mode="constant", value=0.0
                )
            all_log_probs_padded.append(lp)
        return_data["logprobs"] = torch.cat(all_log_probs_padded, dim=0).cpu()

        return return_data

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/score")
    def score(self, data: BatchedDataDict) -> BatchedDataDict[ScoreOutputSpec]:
        global_batch_size = min(self.cfg["batch_size"], data.size)

        # Validate sequence dimension
        sequence_dim, _ = check_sequence_dim(data)

        self.model.eval()
        print("Begin to batch datas")

        # Create score post-processor
        score_post_processor = ScorePostProcessor(cfg=self.cfg)

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                global_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
                cp_size=self.cp_size,
            )

            all_rm_scores = []
            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs

                with get_train_context(
                    cp_size=self.cp_size,
                    cp_mesh=self.cp_mesh,
                    cp_buffers=processed_inputs.cp_buffers,
                    sequence_dim=sequence_dim,
                    dtype=self.dtype,
                    autocast_enabled=self.autocast_enabled,
                ):
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    rm_scores, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        post_processing_fn=score_post_processor,
                        processed_mb=processed_mb,
                        is_reward_model=True,
                        allow_flash_attn_args=False,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the scores for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                all_rm_scores.append(rm_scores)

        all_rm_scores = torch.cat(all_rm_scores, dim=0)
        all_rm_scores = all_rm_scores.squeeze(-1).cpu()
        return_data = BatchedDataDict[ScoreOutputSpec](
            {
                "scores": all_rm_scores,
            }
        )
        return return_data

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/get_features")
    def get_features(
        self,
        data: BatchedDataDict[Any],
        feature_layers: list[float],
        embed_method: str,
        micro_batch_size: Optional[int] = None,
    ) -> BatchedDataDict[FeaturesOutputSpec]:
        """Extract pooled, L2-normalized hidden-state features per sequence.

        AutoModel (v2) counterpart of the v1 worker's ``get_features``, backing
        EBFT's feature-matching reward. Runs a no-grad forward with
        ``output_hidden_states=True`` and pools the requested fractional layers via
        :func:`nemo_rl.algorithms.ebft.pool_features`. Requires no sequence
        packing, ``tensor_parallel_size == 1``, and no context parallelism (the
        EBFT feature extractor is a frozen, single-GPU model).
        """
        if self.enable_seq_packing or self.tp_size > 1 or self.cp_size > 1:
            raise NotImplementedError(
                "get_features supports only the unpacked, TP=1, CP=1 path "
                "(the EBFT feature extractor runs as a single-GPU frozen model); "
                f"got sequence_packing={self.enable_seq_packing}, "
                f"tp_size={self.tp_size}, cp_size={self.cp_size}"
            )

        mbs = micro_batch_size if micro_batch_size is not None else data.size
        sequence_dim, _ = check_sequence_dim(data)
        self.model.eval()

        all_features = []
        with torch.no_grad():
            data.to("cuda")
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                mbs,
                self.dp_mesh,
                tokenizer=self.tokenizer,
                cp_size=self.cp_size,
            )
            for batch_idx, processed_mb in enumerate(processed_iterator):
                if batch_idx >= iterator_len:  # skip dummy padding batches
                    continue
                processed_inputs = processed_mb.processed_inputs
                input_lengths = processed_mb.data_dict.get("input_lengths")
                with get_train_context(
                    cp_size=self.cp_size,
                    cp_mesh=self.cp_mesh,
                    cp_buffers=processed_inputs.cp_buffers,
                    sequence_dim=sequence_dim,
                    dtype=self.dtype,
                    autocast_enabled=self.autocast_enabled,
                ):
                    outputs = model_forward(
                        self.model,
                        processed_inputs,
                        is_reward_model=False,
                        allow_flash_attn_args=False,
                        output_hidden_states=True,
                    )
                hidden_states = tuple(
                    to_local_if_dtensor(h).to(torch.float32)
                    for h in outputs.hidden_states
                )
                features = pool_features(
                    hidden_states,
                    input_lengths.to(hidden_states[0].device),
                    feature_layers,
                    embed_method,
                )
                all_features.append(features.cpu())

        return BatchedDataDict[FeaturesOutputSpec](
            {"features": torch.cat(all_features, dim=0)}
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/generate_strided_blocks")
    def generate_strided_blocks(
        self,
        data: BatchedDataDict[Any],
        stride: int,
        context_length: int,
        gen_len: int,
        temperature: float = 0.6,
        top_p: float = 1.0,
        anchor_offset: "int | None" = None,
    ) -> BatchedDataDict[Any]:
        """Generate all strided blocks for a batch of documents in one packed forward.

        Implements Option-2 block-parallel EBFT generation (Axolotl
        ``_generate_strided_blocks``).  At each generation step a single forward
        pass over the growing packed sequence produces logits for all
        ``num_blocks`` positions simultaneously; sampled tokens are appended and
        the next step proceeds with the extended sequence.

        The attention mask is the dense 4D additive float mask from
        :func:`~nemo_rl.algorithms.ebft.build_strided_dense_mask_and_positions`,
        passed directly to the HF SDPA kernel (bypasses the Automodel wrapper
        which would overwrite attention_mask/position_ids).

        Requires tp=1, cp=1, and sequence packing disabled (same gate as
        ``get_features``).

        Args:
            data: BatchedDataDict with ``input_ids`` ``[B, prompt_len]`` and
                ``input_lengths`` ``[B]``.  ``prompt_len`` is the full document
                prefix; all docs in the batch must have the same ``prompt_len``
                (pad to the max before calling).
            stride: distance between consecutive block anchors.
            context_length: context window size; used as anchor_offset default.
            gen_len: generation tokens per block (``generate_max_len``).
            anchor_offset: position of the first block anchor.  Defaults to
                ``context_length`` (raw-document mode).  Pass the question
                length for structured Q+A data (blocks in the answer span).
            temperature: sampling temperature; 0 → argmax.
            top_p: nucleus sampling threshold (1.0 disables).

        Returns:
            BatchedDataDict with:
              ``full_sequences`` [B, prompt_len + num_blocks * gen_len] — the
                original prompt concatenated with all generated block tokens
                interleaved as ``[step0_blk0, step0_blk1, ..., step1_blk0, ...]``.
              ``num_blocks`` — scalar int (same for every doc in the batch).
              ``prompt_len`` — scalar int.
        """
        if self.enable_seq_packing or self.tp_size > 1 or self.cp_size > 1:
            raise NotImplementedError(
                "generate_strided_blocks requires tp=1, cp=1, and packing off; "
                f"got packing={self.enable_seq_packing}, tp={self.tp_size}, cp={self.cp_size}"
            )

        data.to("cuda")
        prompt_ids = data["input_ids"]  # [B, prompt_len]
        B, prompt_len = prompt_ids.shape
        device = prompt_ids.device

        _anchor = anchor_offset if anchor_offset is not None else context_length
        num_blocks = num_blocks_for_doc(prompt_len, context_length, stride, gen_len, anchor_offset=_anchor)
        if num_blocks <= 0:
            # Document too short — return just the prompt with no generation.
            # Callers must check num_blocks and zero-grad skip.
            return BatchedDataDict(
                {
                    "full_sequences": prompt_ids.cpu(),
                    "num_blocks": torch.tensor([0], dtype=torch.long),
                    "prompt_len": torch.tensor([prompt_len], dtype=torch.long),
                }
            )

        full_sequence = prompt_ids.clone()
        model_dtype = next(self.model.parameters()).dtype
        self.model.eval()

        for generation_step in range(gen_len):
            # Build mask for the sequence as it stands (gen_steps = steps done so far)
            dense_mask, pos_ids = build_strided_dense_mask_and_positions(
                prompt_len=prompt_len,
                num_blocks=num_blocks,
                gen_steps=generation_step,
                stride=stride,
                context_length=context_length,
                device=device,
                batch_size=B,
                dtype=model_dtype,
                anchor_offset=_anchor,
            )

            # Call the HF model directly — bypassing model_forward/ProcessedInputs
            # which would overwrite attention_mask (→ 2D all-ones) and position_ids
            # (→ arange), destroying the strided attention pattern.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = self.model(
                    full_sequence,
                    attention_mask=dense_mask,
                    position_ids=pos_ids,
                    return_dict=True,
                )
            all_logits = output.logits  # [B, cur_len, vocab]

            # Logit source positions: last context token (step 0) or last gen token
            logit_positions = []
            for block_idx in range(num_blocks):
                if generation_step == 0:
                    pos = _anchor + block_idx * stride - 1
                else:
                    pos = prompt_len + (generation_step - 1) * num_blocks + block_idx
                logit_positions.append(pos)

            position_indices = torch.tensor(logit_positions, device=device)
            block_logits = all_logits.index_select(1, position_indices)  # [B, num_blocks, vocab]

            # Sample: temperature + top-p then multinomial, or argmax
            if temperature > 0:
                block_logits = block_logits / temperature
                probs = torch.softmax(block_logits, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    mask = torch.zeros_like(probs, dtype=torch.bool)
                    mask.scatter_(-1, sorted_idx, remove)
                    probs[mask] = 0.0
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                flat_probs = probs.view(-1, probs.shape[-1])
                sampled = torch.multinomial(flat_probs, 1).squeeze(-1).view(B, num_blocks)
            else:
                sampled = torch.argmax(block_logits, dim=-1)  # [B, num_blocks]

            full_sequence = torch.cat([full_sequence, sampled], dim=1)

        return BatchedDataDict(
            {
                "full_sequences": full_sequence.cpu(),
                "num_blocks": torch.tensor([num_blocks], dtype=torch.long),
                "prompt_len": torch.tensor([prompt_len], dtype=torch.long),
            }
        )

    @torch.no_grad()
    def assert_strided_mask_isolation(
        self,
        stride: int = 8,
        context_length: int = 8,
        gen_len: int = 2,
    ) -> dict[str, Any]:
        """Verify that SDPA honors the 4D strided mask (GPU gating test).

        Constructs two full sequences A and B that are identical except at one
        position that lies inside block-1's attention range but outside block-0's.
        Runs the model forward with the strided 4D mask on both.  If the mask is
        honoured:
          - logits at the block-0 step-1 source position are IDENTICAL (block 0
            cannot see block 1's step-0 token)
          - logits at the block-1 step-1 source position DIFFER (block 1 can see
            its own step-0 token which was modified)

        Returns ``{"block0_isolated": bool, "block1_changed": bool}``.  The
        test asserts both are True; if ``block0_isolated`` is False the 4D mask
        is not being applied and the implementation must switch to flex_attention.
        """
        from nemo_rl.algorithms.ebft import build_strided_dense_mask_and_positions

        # Use a small prompt that gives exactly 2 blocks:
        #   num_blocks = (prompt_len - gen_len - context_length) // stride + 1
        #   = (24 - 2 - 8) // 8 + 1 = 2
        prompt_len = 24
        num_blocks = (prompt_len - gen_len - context_length) // stride + 1
        assert num_blocks == 2, f"Expected 2 blocks, got {num_blocks}"

        vocab_size = self.model_config.vocab_size
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype

        # Build two identical full sequences (length = prompt_len + num_blocks * gen_len)
        # that differ only at position (prompt_len + 1) = blk1_step0.
        # Layout: [0..23 prompt][24=blk0_step0][25=blk1_step0][26=blk0_step1][27=blk1_step1]
        torch.manual_seed(42)
        base_seq = torch.randint(1, vocab_size - 1, (1, prompt_len + num_blocks * gen_len), device=device)
        blk1_step0_pos = prompt_len + 0 * num_blocks + 1  # = 25 (gen_step=0, block_idx=1)

        # Sequence layout (num_blocks=2, gen_len=2, prompt_len=24):
        #   [0..23 prompt][24=blk0_step0][25=blk1_step0][26=blk0_step1][27=blk1_step1]
        #
        # Strided mask for position 26 (blk0_step1):
        #   attends to [0:ctx=8], self(26), predecessor blk0_step0(24)
        #   does NOT attend to blk1_step0(25)  ← isolation property
        #
        # Full-causal for position 26:
        #   attends to [0..25], so it WOULD see blk1_step0(25)
        #
        # Modifying token at position 25 (blk1_step0):
        #   - logits at position 26 should be IDENTICAL  (isolation confirmed)
        #   - logits at position 27 should DIFFER (blk1_step1 sees its predecessor at 25)

        seqA = base_seq.clone()
        seqB = base_seq.clone()
        original_tok = seqA[0, blk1_step0_pos].item()
        different_tok = (original_tok + 1) % (vocab_size - 1) + 1  # guaranteed different, non-zero
        seqB[0, blk1_step0_pos] = different_tok

        # Full mask: gen_steps=gen_len means all gen steps are populated in the sequence
        mask, pos_ids = build_strided_dense_mask_and_positions(
            prompt_len=prompt_len,
            num_blocks=num_blocks,
            gen_steps=gen_len,
            stride=stride,
            context_length=context_length,
            device=device,
            batch_size=1,
            dtype=dtype,
        )

        self.model.eval()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outA = self.model(seqA, attention_mask=mask, position_ids=pos_ids, return_dict=True)
            outB = self.model(seqB, attention_mask=mask, position_ids=pos_ids, return_dict=True)

        logitsA = outA.logits.float()  # [1, full_len, vocab]
        logitsB = outB.logits.float()

        # Position 26 (blk0_step1) should NOT see the change at 25 (strided isolation)
        blk0_step1_pos = prompt_len + 1 * num_blocks + 0  # = 26
        blk1_step1_pos = prompt_len + 1 * num_blocks + 1  # = 27
        blk0_isolated = torch.allclose(
            logitsA[0, blk0_step1_pos], logitsB[0, blk0_step1_pos], atol=1e-4
        )
        # Position 27 (blk1_step1) attends to its predecessor at 25 → must differ
        blk1_changed = not torch.allclose(
            logitsA[0, blk1_step1_pos], logitsB[0, blk1_step1_pos], atol=1e-4
        )
        return {"block0_isolated": bool(blk0_isolated), "block1_changed": bool(blk1_changed)}

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/get_strided_features")
    def get_strided_features(
        self,
        data: BatchedDataDict[Any],
        stride: int,
        context_length: int,
        gen_len: int,
        num_blocks: int,
        prompt_len: int,
        feature_layers: list[float],
        embed_method: str,
        anchor_offset: "int | None" = None,
    ) -> BatchedDataDict[Any]:
        """Extract per-block L2-normalized hidden-state features from a strided sequence.

        Takes the ``full_sequences`` from ``generate_strided_blocks`` and runs a
        single forward pass with the full 4D strided mask to produce one feature
        vector per (document, block) pair.

        Supported ``embed_method`` values:
          - ``"last_token"``: hidden state at the last generated token of each block.
          - ``"mean_pooling"``: mean over all ``gen_len`` generated tokens of each block.

        Args:
            data: BatchedDataDict with ``full_sequences [B, prompt_len + num_blocks*gen_len]``.
            stride, context_length, gen_len: strided layout parameters.
            num_blocks: number of strided blocks (scalar int, same for all docs in batch).
            prompt_len: prompt length (scalar int, same for all docs in batch).
            feature_layers: fractional layer depths; see ``resolve_feature_layers``.
            embed_method: ``"last_token"`` or ``"mean_pooling"``.

        Returns:
            BatchedDataDict with:
              ``features [B, num_blocks, feature_dim]`` — L2-normalized per-block
                feature vectors concatenated across ``feature_layers``.
        """
        if self.enable_seq_packing or self.tp_size > 1 or self.cp_size > 1:
            raise NotImplementedError(
                "get_strided_features requires tp=1, cp=1, and packing off; "
                f"got packing={self.enable_seq_packing}, tp={self.tp_size}, cp={self.cp_size}"
            )

        data.to("cuda")
        full_sequences = data["full_sequences"]  # [B, prompt_len + num_blocks*gen_len]
        B, seq_len = full_sequences.shape
        assert seq_len == prompt_len + num_blocks * gen_len, (
            f"Sequence length mismatch: got {seq_len}, "
            f"expected {prompt_len} + {num_blocks} * {gen_len} = {prompt_len + num_blocks * gen_len}"
        )

        device = full_sequences.device
        model_dtype = next(self.model.parameters()).dtype

        mask, pos_ids = build_strided_dense_mask_and_positions(
            prompt_len=prompt_len,
            num_blocks=num_blocks,
            gen_steps=gen_len,
            stride=stride,
            context_length=context_length,
            device=device,
            batch_size=B,
            dtype=model_dtype,
            anchor_offset=anchor_offset,
        )

        self.model.eval()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = self.model(
                full_sequences,
                attention_mask=mask,
                position_ids=pos_ids,
                return_dict=True,
                output_hidden_states=True,
            )

        hidden_states = tuple(
            to_local_if_dtensor(h).to(torch.float32)
            for h in output.hidden_states
        )
        num_transformer_layers = len(hidden_states) - 1
        layer_indices = resolve_feature_layers(feature_layers, num_transformer_layers)

        # Positions of the gen tokens for each block:
        # layout [prompt | step0_blk0 step0_blk1 ... | step1_blk0 ... | ...]
        # token at (step, blk) → prompt_len + step * num_blocks + blk
        all_block_features = []
        for blk in range(num_blocks):
            per_layer = []
            for layer_idx in layer_indices:
                layer = hidden_states[layer_idx]  # [B, seq_len, H]
                if embed_method == "last_token":
                    pos = prompt_len + (gen_len - 1) * num_blocks + blk
                    blk_feat = layer[:, pos, :]  # [B, H]
                else:  # mean_pooling
                    positions = [
                        prompt_len + step * num_blocks + blk
                        for step in range(gen_len)
                    ]
                    blk_feat = layer[:, positions, :].mean(dim=1)  # [B, H]
                # Normalize per layer before concat so each layer contributes
                # equally to the feature direction regardless of activation magnitude.
                # Matches the reference critic (Axolotl hidden_state_method=concat).
                blk_feat = torch.nn.functional.normalize(blk_feat, p=2, dim=-1)
                per_layer.append(blk_feat)
            # [B, H * num_feature_layers]
            all_block_features.append(torch.cat(per_layer, dim=-1))

        # [B, num_blocks, feature_dim]
        features = torch.stack(all_block_features, dim=1)
        features = torch.nn.functional.normalize(features, p=2, dim=-1)

        return BatchedDataDict({"features": features.cpu()})

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/get_causal_block_features")
    def get_causal_block_features(
        self,
        data: BatchedDataDict[Any],
        context_length: int,
        stride: int,
        gen_len: int,
        num_blocks: int,
        feature_layers: list[float],
        embed_method: str,
        anchor_offset: "int | None" = None,
    ) -> BatchedDataDict[Any]:
        """Extract per-block features from original document tokens via causal attention.

        Runs a standard causal forward pass on the raw prompt tokens (no custom mask)
        and extracts hidden states at the anchor positions that correspond to each
        strided block.  This matches the approach used by OpenRLHF and Axolotl:
        GT features come from the original document under full causal context rather
        than from tokens placed in the generated positions under the strided mask.

        For ``embed_method="last_token"``, block k's GT position is:
            ``context_length + k * stride + (gen_len − 1)``
        i.e. the last token of a ``gen_len``-wide sliding window starting at
        ``context_length + k * stride``.

        Args:
            data: BatchedDataDict with ``input_ids [B, prompt_len]`` — the original
                document tokens (truncated to ``prompt_len``).
            context_length: number of prefix tokens before the first anchor.
            stride: distance between consecutive block anchors.
            gen_len: tokens per generated block (window size for GT extraction).
            num_blocks: number of blocks per document.
            feature_layers: fractional layer depths; see ``resolve_feature_layers``.
            embed_method: ``"last_token"`` or ``"mean_pooling"``.

        Returns:
            BatchedDataDict with ``features [B, num_blocks, feature_dim]``.
        """
        data.to("cuda")
        input_ids = data["input_ids"]  # [B, prompt_len]
        B = input_ids.shape[0]

        device = input_ids.device
        model_dtype = next(self.model.parameters()).dtype

        self.model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = self.model(
                input_ids,
                return_dict=True,
                output_hidden_states=True,
            )

        hidden_states = tuple(
            to_local_if_dtensor(h).to(torch.float32)
            for h in output.hidden_states
        )
        del output  # free activations before per-block extraction
        num_transformer_layers = len(hidden_states) - 1
        layer_indices = resolve_feature_layers(feature_layers, num_transformer_layers)

        _anchor = anchor_offset if anchor_offset is not None else context_length
        all_block_features = []
        for blk in range(num_blocks):
            per_layer = []
            for layer_idx in layer_indices:
                layer = hidden_states[layer_idx]  # [B, prompt_len, H]
                if embed_method == "last_token":
                    pos = _anchor + blk * stride + (gen_len - 1)
                    blk_feat = layer[:, pos, :]  # [B, H]
                else:  # mean_pooling
                    positions = [
                        _anchor + blk * stride + step
                        for step in range(gen_len)
                    ]
                    blk_feat = layer[:, positions, :].mean(dim=1)  # [B, H]
                blk_feat = torch.nn.functional.normalize(blk_feat, p=2, dim=-1)
                per_layer.append(blk_feat)
            all_block_features.append(torch.cat(per_layer, dim=-1))

        features = torch.stack(all_block_features, dim=1)  # [B, num_blocks, feature_dim]
        features = torch.nn.functional.normalize(features, p=2, dim=-1)

        return BatchedDataDict({"features": features.cpu()})

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/train_strided")
    def train_strided(
        self,
        data: BatchedDataDict[Any],
        stride: int,
        context_length: int,
        gen_len: int,
        num_blocks: int,
        prompt_len: int,
        anchor_offset: "int | None" = None,
        ce_coef: float = 0.0,
        doc_input_ids: "torch.Tensor | None" = None,
    ) -> dict[str, Any]:
        """Single REINFORCE training step on a strided packed sequence batch.

        Runs one forward + backward pass using the full 4D strided attention mask.
        The per-block sum of log-probs is weighted by the per-block advantage
        (pre-computed by the caller, e.g. via RLOO), producing a standard
        REINFORCE policy gradient loss.

        Optionally adds a cross-entropy auxiliary loss on the original document
        tokens (``doc_input_ids``) to anchor the model's language modeling, weighted
        by ``ce_coef``.  This mirrors OpenRLHF's ``ce_loss_coef`` and prevents
        policy collapse when the RL signal has low variance.

        Log-prob source positions match the generation convention:
          - step 0, block b: logit at ``anchor_offset + b * stride - 1``
          - step > 0, block b: logit at ``prompt_len + (step - 1) * num_blocks + b``
        These are the exact positions sampled from during generation.

        Requires tp=1, cp=1, packing disabled.  Expects the model to be in
        training mode (call ``prepare_for_training()`` before, and
        ``prepare_for_lp_inference()`` / ``finish_training()`` after).

        Args:
            data: BatchedDataDict with:
                ``full_sequences [B, prompt_len + num_blocks * gen_len]``
                ``rewards [B, num_blocks]`` (pre-computed advantages)
            stride, context_length, gen_len: strided layout parameters.
            num_blocks, prompt_len: scalars matching the generation call.
            anchor_offset: first block anchor position (default: context_length).
            ce_coef: weight on the auxiliary CE loss (0 disables it).
            doc_input_ids: ``[B_doc, doc_len]`` original document tokens for CE
                loss.  Required when ``ce_coef > 0``; ignored otherwise.

        Returns:
            dict with ``loss``, ``grad_norm``, ``lr``, and ``ce_loss`` (floats).
        """
        if self.enable_seq_packing or self.tp_size > 1 or self.cp_size > 1:
            raise NotImplementedError(
                "train_strided requires tp=1, cp=1, and packing off; "
                f"got packing={self.enable_seq_packing}, tp={self.tp_size}, cp={self.cp_size}"
            )

        data.to("cuda")
        full_sequences = data["full_sequences"]  # [B, S]
        advantages = data["rewards"].float()     # [B, num_blocks] — pre-computed advantages
        B, seq_len = full_sequences.shape
        device = full_sequences.device
        model_dtype = next(self.model.parameters()).dtype

        assert seq_len == prompt_len + num_blocks * gen_len

        _anchor = anchor_offset if anchor_offset is not None else context_length
        mask, pos_ids = build_strided_dense_mask_and_positions(
            prompt_len=prompt_len,
            num_blocks=num_blocks,
            gen_steps=gen_len,
            stride=stride,
            context_length=context_length,
            device=device,
            batch_size=B,
            dtype=model_dtype,
            anchor_offset=_anchor,
        )

        self.model.train()
        self.optimizer.zero_grad()

        # Optional CE auxiliary loss on the original document tokens.
        # Computed first (shorter sequences) to minimise peak memory.
        ce_loss_val = 0.0
        if ce_coef > 0.0 and doc_input_ids is not None:
            doc_ids = doc_input_ids.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ce_out = self.model(doc_ids, return_dict=True)
            ce_logits = ce_out.logits.float()  # [B_doc, doc_len, V]
            ce_loss = torch.nn.functional.cross_entropy(
                ce_logits[:, :-1].reshape(-1, ce_logits.shape[-1]),
                doc_ids[:, 1:].reshape(-1),
            )
            ce_loss_val = ce_loss.detach().cpu().item()

        # RL forward pass with the full strided packed sequence.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = self.model(
                full_sequences,
                attention_mask=mask,
                position_ids=pos_ids,
                return_dict=True,
            )
        logits = output.logits.float()  # [B, S, V]

        # Build source and target position index tensors.
        # source_pos[step*num_blocks + blk] = logit position for generating token (step, blk)
        # target_pos[step*num_blocks + blk] = position in full_sequences of that generated token
        src_list, tgt_list = [], []
        for step in range(gen_len):
            for blk in range(num_blocks):
                src = (_anchor + blk * stride - 1) if step == 0 else (prompt_len + (step - 1) * num_blocks + blk)
                tgt = prompt_len + step * num_blocks + blk
                src_list.append(src)
                tgt_list.append(tgt)

        src_idx = torch.tensor(src_list, device=device)  # [G]
        tgt_idx = torch.tensor(tgt_list, device=device)  # [G]

        src_logits = logits.index_select(1, src_idx)       # [B, G, V]
        targets = full_sequences.index_select(1, tgt_idx)  # [B, G]

        tok_lp = (
            torch.log_softmax(src_logits, dim=-1)
            .gather(2, targets.unsqueeze(-1))
            .squeeze(-1)
        )  # [B, G]
        per_block_lp = tok_lp.view(B, gen_len, num_blocks).sum(dim=1)  # [B, num_blocks]

        rl_loss = -(advantages * per_block_lp).mean()
        total_loss = rl_loss + ce_coef * ce_loss if ce_coef > 0.0 and doc_input_ids is not None else rl_loss
        total_loss.backward()

        grad_norm = scale_grads_and_clip_grad_norm(
            self.max_grad_norm,
            [self.model],
            norm_type=2.0,
            pp_enabled=False,
            device_mesh=self.device_mesh,
            moe_mesh=self.moe_mesh,
            ep_axis_name="ep"
            if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names
            else None,
            pp_axis_name=None,
            foreach=True,
            num_label_tokens=1,
            dp_group_size=self.dp_size * self.cp_size,
        )
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

        return {
            "loss": rl_loss.detach().cpu().item(),
            "ce_loss": ce_loss_val,
            "grad_norm": float(grad_norm) if grad_norm is not None else 0.0,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/get_topk_logits")
    def get_topk_logits(
        self,
        data: BatchedDataDict[Any],
        k: int,
        micro_batch_size: Optional[int] = None,
    ) -> BatchedDataDict[Any]:
        """Return per-position top-k logits and corresponding global indices.

        Notes:
        - Return shapes are [B, S, k].
        - Computes top-k over the full sequence (no trimming of the last position).
        - If alignment with next-token targets is required, the caller should handle it.
        - If logits are TP-sharded DTensor, performs distributed global top-k across TP.
        - Supports context parallelism with proper CP gather.
        - Otherwise, computes local top-k on full-vocab tensor.
        """
        topk_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg["logprob_batch_size"]
        )

        # Validate sequence dimension
        sequence_dim, seq_dim_size = check_sequence_dim(data)

        out_topk_vals = []
        out_topk_idx = []
        self.model.eval()

        # Create top-k post-processor
        topk_post_processor = TopkLogitsPostProcessor(
            cfg=self.cfg,
            device_mesh=self.device_mesh,
            cp_mesh=self.cp_mesh,
            tp_mesh=self.tp_mesh,
            cp_size=self.cp_size,
            k=k,
            enable_seq_packing=self.enable_seq_packing,
        )

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                topk_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
                cp_size=self.cp_size,
            )

            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs

                with get_train_context(
                    cp_size=self.cp_size,
                    cp_mesh=self.cp_mesh,
                    cp_buffers=processed_inputs.cp_buffers,
                    sequence_dim=sequence_dim,
                    dtype=self.dtype,
                    autocast_enabled=self.autocast_enabled,
                ):
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    (vals, idx), _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        post_processing_fn=topk_post_processor,
                        processed_mb=processed_mb,
                        is_reward_model=False,
                        allow_flash_attn_args=self.allow_flash_attn_args,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the topk values for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                # Keep only real sequence tokens (no trimming here; padded positions can be masked downstream)
                # Shapes remain [B, S, k].
                out_topk_vals.append(vals.cpu())
                out_topk_idx.append(idx.cpu())

        ret = BatchedDataDict[Any]()
        # Pad each micro-batch result on sequence dim to common length (S), similar to get_logprobs
        all_topk_vals_padded = []
        all_topk_idx_padded = []
        target_seq_len = seq_dim_size
        for vals, idx in zip(out_topk_vals, out_topk_idx):
            pad_needed = target_seq_len - vals.shape[1]
            if pad_needed > 0:
                # pad along sequence dimension (second dim): (last_dim_pad_left, last_dim_pad_right, seq_pad_left, seq_pad_right, batch_pad_left, batch_pad_right)
                vals = torch.nn.functional.pad(
                    vals, (0, 0, 0, pad_needed, 0, 0), mode="constant", value=0.0
                )
                idx = torch.nn.functional.pad(
                    idx, (0, 0, 0, pad_needed, 0, 0), mode="constant", value=0
                )
            all_topk_vals_padded.append(vals)
            all_topk_idx_padded.append(idx)

        ret["topk_logits"] = (
            torch.cat(all_topk_vals_padded, dim=0)
            if len(all_topk_vals_padded) > 1
            else all_topk_vals_padded[0]
        ).cpu()
        ret["topk_indices"] = (
            torch.cat(all_topk_idx_padded, dim=0)
            if len(all_topk_idx_padded) > 1
            else all_topk_idx_padded[0]
        ).cpu()
        return ret

    @contextmanager
    def use_reference_model(self) -> Generator[None, None, None]:
        """Context manager that temporarily swaps the reference model and active model.

        On entry: Moves model to CPU, moves reference_model to CUDA. Swaps the references.
                  Also disables top-k/top-p filtering since the reference policy's distribution
                  is different from the current policy, making filtered logprobs incompatible.
        On exit: Restores original references and re-flips cuda/cpu, restores sampling_params.
        """
        with torch.no_grad():
            # Save train model state_dict
            curr_state_dict = get_cpu_state_dict(
                self.model.state_dict().items(), pin_memory=True
            )

            # Swap reference model state_dict to self.model
            for k, v in self.model.state_dict().items():
                val = to_local_if_dtensor(v)
                val.copy_(self.reference_model_state_dict[k])

            # Temporarily disable top-k/top-p filtering for reference policy logprobs.
            # The reference policy has different weights, so its top-k/top-p set is
            # inherently different from the current policy. Using filtered logprobs
            # would cause -inf mismatches that cannot be resolved by masking.
            # Note: We keep temperature scaling since it was applied to prev_logprobs.
            saved_sampling_params = self.sampling_params
            if saved_sampling_params is not None:
                self.sampling_params = TrainingSamplingParams(
                    top_k=None,
                    top_p=1.0,
                    temperature=saved_sampling_params.temperature,
                )
            else:
                self.sampling_params = None

            # - self.model is the original reference_model, now on CUDA
            # - curr_state_dict is the train model, now on CPU
            yield

            # Restore sampling_params
            self.sampling_params = saved_sampling_params

            # Restore train model state_dict
            for k, v in self.model.state_dict().items():
                val = to_local_if_dtensor(v)
                val.copy_(curr_state_dict[k])

    def _add_noise_to_weights(self) -> None:
        """Add small Gaussian noise to the weights of the model. Note that this is used for testing purposes only."""
        noise_std = 0.01  # Standard deviation for the noise
        for p in self.model.parameters():
            if p.requires_grad:
                noise = torch.randn_like(p.data) * noise_std
                p.data.add_(noise)  # Add noise in-place
        torch.cuda.synchronize()

    def return_state_dict(self):
        return self.model.state_dict()

    def return_model_config(self) -> dict[str, Any]:
        """Return the model configuration as a dictionary.

        Returns:
            dict: Model configuration dictionary
        """
        return self.model.config

    @torch.no_grad()
    def prepare_refit_info(self) -> Optional[dict[str, Any]]:
        """Prepare state dict metadata for weight refitting and IPC streaming."""
        state_dict_info = {}
        for name, tensor in self.model.state_dict().items():
            if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"):
                continue
            full_tensor = (
                tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
            )
            # all tensor will be casted to self.dtype in stream_weights_via_ipc_zmq/broadcast_weights_for_collective
            adapted_fqn_tensors = _maybe_adapt_tensor_to_hf(
                self.model, name, full_tensor
            )
            for adapted_fqn, adapted_tensor in adapted_fqn_tensors:
                state_dict_info[adapted_fqn] = (adapted_tensor.shape, self.dtype)

        return state_dict_info

    @torch.no_grad()
    def calibrate_qkv_fp8_scales(
        self,
        data: BatchedDataDict[Any],
        micro_batch_size: Optional[int] = None,
        percentile: float = 99.9,
        margin: float = 1.05,
        include_q: bool = False,
    ) -> dict[str, Any]:
        """Placeholder for FP8 Q/K/V scale calibration, not implemented for DTensorPolicyWorkerV2."""
        raise NotImplementedError(
            "calibrate_qkv_fp8_scales is not implemented for DTensorPolicyWorkerV2"
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/stream_weights_via_ipc_zmq")
    def stream_weights_via_ipc_zmq(
        self,
        buffer_size_bytes: int = 0,
        kv_scales: Optional[dict[str, float]] = None,
    ) -> None:
        """Stream model weights to peer process via ZMQ IPC socket."""
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 kvcache is not currently supported for DTensor path, we will support it in the future."
            )

        self.maybe_init_zmq()
        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)

        from nemo_rl.models.policy.utils import stream_weights_via_ipc_zmq_impl

        # Use the shared implementation
        stream_weights_via_ipc_zmq_impl(
            params_generator=dtensor_params_generator(self.model, self.dtype),
            buffer_size_bytes=buffer_size_bytes,
            zmq_socket=self.zmq_socket,
            rank=self.rank,
            worker_name=str(self),
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/stream_weights_via_http")
    def stream_weights_via_http(
        self,
        sglang_url_to_gpu_uuids: dict[str, list[str]],
    ) -> None:
        """Stream model weights to SGLang servers via HTTP API.

        Args:
            sglang_url_to_gpu_uuids: Dict mapping SGLang server URL to list of GPU UUIDs it uses
        """
        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)

        from nemo_rl.models.policy.utils import stream_weights_via_http_impl

        # Get current GPU UUID
        current_device_uuid = self.report_device_id()

        def dtensor_params_generator():
            """Generator that yields (name, tensor) pairs, converting DTensors to local tensors."""
            state_dict_items = sorted(
                self.model.state_dict().items(), key=lambda x: x[0]
            )
            for name, tensor in state_dict_items:
                if isinstance(tensor, DTensor):
                    # Convert DTensor to full tensor for streaming
                    full_tensor = tensor.full_tensor()
                    # Convert to target dtype
                    yield (
                        name,
                        full_tensor.to(self.dtype, non_blocking=True).contiguous(),
                    )
                else:
                    # Convert to target dtype
                    yield name, tensor.to(self.dtype, non_blocking=True).contiguous()

        # Use the HTTP implementation
        stream_weights_via_http_impl(
            params_generator=dtensor_params_generator(),
            sglang_url_to_gpu_uuids=sglang_url_to_gpu_uuids,
            rank=self.rank,
            worker_name=str(self),
            current_device_uuid=current_device_uuid,
        )

    @torch.no_grad()
    def broadcast_weights_for_collective(
        self, kv_scales: Optional[dict[str, float]] = None
    ) -> None:
        """Broadcast the weights for collective communication."""
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 kvcache is not currently supported for DTensor path, we will support it in the future."
            )

        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            print(
                "[WARNING]: Unless you are lacking of memory, it is not recommended to enable cpu_offload when "
                "using non-colocated generation since it will have an extra onload and offload at refit stage."
            )
            self.model = self.move_to_cuda(self.model)

        # param_iterator will return (name, tensor), we only need tensor
        dtensor_post_iter_func = lambda x: x[1]

        packed_broadcast_producer(
            iterator=dtensor_params_generator(self.model, self.dtype),
            group=self.model_update_group,
            src=0,
            post_iter_func=dtensor_post_iter_func,
        )

        # Manually move model to cpu for cpu offload case
        # cpu offload needs model on CPU before model forward
        if self.cpu_offload:
            self.model = self.move_to_cpu(self.model)

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/prepare_for_lp_inference")
    def prepare_for_lp_inference(self) -> None:
        # onload model to cuda
        if not self.cpu_offload:
            self.move_to_cuda(self.model)
        else:
            self.model = self.move_buffer_to_device(self.model, "cuda")

        self.model.eval()

        # offload optimizer to cpu
        torch.randn(1).cuda()  # wake up torch allocator
        if self.optimizer is not None and self.offload_optimizer_for_logprob:
            self.move_optimizer_to_device("cpu")

        gc.collect()
        torch.cuda.empty_cache()

    @wrap_with_nvtx_name("dtensor_policy_worker_v2/prepare_for_training")
    def prepare_for_training(self, *args, **kwargs) -> None:
        # onload models and optimizer state to cuda
        if not self.cpu_offload:
            self.move_to_cuda(self.model)
        else:
            # when cpu offload is enabled, the buffers do not get moved
            # to cuda automatically, so we need to do that manually
            self.model = self.move_buffer_to_device(self.model, "cuda")

        self.model.train()
        # Move optimizer state to CUDA if it exists
        # colocated generation will always offload optimizer to cuda before refit
        if (
            self.optimizer is not None
            and not self.cpu_offload
            and (self.offload_optimizer_for_logprob or self.is_generation_colocated)
        ):
            self.move_optimizer_to_device("cuda")

        torch.cuda.empty_cache()

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/offload_before_refit")
    def offload_before_refit(self) -> None:
        """Offload the optimizer to the CPU."""
        torch.randn(1).cuda()  # wake up torch allocator
        if self.optimizer is not None:
            self.move_optimizer_to_device("cpu")

        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    @wrap_with_nvtx_name("dtensor_policy_worker_v2/offload_after_refit")
    def offload_after_refit(self) -> None:
        """Offload as much as possible on the CPU."""
        self.model = self.move_to_cpu(self.model)
        self.model.eval()
        torch.randn(1).cuda()  # wake up torch allocator
        self.offload_before_refit()  # rerun the old offload function

        # Print memory stats after offloading
        allocated = torch.cuda.memory_allocated() / (1024**3)  # Convert to GB
        reserved = torch.cuda.memory_reserved() / (1024**3)  # Convert to GB
        print(
            f"GPU Memory after optimizer offload: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved"
        )

    def move_optimizer_to_device(self, device: str | torch.device) -> None:
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, (DTensor, torch.Tensor)):
                    state[k] = v.to(device)

    def move_to_device(self, model: nn.Module, device: str | torch.device) -> nn.Module:
        model = self.move_buffer_to_device(model, device)
        return model.to(device)

    def move_buffer_to_device(
        self, model: nn.Module, device: str | torch.device
    ) -> nn.Module:
        # FSDP modules do not move buffers to the device automatically
        for v in model.buffers():
            torch.utils.swap_tensors(v, v.to(device))

        return model

    def move_to_cuda(self, model: torch.nn.Module) -> torch.nn.Module:
        model = self.move_to_device(model, "cuda")
        gc.collect()
        torch.cuda.empty_cache()
        return model

    def move_to_cpu(self, model: torch.nn.Module) -> torch.nn.Module:
        model = self.move_to_device(model, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return model

    def save_checkpoint(
        self,
        weights_path: str,
        optimizer_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        checkpointing_cfg: Optional[CheckpointingConfig] = None,
    ) -> None:
        """Save a checkpoint of the model.

        the optimizer states are saved only if `optimizer` and `optimizer_path` are provided.
        """
        self.checkpoint_manager.save_checkpoint(
            model=self.model,
            weights_path=weights_path,
            optimizer=self.optimizer,
            optimizer_path=optimizer_path,
            scheduler=self.scheduler,
            tokenizer=self.tokenizer if tokenizer_path else None,
            tokenizer_path=tokenizer_path,
            checkpointing_cfg=checkpointing_cfg,
            lora_enabled=self.lora_enabled,
            peft_config=self.peft_config,
        )

    def load_checkpoint(
        self,
        weights_path: str,
        optimizer_path: Optional[str] = None,
    ) -> None:
        """Load a checkpoint into the model using Automodel Checkpointer."""
        self.checkpoint_manager.load_checkpoint(
            model=self.model,
            weights_path=weights_path,
            optimizer=self.optimizer,
            optimizer_path=optimizer_path,
            scheduler=self.scheduler,
        )

    def _init_checkpoint_manager(
        self,
        config_updates: Optional[dict[str, Any]] = None,
        checkpoint_root: Optional[str] = None,
    ) -> None:
        """Initialize the AutomodelCheckpointManager for this worker.

        This creates the checkpoint manager bound to this worker's device meshes
        and initializes its underlying checkpointer.

        Args:
            config_updates: Dict of CheckpointingConfig fields to set during initialization.
            checkpoint_root: Optional root directory for checkpoints.
        """
        if self.checkpoint_manager is None:
            self.checkpoint_manager = AutomodelCheckpointManager(
                dp_mesh=self.dp_mesh,
                tp_mesh=self.tp_mesh,
                moe_mesh=self.moe_mesh,
            )
            self.checkpoint_manager.init_checkpointer(
                config_updates=config_updates,
                checkpoint_root=checkpoint_root,
            )


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("dtensor_policy_worker_v2")
)  # pragma: no cover
class DTensorPolicyWorkerV2(DTensorPolicyWorkerV2Impl):
    def ping_strided(self) -> str:
        """Minimal probe: confirms the new code version is running."""
        import sys

        return f"generate_strided_blocks={'generate_strided_blocks' in dir(self)} pythonpath={[p for p in sys.path if 'workspace' in p or 'nemo' in p][:3]}"
