# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Generator

import ray
import torch
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.weight_sync.utils import _preprocess_tensor_for_update_weights
from sglang.srt.weight_sync.utils import update_weights as sgl_update_weights
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from verl.utils.distributed.device import get_device_id, is_npu_available
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter
from verl.workers.rollout.sglang.patch.quant_refit_patch import LOADER_FQN
from verl.workers.rollout.sglang.utils.pd_switch import pdt_snapshot_step
from verl.workers.rollout.sglang.utils.quant_utils import (
    resolve_sglang_quantization_config,
    uses_sglang_refit_loader,
)
from verl.workers.rollout.sglang.utils.sglang_utils import (
    DEEPSEEK_V4_FUSION_GROUPS,
    SGLANG_LORA_NAME,
    get_named_tensor_buckets,
    lora_base_kept_on_sleep,
    lora_rank_of,
    normalize_peft_config_for_sglang,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _check_ipc_response(stage: str, response: dict) -> None:
    # SGLang sends plain text on a successful cache flush. The HTTP adapter
    # returns an empty dict after exhausting retries, which must block publication.
    if (
        stage == "flush_cache"
        and response
        and "success" not in response
        and response.get("text", "").startswith("Cache flushed.")
    ):
        return
    if not response or response.get("success") is not True:
        raise RuntimeError(f"SGLang {stage} failed: {response!r}")


def _strip_lora_base_layer(name: str) -> str:
    """Drop the ``.base_layer`` segment ``replace_lora_wrapper()`` inserts for vLLM; SGLang
    has no such level and its loader raises KeyError on it."""
    return name.replace(".base_layer.", ".") if ".base_layer." in name else name


def _to_ipc_device(tensor: torch.Tensor) -> torch.Tensor:
    """Move a CPU tensor to the device, one at a time: sglang's IPC patch indexes a reducer slot
    that only device tensors have."""
    return tensor.to(get_device_id(), non_blocking=True) if tensor.device.type == "cpu" else tensor


_HOST_IPC_LOCK = threading.Lock()


def _host_ipc_bucket(live):
    """Copy weights into one CPU bucket shared with the co-located TP worker."""
    from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

    bucket = FlattenedTensorBucket.empty(
        names=[name for name, _ in live],
        dtypes=[t.dtype for _, t in live],
        shapes=[t.shape for _, t in live],
        device="cpu",
    )
    for (_, dst), (_, src) in zip(bucket.reconstruct_tensors(), live, strict=True):
        # Finish D2H before handing the storage to a separate process.
        dst.copy_(src, non_blocking=False)
    return bucket


def _serialize_host_bucket(payload):
    # Ray and the server start independently, so they cannot depend on the
    # multiprocessing FD sharer's inherited authkey. Scope this process-wide
    # setting to synchronous serialization, including the failure path.
    mp = torch.multiprocessing
    with _HOST_IPC_LOCK:
        previous = mp.get_sharing_strategy()
        try:
            mp.set_sharing_strategy("file_system")
            return MultiprocessingSerializer.serialize(payload)
        finally:
            mp.set_sharing_strategy(previous)


# because chatCompletion is an async method, it makes the whole ray actor be an async actor
# which can not call loop.run_until_complete. So we need to make the engine to be an async class
class ServerAdapter(BaseRollout):
    """SGLang server adapter used in native http server mode, serve as http client to request SGLang server
    to resume/release/update weights and kv_cache.

    - hybrid mode: reside in each hybrid worker to sync weights between training engine and SGLang server.
    - standalone/colocated mode: just a dummy placeholder to occupy the GPU to prevent ray scheduling new GPU actor.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
        replica_rank: int = -1,
    ):
        super().__init__(config, model_config, device_mesh)
        self._engine: AsyncHttpServerAdapter = None

        rank = int(os.environ["RANK"])
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        # PD asymmetric layout inflates per-replica footprint; must match
        # LLMServerManager.replica_world_size in llm_server.py or trainer-to-replica mapping breaks.
        disagg = getattr(self.config, "disaggregation", None)
        prefill_tp = self.config.tensor_model_parallel_size
        if disagg is not None and getattr(disagg, "enabled", False):
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            rollout_world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * self.config.data_parallel_size
                * self.config.pipeline_model_parallel_size
            )
        else:
            rollout_world_size = prefill_tp * self.config.data_parallel_size * self.config.pipeline_model_parallel_size
        if replica_rank == -1:
            self.replica_rank = rank // rollout_world_size
        else:
            self.replica_rank = replica_rank
        self.rollout_rank = rank % rollout_world_size
        self.node_rank = self.rollout_rank // local_world_size
        self.local_rank = self.rollout_rank % local_world_size

        # Map each trainer rank to its co-located SGLang server so weight-update
        # IPC handles stay on the GPU where they were created. _pd_role names
        # the initial actor slot, even when this server later changes roles.
        # All supported layouts start with one prefill actor.
        self._pd_role = None
        self._pd_server_index = None
        self._pd_tp_local_rank = None
        if disagg is not None and getattr(disagg, "enabled", False):
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            # Modulo by single-group footprint so if DP>1 is ever enabled,
            # each DP group's ranks resolve to the same role offsets.
            footprint = prefill_tp + disagg.decode_replicas * decode_tp
            local = self.rollout_rank % footprint
            if local < prefill_tp:
                self._pd_role = "prefill"
                self._pd_server_index = 0
                self._pd_tp_local_rank = local
            else:
                off = local - prefill_tp
                self._pd_role = "decode"
                self._pd_server_index = off // decode_tp
                self._pd_tp_local_rank = off % decode_tp
        self._has_server = (disagg is None or not getattr(disagg, "enabled", False)) or (self._pd_role is not None)

        # sleep_level controls what gets released during sleep/release:
        #   2 (default) = release weights + kv_cache (full sleep, merge path or adapter path with resync_base)
        #   1 = release kv_cache only (keep base weights, adapter path)
        # From config, not assigned after the first sync: sleep() branches on the same predicate.
        self.sleep_level = 1 if lora_base_kept_on_sleep(self.model_config) else 2

    async def _init_server_adapter(self):
        if self._engine is not None:
            return

        if not self._has_server:
            return

        # device_mesh is needed to gather cuda ipc handle to update weights.
        if self.device_mesh is None:
            assert torch.distributed.is_initialized(), "torch distributed must be initialized"
            infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
            infer_pp = self.config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = torch.distributed.get_world_size() // infer_world_size
            self.device_mesh = init_device_mesh(
                "cpu", mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

        # Only the role's TP-rank-0 builds an adapter; others participate in
        # FSDP collectives but skip HTTP dispatch.
        if self._pd_role is not None:
            if self._pd_tp_local_rank != 0:
                return
        else:
            if self.device_mesh["infer_tp"].get_local_rank() != 0:
                return

        if self._pd_role == "prefill":
            actor_name = f"sglang_server_{self.replica_rank}_0"
            timeout_kwargs = {}
        elif self._pd_role == "decode":
            actor_name = f"sglang_server_decode_{self.replica_rank}_{self._pd_server_index}"
            # Decode init on long-prompt workloads can stall past the default
            # (60s × 12); shorter timeout + fewer attempts avoids trainer lockup.
            timeout_kwargs = {"timeout": 10.0, "max_attempts": 2}
        else:
            actor_name = f"sglang_server_{self.replica_rank}_{self.node_rank}"
            timeout_kwargs = {}

        self.server_actor = ray.get_actor(actor_name)
        server_address, server_port = await self.server_actor.get_server_address.remote()
        admin_api_key = await self.server_actor.get_admin_api_key.remote()
        host = f"[{server_address}]" if is_valid_ipv6_address(server_address) else server_address
        logger.info(
            f"ServerAdapter {self._pd_role or 'colocated'}: "
            f"replica_rank={self.replica_rank}, rollout_rank={self.rollout_rank}, "
            f"server={host}:{server_port}, actor={actor_name}"
        )

        self._engine = AsyncHttpServerAdapter(
            model_path=self.model_config.local_path,
            host=host,
            port=server_port,
            admin_api_key=admin_api_key,
            launch_server=False,
            trust_remote_code=self.model_config.trust_remote_code,
            **timeout_kwargs,
        )

    def _is_server_tp_leader(self) -> bool:
        """True if this rank is TP-rank-0 of its server's group.

        In PD, the role's TP (prefill_tp or decode_tp) may differ from the
        config-level TP that device_mesh was built with, so use
        _pd_tp_local_rank when PD is active.
        """
        if self._pd_role is not None:
            return self._pd_tp_local_rank == 0
        return self.device_mesh["infer_tp"].get_local_rank() == 0

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tag: weights or kv_cache.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            pdt = (getattr(self.config, "custom", None) or {}).get("qwen4_pdt_mode")
            if pdt and tags == ["weights"]:
                self._pdt_resume_start = time.perf_counter_ns()
            await self._engine.resume_memory_occupation(tags=tags)
            if pdt and tags == ["kv_cache"]:
                elapsed = time.perf_counter_ns() - self._pdt_resume_start
                slot = 1 + self._pd_server_index if self._pd_role == "decode" else 0
                print(
                    f"UA_QWEN4_TRACE event=pdt_resume version={self._pdt_version} "
                    f"slot={slot} role={self._pd_role} elapsed_ns={elapsed}",
                    flush=True,
                )

                # Physical actor identities stay stable while the active P/D roles move.
                # Both the weight and KV releases must have been undone before exporting.
                target = pdt_snapshot_step(self.config.custom)
                if slot in (0, 1) and target is not None and target == self._pdt_version:
                    await self.server_actor.export_pdt_snapshot.remote(self._pdt_version, slot)

    async def release(self):
        """Release weights and kv cache in GPU memory.

        When sleep_level=1 (LoRA adapter mode), only releases kv_cache
        to keep base weights alive across training iterations.
        When sleep_level=2 (default/merge mode, or adapter mode with resync_base), releases everything.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            if self.sleep_level == 1:
                tags = ["kv_cache"]
            else:
                tags = ["kv_cache", "weights"]
            await self._engine.release_memory_occupation(tags=tags)

    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int = None,
        wire_format: str = "named_tensors",
        **kwargs,
    ):
        """
        Update model weights using tensor buckets, similar to THUDM/slime's implementation.

        Notes:
          - For the best performance of `rebuild_cuda_tensor`, it is recommended to:
              1. Enable `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES`.
              2. Manually set `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
            when using Tensor Parallelism (TP >= 8).
          - See reference implementations in SLIME:
            - Main logic: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L452
            - runtime envs: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L39
        """
        await self._init_server_adapter()
        quantization = resolve_sglang_quantization_config(self.config, self.model_config)
        use_quantized_refit = quantization is not None and uses_sglang_refit_loader(quantization)

        # Delta checkpoint-engine wire (standalone replicas): the generator yields
        # per-flush sparse payloads, applied in place through the verl custom
        # weight loader. Hybrid replicas pass full (name, tensor) pairs with no
        # wire_format kwarg and take the bucketed path below.
        if wire_format == "delta_flush":
            if use_quantized_refit:
                raise ValueError(
                    "SGLang MXFP8/MXFP4 custom refit is not supported with wire_format='delta_flush'; "
                    "use the regular bucketed weight sync"
                )
            await self._update_weights_delta(weights, global_steps=global_steps)
            return

        # All ranks MUST iterate the weights generator below — DTensor.full_tensor()
        # all_gather's across the FSDP group and skipping deadlocks the others.
        # Only HTTP dispatch is gated on self._engine.

        peft_config, base_sync_done = kwargs.get("peft_config", None), kwargs.get("base_sync_done", False)
        if (
            is_npu_available
            and getattr(self.model_config.hf_config, "model_type", None) == "qwen4_moe"
            and wire_format == "named_tensors"
            and quantization is None
            and not peft_config
            and not lora_rank_of(self.model_config)
            and not getattr(self.config.mtp, "enable", False)
            and self.config.pipeline_model_parallel_size == self.config.data_parallel_size == 1
            and (
                self._pd_role is None
                or self.config.disaggregation.decode_tensor_model_parallel_size
                in (None, self.config.tensor_model_parallel_size)
            )
        ):
            await self._update_qwen4_ipc(weights, global_steps)
            return
        if peft_config and base_sync_done:
            if self.device_mesh["infer_tp"].get_local_rank() == 0:
                # unload lora
                models_result = await self._engine.available_models()
                exists = any(item["id"] == SGLANG_LORA_NAME for item in models_result["data"])
                if exists:
                    await self._engine.unload_lora_adapter(SGLANG_LORA_NAME)

                # load lora by tensor
                serialize_peft_config, serialize_named_tensors = self.wrap_lora_params(peft_config, weights)
                from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput

                req = LoadLoRAAdapterFromTensorsReqInput(
                    lora_name=SGLANG_LORA_NAME,
                    config_dict=serialize_peft_config,
                    serialized_named_tensors=serialize_named_tensors,
                )
                # send http request
                await self._engine.load_lora_adapter_from_tensor(req)
        else:
            update_weights_bucket_bytes = int(self.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
            fusion_groups = (
                DEEPSEEK_V4_FUSION_GROUPS
                if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4"
                else ()
            )
            if self._engine is not None and self._is_server_tp_leader():
                await self._engine.begin_weight_update()
            try:
                async for params_batch in get_named_tensor_buckets(
                    weights, update_weights_bucket_bytes, fusion_groups=fusion_groups
                ):
                    load_format = LOADER_FQN if use_quantized_refit else None
                    await sgl_update_weights(
                        engine=self._engine,
                        params_batch=[(_strip_lora_base_layer(name), _to_ipc_device(t)) for name, t in params_batch],
                        device_mesh_key="infer_tp",
                        device_mesh=self.device_mesh,
                        load_format=load_format,
                    )
            finally:
                if self._engine is not None and self._is_server_tp_leader():
                    await self._engine.end_weight_update()

        if self._engine is not None and self._is_server_tp_leader():
            await self._engine.flush_cache()
            if global_steps is not None:
                await self.server_actor.set_global_steps.remote(global_steps)

    @contextmanager
    def _ipc_phase(self, stage: str):
        """Keep every PP=1 producer in the same bucket until all TP leaders acknowledge it."""
        error = None
        try:
            yield
        except (Exception, asyncio.CancelledError) as exc:
            # Ray can surface a peer's collective failure before the originating
            # rank. Preserve its traceback locally without another collective.
            logger.exception(
                "Qwen4 IPC failure stage=%s replica=%s rollout_rank=%s",
                stage,
                self.replica_rank,
                self.rollout_rank,
            )
            error = exc

        # Other TP groups (including the paired PD role) must not enter the next
        # FSDP collective or publish a step if just one server failed.
        failed = torch.tensor([int(error is not None)], dtype=torch.int32, device=self.device_mesh.device_type)
        for axis in ("infer_tp", "dp"):
            mesh = self.device_mesh[axis]
            if mesh.size() > 1:
                torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX, group=mesh.get_group())
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError(f"SGLang {stage} failed on another rollout rank")

    async def _update_qwen4_ipc(self, weights, global_steps):
        """Send full PP=1 buckets without an in-process SGLang Engine or get_parallel() context."""
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        leader = self.device_mesh["infer_tp"].get_local_rank() == 0
        bucket_bytes = int(self.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
        trace = leader and global_steps is not None and os.getenv("UA_QWEN4_TRACE") == "1"
        bucket_count = leader_bytes = 0
        custom = getattr(self.config, "custom", None) or {}
        opened = False
        try:
            with self._ipc_phase("begin_weight_update"):
                monkey_patch_torch_reductions()
                if leader:
                    _check_ipc_response("begin_weight_update", await self._engine.begin_weight_update())
                    opened = True

            batches = get_named_tensor_buckets(weights, bucket_bytes)
            flatten = custom.get("qwen4_flattened_ipc", False)
            host_ipc = custom.get("qwen4_host_ipc", False)
            applied = False
            while True:
                with self._ipc_phase("serialize"):
                    batch = await anext(batches, None)
                    if batch is None:
                        if not applied:
                            raise RuntimeError("Refusing to publish an empty SGLang weight update")
                        break
                    # Hold the materialized DTensor storage on every producer until
                    # the corresponding server has finished importing its handles.
                    tensors = (
                        (_strip_lora_base_layer(name), _preprocess_tensor_for_update_weights(t.detach()))
                        for name, t in batch
                    )
                    packed = None
                    if host_ipc:
                        # Even a single weight needs a host handle in this mode.
                        live = list(tensors)
                        packed = _host_ipc_bucket(live)
                    else:
                        live = [(name, _to_ipc_device(t)) for name, t in tensors]
                        if flatten and len(live) > 1:
                            from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

                            packed = FlattenedTensorBucket(named_tensors=live)
                    if packed is not None:
                        payload = {
                            "flattened_tensor": packed.get_flattened_tensor(),
                            "metadata": packed.get_metadata(),
                        }
                        pack = _serialize_host_bucket if host_ipc else MultiprocessingSerializer.serialize
                        serialized = (payload["metadata"], pack(payload))
                        del payload
                    else:
                        serialized = [(name, MultiprocessingSerializer.serialize(t)) for name, t in live]
                with self._ipc_phase("update_weights_from_tensor"):
                    fmt = "flattened_bucket" if packed is not None else None
                    req = self._gather_ipc_request(serialized, load_format=fmt, flush_cache=False)
                    if leader:
                        post = asyncio.create_task(self._engine.update_weights_from_tensor(req))
                        try:
                            result = await asyncio.shield(post)
                        except asyncio.CancelledError:
                            await post
                            raise
                        _check_ipc_response("update_weights_from_tensor", result)
                        if trace:
                            # Tensor metadata only. No device reads or extra collectives.
                            bucket_count += 1
                            leader_bytes += sum(t.nbytes for _, t in live)
                applied = True
                del batch, live, serialized, req, packed
        finally:
            with self._ipc_phase("end_weight_update"):
                if opened:
                    # The server closes its session before the final TP checks. A timed-out POST
                    # may already have committed, so allow one longer wait without replaying it.
                    if custom.get("qwen4_npu_pd") is True and custom.get("qwen4_pdt_mode") == "cycle":
                        result = await self._engine.end_weight_update(single_attempt_timeout=300.0)
                    else:
                        result = await self._engine.end_weight_update()
                    _check_ipc_response("end_weight_update", result)

        with self._ipc_phase("flush_cache"):
            if leader:
                _check_ipc_response("flush_cache", await self._engine.flush_cache())
        if global_steps is not None:
            with self._ipc_phase("set_global_steps"):
                if leader:
                    await self.server_actor.set_global_steps.remote(global_steps)
                    if (getattr(self.config, "custom", None) or {}).get("qwen4_pdt_mode"):
                        self._pdt_version = global_steps
            if trace:
                # Print only after every leader has acknowledged publication.
                slot = ""
                if (getattr(self.config, "custom", None) or {}).get("qwen4_pd_switch_interval"):
                    slot = f" slot={1 + self._pd_server_index if self._pd_role == 'decode' else 0}"
                print(
                    f"UA_QWEN4_TRACE event=ipc role={self._pd_role or 'combined'} replica={self.replica_rank} "
                    f"version={global_steps} buckets={bucket_count} leader_bytes={leader_bytes}{slot}"
                    f"{' transport=host' if host_ipc else ''}",
                    flush=True,
                )

    async def _update_weights_delta(self, flushes, global_steps: int = None) -> None:
        """Apply the delta engine's sparse flushes in place.

        ``flushes`` is ``CheckpointEngine.receive_weights``'s generator of
        ``(named_tensors, is_last)`` items: one sentinel-encoded flush at a time,
        already resident on this worker's GPU. Every rank of the replica consumes
        the generator (the gather below is collective); TP0 posts one
        ``update_weights_from_tensor`` per flush with ``load_format`` pointing at
        the verl delta loader, and the radix cache is flushed only on the last
        flush of the stream.
        """
        assert self._pd_role is None, "delta checkpoint engine does not support PD disaggregation"
        if self._engine is not None and self._is_server_tp_leader():
            await self._engine.begin_weight_update()
        applied = 0
        try:
            for named, is_last in flushes:
                await self._update_weights_delta_flush(named, flush_cache=is_last)
                applied += 1
                del named
        finally:
            if self._engine is not None and self._is_server_tp_leader():
                await self._engine.end_weight_update()
        if self._engine is not None and self._is_server_tp_leader() and global_steps is not None:
            await self.server_actor.set_global_steps.remote(global_steps)
        logger.info("delta apply v=%s flushes=%d (in-place via sglang loader)", global_steps, applied)

    async def _update_weights_delta_flush(self, params_batch, flush_cache: bool) -> None:
        """Hand one sparse flush to the colocated SGLang server via same-GPU CUDA IPC.

        SPMD across the replica's CheckpointEngineWorkers: every rank serializes its
        local GPU copy, TP0 gathers the IPC handles and posts one
        ``update_weights_from_tensor`` with ``load_format`` pointing at the verl
        loader. Same flow as ``sglang.srt.weight_sync.utils.update_weights``, inlined
        so the radix cache is flushed only on the stream's last flush instead of on
        every bucket. Checksum is re-verified inside each SGLang worker (fail loud).
        """
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN

        monkey_patch_torch_reductions()
        serialized = [(name, MultiprocessingSerializer.serialize(t.detach())) for name, t in params_batch]
        req = self._gather_ipc_request(serialized, load_format=LOADER_FQN, flush_cache=flush_cache)
        if req is not None:
            await self._engine.update_weights_from_tensor(req)

    def _gather_ipc_request(self, serialized, *, load_format, flush_cache):
        import torch.distributed as dist
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor

        mesh = self.device_mesh["infer_tp"]
        tp_size = mesh.mesh.size()[0]

        gathered = [None for _ in range(tp_size)] if mesh.get_local_rank() == 0 else None
        dist.gather_object(
            obj=serialized,
            object_gather_list=gathered,
            dst=mesh.mesh.tolist()[0],
            group=mesh.get_group(),
        )
        if mesh.get_local_rank() != 0:
            return

        if load_format == "flattened_bucket":
            # Each PP=1 worker deserializes only its own entry. Reusing a
            # leader's handle on its peers would select the wrong NPU.
            metadata, payloads = zip(*gathered, strict=True)
            if any(layout != metadata[0] for layout in metadata[1:]):
                raise ValueError("IPC bucket layout mismatch across TP ranks")
            return UpdateWeightsFromTensorReqInput(
                serialized_named_tensors=list(payloads), load_format=load_format, flush_cache=flush_cache
            )

        named_tensors = []
        for parts in zip(*gathered, strict=True):
            name = parts[0][0]
            if any(peer_name != name for peer_name, _ in parts):
                raise ValueError(f"IPC tensor name mismatch across TP ranks for {name!r}")
            named_tensors.append((name, LocalSerializedTensor(values=[part[1] for part in parts])))
        return UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(named_tensors) for _ in range(tp_size)],
            load_format=load_format,
            flush_cache=flush_cache,
        )

    def wrap_lora_params(self, peft_config: dict, weights: Generator[tuple[str, torch.Tensor]]):
        # peft config
        peft_config_json = normalize_peft_config_for_sglang(peft_config)

        # lora weights
        processed_weights: dict[str, torch.Tensor] = {
            name: _to_ipc_device(_preprocess_tensor_for_update_weights(tensor.detach())) for name, tensor in weights
        }

        # One serialized copy per TP rank, same field and shape as the weight sync above.
        tp_size = self.device_mesh["infer_tp"].mesh.size()[0]
        serialized_named_tensors = [MultiprocessingSerializer.serialize(processed_weights) for _ in range(tp_size)]

        return peft_config_json, serialized_named_tensors
