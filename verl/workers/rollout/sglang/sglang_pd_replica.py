# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""SGLang PD-disaggregated replica: 1 prefill + N decode servers per replica,
asymmetric TP supported. MVP: prefill_replicas=1, whole replica on one node."""

import asyncio
import json
import logging
import os
import uuid
from dataclasses import replace as _dc_replace
from typing import Optional

import ray
from omegaconf import DictConfig
from ray.actor import ActorHandle

from verl.utils.distributed.device import is_torch_npu_available
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import RolloutConfig
from verl.workers.rollout.pd_ports import release_pd_ports, reserve_bootstrap_port
from verl.workers.rollout.sglang.async_sglang_server import (
    SGLangReplica,
    visible_devices_keyword,
)

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


def _npu_worker_info(_, rank: int):
    """Run inside the training actor. Ray IDs are physical, torch device indices are process-local."""
    from verl.utils.distributed.device import get_torch_device

    context = ray.get_runtime_context()
    if int(os.environ["RANK"]) != rank or int(os.environ["WORLD_SIZE"]) != 8:
        raise ValueError(f"NPU PD expected eight workers in rank order, mismatch at rank {rank}")
    visible = os.environ.get(visible_devices_keyword, "").split(",")
    if len(visible) not in (1, 8) or not all(x.isascii() and x.isdecimal() for x in visible):
        raise ValueError(f"Invalid {visible_devices_keyword} for NPU PD rank {rank}: {visible}")
    devices = tuple(map(int, visible))
    runtime = get_torch_device()
    # Ray's RPC thread may default to device 0. Verify the training actor's binding against Ray below.
    local = int(os.environ["LOCAL_RANK"]) if len(devices) == 8 else int(os.getenv("LOCAL_RANK", "0"))
    expected = rank if len(devices) == 8 else 0
    if runtime.device_count() != len(devices) or local != expected:
        raise ValueError(f"NPU PD rank {rank} expected local rank {expected}, got {local}, visible={visible}")
    assigned = context.get_accelerator_ids().get("NPU", [])
    if len(assigned) != 1 or int(assigned[0]) != devices[local]:
        raise ValueError(f"NPU PD rank {rank} uses device {devices[local]}, Ray assigned {assigned}")
    return context.get_node_id(), devices, ray.util.get_node_ip_address().strip("[]")


def _npu_server_devices(infos) -> str:
    """Keep the transfer engine's GPU indices equal to physical device IDs on both servers."""
    if len(infos) != 8 or len({(node, ip) for node, _, ip in infos}) != 1:
        raise ValueError("NPU PD requires eight workers on one Ray node")
    lists = [devices for _, devices, _ in infos]
    if all(len(devices) == 1 for devices in lists):
        physical = [devices[0] for devices in lists]
    elif len(lists[0]) == 8 and all(devices == lists[0] for devices in lists):
        physical = lists[0]
    else:
        raise ValueError("NPU PD requires identical shared visibility or one device per worker")
    if len(set(physical)) != 8:
        raise ValueError(f"NPU PD ranks overlap on physical devices {physical}")
    # With ASCEND_NPU_PHY_ID=-1 Mooncake uses SGLang's gpu_id. A decode-only visibility
    # mask would renumber 4..7 to 0..3. Never sort or silently remap a trainer's IPC source.
    if list(physical) != list(range(8)):
        raise ValueError(f"NPU PD requires physical devices 0..7 in trainer rank order, got {physical}")
    logger.info("NPU PD physical devices in trainer rank order: %s", physical)
    return ",".join(map(str, physical))


def _memfabric_env() -> dict[str, str]:
    env = {
        key: os.environ.get(key, "")
        for key in ("MC_USE_TENT", "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE", "MF_PROTOCOL", "MC_TENT_CONF")
    }
    if env["MC_USE_TENT"] != "1" or env["ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"].lower() != "true":
        raise ValueError("NPU PD requires MC_USE_TENT=1 and ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true")
    if env["MF_PROTOCOL"] not in ("device_sdma", "device_urma"):
        raise ValueError("NPU PD requires MF_PROTOCOL=device_sdma or device_urma")
    for key, expected in (("SGLANG_MOONCAKE_TRANSFER_ENGINE", "te"), ("ASCEND_NPU_PHY_ID", "-1")):
        if os.environ.get(key, expected) != expected:
            raise ValueError(f"NPU PD requires {key}={expected}")
        env[key] = expected
    for key in ("MC_FORCE_TCP", "MF_DATA_OP_TYPE", "SGLANG_MF_SPLIT_PROTOCOLS", "MOONCAKE_PROTOCOL"):
        if os.environ.get(key):
            raise ValueError(f"Unset {key} for the NPU PD MemFabric path")
    for key in ("SGLANG_HOST_IP", "MF_TRANSFER_TIMEOUT"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    path = env["MC_TENT_CONF"]
    if not os.path.isabs(path) or not os.path.isfile(path) or not os.access(path, os.R_OK):
        raise ValueError("NPU PD requires a readable absolute MC_TENT_CONF path")
    try:
        with open(path, encoding="utf-8") as f:
            conf = json.load(f)
        memfabric = conf["transports"]["memfabric"]["enable"]
        policies = [rule["transports"] for rule in conf["policy"] if rule["segment_type"] == "memory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Invalid MC_TENT_CONF for NPU PD") from exc
    if memfabric is not True or not policies or any(routes != ["memfabric"] for routes in policies):
        raise ValueError("MC_TENT_CONF must enable MemFabric and route memory exclusively over memfabric")
    return env


class SGLangPDReplica(SGLangReplica):
    """Replica that runs SGLang in prefill-decode disaggregated mode."""

    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: DictConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
    ):
        super().__init__(
            replica_rank,
            config,
            model_config,
            gpus_per_node,
            is_reward_model,
            is_teacher_model,
        )
        disagg = self.config.disaggregation
        assert disagg.enabled, "SGLangPDReplica requires rollout.disaggregation.enabled=True"

        if disagg.prefill_replicas != 1:
            raise NotImplementedError(f"prefill_replicas=1 only (got {disagg.prefill_replicas})")
        self._n_prefill = disagg.prefill_replicas
        self._n_decode = disagg.decode_replicas

        self._prefill_tp = self.config.tensor_model_parallel_size
        # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
        self._decode_tp = (
            disagg.decode_tensor_model_parallel_size
            if disagg.decode_tensor_model_parallel_size is not None
            else self._prefill_tp
        )

        pd_world_size = self._prefill_tp + self._n_decode * self._decode_tp
        if pd_world_size > gpus_per_node:
            raise NotImplementedError(
                f"PD replica needs {pd_world_size} GPUs but gpus_per_node={gpus_per_node}; "
                f"use more replicas to span nodes"
            )

        if self.config.data_parallel_size != 1:
            raise NotImplementedError(f"data_parallel_size=1 only (got {self.config.data_parallel_size})")
        self.world_size = pd_world_size
        self.gpus_per_replica_node = min(self.gpus_per_node, self.world_size)
        assert self.world_size % self.gpus_per_replica_node == 0
        self.nnodes = self.world_size // self.gpus_per_replica_node

        self._prefill_servers: list[ActorHandle] = []
        self._decode_servers: list[ActorHandle] = []
        self._prefill_server_address: Optional[str] = None
        self._decode_server_addresses: list[str] = []
        self._bootstrap_port: Optional[int] = None
        self._pd_lifecycle_lock = asyncio.Lock()
        self._pause_failed = False

    @staticmethod
    async def _set_group_paused(servers: list[ActorHandle], *, paused: bool) -> None:
        async def change(server):
            # Submit inside a task so even a synchronous Ray error cannot skip other peers.
            rpc = server.abort_all_requests if paused else server.resume_generation
            await rpc.remote()

        group = asyncio.gather(*(change(server) for server in servers), return_exceptions=True)
        # Cancellation must not let another transition race outstanding remote calls.
        cancelled = None
        while not group.done():
            try:
                await asyncio.shield(group)
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled is not None:
            raise cancelled
        for result in group.result():
            if isinstance(result, BaseException):
                raise result

    async def abort_all_requests(self, reject_request: bool = False):
        """Stop prefill before pausing the independent decode engines."""
        if reject_request:
            logger.warning("SGLang PD ignores reject_request=True. New requests wait until generation resumes.")
        async with self._pd_lifecycle_lock:
            self._pause_failed = True
            await self._set_group_paused(self._prefill_servers, paused=True)
            await self._set_group_paused(self._decode_servers, paused=True)
            self._pause_failed = False

    async def resume_generation(self):
        """Only reopen prefill once every configured decoder has resumed."""
        async with self._pd_lifecycle_lock:
            if not self._prefill_servers and not self._decode_servers:
                return
            if self._pause_failed:
                raise RuntimeError("SGLang PD pause did not complete. Retry abort_all_requests before resuming.")
            if len(self._prefill_servers) != self._n_prefill or len(self._decode_servers) != self._n_decode:
                raise RuntimeError("Cannot resume an incomplete SGLang PD replica")
            await self._set_group_paused(self._decode_servers, paused=False)
            await self._set_group_paused(self._prefill_servers, paused=False)

    async def launch_servers(self):
        assert len(self.workers) == self.world_size
        npu = visible_devices_keyword == "ASCEND_RT_VISIBLE_DEVICES"
        opt_in = (self.config.custom or {}).get("qwen4_npu_pd") is True
        switch_interval = (self.config.custom or {}).get("qwen4_pd_switch_interval", 0)
        if type(switch_interval) is not int or switch_interval < 0 or (switch_interval and not opt_in):
            raise ValueError("qwen4_pd_switch_interval requires Qwen4 NPU PD and a nonnegative integer")
        npu_env = None
        if npu or is_torch_npu_available(check_device=False) or opt_in:
            if not (npu and opt_in):
                raise NotImplementedError("Experimental NPU PD requires Ascend and rollout.custom.qwen4_npu_pd=True")
            npu_env = _memfabric_env()
            self._validate_npu_config()
            worker_infos = await asyncio.gather(
                *(worker.__ray_call__.remote(_npu_worker_info, rank) for rank, worker in enumerate(self.workers))
            )
            prefill_devs = _npu_server_devices(worker_infos)
        else:
            worker_infos = await asyncio.gather(
                *[
                    worker.__ray_call__.remote(
                        lambda self: (
                            ray.get_runtime_context().get_node_id(),
                            os.environ[visible_devices_keyword],
                            ray.util.get_node_ip_address().strip("[]"),
                        )
                    )
                    for worker in self.workers
                ]
            )
            prefill_devs = self._collect_cuda_devices(worker_infos[: self._prefill_tp])

        prefill_end = self._prefill_tp
        prefill_workers = self.workers[0:prefill_end]
        prefill_node_id = worker_infos[0][0]

        bootstrap_port = self.config.disaggregation.bootstrap_port
        reservation_id = uuid.uuid4().hex
        if switch_interval and bootstrap_port is None:
            from verl.workers.rollout.pd_ports import reserve_pd_ports

            ports, _ = await prefill_workers[0].__ray_call__.remote(
                reserve_pd_ports, reservation_id, worker_infos[0][2], False, [1] * (1 + self._n_decode), []
            )
            bootstrap_port = ports[0]
        elif switch_interval:
            ports = list(range(bootstrap_port, bootstrap_port + 1 + self._n_decode))
            if not 0 < bootstrap_port or ports[-1] > 65535:
                raise ValueError("Insufficient bootstrap ports for switchable PD actors")
        elif bootstrap_port is None:
            # The bootstrap server listens on the prefill node. Its worker holds the port
            # there until the engines have started, so no other process can take it first.
            bootstrap_port = await prefill_workers[0].__ray_call__.remote(
                reserve_bootstrap_port, reservation_id, worker_infos[0][2]
            )
        self._bootstrap_port = bootstrap_port

        try:
            [prefill_server] = await self._launch_one(
                role="prefill",
                workers=prefill_workers,
                node_id=prefill_node_id,
                cuda_visible_devices=prefill_devs,
                bootstrap_port=self._bootstrap_port,
                tp=self._prefill_tp,
                actor_name=f"sglang_server_{self.replica_rank}_0",
                npu_env=npu_env,
            )
            self._prefill_servers = [prefill_server]

            prefill_address, prefill_port = await prefill_server.get_server_address.remote()

            def _fmt(addr, port):
                return f"[{addr}]:{port}" if is_valid_ipv6_address(addr) else f"{addr}:{port}"

            self._prefill_server_address = _fmt(prefill_address, prefill_port)

            self._decode_servers = []
            self._decode_server_addresses = []
            for i in range(self._n_decode):
                start = self._prefill_tp + i * self._decode_tp
                end = start + self._decode_tp
                workers_i = self.workers[start:end]
                node_id_i = worker_infos[start][0]
                devs_i = prefill_devs if npu else self._collect_cuda_devices(worker_infos[start:end])

                [decode_server] = await self._launch_one(
                    role="decode",
                    workers=workers_i,
                    node_id=node_id_i,
                    cuda_visible_devices=devs_i,
                    bootstrap_port=ports[1 + i] if switch_interval else self._bootstrap_port,
                    tp=self._decode_tp,
                    device_offset=start,
                    actor_name=f"sglang_server_decode_{self.replica_rank}_{i}",
                    npu_env=npu_env,
                )
                self._decode_servers.append(decode_server)

                d_addr, d_port = await decode_server.get_server_address.remote()
                self._decode_server_addresses.append(_fmt(d_addr, d_port))

            self._server_address = self._prefill_server_address
            self._server_handle = prefill_server

            if switch_interval:
                await prefill_server.set_pd_peer.remote(list(self._decode_servers), prefill_address, ports)
            else:
                await prefill_server.set_pd_peer.remote(list(self._decode_servers), prefill_address)
        except BaseException:
            # The launch error is on its way out. The reservation is still given back, so that
            # a retry can bind the port, but a release that fails on its own (its worker may be
            # the reason the launch failed) must not take the launch error's place.
            await self._release_bootstrap_port(prefill_workers[0], reservation_id, raise_on_failure=False)
            raise
        await self._release_bootstrap_port(prefill_workers[0], reservation_id, raise_on_failure=True)

        logger.info(
            f"SGLangPDReplica rank={self.replica_rank} launched: "
            f"prefill={self._prefill_server_address}, "
            f"decodes=[{', '.join(self._decode_server_addresses)}], "
            f"bootstrap_port={self._bootstrap_port}"
        )

    async def _release_bootstrap_port(self, worker, reservation_id: str, *, raise_on_failure: bool) -> None:
        """Give the bootstrap port back that ``launch_servers`` reserved on ``worker``.

        Args:
            worker: The prefill worker that holds the reservation.
            reservation_id: Id of the reservation to release.
            raise_on_failure: Set after a launch that succeeded: the reservation has to be
                gone then, or the port stays taken for every later launch of the replica.
                Cleared while a launch error is on its way out.
        """
        if self.config.disaggregation.bootstrap_port is not None:
            return
        try:
            await worker.__ray_call__.remote(release_pd_ports, reservation_id)
        except Exception:
            if raise_on_failure:
                raise
            logger.warning(
                f"SGLangPDReplica rank={self.replica_rank}: failed to release the bootstrap port "
                f"reservation {reservation_id}:",
                exc_info=True,
            )

    @staticmethod
    def _collect_cuda_devices(worker_infos) -> str:
        devs = set()
        for worker_info in worker_infos:
            for d in worker_info[1].split(","):
                if d.strip():
                    devs.add(int(d))
        return ",".join(str(d) for d in sorted(devs))

    def _validate_npu_config(self):
        from verl.utils.misc.config import omega_conf_to_dataclass
        from verl.workers.config import HFModelConfig
        from verl.workers.rollout.sglang.utils.sglang_utils import lora_rank_of

        cfg = self.config
        pd = cfg.disaggregation
        allowed = {(1, 4, 1, 4)}
        if (cfg.custom or {}).get("qwen4_pd_switch_interval", 0):
            # All actors keep their physical TP group and local IPC destination.
            # The ingress slot stays fixed while the active roles change.
            allowed.add((1, 2, 3, 2))
            if pd.prefill_engine_kwargs != pd.decode_engine_kwargs or (
                pd.prefill_gpu_memory_utilization != pd.decode_gpu_memory_utilization
            ):
                raise ValueError("Switchable NPU PD requires symmetric engine settings")
        if (
            self.rollout_mode.value != "hybrid"
            or self.replica_rank != 0
            or self.gpus_per_node != 8
            or (self._n_prefill, self._prefill_tp, self._n_decode, self._decode_tp) not in allowed
            or cfg.data_parallel_size != 1
            or cfg.pipeline_model_parallel_size != 1
        ):
            raise ValueError("NPU PD requires one 8-device hybrid replica, 1P TP4 + 1D TP4 or switchable 1P3D TP2, PP=DP=1")
        if pd.transfer_backend != "mooncake":
            raise ValueError("NPU PD requires the Mooncake transfer backend")
        # LLMServerManager passes the raw model DictConfig. Resolve it as SGLangHttpServer does.
        model = omega_conf_to_dataclass(self.model_config, dataclass_type=HFModelConfig)
        hf = model.hf_config
        text = getattr(hf, "text_config", None)
        dimensions = ("hidden_size", "num_hidden_layers", "num_experts", "num_experts_per_tok")
        shape = tuple(getattr(text, name, None) for name in dimensions)
        if getattr(hf, "model_type", None) != "qwen4_moe" or shape != (2048, 40, 256, 8):
            raise ValueError("NPU PD requires Qwen4-35B-A3B")
        if (
            cfg.dtype != "bfloat16"
            or cfg.load_format != "auto"
            or cfg.quantization.enabled
            or any(
                getattr(config, key, None) is not None
                for config in (hf, text)
                for key in ("quantization_config", "compression_config")
            )
            or lora_rank_of(model)
            or model.lora_adapter_path
            or any(mtp and mtp.enable for mtp in (cfg.mtp, model.mtp))
        ):
            raise ValueError(
                "NPU PD requires a full BF16 checkpoint with load_format=auto and no quantization/LoRA/MTP"
            )
        # SGLang merges engine_kwargs last. Reject conflicting overrides for both roles before starting either.
        protected = {
            "model_path",
            "dtype",
            "load_format",
            "json_model_override_args",
            "custom_weight_loader",
            "base_gpu_id",
            "gpu_id_step",
            "tp_size",
            "dp_size",
            "pp_size",
            "ep_size",
            "nnodes",
            "node_rank",
            "dist_init_addr",
            "enable_lora",
            "kv_cache_dtype",
            "mem_fraction_static",
            "disaggregation_mode",
            "enable_pd_role_switch",
            "disaggregation_transfer_backend",
            "disaggregation_bootstrap_port",
            "disaggregation_ib_device",
        }
        for options in (cfg.engine_kwargs.get("sglang") or {}, pd.prefill_engine_kwargs, pd.decode_engine_kwargs):
            for key in options:
                if key in protected or key.startswith(("quantization", "lora_", "speculative_")):
                    raise ValueError(f"NPU PD does not allow overriding {key}")
            if options.get("device", "npu") != "npu" or options.get("attention_backend", "ascend") != "ascend":
                raise ValueError("NPU PD requires device=npu and attention_backend=ascend")

    async def _launch_one(
        self,
        role: str,
        workers: list[ActorHandle],
        node_id: str,
        cuda_visible_devices: str,
        bootstrap_port: int,
        tp: int,
        actor_name: str,
        npu_env: Optional[dict[str, str]] = None,
        device_offset: int = 0,
    ) -> list[ActorHandle]:
        base_gpu_id = 0
        if npu_env is not None:
            base_gpu_id = device_offset
            env = {
                **self._get_server_env_vars([node_id]),
                **npu_env,
                visible_devices_keyword: cuda_visible_devices,
            }
            from verl.workers.rollout.sglang.utils.pd_switch import configure_pd_decode_graph, configure_pdt_reuse

            configure_pdt_reuse(self.config.custom, env, role=role, device_offset=device_offset, tp=tp)
            pd = self.config.disaggregation
            utilization = getattr(pd, f"{role}_gpu_memory_utilization")
            engine_kwargs = dict(self.config.engine_kwargs)
            engine_kwargs["sglang"] = {
                **(engine_kwargs.get("sglang") or {}),
                **getattr(pd, f"{role}_engine_kwargs"),
                "device": "npu",
                "attention_backend": "ascend",
            }
            custom = self.config.custom or {}
            if custom.get("qwen4_pd_switch_interval", 0):
                engine_kwargs["sglang"]["enable_pd_role_switch"] = True
                if not custom.get("qwen4_pd_decode_graph", False):
                    engine_kwargs["sglang"].update(disable_prefill_cuda_graph=True, disable_decode_cuda_graph=True)
            if custom.get("qwen4_pd_decode_graph", False):
                configure_pd_decode_graph(
                    custom, env, engine_kwargs["sglang"], enforce_eager=self.config.enforce_eager, tp=tp
                )
            pool_config = _dc_replace(
                self.config,
                tensor_model_parallel_size=tp,
                gpu_memory_utilization=utilization if utilization is not None else self.config.gpu_memory_utilization,
                engine_kwargs=engine_kwargs,
            )
        else:
            env = {f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}": "1"}
            if os.environ.get(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}", None):
                base_gpu_id = (0 + self.replica_rank * self.world_size) % self.gpus_per_node
            pool_config = _dc_replace(self.config, tensor_model_parallel_size=tp)

        server = self.server_class.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_id, soft=False
            ),
            runtime_env={"env_vars": env},
            name=actor_name,
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(
            config=pool_config,
            model_config=self.model_config,
            rollout_mode=self.rollout_mode,
            workers=workers,
            replica_rank=self.replica_rank,
            node_rank=0,
            nnodes=1,
            cuda_visible_devices=cuda_visible_devices,
            base_gpu_id=base_gpu_id,
            disaggregation_role=role,
            disaggregation_bootstrap_port=bootstrap_port,
        )
        # The replica owns the server from the moment its actor exists, so that the
        # caller can also find and destroy it when the launch below fails.
        self.servers.append(server)
        await server.launch_server.remote(master_address=None, master_port=None)
        return [server]
