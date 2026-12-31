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

"""Synchronous rollout routing with stable actor identities across SGLang role changes."""

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path


def configure_pd_hccl(custom, env):
    """Only the dedicated PD server actor and its future TP children should inherit this change."""
    if custom and custom.get("qwen4_npu_pd") is True and custom.get("qwen4_rollout_hccl_default") is True:
        # The trainer may set AIV globally. Omitting the key in Ray's runtime_env
        # still inherits it, so remove it in the actor before spawning TP workers.
        env.pop("HCCL_OP_EXPANSION_MODE", None)


def configure_pd_decode_graph(custom, env, options, *, enforce_eager, tp):
    """Opt in on both initial roles. Prefill otherwise disables decode capture at startup."""
    if not custom or not custom.get("qwen4_pd_decode_graph", False):
        return
    if (
        custom["qwen4_pd_decode_graph"] is not True
        or custom.get("qwen4_npu_pd") is not True
        or custom.get("qwen4_pdt_mode") != "cycle"
        or not custom.get("qwen4_pd_switch_interval")
        or tp != 2
        or enforce_eager
    ):
        raise ValueError("Qwen4 PD Decode Graph requires a switchable TP2 NPU cycle with enforce_eager=False")
    graph = {
        "disable_prefill_cuda_graph": True,
        "disable_decode_cuda_graph": False,
        "cuda_graph_backend_decode": "full",
        "cuda_graph_max_bs_decode": 8,
        "prefill_max_requests": 1,
    }
    for key, value in options.items():
        if key in graph and value == graph[key]:
            continue
        if "cuda_graph" in key or key == "prefill_max_requests":
            raise ValueError(f"Conflicting Qwen4 Decode Graph override: {key}")
    env["SGLANG_NPU_QSA_BATCH_INVARIANT"] = "1"
    options.update(graph)


def configure_pdt_reuse(custom, env, *, role, device_offset, tp):
    """Set the SGLang flag only in the Ray actor for the moving TP2 slot."""
    if not custom or custom.get("qwen4_pdt_reuse_mooncake") is not True:
        return
    if (
        custom.get("qwen4_npu_pd") is not True
        or custom.get("qwen4_pdt_mode") != "cycle"
        or not custom.get("qwen4_pd_switch_interval")
        or tp != 2
        or device_offset not in (0, 2, 4, 6)
        or role != ("prefill" if device_offset == 0 else "decode")
    ):
        raise ValueError("Mooncake registration reuse requires the Qwen4 NPU 1P3D TP2 cycle")
    # PDRouteTable only moves the last decode slot. Explicit zeroes also
    # guard the fixed actors against an inherited environment override.
    env["SGLANG_PD_MOONCAKE_REUSE"] = "1" if device_offset == 6 else "0"


class PDRouteTable:
    """Keep actor/IPC slots fixed. Publish the next roles only after every affected engine has switched."""

    def __init__(self, ports, interval, *, pdt_mode=None):
        # One synchronous, single-turn batch. The control uses the same drain points.
        if pdt_mode is not None and (len(ports) != 4 or pdt_mode not in ("cycle", "static")):
            raise ValueError("PDT requires four slots and cycle or static mode")
        if type(interval) is not int or interval < 1:
            raise ValueError("PD switch interval must be a positive integer")
        if len(ports) < 2 or len(set(ports)) != len(ports) or not all(0 < p < 65536 for p in ports):
            raise ValueError("Each switchable server needs its own bootstrap port")
        self.ports = tuple(ports)
        self.interval = interval
        self.roles = ("prefill",) + ("decode",) * (len(ports) - 1)
        self.step = None
        self.failed = False
        self.active = 0
        self.sequence = 0
        self._lock = asyncio.Lock()
        self.pdt_mode = pdt_mode
        self.phase = 0
        self.issued = 0
        self.training = False
        self._drained = asyncio.Event()
        self._drained.set()

    def _layout(self, step):
        base = ("prefill",) + ("decode",) * (len(self.ports) - 1)
        if not (step // self.interval) % 2:
            return base
        if len(base) == 2:
            return ("decode", "prefill")
        return (*base[:-1], "prefill")

    async def enter_train(self):
        """Close admission before the local engines return their memory to the trainer."""
        async with self._lock:
            if not self.pdt_mode or self.step is None:  # initial sleep before loading the checkpoint
                return
            if self.failed or self.training or self.active or self.issued != 32 or self.phase != 2:
                raise RuntimeError("Cannot enter Train with incomplete or outstanding PDT requests")
            self.training = True

    async def _advance(self, step, switch, phase=0):
        if type(step) is not int or step < 0 or (self.step is not None and step < self.step):
            raise RuntimeError(f"Invalid PD weight version {step}, previous={self.step}")
        if self.active:
            raise RuntimeError("Outstanding PD requests at a synchronous weight boundary")
        desired = self._layout(step)
        if self.pdt_mode:
            # An intra-step role change never advances the policy version.
            desired = self._layout(self.interval if self.pdt_mode == "cycle" and phase == 1 else 0)
        # Check every peer's weight version, including engines that keep their role.
        # Once a commit RPC is in flight an exception may leave a partial change.
        # Never route to this replica again if we cannot establish its actual state.
        prepare_end_ns = None
        try:
            for prepare in (True, False):
                for slot, (old, new) in enumerate(zip(self.roles, desired, strict=True)):
                    if prepare or old != new:
                        await switch(slot, old, new, step, prepare)
                if prepare and self.pdt_mode and phase:
                    prepare_end_ns = time.perf_counter_ns()
        except BaseException:
            self.failed = True
            raise
        self.roles = desired
        self.step = step
        self.phase = phase
        self.sequence = 0
        return prepare_end_ns

    async def _admit_pdt(self, step, switch):
        if step is None or self.step != step:
            expected = 0 if self.step is None else self.step + 1
            if step != expected or (self.step is not None and not self.training):
                raise RuntimeError("PDT requires a completed training handoff and the next weight version")
            await self._advance(step, switch)
            self.training = False
            self.issued = 0
        if self.training or self.issued >= 32:
            raise RuntimeError("PDT admission closed for this weight version")
        if self.issued in (8, 24):
            # Hold the admission lock while old requests drain. Their finally
            # blocks never acquire it. No later request can overtake the boundary.
            start = time.perf_counter_ns()
            await self._drained.wait()
            if self.failed:
                raise RuntimeError("PDT generation failed while draining")
            drained = time.perf_counter_ns()
            old = self.roles[-1]
            prepare_end_ns = await self._advance(step, switch, self.phase + 1)
            elapsed = time.perf_counter_ns() - drained
            print(
                f"UA_QWEN4_TRACE event=pdt_switch version={step} phase={self.phase} slot=3 "
                f"old={old} new={self.roles[-1]} drain_ns={drained - start} switch_ns={elapsed} "
                f"start_ns={drained} prepare_end_ns={prepare_end_ns}",
                flush=True,
            )
        self.issued += 1
        self._drained.clear()

    @asynccontextmanager
    async def pair(self, step, switch):
        async with self._lock:
            if self.failed:
                raise RuntimeError("PD role switch failed. Restart the replica before dispatch.")
            if self.pdt_mode:
                await self._admit_pdt(step, switch)
            elif step is None or self.step != step:
                await self._advance(step, switch)
            ps = [i for i, role in enumerate(self.roles) if role == "prefill"]
            ds = [i for i, role in enumerate(self.roles) if role == "decode"]
            p, d = ps[(self.sequence // len(ds)) % len(ps)], ds[self.sequence % len(ds)]
            self.sequence += 1
            self.active += 1
        try:
            yield p, d, self.ports[p]
        except BaseException:
            if self.pdt_mode:
                self.failed = True
            raise
        finally:
            self.active -= 1
            if self.pdt_mode and self.active == 0:
                self._drained.set()


def pdt_snapshot_step(custom):
    """An omitted snapshot is a no-op. Reject half-configured or ambiguous exports."""
    if "qwen4_pdt_snapshot_step" not in custom and "qwen4_pdt_snapshot_dir" not in custom:
        return None
    step = custom.get("qwen4_pdt_snapshot_step")
    root = custom.get("qwen4_pdt_snapshot_dir")
    if type(step) is not int or step < 1 or not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("PDT snapshots require a positive integer step and an absolute directory")
    return step


async def export_pdt_snapshot(server, step: int, slot: int):
    """Export the two physical TP2 groups after the synchronous update has committed."""
    from sglang.srt.managers.io_struct import RpcReqInput

    config = server.config
    custom = config.custom or {}
    if (
        custom.get("qwen4_pdt_mode") not in ("cycle", "static")
        or config.tensor_model_parallel_size != 2
        or config.data_parallel_size != 1
        or config.pipeline_model_parallel_size != 1
        or server.replica_rank != 0
        or server.node_rank != 0
        or type(slot) is not int
        or slot not in (0, 1)
        or server.base_gpu_id != 2 * slot
    ):
        raise ValueError("Expected PDT TP2 physical slot 0 or 1")
    if type(step) is not int or step != pdt_snapshot_step(custom) or step != server.global_steps:
        raise RuntimeError(f"PDT snapshot version mismatch for slot {slot}")
    root = Path(custom["qwen4_pdt_snapshot_dir"])
    if not root.is_dir():
        raise ValueError("PDT snapshot directory does not exist")
    destination = root / ("tp2_a", "tp2_b")[slot]
    destination.mkdir(mode=0o700)
    request = RpcReqInput(
        method="qwen4_tp_snapshot",
        parameters={"action": "export", "path": str(destination), "version": str(server.global_steps)},
    )
    start = time.perf_counter_ns()
    result = await server.tokenizer_manager.collective_rpc(request)
    if not result.success:
        raise RuntimeError(f"PDT snapshot failed on slot {slot}: {result.message}")
    if server.global_steps != step:
        raise RuntimeError(f"PDT version changed during snapshot on slot {slot}")
    print(
        f"UA_QWEN4_TRACE event=pdt_snapshot version={step} slot={slot} elapsed_ns={time.perf_counter_ns() - start}",
        flush=True,
    )
