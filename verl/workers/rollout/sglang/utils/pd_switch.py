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
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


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

    async def _advance(self, step, switch, phase=0, *, target=None):
        if type(step) is not int or step < 0 or (self.step is not None and step < self.step):
            raise RuntimeError(f"Invalid PD weight version {step}, previous={self.step}")
        if self.active:
            raise RuntimeError("Outstanding PD requests at a synchronous weight boundary")
        desired = self._layout(step)
        if target is not None:
            if self.pdt_mode != "cycle" or type(target) is not int or target not in (1, 2):
                raise ValueError("Expected a TP2 cycle target with one or two prefill slots")
            desired = self._layout(self.interval if target == 2 else 0)
        elif self.pdt_mode:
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
            p, d = self._acquire_pair()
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

    def _acquire_pair(self):
        ps = [i for i, role in enumerate(self.roles) if role == "prefill"]
        ds = [i for i, role in enumerate(self.roles) if role == "decode"]
        p, d = ps[(self.sequence // len(ds)) % len(ps)], ds[self.sequence % len(ds)]
        self.sequence += 1
        self.active += 1
        return p, d


class PolicyPDRouteTable(PDRouteTable):
    """Two-turn PDT with a tool between turns and one owner of the routing epoch.

    The policy observes request and tool events on the actor's asyncio loop. Only
    admission and layout commits take the lock. In particular a finishing model
    request must never wait behind an action that is draining that same request.
    """

    def __init__(self, ports, interval, *, arm, policy):
        super().__init__(ports, interval, pdt_mode="cycle")
        if arm not in ("fixed1", "fixed2", "backlog", "predict"):
            raise ValueError("Unexpected PDT policy")
        self.arm = arm
        self.policy = policy
        self.epoch = 0
        self.closed = False
        self._wake = asyncio.Event()
        self._watcher = None
        self._states = {}
        self._calls = {}
        self._inflight = {}
        self._latency_s = 0.0

    def _check(self, version):
        if self.failed:
            raise RuntimeError("PDT policy failed. Restart the replica before dispatch.")
        if type(version) is not int or version != self.step or self.closed or self.training:
            raise RuntimeError("PDT event outside the active weight version")

    async def _begin(self, version, switch):
        if type(version) is not int or version < 0 or self.failed:
            raise RuntimeError("Invalid PDT weight version or failed replica")
        async with self._lock:
            if self.failed:
                raise RuntimeError("PDT replica failed during weight publication")
            if self.step == version:
                return  # another coroutine committed this version during our wait
            expected = 0 if self.step is None else self.step + 1
            if version != expected or (self.step is not None and not self.training):
                raise RuntimeError("PDT requires a completed training handoff and the next weight version")
            await self._advance(version, switch, target=1)
            self.policy.begin(version)
            self.training = self.closed = False
            self._states.clear()
            self._calls.clear()
            self._last_change = None
            self.issued = self._decisions = 0

    def _decision(self):
        now = time.monotonic()
        drain = max((self._latency_s - (now - start) for start in self._inflight.values()), default=0.0)
        decision = self.policy.decide(
            version=self.step,
            epoch=self.epoch,
            prefills=self.roles.count("prefill"),
            now=now,
            last_change=self._last_change,
            drain_s=max(0.0, drain),
            phase=self.phase,
        )
        if decision["version"] != self.step or decision["epoch"] != self.epoch:
            return {"target": self.roles.count("prefill"), "reason": "stale_decision"}
        if type(decision["target"]) is not int or decision["target"] not in (1, 2):
            raise ValueError("Invalid PDT policy target")
        return decision

    async def _schedule(self, switch, *, restore=False):
        """Called with the admission lock. Recheck the workload after any drain."""
        self._check(self.step)
        current = self.roles.count("prefill")
        decision = {"target": 1, "reason": "train_restore"} if restore else self._decision()
        start = time.perf_counter_ns()
        drain_ns = 0
        if decision["target"] != current and self.active:
            await self._drained.wait()
            drain_ns = time.perf_counter_ns() - start
            self._check(self.step)
            decision = self._decision()
        target = decision["target"]
        self._decisions += 1
        print(
            f"UA_QWEN4_TRACE event=pdt_decision version={self.step} phase={self.phase} "
            f"decision_id={self._decisions} arm={self.arm} current={current} target={target} "
            f"backlog_target={decision.get('backlog_target', target)} "
            f"forecast_returns={decision.get('forecast_returns', 0)} net_s={decision.get('net_s', 0)} "
            f"reason={decision['reason']}",
            flush=True,
        )
        if target == current:
            return
        drained = time.perf_counter_ns()
        old = self.roles[-1]
        prepared = await self._advance(self.step, switch, self.phase + 1, target=target)
        self._check(self.step)
        self.epoch += 1
        self._last_change = time.monotonic()
        print(
            f"UA_QWEN4_TRACE event=pdt_switch version={self.step} phase={self.phase} slot=3 "
            f"old={old} new={self.roles[-1]} drain_ns={drain_ns} "
            f"switch_ns={time.perf_counter_ns() - drained} start_ns={drained} prepare_end_ns={prepared}",
            flush=True,
        )

    async def _watch_tools(self, version, switch):
        """Allow an idle decode slot to switch while a tool is still executing."""
        try:
            while not self.failed and version == self.step and not self.closed:
                self._wake.clear()
                async with self._lock:
                    if version != self.step or self.closed or not self.policy.snapshot()["pending"]:
                        return
                    await self._schedule(switch)
                # Re-evaluate survival estimates and dwell limits without waiting for another prompt.
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=0.2)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            self.failed = True
            raise
        except Exception:
            self.failed = True
            logger.exception("PDT tool prediction failed at version %s", version)

    async def event(self, event, switch):
        """Consume a tool event or verify the batch after the producer's queue writes."""
        try:
            version = event["version"]
            self._check(version)
            kind = event["kind"]
            if kind == "batch_close":
                async with self._lock:
                    self._check(version)
                    return await self._close(event["trajectory_ids"], switch)
            tid, call = event["trajectory_id"], event["request_id"]
            if kind not in ("tool_start", "tool_end", "tool_cancel"):
                raise ValueError("Expected a successful tool call between PDT turns")
            if kind == "tool_start":
                if self._states.get(tid) != "tool_ready" or call in self._calls:
                    raise RuntimeError("Unexpected or duplicate PDT tool start")
                self._calls[call] = tid
                self._states[tid] = "tool_active"
            else:
                if self._states.get(tid) != "tool_active" or self._calls.get(call) != tid:
                    raise RuntimeError("Unexpected or mismatched PDT tool end")
                self._states[tid] = "returned"
            if not self.policy.event(event):
                raise RuntimeError("PDT tool event was not accepted")
            if kind == "tool_cancel":
                raise RuntimeError("PDT tool cancelled, batch is incomplete")
            # Never delay the start of the actual tool behind a drain or switch RPC.
            if self.arm == "predict":
                self._wake.set()
                if kind == "tool_start" and (self._watcher is None or self._watcher.done()):
                    self._watcher = asyncio.create_task(self._watch_tools(version, switch))
            return True
        except BaseException:
            self.failed = True
            raise

    async def _close(self, ids, switch):
        snapshot = self.policy.snapshot()
        if (
            not isinstance(ids, list)
            or len(ids) != 32
            or len(set(ids)) != 32
            or set(ids) != self._states.keys()
            or set(self._states.values()) != {"done"}
            or self.active
            or self.issued != 64
            or snapshot["ready"]
            or snapshot["active"]
            or snapshot["pending"]
            or snapshot["finished"] != self.issued
            or snapshot["tools_started"] != 32
            or snapshot["tools_ended"] != 32
            or snapshot["tools_cancelled"]
        ):
            raise RuntimeError("Incomplete or mismatched PDT batch")
        # All four actors must still be awake here. Their subsequent sleep RPCs run concurrently.
        if self.roles[-1] != "decode":
            await self._schedule(switch, restore=True)
        self.closed = True
        self._wake.set()
        summary = dict(
            version=self.step, arm=self.arm, requests=self.issued, trajectories=len(ids),
            tools=snapshot["tools_ended"], switches=self.phase, epoch=self.epoch,
        )
        print("UA_QWEN4_TRACE event=pdt_closed " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
        return summary

    async def enter_train(self):
        async with self._lock:
            if self.step is None and not self.failed:
                return
            if self.failed or self.training or not self.closed or self.active or self.roles[-1] != "decode":
                raise RuntimeError("Cannot enter Train with an unconfirmed PDT batch")
            self.training = True

    @asynccontextmanager
    async def pair(self, step, switch, *, request, prompt_tokens, budget):
        try:
            if (
                not isinstance(request, dict)
                or type(step) is not int
                or type(request.get("version")) is not int
                or request["version"] != step
            ):
                raise RuntimeError("PDT request has the wrong weight version")
            if step != self.step:
                await self._begin(step, switch)
            self._check(step)
            tid, turn = request["trajectory_id"], request["turn_id"]
            if (
                not isinstance(tid, str)
                or not tid
                or type(turn) is not int
                or turn not in (0, 1)
                or request["last_turn"] is not (turn == 1)
                or self._states.get(tid) != (None if turn == 0 else "returned")
                or (turn == 0 and len(self._states) >= 32)
            ):
                raise RuntimeError("Invalid, duplicate or out-of-order PDT turn")
            self._states[tid] = "queued"
            key = f"{tid}/{turn}"
            model = dict(version=step, trajectory_id=tid, request_id=key, turn_id=turn)
            self.policy.event(dict(model, kind="ready", prompt_tokens=prompt_tokens, budget=budget))
            await asyncio.sleep(0)  # let concurrently ready requests contribute to the queue snapshot
            async with self._lock:
                self._check(step)
                await self._schedule(switch)
                self.policy.event(dict(model, kind="start"))
                self._inflight[key] = time.monotonic()
                self.issued += 1
                self._drained.clear()
                p, d = self._acquire_pair()
            try:
                yield p, d, self.ports[p]
                self.policy.event(dict(model, kind="finish", completion_tokens=request["completion_tokens"]))
                self._states[tid] = "done" if turn else "tool_ready"
            finally:
                duration = time.monotonic() - self._inflight.pop(key)
                self._latency_s = 0.8 * self._latency_s + 0.2 * duration if self._latency_s else duration
                self.active -= 1
                if self.active == 0:
                    self._drained.set()
                    self._wake.set()
        except BaseException:
            self.failed = True
            raise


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
