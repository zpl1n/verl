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
"""Switching and routing use the actual PDRouteTable without allocating devices or importing Ray."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

source = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/utils/pd_switch.py"
spec = importlib.util.spec_from_file_location("switch_under_test", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PDRouteTable = module.PDRouteTable


def test_decode_graph_requires_compatible_cycle():
    env, options = {}, {}
    custom = dict(qwen4_npu_pd=True, qwen4_pdt_mode="cycle", qwen4_pd_switch_interval=1)
    module.configure_pd_decode_graph(custom, env, options, enforce_eager=True, tp=2)
    assert env == options == {}
    custom["qwen4_pd_decode_graph"] = True
    for tp, eager in [(4, False), (2, True)]:
        with pytest.raises(ValueError, match="switchable TP2"):
            module.configure_pd_decode_graph(custom, env, options, enforce_eager=eager, tp=tp)
    for bad in ({"disable_cuda_graph": True}, {"cuda_graph_backend_decode": "disabled"}):
        with pytest.raises(ValueError, match="Conflicting"):
            module.configure_pd_decode_graph(custom, env, bad, enforce_eager=False, tp=2)
    assert env == options == {}
    module.configure_pd_decode_graph(custom, env, options, enforce_eager=False, tp=2)
    assert env["SGLANG_NPU_QSA_BATCH_INVARIANT"] == "1"
    assert options["cuda_graph_backend_decode"] == "full"
    assert options["disable_prefill_cuda_graph"] and not options["disable_decode_cuda_graph"]
    assert options["prefill_max_requests"] == 1


def test_only_moving_slot_inherits_mooncake_reuse():
    custom = dict(qwen4_npu_pd=True, qwen4_pdt_mode="cycle", qwen4_pd_switch_interval=1)
    key = "SGLANG_PD_MOONCAKE_REUSE"
    unchanged = {}
    module.configure_pdt_reuse(custom, unchanged, role="decode", device_offset=6, tp=2)
    assert unchanged == {}
    custom["qwen4_pdt_reuse_mooncake"] = True
    for offset in (0, 2, 4, 6):
        actor = {key: "1"}
        role = "decode" if offset else "prefill"
        module.configure_pdt_reuse(custom, actor, role=role, device_offset=offset, tp=2)
        assert actor == {key: "1" if offset == 6 else "0"}
    for opts in (dict(qwen4_pdt_mode="static"), dict(qwen4_npu_pd=False), dict(qwen4_pd_switch_interval=0)):
        with pytest.raises(ValueError, match="TP2 cycle"):
            module.configure_pdt_reuse({**custom, **opts}, {}, role="decode", device_offset=6, tp=2)
    with pytest.raises(ValueError, match="TP2 cycle"):
        module.configure_pdt_reuse(custom, {}, role="decode", device_offset=4, tp=4)


@pytest.mark.parametrize(
    "custom",
    [
        None,
        {},
        {"qwen4_npu_pd": True},
        {"qwen4_rollout_hccl_default": True},
        {"qwen4_npu_pd": True, "qwen4_rollout_hccl_default": "False"},
    ],
)
def test_keep_inherited_hccl(custom):
    env = {"HCCL_OP_EXPANSION_MODE": "AIV"}
    module.configure_pd_hccl(custom, env)
    assert env == {"HCCL_OP_EXPANSION_MODE": "AIV"}


def test_pd_hccl_default_only_clears_actor_override():
    trainer = {"HCCL_OP_EXPANSION_MODE": "AIV", "HCCL_NPU_SOCKET_PORT_RANGE": "auto"}
    actor = trainer.copy()
    custom = {"qwen4_npu_pd": True, "qwen4_rollout_hccl_default": True}
    for _ in range(2):
        module.configure_pd_hccl(custom, actor)
        assert actor == {"HCCL_NPU_SOCKET_PORT_RANGE": "auto"}
    assert trainer["HCCL_OP_EXPANSION_MODE"] == "AIV"


@pytest.mark.parametrize("ports,interval", [([1], 1), ([1, 1], 1), ([1, 65536], 1), ([1, 2], 0)])
def test_invalid_layout(ports, interval):
    with pytest.raises(ValueError):
        PDRouteTable(ports, interval)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [2, 3, 4])
async def test_versioned_round_trip(size):
    ports = list(range(9000, 9000 + size))
    routes = PDRouteTable(ports, 2)
    roles = list(routes.roles)
    commits, checks = [], []

    async def switch(i, old, new, step, prepare):
        assert roles[i] == old
        if prepare:
            checks.append((step, i))
        else:
            assert all((step, j) in checks for j in range(size))
            roles[i] = new
            commits.append((step, i))

    async def request(step):
        async with routes.pair(step, switch) as (p, d, port):
            await asyncio.sleep(0)
            assert roles[p] == "prefill" and roles[d] == "decode" and port == ports[p]
            return p, d

    for step in range(5):
        pairs = await asyncio.gather(*(request(step) for _ in range(12)))
        assert set(pairs) == {(p, d) for p in range(size) for d in range(size)
                              if roles[p] == "prefill" and roles[d] == "decode"}
        assert tuple(roles) == routes.roles
    assert commits == ([(2, 0), (2, 1), (4, 0), (4, 1)] if size == 2 else [(2, size - 1), (4, size - 1)])
    assert len(checks) == 5 * size
    with pytest.raises(RuntimeError, match="Invalid PD weight"):
        await request(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("prepare,error", [(True, ValueError), (False, RuntimeError), (False, asyncio.CancelledError)])
async def test_partial_transition_blocks_further_dispatch(prepare, error):
    routes = PDRouteTable([8080, 8081], 1)

    async def change(i, old, new, step, preflight):
        if i == 1 and preflight == prepare:
            raise error()

    with pytest.raises(error):
        async with routes.pair(1, change):
            pytest.fail("dispatched during partial transition")
    assert routes.roles == ("prefill", "decode")
    with pytest.raises(RuntimeError, match="Restart"):
        async with routes.pair(1, change):
            pytest.fail("routed on a failed replica")


@pytest.mark.asyncio
async def test_no_switch_under_active_request():
    routes = PDRouteTable([9000, 9001], 1)
    switch = AsyncMock()
    async with routes.pair(0, switch):
        with pytest.raises(RuntimeError, match="Outstanding"):
            async with routes.pair(1, switch):
                pytest.fail("switched with a request in flight")
        assert switch.await_count == 2
    assert routes.active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cycle", "static"])
async def test_same_version_drain_train_and_resume(mode):
    table = PDRouteTable(range(8010, 8014), 1, pdt_mode=mode)
    commits = []
    trace = []

    async def switch(slot, old, new, version, prepare):
        assert table.active == 0
        if not prepare:
            commits.append((slot, old, new, version))

    async def request(version):
        async with table.pair(version, switch) as (p, d, port):
            trace.append((version, table.phase, p, d))
            await asyncio.sleep(0)
            assert trace[-1][:2] == (version, table.phase)
            assert port == 8010 + p

    for v in range(2):
        await asyncio.gather(*(request(v) for _ in range(32)))
        for phase, count in enumerate([8, 16, 8]):
            pairs = [(p, d) for version, w, p, d in trace if version == v and w == phase]
            moving = mode == "cycle" and phase == 1
            assert len(pairs) == count
            assert set(pairs) == ({(0, 1), (0, 2), (3, 1), (3, 2)} if moving else {(0, 1), (0, 2), (0, 3)})
        with pytest.raises(RuntimeError, match="handoff"):
            await request(v + 1)
        await table.enter_train()
        with pytest.raises(RuntimeError, match="closed"):
            await request(v)
    expected = [(3, "decode", "prefill", v) for v in (0, 1)]
    assert commits[::2] == (expected if mode == "cycle" else [])
    assert commits[1::2] == ([(3, "prefill", "decode", v) for v in (0, 1)] if mode == "cycle" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cycle", "static"])
async def test_pdt_switch_trace_boundaries(mode, monkeypatch, capsys):
    table = PDRouteTable(range(8010, 8014), 1, pdt_mode=mode)
    now = 100
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter_ns=lambda: now))

    async def switch(slot, old, new, version, prepare):
        nonlocal now
        now += 5 if prepare else 19

    for _ in range(9):
        async with table.pair(0, switch):
            pass

    # Four initial checks, then four prepares and (cycle only) one commit.
    role, elapsed = ("prefill", 39) if mode == "cycle" else ("decode", 20)
    assert capsys.readouterr().out.strip() == (
        "UA_QWEN4_TRACE event=pdt_switch version=0 phase=1 slot=3 "
        f"old=decode new={role} drain_ns=0 switch_ns={elapsed} start_ns=120 prepare_end_ns=140"
    )


@pytest.mark.asyncio
async def test_pdt_does_not_switch_under_failed_request():
    table = PDRouteTable(range(8010, 8014), 1, pdt_mode="cycle")
    switch = AsyncMock()

    async def request():
        async with table.pair(0, switch):
            pytest.fail("dispatched into an unverified phase")

    with pytest.raises(ValueError):
        async with table.pair(0, switch):
            for _ in range(7):
                async with table.pair(0, switch):
                    pass
            with pytest.raises(RuntimeError, match="incomplete"):
                await table.enter_train()
            pending = asyncio.create_task(request())
            await asyncio.sleep(0)
            assert not pending.done()
            raise ValueError("generation failed")
    with pytest.raises(RuntimeError, match="draining"):
        await asyncio.wait_for(pending, timeout=1)
    assert switch.await_count == 4
    assert table.active == 0 and table.failed


class _Policy:
    """Deterministic application policy with the same event and decision contract."""

    def __init__(self, target=1):
        self.target = target
        self.stale = False
        self.events = []
        self.checked = asyncio.Event()

    def begin(self, version):
        self.events.clear()

    def event(self, event):
        self.events.append(event)
        return True

    def snapshot(self):
        kinds = [event["kind"] for event in self.events]
        return dict(
            pending=kinds.count("tool_start") - kinds.count("tool_end"),
            finished=kinds.count("finish"),
            ready=kinds.count("ready") - kinds.count("start"),
            active=kinds.count("start") - kinds.count("finish"),
            tools_started=kinds.count("tool_start"),
            tools_ended=kinds.count("tool_end"),
            tools_cancelled=0,
        )

    def decide(self, *, version, epoch, **kwargs):
        self.checked.set()
        return dict(version=version, epoch=epoch - int(self.stale), target=self.target, reason="test")


def _metadata(tid, turn, version=0):
    return dict(trajectory_id=tid, version=version, turn_id=turn, last_turn=turn == 1, completion_tokens=2)


def _tool(tid, kind, version=0):
    event = dict(kind=kind, version=version, trajectory_id=tid, request_id=f"{tid}/call")
    if kind == "tool_start":
        event.update(tool="lookup", prefix_tokens=3)
    return event


def _pair(routes, switch, tid, turn=0, version=0):
    return routes.pair(version, switch, request=_metadata(tid, turn, version), prompt_tokens=12, budget=16)


@pytest.mark.asyncio
@pytest.mark.parametrize("arm,target", [("fixed1", 1), ("fixed2", 2)])
async def test_policy_batch_membership_and_training_handoff(arm, target):
    policy = _Policy(target)
    routes = module.PolicyPDRouteTable(range(8100, 8104), 1, arm=arm, policy=policy)
    commits = []

    async def switch(slot, old, new, version, prepare):
        assert routes.active == 0
        if not prepare:
            assert slot == 3
            commits.append((version, new))

    async def trajectory(tid, version):
        async with _pair(routes, switch, tid, version=version):
            await asyncio.sleep(0)
        await routes.event(_tool(tid, "tool_start", version), switch)
        await routes.event(_tool(tid, "tool_end", version), switch)
        async with _pair(routes, switch, tid, turn=1, version=version):
            assert routes.roles.count("prefill") == target
            await asyncio.sleep(0)

    await routes.enter_train()  # initial sleep
    for version in range(2):
        ids = [f"{version}-{i}" for i in range(32)]
        await asyncio.gather(*(trajectory(tid, version) for tid in ids))
        with pytest.raises(RuntimeError, match="unconfirmed"):
            await routes.enter_train()
        result = await routes.event(dict(kind="batch_close", version=version, trajectory_ids=ids), switch)
        assert result == dict(
            version=version, arm=arm, requests=64, trajectories=32, tools=32,
            switches=2 * (target - 1), epoch=2 * (version + 1) * (target - 1),
        )
        assert routes.roles[-1] == "decode"
        await routes.enter_train()
    assert commits == ([] if target == 1 else [(v, role) for v in range(2) for role in ("prefill", "decode")])


@pytest.mark.asyncio
async def test_policy_prediction_acts_during_tool_wait_without_next_request():
    policy = _Policy()
    routes = module.PolicyPDRouteTable(range(8100, 8104), 1, arm="predict", policy=policy)
    committed = asyncio.Event()

    async def switch(slot, old, new, version, prepare):
        if not prepare:
            assert slot == 3 and not routes.active and policy.snapshot()["pending"] == 1
            committed.set()

    async with _pair(routes, switch, "a"):
        pass
    policy.target = 2
    await routes.event(_tool("a", "tool_start"), switch)
    await asyncio.wait_for(committed.wait(), timeout=1)
    await routes.event(_tool("a", "tool_end"), switch)
    await asyncio.wait_for(routes._watcher, timeout=1)
    async with _pair(routes, switch, "a", turn=1):
        assert routes.phase == routes.epoch == 1 and routes.step == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [True, False])
async def test_policy_rechecks_after_drain_and_ignores_stale_advice(stale):
    policy = _Policy()
    routes = module.PolicyPDRouteTable(range(8100, 8104), 1, arm="backlog", policy=policy)
    switch = AsyncMock()

    async def second():
        async with _pair(routes, switch, "b"):
            assert routes.roles.count("prefill") == (1 if stale else 2)

    async with _pair(routes, switch, "a"):
        policy.target = 2
        policy.checked.clear()
        queued = asyncio.create_task(second())
        await asyncio.wait_for(policy.checked.wait(), timeout=1)
        assert not queued.done() and switch.await_count == 4
        policy.stale = stale
    await asyncio.wait_for(queued, timeout=1)
    assert routes.epoch == (0 if stale else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["next_version", "duplicate", "skip_tool", "tool_cancel", "close", "bad_id"])
async def test_policy_rejects_out_of_order_and_incomplete_batches(invalid):
    policy = _Policy()
    routes = module.PolicyPDRouteTable(range(8100, 8104), 1, arm="backlog", policy=policy)
    switch = AsyncMock()
    async with _pair(routes, switch, "a"):
        pass
    with pytest.raises(RuntimeError):
        if invalid == "close":
            await routes.event(dict(kind="batch_close", version=0, trajectory_ids=["a"]), switch)
        elif invalid in ("tool_cancel", "bad_id"):
            await routes.event(_tool("a", "tool_start"), switch)
            event = _tool("a", "tool_cancel" if invalid == "tool_cancel" else "tool_end")
            if invalid == "bad_id":
                event["request_id"] = "different"
            await routes.event(event, switch)
        else:
            async with _pair(routes, switch, "a", int(invalid == "skip_tool"), int(invalid == "next_version")):
                pytest.fail("invalid dispatch")
    assert routes.failed
    with pytest.raises(RuntimeError):
        await routes.enter_train()


@pytest.mark.asyncio
async def test_policy_role_commit_failure_keeps_old_epoch_and_blocks_admission():
    policy = _Policy(2)
    routes = module.PolicyPDRouteTable(range(8100, 8104), 1, arm="fixed2", policy=policy)

    async def switch(slot, old, new, version, prepare):
        if not prepare:
            raise RuntimeError("commit failed")

    with pytest.raises(RuntimeError, match="commit failed"):
        async with _pair(routes, switch, "a"):
            pytest.fail("uncommitted role")
    assert routes.failed and routes.epoch == routes.phase == 0 and routes.roles[-1] == "decode"
    with pytest.raises(RuntimeError, match="Restart"):
        async with _pair(routes, switch, "b"):
            pytest.fail("failed replica")
