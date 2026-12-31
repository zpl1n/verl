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
