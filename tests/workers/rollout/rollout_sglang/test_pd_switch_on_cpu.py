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
from unittest.mock import AsyncMock

import pytest

source = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/utils/pd_switch.py"
spec = importlib.util.spec_from_file_location("switch_under_test", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PDRouteTable = module.PDRouteTable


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
