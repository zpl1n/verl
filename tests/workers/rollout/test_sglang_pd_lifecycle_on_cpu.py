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
"""Exercise the real PD replica with local RPCs and no SGLang or Ray runtime."""

import asyncio
import importlib.util
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytestmark = pytest.mark.asyncio


@pytest.fixture
def replica():
    class Base:
        def __init__(self, rank, config, model, gpus_per_node, *args):
            self.config = config
            self.gpus_per_node = gpus_per_node

    imports = {
        "ray": SimpleNamespace(),
        "ray.actor": SimpleNamespace(ActorHandle=object),
        "omegaconf": SimpleNamespace(DictConfig=dict),
        "verl.utils.distributed.device": SimpleNamespace(is_torch_npu_available=None),
        "verl.utils.distributed.net_utils": SimpleNamespace(is_valid_ipv6_address=None),
        "verl.workers.config": SimpleNamespace(RolloutConfig=object),
        "verl.workers.rollout.pd_ports": SimpleNamespace(release_pd_ports=None, reserve_bootstrap_port=None),
        "verl.workers.rollout.sglang.async_sglang_server": SimpleNamespace(
            SGLangReplica=Base, visible_devices_keyword=""
        ),
    }
    path = Path(__file__).resolve().parents[3] / "verl/workers/rollout/sglang/sglang_pd_replica.py"
    spec = importlib.util.spec_from_file_location("pd_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    pd = SimpleNamespace(enabled=True, prefill_replicas=1, decode_replicas=2, decode_tensor_model_parallel_size=None)
    config = SimpleNamespace(disaggregation=pd, tensor_model_parallel_size=1, data_parallel_size=1)
    replica = module.SGLangPDReplica(0, config, {})
    for group, count in [(replica._prefill_servers, 1), (replica._decode_servers, 2)]:
        for _ in range(count):
            group.append(Mock(abort_all_requests=Mock(remote=AsyncMock()), resume_generation=Mock(remote=AsyncMock())))
    return replica


@pytest.mark.parametrize("method", ["abort_all_requests", "resume_generation"])
async def test_order_and_concurrent_decode_calls(replica, caplog, method):
    prefill = replica._prefill_servers[0]
    first, second = replica._decode_servers
    first_started, second_started = asyncio.Event(), asyncio.Event()
    prefill_rpc = getattr(prefill, method).remote
    pausing = method == "abort_all_requests"

    async def rendezvous(started, peer_started):
        assert prefill_rpc.await_count == int(pausing)
        started.set()
        await peer_started.wait()

    getattr(first, method).remote.side_effect = partial(rendezvous, first_started, second_started)
    getattr(second, method).remote.side_effect = partial(rendezvous, second_started, first_started)
    kwargs = {"reject_request": True} if pausing else {}
    await asyncio.wait_for(getattr(replica, method)(**kwargs), timeout=3)
    prefill_rpc.assert_awaited_once_with()
    assert first_started.is_set() and second_started.is_set()
    if pausing:
        assert "reject_request=True" in caplog.text


async def test_prefill_pause_failure_stops_transition(replica):
    prefill = replica._prefill_servers[0]
    prefill.abort_all_requests.remote.side_effect = RuntimeError("prefill unavailable")
    with pytest.raises(RuntimeError, match="prefill unavailable"):
        await replica.abort_all_requests()
    for decoder in replica._decode_servers:
        decoder.abort_all_requests.remote.assert_not_called()
    with pytest.raises(RuntimeError, match="pause"):
        await replica.resume_generation()
    prefill.resume_generation.remote.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("decode failed"), asyncio.CancelledError()])
async def test_decode_failure_waits_for_sibling_and_keeps_prefill_closed(replica, error):
    first, second = replica._decode_servers
    first.resume_generation.remote = Mock(side_effect=error)
    complete = asyncio.Event()

    async def finish():
        await asyncio.sleep(0)
        complete.set()

    second.resume_generation.remote.side_effect = finish
    with pytest.raises(type(error)):
        await replica.resume_generation()
    assert complete.is_set()
    replica._prefill_servers[0].resume_generation.remote.assert_not_called()


async def test_cancelled_pause_settles_before_queued_resume(replica):
    started, release = asyncio.Event(), asyncio.Event()

    async def wait_for_release():
        started.set()
        await release.wait()

    replica._decode_servers[0].abort_all_requests.remote.side_effect = wait_for_release
    pause = asyncio.create_task(replica.abort_all_requests())
    await asyncio.wait_for(started.wait(), timeout=3)
    pause.cancel()
    resume = asyncio.create_task(replica.resume_generation())
    await asyncio.sleep(0)
    assert not pause.done() and not resume.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await pause
    with pytest.raises(RuntimeError, match="pause"):
        await resume
    replica._prefill_servers[0].resume_generation.remote.assert_not_called()
    await replica.abort_all_requests()
    await replica.resume_generation()


async def test_incomplete_replica_never_opens_prefill(replica):
    replica._decode_servers.pop()
    with pytest.raises(RuntimeError, match="incomplete"):
        await replica.resume_generation()
    replica._prefill_servers[0].resume_generation.remote.assert_not_called()
    replica._prefill_servers.clear()
    replica._decode_servers.clear()
    await replica.abort_all_requests()
    await replica.resume_generation()
