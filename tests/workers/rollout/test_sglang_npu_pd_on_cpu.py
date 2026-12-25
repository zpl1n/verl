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
"""Exercise SGLangPDReplica.launch_servers through the actor options and launch RPCs without Ray or NPUs."""

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytestmark = pytest.mark.asyncio
VISIBLE = "ASCEND_RT_VISIBLE_DEVICES"
NOSET = f"RAY_EXPERIMENTAL_NOSET_{VISIBLE}"


@dataclass
class Config:
    disaggregation: object
    engine_kwargs: dict
    custom: dict
    quantization: object
    mtp: object
    gpu_memory_utilization: float = 0.5
    tensor_model_parallel_size: int = 4
    pipeline_model_parallel_size: int = 1
    data_parallel_size: int = 1
    dtype: str = "bfloat16"
    load_format: str = "auto"
    ray_actor_max_concurrency: int = 16


class Worker:
    def __init__(self, rank, ray, device):
        self.__ray_call__ = SimpleNamespace(remote=self.call)
        self.ray = ray
        self.device = device
        self.rank = self.local = rank
        self.assigned = [str(rank)]
        self.visible = "0,1,2,3,4,5,6,7"
        self.node = "node-a"

    async def call(self, callback, *args):
        self.ray.get_runtime_context.return_value = self
        self.device.current_device.return_value = 0  # Ray callbacks may run on an unbound thread.
        self.device.device_count.return_value = len(self.visible.split(","))
        env = {"RANK": str(self.rank), "WORLD_SIZE": "8", "LOCAL_RANK": str(self.local), VISIBLE: self.visible}
        env["CUDA_VISIBLE_DEVICES"] = str(self.rank)
        with patch.dict(os.environ, env):
            return callback(self, *args)

    def get_node_id(self):
        return self.node

    def get_accelerator_ids(self):
        return {"NPU": self.assigned}


@pytest.fixture
def replica(monkeypatch, tmp_path):
    class Base:
        def __init__(self, rank, config, model, gpus_per_node, *args):
            self.config, self.model_config = config, model
            self.replica_rank, self.gpus_per_node = rank, gpus_per_node
            self.rollout_mode = SimpleNamespace(value="hybrid")
            self.servers = []

        def _get_server_env_vars(self, node_ids):
            return {NOSET: "1", "TASK_QUEUE_ENABLE": "1"}

    ray, device = Mock(), Mock()
    ray.util.get_node_ip_address.return_value = "10.0.0.1"
    imports = {
        "ray": ray,
        "ray.actor": SimpleNamespace(ActorHandle=object),
        "omegaconf": SimpleNamespace(DictConfig=dict),
        "verl.utils.distributed.device": SimpleNamespace(
            is_torch_npu_available=lambda check_device: True, get_torch_device=lambda: device
        ),
        "verl.utils.distributed.net_utils": SimpleNamespace(is_valid_ipv6_address=lambda addr: False),
        "verl.utils.misc.config": SimpleNamespace(omega_conf_to_dataclass=lambda model, dataclass_type: model),
        "verl.workers.config": SimpleNamespace(RolloutConfig=Config, HFModelConfig=object),
        "verl.workers.rollout.pd_ports": SimpleNamespace(release_pd_ports=None, reserve_bootstrap_port=None),
        "verl.workers.rollout.sglang.utils.sglang_utils": SimpleNamespace(lora_rank_of=lambda model: model.lora_rank),
        "verl.workers.rollout.sglang.async_sglang_server": SimpleNamespace(
            SGLangReplica=Base, visible_devices_keyword=VISIBLE
        ),
    }
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[3] / "verl/workers/rollout/sglang/sglang_pd_replica.py"
    spec = importlib.util.spec_from_file_location("npu_pd_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pd = SimpleNamespace(
        enabled=True,
        prefill_replicas=1,
        decode_replicas=1,
        decode_tensor_model_parallel_size=None,
        transfer_backend="mooncake",
        bootstrap_port=9000,
        prefill_gpu_memory_utilization=0.4,
        decode_gpu_memory_utilization=None,
        prefill_engine_kwargs={"chunked_prefill_size": 4096},
        decode_engine_kwargs={"max_running_requests": 8},
    )
    config = Config(
        pd,
        {"sglang": {"enable_fp32_lm_head": True}},
        {"qwen4_npu_pd": True},
        SimpleNamespace(enabled=False),
        SimpleNamespace(enable=False),
    )
    text = SimpleNamespace(hidden_size=2048, num_hidden_layers=40, num_experts=256, num_experts_per_tok=8)
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen4_moe", text_config=text),
        lora_rank=0,
        lora_adapter_path=None,
        mtp=SimpleNamespace(enable=False),
    )
    replica = module.SGLangPDReplica(0, config, model)
    replica.module = module
    replica.workers = [Worker(rank, ray, device) for rank in range(8)]
    replica.server_class = Mock()
    servers = [Mock() for _ in range(2)]
    for i, server in enumerate(servers):
        server.launch_server.remote = AsyncMock()
        server.get_server_address.remote = AsyncMock(return_value=("10.0.0.1", 10000 + i))
        server.set_pd_peer.remote = AsyncMock()
    replica.server_class.options.return_value.remote.side_effect = servers
    conf = tmp_path / "tent.json"
    conf.write_text(
        json.dumps(
            {
                "transports": {"memfabric": {"enable": True}},
                "policy": [{"segment_type": "memory", "transports": ["memfabric"]}],
            }
        ),
        encoding="utf-8",
    )
    for key in (
        "SGLANG_MOONCAKE_TRANSFER_ENGINE",
        "ASCEND_NPU_PHY_ID",
        "MC_FORCE_TCP",
        "MF_DATA_OP_TYPE",
        "SGLANG_MF_SPLIT_PROTOCOLS",
        "MOONCAKE_PROTOCOL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MC_TENT_CONF", str(conf))
    monkeypatch.setenv("MF_PROTOCOL", "device_urma")
    monkeypatch.setenv("MC_USE_TENT", "1")
    monkeypatch.setenv("ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE", "true")
    return replica


@pytest.mark.parametrize("shared", [True, False])
async def test_launch_preserves_worker_order_and_roles(replica, monkeypatch, shared):
    ids = list(map(str, range(8)))
    for worker, physical in zip(replica.workers, ids, strict=True):
        worker.assigned = [physical]
        worker.visible = ",".join(ids) if shared else physical
        worker.local = worker.rank if shared else 0
    if not shared:
        monkeypatch.setenv("MF_PROTOCOL", "device_sdma")
    await replica.launch_servers()
    options = replica.server_class.options
    assert options.call_count == 2
    for index, role in enumerate(("prefill", "decode")):
        start = 4 * index
        env = options.call_args_list[index].kwargs["runtime_env"]["env_vars"]
        kwargs = options.return_value.remote.call_args_list[index].kwargs
        assert kwargs["workers"] == replica.workers[start : start + 4]
        assert kwargs["disaggregation_role"] == role
        assert kwargs["disaggregation_bootstrap_port"] == 9000
        assert kwargs["base_gpu_id"] == start
        assert env[VISIBLE] == kwargs["cuda_visible_devices"] == ",".join(ids)
        assert env["SGLANG_MOONCAKE_TRANSFER_ENGINE"] == "te"
        assert env["ASCEND_NPU_PHY_ID"] == "-1"
        assert env[NOSET] == env["TASK_QUEUE_ENABLE"] == "1"
        for key in ("MC_USE_TENT", "MC_TENT_CONF", "MF_PROTOCOL", "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"):
            assert env[key] == os.environ[key]
        config = kwargs["config"]
        assert config.tensor_model_parallel_size == 4
        assert config.gpu_memory_utilization == (0.4, 0.5)[index]
        assert config.engine_kwargs["sglang"] == {
            "enable_fp32_lm_head": True,
            "device": "npu",
            "attention_backend": "ascend",
            **getattr(config.disaggregation, f"{role}_engine_kwargs"),
        }
        replica.servers[index].launch_server.remote.assert_awaited_once()
    replica.servers[0].set_pd_peer.remote.assert_awaited_once_with([replica.servers[1]], "10.0.0.1")
    assert replica.config.engine_kwargs == {"sglang": {"enable_fp32_lm_head": True}}


@pytest.mark.parametrize("tp,count", [(4, 2), (2, 4)])
async def test_switchable_actors_keep_physical_slots_and_distinct_ports(replica, tp, count):
    cfg = replica.config
    cfg.custom["qwen4_pd_switch_interval"] = 1
    cfg.disaggregation.prefill_gpu_memory_utilization = None
    cfg.disaggregation.prefill_engine_kwargs = cfg.disaggregation.decode_engine_kwargs = {}
    cfg.tensor_model_parallel_size = tp
    cfg.disaggregation.decode_replicas = count - 1
    replica._n_decode = count - 1
    replica._prefill_tp = replica._decode_tp = tp
    servers = [Mock() for _ in range(count)]
    for i, server in enumerate(servers):
        server.launch_server.remote = AsyncMock()
        server.get_server_address.remote = AsyncMock(return_value=("10.0.0.1", 10000 + i))
        server.set_pd_peer.remote = AsyncMock()
    replica.server_class.options.return_value.remote.side_effect = servers
    await replica.launch_servers()
    ports = list(range(9000, 9000 + count))
    servers[0].set_pd_peer.remote.assert_awaited_once_with(servers[1:], "10.0.0.1", ports)
    for slot, call in enumerate(replica.server_class.options.return_value.remote.call_args_list):
        assert call.kwargs["base_gpu_id"] == slot * tp
        assert call.kwargs["workers"] == replica.workers[slot * tp : (slot + 1) * tp]
        assert call.kwargs["disaggregation_bootstrap_port"] == ports[slot]
        assert call.kwargs["config"].engine_kwargs["sglang"]["enable_pd_role_switch"] is True


async def test_switchable_bootstrap_reservations_are_released(replica, monkeypatch):
    custom = replica.config.custom
    custom["qwen4_pd_switch_interval"] = 1
    cfg = replica.config.disaggregation
    cfg.prefill_gpu_memory_utilization = None
    cfg.prefill_engine_kwargs = cfg.decode_engine_kwargs = {}
    cfg.bootstrap_port = None
    reserve, release = Mock(return_value=([8122, 8124], [])), Mock()
    monkeypatch.setattr(sys.modules["verl.workers.rollout.pd_ports"], "reserve_pd_ports", reserve, raising=False)
    monkeypatch.setattr(replica.module, "release_pd_ports", release)
    await replica.launch_servers()
    release.assert_called_once_with(replica.workers[0], reserve.call_args.args[1])
    launches = replica.server_class.options.return_value.remote.call_args_list
    assert [c.kwargs["disaggregation_bootstrap_port"] for c in launches] == [8122, 8124]


async def test_dynamic_pd_rejects_asymmetric_engine_config(replica):
    replica.config.custom["qwen4_pd_switch_interval"] = 1
    with pytest.raises(ValueError, match="symmetric"):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


async def test_both_roles_use_one_reserved_port(replica, monkeypatch):
    reserve, release = Mock(return_value=8812), Mock()
    monkeypatch.setattr(replica.module, "reserve_bootstrap_port", reserve)
    monkeypatch.setattr(replica.module, "release_pd_ports", release)
    replica.config.disaggregation.bootstrap_port = None
    await replica.launch_servers()
    reserve.assert_called_once_with(replica.workers[0], reserve.call_args.args[1], "10.0.0.1")
    release.assert_called_once_with(replica.workers[0], reserve.call_args.args[1])
    launches = replica.server_class.options.return_value.remote.call_args_list
    assert [call.kwargs["disaggregation_bootstrap_port"] for call in launches] == [8812, 8812]


async def test_cuda_path_does_not_require_npu_options(replica, monkeypatch):
    monkeypatch.setattr(replica.module, "visible_devices_keyword", "CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(replica.module, "is_torch_npu_available", lambda check_device: False)
    monkeypatch.delenv("MC_TENT_CONF")
    replica.config.custom = None
    replica.config.disaggregation.transfer_backend = "nixl"
    await replica.launch_servers()
    launches = replica.server_class.options.return_value.remote.call_args_list
    assert [call.kwargs["cuda_visible_devices"] for call in launches] == ["0,1,2,3", "4,5,6,7"]
    for call in replica.server_class.options.call_args_list:
        assert call.kwargs["runtime_env"]["env_vars"] == {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}


@pytest.mark.parametrize("flag", [None, False, "true", 1])
async def test_requires_explicit_boolean_opt_in(replica, flag):
    replica.config.custom = None if flag is None else {"qwen4_npu_pd": flag}
    with pytest.raises(NotImplementedError, match="qwen4_npu_pd"):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize(
    "key, value",
    [
        ("node", "node-b"),
        ("rank", 3),
        ("local", 0),
        ("assigned", []),
        ("assigned", ["4", "5"]),
        ("assigned", ["3"]),
        ("visible", "0,1,2,3,4,5,7,6"),
        ("visible", ""),
        ("visible", "bad"),
    ],
)
async def test_rejects_bad_worker_before_launch(replica, key, value):
    setattr(replica.workers[4], key, value)
    with pytest.raises(ValueError):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize("shared", [True, False])
async def test_rejects_overlapping_roles(replica, shared):
    for worker in replica.workers:
        worker.assigned = [str(worker.rank % 4)]
        worker.visible = "0,1,2,3,0,1,2,3" if shared else worker.assigned[0]
        worker.local = worker.rank if shared else 0
    with pytest.raises(ValueError, match="overlap"):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize("shared", [True, False])
async def test_rejects_permuted_physical_devices(replica, shared):
    devices = "0,1,2,3,7,6,5,4"
    for worker in replica.workers:
        worker.assigned = [devices.split(",")[worker.rank]]
        worker.visible = devices if shared else worker.assigned[0]
        worker.local = worker.rank if shared else 0
    with pytest.raises(ValueError, match="trainer rank order"):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize(
    "field, value",
    [
        ("_decode_tp", 2),
        ("_n_decode", 2),
        ("config.pipeline_model_parallel_size", 2),
        ("config.data_parallel_size", 2),
        ("config.disaggregation.transfer_backend", "nixl"),
        ("model_config.hf_config.model_type", "other"),
        ("model_config.hf_config.text_config.hidden_size", 4096),
        ("model_config.hf_config.text_config.quantization_config", {}),
        ("model_config.hf_config.compression_config", {}),
        ("model_config.lora_rank", 8),
        ("config.quantization.enabled", True),
        ("config.mtp.enable", True),
        ("config.load_format", "dummy"),
        ("config.disaggregation.decode_engine_kwargs", {"base_gpu_id": 0}),
        ("config.engine_kwargs", {"sglang": {"speculative_algorithm": "EAGLE"}}),
    ],
)
async def test_rejects_unsupported_config(replica, field, value):
    obj = replica
    *path, key = field.split(".")
    for part in path:
        obj = getattr(obj, part)
    setattr(obj, key, value)
    with pytest.raises(ValueError):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize("key", ["MC_USE_TENT", "MC_TENT_CONF", "MF_PROTOCOL", "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"])
async def test_requires_memfabric_env(replica, monkeypatch, key):
    monkeypatch.delenv(key)
    with pytest.raises(ValueError, match=key):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize(
    "key, value",
    [
        ("SGLANG_MOONCAKE_TRANSFER_ENGINE", "store"),
        ("ASCEND_NPU_PHY_ID", "0"),
        ("MC_FORCE_TCP", "1"),
        ("MF_DATA_OP_TYPE", "1"),
        ("SGLANG_MF_SPLIT_PROTOCOLS", "1"),
        ("MOONCAKE_PROTOCOL", "tcp"),
        ("MF_PROTOCOL", "tcp"),
    ],
)
async def test_rejects_transport_overrides(replica, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()


@pytest.mark.parametrize("routes", [[], ["tcp"], ["memfabric", "tcp"]])
async def test_rejects_unverified_tent_routes(replica, routes):
    path = Path(os.environ["MC_TENT_CONF"])
    conf = json.loads(path.read_text(encoding="utf-8"))
    conf["policy"][0]["transports"] = routes
    path.write_text(json.dumps(conf), encoding="utf-8")
    with pytest.raises(ValueError, match="MC_TENT_CONF"):
        await replica.launch_servers()
    replica.server_class.options.assert_not_called()
