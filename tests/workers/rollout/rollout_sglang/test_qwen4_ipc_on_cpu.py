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
"""Run the SGLang adapter with two local TP pairs, no accelerator or server."""

import asyncio
import importlib.util
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest


class Pair:
    """A two-rank collective. Every participant must reach each barrier."""

    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=5)
        self.values = [None, None]

    def exchange(self, rank, value):
        self.values[rank] = value
        self.barrier.wait()
        result = self.values.copy()
        self.barrier.wait()
        return result

    def mesh(self, local, first=0):
        return NS(
            mesh=NS(size=lambda: (2,), tolist=lambda: [first, first + 1]),
            get_local_rank=lambda: local,
            get_group=lambda: (self, local),
            size=lambda: 2,
        )


class Mesh(dict):
    device_type = "cpu"


def gather_object(*, obj, object_gather_list, dst, group):
    pair, rank = group
    values = pair.exchange(rank, obj)
    if rank == 0:
        assert dst in (0, 2)
        object_gather_list[:] = values
    else:
        assert object_gather_list is None


def all_reduce(flag, *, op, group):
    pair, rank = group
    flag[0] = max(pair.exchange(rank, flag[0]))


class Flag(list):
    def item(self):
        return self[0]


class Tensor:
    nbytes = 12
    dtype = "float32"
    shape = (3,)

    def __init__(self, rank):
        self.rank = rank
        self.device = NS(type="cpu")

    def detach(self):
        return self

    def to(self, device, non_blocking):
        assert device == 0 and non_blocking
        live = Tensor(self.rank)
        live.device = NS(type="npu")
        return live


def serialize(value):
    # Handles never keep storage alive. Serialize each consumer payload independently.
    return NS(tensors=value) if isinstance(value, list) else weakref.ref(value)


async def buckets(weights, size, **kwargs):
    assert size == 1 << 20
    for entry in weights:
        yield [entry]


@pytest.fixture
def rollout(monkeypatch):
    dist = NS(gather_object=gather_object, all_reduce=all_reduce, ReduceOp=NS(MAX="max"))
    sgl = "verl.workers.rollout.sglang"
    path = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/utils/pd_switch.py"
    spec = importlib.util.spec_from_file_location("pd_switch_under_test", path)
    switch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(switch)
    imports = {
        f"{sgl}.utils.pd_switch": switch,
        "ray": NS(),
        "torch": NS(distributed=dist, tensor=lambda values, **kw: Flag(values), int32=int),
        "torch.distributed": dist,
        "torch.distributed.device_mesh": NS(DeviceMesh=object, init_device_mesh=None),
        "sglang.srt.utils": NS(MultiprocessingSerializer=NS(serialize=serialize)),
        "sglang.srt.utils.patch_torch": NS(monkey_patch_torch_reductions=lambda: None),
        "sglang.srt.weight_sync.utils": NS(
            _preprocess_tensor_for_update_weights=lambda t: Tensor(t.rank + 10),
            update_weights=AsyncMock(),
        ),
        "sglang.srt.managers.io_struct": NS(UpdateWeightsFromTensorReqInput=NS, RpcReqInput=NS),
        "sglang.srt.model_executor.model_runner_components.weight_updater": NS(LocalSerializedTensor=NS),
        "verl.utils.distributed.device": NS(get_device_id=lambda: 0, is_npu_available=True),
        "verl.utils.distributed.net_utils": NS(is_valid_ipv6_address=None),
        "verl.workers.config": NS(HFModelConfig=object, RolloutConfig=object),
        "verl.workers.rollout.base": NS(BaseRollout=object),
        f"{sgl}.http_server_engine": NS(AsyncHttpServerAdapter=None),
        f"{sgl}.patch.quant_refit_patch": NS(LOADER_FQN="quant"),
        f"{sgl}.utils.delta_loader": NS(LOADER_FQN="delta"),
        f"{sgl}.utils.quant_utils": NS(
            resolve_sglang_quantization_config=lambda c, m: c.quantization,
            uses_sglang_refit_loader=lambda q: q == "refit",
        ),
        f"{sgl}.utils.sglang_utils": NS(
            DEEPSEEK_V4_FUSION_GROUPS=(),
            SGLANG_LORA_NAME="",
            get_named_tensor_buckets=buckets,
            lora_base_kept_on_sleep=None,
            lora_rank_of=lambda m: m.lora_rank,
            normalize_peft_config_for_sglang=None,
        ),
    }
    for key, value in imports.items():
        monkeypatch.setitem(sys.modules, key, value)
    path = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/sglang_rollout.py"
    spec = importlib.util.spec_from_file_location("rollout_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def adapters(rollout):
    tp, dp = [Pair(), Pair()], [Pair(), Pair()]
    for rank in range(4):
        replica, local = divmod(rank, 2)
        worker = object.__new__(rollout.ServerAdapter)
        worker.replica_rank = 0
        worker.rollout_rank = rank
        worker.device_mesh = Mesh(infer_tp=tp[replica].mesh(local, 2 * replica), dp=dp[local].mesh(replica))
        worker._init_server_adapter = AsyncMock()
        worker._pd_server_index = 0
        worker._pd_role, worker._pd_tp_local_rank = ("prefill", "decode")[replica], local
        worker.config = NS(
            quantization=None,
            mtp=None,
            pipeline_model_parallel_size=1,
            data_parallel_size=1,
            tensor_model_parallel_size=2,
            disaggregation=NS(decode_tensor_model_parallel_size=2),
            checkpoint_engine=NS(update_weights_bucket_megabytes=1),
        )
        worker.model_config = NS(hf_config=NS(model_type="qwen4_moe"), lora_rank=0)
        worker.server_actor = NS(set_global_steps=NS(remote=AsyncMock()))
        worker._engine = None
        if local == 0:
            worker._engine = NS(
                begin_weight_update=AsyncMock(return_value={"success": True}),
                end_weight_update=AsyncMock(return_value={"success": True}),
                update_weights_from_tensor=AsyncMock(return_value={"success": True}),
                flush_cache=AsyncMock(return_value={"text": "Cache flushed."}),
            )
        yield worker


def run_update(workers, wire_format="named_tensors", count=2):
    def run(rank):
        weights = [(f"{i}.base_layer.weight", Tensor(rank)) for i in range(count)]
        if wire_format == "delta_flush":
            weights = [([weight], bool(i)) for i, weight in enumerate(weights)]
        try:
            asyncio.run(workers[rank].update_weights(iter(weights), global_steps=8, wire_format=wire_format))
        except (RuntimeError, ValueError) as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(run, range(4)))


@pytest.mark.parametrize("flag", ["0", "1"])
def test_ipc_trace_only_after_collective_publication(rollout, monkeypatch, capsys, flag):
    monkeypatch.setenv("UA_QWEN4_TRACE", flag)
    workers = list(adapters(rollout))
    assert run_update(workers) == [None] * 4
    expected = [
        f"UA_QWEN4_TRACE event=ipc role={role} replica=0 version=8 buckets=2 leader_bytes=24"
        for role in ("decode", "prefill")
    ]
    assert sorted(capsys.readouterr().out.splitlines()) == (expected if flag == "1" else [])
    workers[2].server_actor.set_global_steps.remote.side_effect = RuntimeError("publish failed")
    assert all("publish" in err or "set_global_steps" in err for err in run_update(workers))
    assert not capsys.readouterr().out


def test_ipc_switch_trace_uses_initial_slot_not_current_role(rollout, monkeypatch, capsys):
    monkeypatch.setenv("UA_QWEN4_TRACE", "1")
    workers = list(adapters(rollout))
    for worker in workers:
        worker.config.custom = {"qwen4_pd_switch_interval": 1}
        if worker._pd_role == "decode":
            worker._pd_server_index = 2
    assert run_update(workers) == [None] * 4
    assert sorted(line.split()[-1] for line in capsys.readouterr().out.splitlines()) == ["slot=0", "slot=3"]


@pytest.mark.parametrize("mismatch", [False, True])
def test_flat_ipc_keeps_one_rank_local_handle_until_ack(rollout, monkeypatch, mismatch):
    class Bucket:
        def __init__(self, named_tensors):
            self.names = [name for name, _ in named_tensors]
            rank = named_tensors[0][1].rank
            self.flat = Tensor(rank)
            if mismatch and rank == 13:
                self.names.reverse()

        def get_metadata(self):
            return self.names

        def get_flattened_tensor(self):
            return self.flat

    async def together(weights, size):
        yield list(weights)

    def pack(payload):
        return (payload["metadata"], weakref.ref(payload["flattened_tensor"]))

    def consumer(tp0):
        async def post(req):
            await asyncio.sleep(0)
            assert req.load_format == "flattened_bucket" and not req.flush_cache
            assert len(req.serialized_named_tensors) == 2
            for local, (names, ref) in enumerate(req.serialized_named_tensors):
                assert names == ["0.weight", "1.weight"]
                assert ref().rank == tp0 + local + 10
            return {"success": True}

        return post

    monkeypatch.setitem(sys.modules, "sglang.srt.weight_sync.tensor_bucket", NS(FlattenedTensorBucket=Bucket))
    monkeypatch.setattr(rollout, "get_named_tensor_buckets", together)
    monkeypatch.setattr(rollout.MultiprocessingSerializer, "serialize", pack)
    workers = list(adapters(rollout))
    for rank, worker in enumerate(workers):
        worker.config.custom = {"qwen4_flattened_ipc": True}
        if rank % 2 == 0:
            worker._engine.update_weights_from_tensor.side_effect = consumer(rank)

    errors = run_update(workers)
    if mismatch:
        assert all(errors) and any("layout mismatch" in error for error in errors)
        for worker in workers:
            worker.server_actor.set_global_steps.remote.assert_not_called()
    else:
        assert errors == [None] * 4
        for rank in (0, 2):
            workers[rank]._engine.update_weights_from_tensor.assert_awaited_once()


@pytest.mark.parametrize("count,fail", [(1, False), (3, False), (2, True)])
def test_host_ipc_is_rank_local_and_restores_strategy(rollout, monkeypatch, capsys, count, fail):
    strategy = ["file_descriptor"]

    class HostBucket:
        @classmethod
        def empty(cls, *, names, dtypes, shapes, device):
            assert names == [f"{i}.weight" for i in range(count)]
            assert dtypes == ["float32"] * count and shapes == [(3,)] * count and device == "cpu"
            bucket = cls()
            bucket.names = names
            bucket.flat = Tensor([])
            return bucket

        def reconstruct_tensors(self):
            def copy_(source, *, non_blocking):
                assert not non_blocking and source.device.type == "cpu"
                self.flat.rank.append(source.rank)

            return [(name, NS(copy_=copy_)) for name in self.names]

        def get_metadata(self):
            return self.names

        def get_flattened_tensor(self):
            return self.flat

    async def together(weights, size):
        yield list(weights)

    def pack(payload):
        assert strategy[0] == "file_system"
        flat = payload["flattened_tensor"]
        assert flat.device.type == "cpu"
        if fail and flat.rank[0] == 13:
            raise RuntimeError("host sharing failed")
        return weakref.ref(flat)

    def consumer(tp0):
        async def post(req):
            await asyncio.sleep(0)
            assert req.load_format == "flattened_bucket" and not req.flush_cache
            assert len(req.serialized_named_tensors) == 2
            for local, ref in enumerate(req.serialized_named_tensors):
                assert ref().rank == [tp0 + local + 10] * count
            return {"success": True}

        return post

    mp = NS(get_sharing_strategy=lambda: strategy[0], set_sharing_strategy=lambda s: strategy.__setitem__(0, s))
    monkeypatch.setattr(rollout.torch, "multiprocessing", mp, raising=False)
    monkeypatch.setitem(sys.modules, "sglang.srt.weight_sync.tensor_bucket", NS(FlattenedTensorBucket=HostBucket))
    monkeypatch.setattr(rollout, "get_named_tensor_buckets", together)
    monkeypatch.setattr(rollout.MultiprocessingSerializer, "serialize", pack)
    monkeypatch.setenv("UA_QWEN4_TRACE", "1")
    workers = list(adapters(rollout))
    for rank, worker in enumerate(workers):
        worker.config.custom = {"qwen4_host_ipc": True}
        if rank % 2 == 0:
            worker._engine.update_weights_from_tensor.side_effect = consumer(rank)
    errors = run_update(workers, count=count)
    assert strategy == ["file_descriptor"]
    if fail:
        assert all(errors) and "host sharing failed" in errors
        for rank in (0, 2):
            workers[rank]._engine.update_weights_from_tensor.assert_not_called()
            workers[rank].server_actor.set_global_steps.remote.assert_not_called()
        assert not capsys.readouterr().out
    else:
        assert errors == [None] * 4
        assert capsys.readouterr().out.count("transport=host") == 2


@pytest.mark.parametrize("pd", [False, True])
def test_ipc_storage_and_rank_order(rollout, pd):
    workers = list(adapters(rollout))
    # Even with packing enabled, avoid copying a single large tensor.
    if pd:
        for worker in workers:
            worker.config.custom = {"qwen4_flattened_ipc": True}
    if not pd:
        for worker in workers:
            worker._pd_role = None

    def consumer(tp0):
        async def post(req):
            await asyncio.sleep(0)
            assert req.load_format is None and not req.flush_cache
            first, second = req.serialized_named_tensors
            assert first is not second
            for payload in (first, second):
                [(name, handles)] = payload.tensors
                assert name in {"0.weight", "1.weight"}
                assert [ref().rank for ref in handles.values] == [10 + tp0, 11 + tp0]
                assert all(ref().device.type == "npu" for ref in handles.values)
            return {"success": True}

        return post

    for rank in (0, 2):
        workers[rank]._engine.update_weights_from_tensor.side_effect = consumer(rank)
    assert run_update(workers) == [None] * 4
    rollout.sgl_update_weights.assert_not_called()
    for rank in (0, 2):
        engine = workers[rank]._engine
        assert engine.update_weights_from_tensor.await_count == 2
        engine.flush_cache.assert_awaited_once()
        workers[rank].server_actor.set_global_steps.remote.assert_awaited_once_with(8)


@pytest.mark.parametrize(
    "stage", ["begin_weight_update", "update_weights_from_tensor", "end_weight_update", "flush_cache"]
)
def test_failed_decode_blocks_publication_on_both_servers(rollout, stage, caplog):
    workers = list(adapters(rollout))
    getattr(workers[2]._engine, stage).return_value = {} if stage == "flush_cache" else {"success": False}
    errors = run_update(workers)
    assert all(stage in error for error in errors)
    origins = [r for r in caplog.records if "Qwen4 IPC failure" in r.getMessage()]
    assert len(origins) == 1 and origins[0].exc_info is not None
    assert f"stage={stage} replica=0 rollout_rank=2" in origins[0].getMessage()
    for worker in workers:
        worker.server_actor.set_global_steps.remote.assert_not_called()
    workers[0]._engine.end_weight_update.assert_awaited_once()
    if stage == "update_weights_from_tensor":
        workers[0]._engine.update_weights_from_tensor.assert_awaited_once()


@pytest.mark.parametrize(
    "custom, expected",
    [
        ({"qwen4_npu_pd": True, "qwen4_pdt_mode": "cycle"}, {"single_attempt_timeout": 300.0}),
        ({"qwen4_npu_pd": True, "qwen4_pdt_mode": "static"}, {}),
        ({"qwen4_npu_pd": True}, {}),
        ({"qwen4_pdt_mode": "cycle"}, {}),
        ({"qwen4_npu_pd": "False", "qwen4_pdt_mode": "cycle"}, {}),
    ],
)
def test_single_attempt_finalization_only_for_npu_pd_cycle(rollout, custom, expected):
    workers = list(adapters(rollout))
    for worker in workers:
        worker.config.custom = custom
    assert run_update(workers) == [None] * 4
    for leader in workers[::2]:
        leader._engine.end_weight_update.assert_awaited_once_with(**expected)
        leader.server_actor.set_global_steps.remote.assert_awaited_once_with(8)


def test_failed_cycle_finalization_blocks_every_leader(rollout):
    workers = list(adapters(rollout))
    for worker in workers:
        worker.config.custom = {"qwen4_npu_pd": True, "qwen4_pdt_mode": "cycle"}
    workers[0]._engine.end_weight_update.side_effect = RuntimeError("end_weight_update timed out")
    assert all("end_weight_update" in error for error in run_update(workers))
    for leader in workers[::2]:
        leader._engine.end_weight_update.assert_awaited_once_with(single_attempt_timeout=300.0)
        leader._engine.flush_cache.assert_not_awaited()
        leader.server_actor.set_global_steps.remote.assert_not_awaited()


def test_empty_weights_do_not_publish(rollout):
    workers = list(adapters(rollout))
    assert all("empty" in error for error in run_update(workers, count=0))
    for worker in workers[::2]:
        worker._engine.end_weight_update.assert_awaited_once()
        worker._engine.flush_cache.assert_not_called()
        worker.server_actor.set_global_steps.remote.assert_not_called()


def test_non_leader_serialization_failure_stops_all_ranks(rollout):
    workers = list(adapters(rollout))

    def preprocess(tensor):
        if tensor.rank == 3:
            raise RuntimeError("serialize failed")
        return tensor

    rollout._preprocess_tensor_for_update_weights = preprocess
    assert all("serialize" in error for error in run_update(workers))
    for worker in workers[::2]:
        worker._engine.update_weights_from_tensor.assert_not_called()
        worker.server_actor.set_global_steps.remote.assert_not_called()


def test_delta_wire_preserves_loader_and_final_flush(rollout):
    workers = list(adapters(rollout))
    for worker in workers:
        worker._pd_role = None
    assert run_update(workers, "delta_flush") == [None] * 4
    for worker in workers[::2]:
        requests = [call.args[0] for call in worker._engine.update_weights_from_tensor.await_args_list]
        assert [(req.load_format, req.flush_cache) for req in requests] == [("delta", False), ("delta", True)]


@pytest.mark.parametrize("other", ["gpu", "model", "pp", "asymmetric", "quantized", "lora"])
def test_other_updates_still_use_sglang(rollout, other):
    worker = next(adapters(rollout))
    if other == "gpu":
        rollout.is_npu_available = False
    elif other == "model":
        worker.model_config.hf_config.model_type = "other"
    elif other == "pp":
        worker.config.pipeline_model_parallel_size = 2
    elif other == "asymmetric":
        worker.config.disaggregation.decode_tensor_model_parallel_size = 1
    elif other == "quantized":
        worker.config.quantization = "refit"
    else:
        worker.model_config.lora_rank = 2
    asyncio.run(worker.update_weights(iter([("weight", Tensor(0))])))
    rollout.sgl_update_weights.assert_awaited_once()


def snapshot_actor(root, slot):
    cfg = NS(
        custom={
            "qwen4_pdt_mode": "cycle",
            "qwen4_pdt_snapshot_dir": str(root),
            "qwen4_pdt_snapshot_step": 1,
        },
        tensor_model_parallel_size=2,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
    )
    return NS(
        config=cfg,
        replica_rank=0,
        node_rank=0,
        global_steps=1,
        base_gpu_id=2 * slot,
        tokenizer_manager=NS(collective_rpc=AsyncMock(return_value=NS(success=True))),
    )


@pytest.mark.asyncio
async def test_snapshot_after_resume_only_on_selected_leaders(rollout, tmp_path, capsys):
    switch = sys.modules["verl.workers.rollout.sglang.utils.pd_switch"]
    for rank, worker in enumerate(adapters(rollout)):
        slot = rank // 2
        actor = snapshot_actor(tmp_path, slot)
        worker.config = actor.config
        worker.config.free_cache_engine = True

        async def export(step, physical_slot, worker=worker, actor=actor):
            worker._engine.resume_memory_occupation.assert_awaited_with(tags=["kv_cache"])
            await switch.export_pdt_snapshot(actor, step, physical_slot)

        rpc = AsyncMock(side_effect=export)
        worker.server_actor.export_pdt_snapshot = NS(remote=rpc)
        if worker._engine:
            worker._engine.resume_memory_occupation = AsyncMock()
        for version in (0, 1, 2):
            worker._pdt_version = version
            await worker.resume(["weights"])
            await worker.resume(["kv_cache"])
        if rank % 2:
            rpc.assert_not_awaited()
            continue
        rpc.assert_awaited_once_with(1, slot)
        request = actor.tokenizer_manager.collective_rpc.await_args.args[0]
        assert request.method == "qwen4_tp_snapshot"
        directory = tmp_path / ("tp2_a", "tp2_b")[slot]
        assert directory.is_dir()
        assert request.parameters == {"action": "export", "path": str(directory), "version": "1"}
        with pytest.raises(FileExistsError):
            await switch.export_pdt_snapshot(actor, 1, slot)
    lines = [line for line in capsys.readouterr().out.splitlines() if "event=pdt_snapshot" in line]
    assert len(lines) == 2
    for slot, line in enumerate(lines):
        assert f"version=1 slot={slot} elapsed_ns=" in line


@pytest.mark.asyncio
async def test_snapshot_opt_in_and_failures(rollout, tmp_path):
    switch = sys.modules["verl.workers.rollout.sglang.utils.pd_switch"]
    assert rollout.pdt_snapshot_step({}) is None
    actor = snapshot_actor(tmp_path, 0)
    for step, path in [(True, str(tmp_path)), (0, str(tmp_path)), (1, "relative"), (1, None)]:
        with pytest.raises(ValueError):
            rollout.pdt_snapshot_step({"qwen4_pdt_snapshot_step": step, "qwen4_pdt_snapshot_dir": path})
    with pytest.raises(ValueError, match="physical slot"):
        await switch.export_pdt_snapshot(actor, 1, 1)
    actor.global_steps = 0
    with pytest.raises(RuntimeError, match="version mismatch"):
        await switch.export_pdt_snapshot(actor, 1, 0)
    actor.tokenizer_manager.collective_rpc.assert_not_awaited()
    actor.global_steps = 1
    actor.tokenizer_manager.collective_rpc.return_value = NS(success=False, message="offloaded")
    with pytest.raises(RuntimeError, match="offloaded"):
        await switch.export_pdt_snapshot(actor, 1, 0)
