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
"""Exercise the V1 coordinator and WindowedFIFO with an in-memory TransferQueue."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

V1 = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1"


class _Batch(dict):
    def __len__(self):
        return len(self["uid"])

    def select(self, *fields):
        return {name: self[name] for name in fields}


class _Meta(SimpleNamespace):
    def __len__(self):
        return len(self.keys)


class _Queue:
    KVBatchMeta = _Meta

    def __init__(self):
        self.tags = {}
        self.fields = {}

    def kv_batch_put(self, keys, partition_id, tags, fields):
        for i, key in enumerate(keys):
            self.tags[key] = tags[i]
            self.fields[key] = {k: v[i] for k, v in fields.items()}

    def kv_list(self, partition_id=None):
        # Metadata arrival order must not control selection or intra-batch order.
        return {"train": dict(reversed(self.tags.items()))}

    def kv_clear(self, keys, partition_id):
        for key in keys:
            self.tags.pop(key)
            self.fields.pop(key, None)

    def kv_exists(self, keys, partition_id):
        return {key: list(self.fields[key]) for key in keys if key in self.fields}

    def kv_batch_get(self, keys, partition_id, select_fields):
        return {field: [self.fields[key][field] for key in keys] for field in select_fields}

    def finish(self, uid, version=0):
        self.tags[uid]["status"] = "finished"
        for sid in (1, 0):
            self.tags[f"{uid}_{sid}"] = dict(is_session=True, status="finished", session_id=sid)
            key = f"{uid}_{sid}_0"
            self.tags[key] = dict(status="success", uid=uid, min_global_steps=version, max_global_steps=version)
            self.fields[key] = dict(uid=uid, session_id=sid, input_ids=[1, 2], responses=[2], response_mask=[1])


def _load(name):
    spec = importlib.util.spec_from_file_location(f"verl.trainer.ppo.v1.{name}", V1 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def runtime():
    # Import the actual coordinator. Only its external services and unused
    # training dependencies are substituted, so this test needs no Ray cluster.
    modules = {
        name: Mock()
        for name in (
            "numpy",
            "ray",
            "torch",
            "tensordict.tensorclass",
            "torchdata.stateful_dataloader",
            "verl.trainer.ppo.utils",
            "verl.trainer.ppo.v1.agent_loop_tq",
            "verl.trainer.utils.skip",
            "verl.utils.dataset.dataloader",
            "verl.utils.dataset.rl_dataset",
            "verl.utils.misc.import_utils",
            "verl.utils.tensor",
        )
    }
    modules["ray"].remote.side_effect = lambda **kwargs: lambda cls: cls
    modules["transfer_queue"] = _Queue()
    modules["tensordict"] = SimpleNamespace(TensorDict=_Batch)
    modules["tensordict.tensorclass"].NonTensorData = type("NonTensorData", (), {})
    skip = modules["verl.trainer.utils.skip"].SkipManager
    skip.annotate_tq.side_effect = lambda **kwargs: lambda f: f
    skip.skip_instances = {}
    with patch.dict(sys.modules, modules):
        sys.modules["verl.trainer.ppo.v1"] = SimpleNamespace(tq_schema=_load("tq_schema"))
        _load("streaming_dataloader")
        return _load("windowed_fifo")


def _build(runtime, *, threshold=2, strategy="wait", **options):
    loader = runtime.WindowedFIFO.__new__(runtime.WindowedFIFO)
    loader.global_steps = 0
    loader.trainer_mode = "colocate_async"
    loader.config = SimpleNamespace(
        trainer=SimpleNamespace(v1={"colocate_async": {"watermark_batches": 1.25}}),
        data=SimpleNamespace(train_batch_size=16),
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=2)),
    )
    loader._init_replay_state(
        max_off_policy_strategy=strategy,
        max_off_policy_threshold=threshold,
        sampler_kwargs={"window_groups": 20, "total_groups": 48, **options},
        poll_interval=0.01,
    )
    loader._init_refill_policy()
    loader._train_state_ready = True
    loader.agent_loop_manager = Mock()
    # UIDs intentionally sort in the opposite direction from dispatch order.
    loader.uids = [f"u{99 - i}" for i in range(48)]
    iterator = iter(loader.uids)
    loader._next_train_batch = lambda n: _Batch(uid=[next(iterator) for _ in range(n)])
    return loader


def test_three_batches_with_four_carryover_groups(runtime):
    async def simulate():
        loader = _build(runtime)
        assert loader._refill_to_watermark() == 20
        sampled = []
        try:
            for step, indices in enumerate([range(4, 20), [0, 1, 2, 3, *range(20, 32)], range(32, 48)], start=1):
                if step == 2:
                    # The four stragglers started before the first update.
                    for uid in loader.uids[:4]:
                        runtime.tq.finish(uid, version=0)
                        runtime.tq.tags[f"{uid}_0_0"]["max_global_steps"] = 1
                    assert await loader.count_sampleable(step) == 4
                    assert loader._issued == 36
                if step == 3:
                    # Only the next trainer request releases the last 12 groups.
                    assert await loader.count_sampleable(step) == 0
                    assert loader._issued == 48
                for i in reversed(indices):
                    if i >= 4:
                        runtime.tq.finish(loader.uids[i], version=step - 1)
                assert await loader.count_sampleable(step) == 16
                assert await loader.wait_sampleable(step, 16) == {}
                batch, _, count = await loader.sample(step, 16)
                assert count == 32
                assert batch.keys == [f"{loader.uids[i]}_{sid}_0" for i in indices for sid in (0, 1)]
                sampled.extend(batch.keys)
                assert loader._issued == (20, 36, 48)[step - 1]
                runtime.tq.kv_clear(batch.keys, "train")
            assert len(sampled) == len(set(sampled)) == 96
            assert not loader._order and not runtime.tq.tags
        finally:
            if loader._coordinator_task is not None:
                loader._coordinator_task.cancel()

    asyncio.run(simulate())


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_post_sample_refill_waits_only_for_colocated_publication(runtime, mode):
    async def simulate():
        loader = _build(runtime)
        loader.trainer_mode = mode
        loader._refill_to_watermark()
        for uid in loader.uids[:16]:
            runtime.tq.finish(uid)
        try:
            await loader.sample(1, 16)
            expected = 20 if mode == "colocate_async" else 36
            assert loader._issued == expected
            for uid in loader.uids[16:20]:
                runtime.tq.finish(uid)
            assert await loader.count_sampleable(1) == 4
            assert loader._issued == expected
            assert await loader.count_sampleable(2) == 4
            assert loader._issued == 36
        finally:
            if loader._coordinator_task is not None:
                loader._coordinator_task.cancel()

    asyncio.run(simulate())


def test_consumed_uid_cannot_be_dispatched_again(runtime):
    loader = _build(runtime)
    loader._refill_to_watermark()
    for uid in loader.uids[:16]:
        runtime.tq.finish(uid)
    eligible, _, _ = loader.poll_once(1, "train", 16)
    batch = loader.materialize_sampleable(1, "train", eligible, 16)
    runtime.tq.kv_clear(batch.keys, "train")
    loader.global_steps = 2
    with pytest.raises(ValueError, match="distinct new prompt UIDs"):
        loader._register_prompts(_Batch(uid=[loader.uids[0]]), "train")
    assert loader.uids[0] not in runtime.tq.tags
    assert loader._issued == 20


def test_window_slides_only_when_oldest_finishes(runtime):
    loader = _build(runtime, threshold=8)
    loader._refill_to_watermark()
    for uid in loader.uids[4:20]:
        runtime.tq.finish(uid)
    eligible, _, ready = loader.poll_once(1, "train", 16)
    assert ready
    loader.materialize_sampleable(1, "train", eligible, 16)
    loader.global_steps = 2
    assert loader._refill_to_watermark() == 0
    assert loader._issued == 20
    assert loader.poll_once(2, "train", 16) == (set(), {}, False)
    runtime.tq.finish(loader.uids[0])
    loader.poll_once(2, "train", 16)
    assert loader._refill_to_watermark() == 1
    assert loader._issued == 21
    for uid in loader.uids[1:4]:
        runtime.tq.finish(uid)
    loader.poll_once(2, "train", 16)
    assert loader._refill_to_watermark() == 15
    for uid in loader.uids[20:36]:
        runtime.tq.finish(uid)
    eligible, _, ready = loader.poll_once(2, "train", 16)
    assert ready and len(eligible) == 20
    batch = loader.materialize_sampleable(2, "train", eligible, 16)
    assert batch.keys[0] == f"{loader.uids[0]}_0_0"
    assert batch.keys[-1] == f"{loader.uids[31]}_1_0"


@pytest.mark.parametrize("lo,hi", [(0, 2), (0, 0), (2, 3)])
def test_reject_old_partial_or_future_version_without_clearing(runtime, lo, hi):
    loader = _build(runtime)
    loader.global_steps = 3
    loader._refill_to_watermark()
    for uid in loader.uids[:16]:
        runtime.tq.finish(uid, version=2)
    key = f"{loader.uids[15]}_1_0"
    runtime.tq.tags[key].update(min_global_steps=lo, max_global_steps=hi)
    before = set(runtime.tq.tags)
    eligible, _, ready = loader.poll_once(3, "train", 16)
    assert ready
    with pytest.raises(RuntimeError, match="version budget"):
        loader.materialize_sampleable(3, "train", eligible, 16)
    assert set(runtime.tq.tags) == before and len(loader._order) == 20


def test_wait_threshold_and_timeout_preserve_queue(runtime):
    loader = _build(runtime, wait_timeout_s=5)
    loader._refill_to_watermark()
    for uid in loader.uids[4:20]:
        runtime.tq.finish(uid)
    assert loader.poll_once(1, "train", 16)[2]
    before = set(runtime.tq.tags)
    with patch.object(runtime, "time", monotonic=Mock(side_effect=[10, 15])):
        assert not loader.poll_once(2, "train", 16)[2]
        with pytest.raises(TimeoutError, match="unfinished"):
            loader.poll_once(2, "train", 16)
    assert set(runtime.tq.tags) == before


@pytest.mark.parametrize(
    "fault", ["failure", "failed_session", "no_session", "extra_session", "no_row", "extra", "bad_tag"]
)
def test_reject_partial_or_failed_group_before_sampling(runtime, fault):
    loader = _build(runtime)
    loader._refill_to_watermark()
    uid = loader.uids[0]
    runtime.tq.finish(uid)
    tags = runtime.tq.tags
    if fault == "failure":
        tags[uid]["status"] = "failure"
    elif fault == "failed_session":
        tags[f"{uid}_0"]["status"] = "failure"
    elif fault == "no_session":
        del tags[f"{uid}_0"]
    elif fault == "extra_session":
        tags[f"{uid}_2"] = dict(is_session=True, status="finished", session_id=2)
    elif fault == "no_row":
        del tags[f"{uid}_1_0"]
    elif fault == "extra":
        tags[f"{uid}_0_1"] = tags[f"{uid}_0_0"]
    else:
        tags[f"{uid}_1_0"]["status"] = "failure"
    with pytest.raises(RuntimeError):
        loader.poll_once(1, "train", 16)
    assert uid in tags


@pytest.mark.parametrize("fault", ["missing", "wrong_sid", "no_mask"])
def test_tq_payload_checked_before_consuming(runtime, fault):
    loader = _build(runtime)
    loader._refill_to_watermark()
    uid = loader.uids[0]
    runtime.tq.finish(uid)
    key = f"{uid}_0_0"
    if fault == "missing":
        del runtime.tq.fields[key]
    elif fault == "wrong_sid":
        runtime.tq.fields[key]["session_id"] = 1
    else:
        del runtime.tq.fields[key]["response_mask"]
    eligible, _, ready = loader.poll_once(1, "train", 1)
    assert ready
    with pytest.raises(RuntimeError):
        loader.materialize_sampleable(1, "train", eligible, 1)
    assert uid in runtime.tq.tags and uid in loader._order


def test_restore_keeps_dispatch_order(runtime):
    original = _build(runtime)
    original._refill_to_watermark()
    for uid in original.uids[:20]:
        runtime.tq.finish(uid)
    restored = _build(runtime)
    assert restored._reissue_inflight_prompts() == 0
    ready, _, _ = restored.poll_once(1, "train", 16)
    batch = restored.materialize_sampleable(1, "train", ready, 16)
    assert batch.keys[::2] == [f"{uid}_0_0" for uid in original.uids[:16]]


@pytest.mark.parametrize(
    "options",
    [dict(strategy="drop"), dict(threshold=1), dict(window_groups=15), dict(wait_timeout_s=0), dict(total_groups=17)],
)
def test_invalid_options(runtime, options):
    with pytest.raises(ValueError):
        _build(runtime, **options)
