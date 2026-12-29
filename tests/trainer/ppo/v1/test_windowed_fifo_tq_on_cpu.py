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
"""Run only in an isolated, empty TransferQueue environment."""

import asyncio
from types import SimpleNamespace

import numpy as np
import torch
import transfer_queue as tq
from omegaconf import OmegaConf

from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.streaming_dataloader import resolve_streaming_dataloader_cls
from verl.utils.tensor import tensordict_utils as tu


def complete(indices, version):
    uids = [f"test{i:03d}" for i in indices]
    pairs = [(uid, sid) for uid in uids for sid in (0, 1)]
    values = tu.get_tensordict(
        {
            "uid": np.array([uid for uid, _ in pairs], dtype=object),
            "session_id": torch.tensor([sid for _, sid in pairs]),
            "input_ids": torch.ones((len(pairs), 3), dtype=torch.long),
            "responses": torch.ones((len(pairs), 1), dtype=torch.long),
            "response_mask": torch.ones((len(pairs), 1), dtype=torch.long),
        }
    )
    tq.kv_batch_put(
        partition_id="train",
        keys=[tq_schema.trajectory_key(uid, sid, 0) for uid, sid in pairs],
        fields=values,
        tags=[
            dict(status="success", uid=uid, min_global_steps=version, max_global_steps=version) for uid, sid in pairs
        ],
    )
    tq.kv_batch_put(
        partition_id="train",
        keys=[tq_schema.session_key(uid, sid) for uid, sid in pairs],
        tags=[tq_schema.session_tag(tq_schema.SESSION_FINISHED, sid) for uid, sid in pairs],
    )
    tq.kv_batch_put(partition_id="train", keys=uids, tags=[{"status": "finished"} for _ in uids])


async def run():
    custom = {"path": "pkg://verl.trainer.ppo.v1.windowed_fifo", "name": "WindowedFIFO"}
    config = OmegaConf.create(
        {
            "trainer": {
                "v1": {
                    "trainer_mode": "colocate_async",
                    "colocate_async": {"watermark_batches": 1.25},
                    "sampler": {"custom_sampler": custom},
                }
            },
            "data": {"train_batch_size": 16},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )
    cls = resolve_streaming_dataloader_cls(config)
    obj = cls.__new__(cls)
    obj.global_steps = 0
    obj.trainer_mode = "colocate_async"
    obj.config = config
    obj._init_replay_state(
        max_off_policy_strategy="wait",
        max_off_policy_threshold=2,
        sampler_kwargs={"window_groups": 20, "total_groups": 48},
        poll_interval=0.05,
    )
    obj._init_refill_policy()
    obj._train_state_ready = True
    obj.agent_loop_manager = SimpleNamespace(generate_sequences=lambda _batch: None)
    obj._next_train_batch = lambda n: tu.get_tensordict(
        {
            "uid": np.array([f"test{i:03d}" for i in range(obj._issued, obj._issued + n)], dtype=object),
            "row": torch.arange(n),
        }
    )
    assert not (tq.kv_list() or {}).get("train")
    obj._refill_to_watermark()
    assert obj._issued == 20
    sampled = []
    try:
        for step, ids in enumerate([list(range(4, 20)), list(range(4)) + list(range(20, 32)), list(range(32, 48))], 1):
            if step == 2:
                complete(range(4), 0)
                assert await obj.count_sampleable(step) == 4 and obj._issued == 36
            if step == 3:
                assert await obj.count_sampleable(step) == 0 and obj._issued == 48
            complete([i for i in reversed(ids) if i >= 4], step - 1)
            assert await obj.count_sampleable(step) == 16
            batch, _, count = await obj.sample(step, 16)
            assert batch.keys == [f"test{i:03d}_{sid}_0" for i in ids for sid in (0, 1)]
            assert count == 32 and obj._issued == (20, 36, 48)[step - 1]
            sampled.extend(batch.keys)
            tq.kv_clear(keys=batch.keys, partition_id="train")
            print(f"step={step} emitted={obj._issued} selected={count} outstanding={len(obj._order)}", flush=True)
        assert len(sampled) == len(set(sampled)) == 96
        assert not obj._order and not (tq.kv_list() or {}).get("train")
        print("PASS 48 groups, 96 unique rows, no outstanding work", flush=True)
    finally:
        if obj._coordinator_task is not None:
            obj._coordinator_task.cancel()


def test_windowed_fifo_real_queue():
    """Check 20/36/48 admissions, not just a simulated tag dictionary."""
    tq.init()
    try:
        asyncio.run(run())
    finally:
        tq.close()


if __name__ == "__main__":
    import ray

    ray.init(num_cpus=4, include_dashboard=False, object_store_memory=512 * 1024 * 1024)
    try:
        test_windowed_fifo_real_queue()
    finally:
        ray.shutdown()
