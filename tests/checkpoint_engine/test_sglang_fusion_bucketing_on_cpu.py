# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import asyncio
import weakref

import pytest
import torch

from verl.workers.rollout.sglang.utils.sglang_utils import DEEPSEEK_V4_FUSION_GROUPS, get_named_tensor_buckets


def _tensor(nbytes):
    return torch.empty(nbytes, dtype=torch.uint8)


def _buckets(items, fusion_groups=()):
    async def collect():
        return [bucket async for bucket in get_named_tensor_buckets(iter(items), 1024, fusion_groups)]

    return asyncio.run(collect())


@pytest.mark.parametrize("group", DEEPSEEK_V4_FUSION_GROUPS)
def test_deepseek_v4_fusion_group_stays_in_one_bucket(group):
    prefix = "model.layers.7"
    items = [("filler", _tensor(1000)), *((prefix + suffix, _tensor(64)) for suffix in group)]
    buckets = _buckets(items, DEEPSEEK_V4_FUSION_GROUPS)
    names = [[name for name, _ in bucket] for bucket in buckets]
    assert any(all(prefix + suffix in bucket for suffix in group) for bucket in names)


def test_fusion_grouping_is_opt_in_for_non_deepseek_models():
    name = "model.layers.7.attn.wq_a.weight"
    assert [[item_name for item_name, _ in bucket] for bucket in _buckets([(name, _tensor(64))])] == [[name]]


@pytest.mark.parametrize("size", [1024, 2048])
def test_full_bucket_released_before_next_gather(size):
    def collectives():
        tensor = _tensor(size)
        previous = weakref.ref(tensor)
        yield "large", tensor
        del tensor
        assert previous() is None
        yield "small", _tensor(1)

    async def consume():
        batches = get_named_tensor_buckets(collectives(), 1024)
        batch = await anext(batches)
        assert [name for name, _ in batch] == ["large"]
        del batch
        assert [name for name, _ in await anext(batches)] == ["small"]
        assert await anext(batches, None) is None

    asyncio.run(consume())


def test_deepseek_v4_incomplete_group_fails_loudly():
    with pytest.raises(ValueError, match="never completed"):
        _buckets(
            [("model.layers.7.attn.wq_a.weight", _tensor(64))],
            DEEPSEEK_V4_FUSION_GROUPS,
        )
