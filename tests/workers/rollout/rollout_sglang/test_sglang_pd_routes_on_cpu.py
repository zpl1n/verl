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

from types import SimpleNamespace

import numpy as np
import pytest

from verl.workers.rollout.sglang.utils.pd_routes import join_pd_outputs


def _output(routes, tokens=(), step=7):
    return SimpleNamespace(
        token_ids=list(tokens),
        log_probs=[-0.1] * len(tokens),
        routed_experts=routes,
        stop_reason="stop",
        extra_fields={"global_steps": step, "response_topk_ids": [[t] for t in tokens]},
    )


def _routes(rows):
    return np.arange(rows * 6, dtype=np.int32).reshape(rows, 2, 3)


def test_pd_routes_align_with_prompt_and_all_but_last_output_token():
    routes = _routes(5)
    prefill = _output(routes[:3])
    decode = _output(routes[3:], [10, 11, 12])
    result = join_pd_outputs(prefill, decode, prompt_len=3, replay=True, global_steps=7)
    assert result is decode
    np.testing.assert_array_equal(result.routed_experts, routes)
    assert result.token_ids == [10, 11, 12]
    assert result.log_probs == [-0.1] * 3
    assert result.extra_fields["response_topk_ids"] == [[10], [11], [12]]


@pytest.mark.parametrize("suffix", [None, _routes(0)])
def test_pd_single_token_requires_only_prompt_routes(suffix):
    prompt = _routes(3)
    result = join_pd_outputs(_output(prompt), _output(suffix, [10]), prompt_len=3, replay=True, global_steps=7)
    np.testing.assert_array_equal(result.routed_experts, prompt)


def test_pd_empty_abort_can_retry_without_routes_across_weight_update():
    decode = _output(_routes(0), step=8)
    decode.stop_reason = "abort"
    result = join_pd_outputs(_output(_routes(3)), decode, prompt_len=3, replay=True, global_steps=7)
    assert result.stop_reason == "abort" and not result.token_ids
    assert result.routed_experts is None


@pytest.mark.parametrize(
    "prefix, suffix, leg",
    [
        (None, _routes(2), "prefill"),
        (_routes(2), _routes(2), "prefill"),
        (_routes(3), None, "decode"),
        (_routes(3), _routes(1), "decode"),
        (_routes(3), _routes(5), "decode"),  # stale prompt rows from decode
        (_routes(3), _routes(2).reshape(2, 3, 2), "decode"),
    ],
)
def test_pd_rejects_misaligned_routes(prefix, suffix, leg):
    with pytest.raises(ValueError, match=f"{leg} routed_experts"):
        join_pd_outputs(_output(prefix), _output(suffix, [10, 11, 12]), prompt_len=3, replay=True, global_steps=7)


@pytest.mark.parametrize("p_step, d_step", [(7, 8), (8, 7), (8, 8), (None, 7)])
def test_pd_rejects_mixed_or_changed_weight_versions_even_without_replay(p_step, d_step):
    with pytest.raises(ValueError, match="weight version mismatch"):
        join_pd_outputs(
            _output(None, step=p_step), _output(None, [10], step=d_step), prompt_len=3, replay=False, global_steps=7
        )


def test_pd_without_replay_preserves_decode_result_before_first_weight_update():
    decode = _output(None, [10, 11], step=None)
    assert join_pd_outputs(_output(None, step=None), decode, prompt_len=3, replay=False, global_steps=None) is decode
