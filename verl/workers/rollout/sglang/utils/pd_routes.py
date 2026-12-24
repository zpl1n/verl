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

"""Reassemble SGLang prefill/decode results for rollout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from verl.workers.rollout.replica import TokenOutput


def join_pd_outputs(
    prefill: TokenOutput,
    decode: TokenOutput,
    *,
    prompt_len: int,
    replay: bool,
    global_steps: int | None,
) -> TokenOutput:
    """Keep decode's response and align route rows to prompt + output[:-1]."""
    if not decode.token_ids:
        # A zero-token abort may have no routes, or only the discarded prompt.
        decode.routed_experts = None
        return decode

    p_step = prefill.extra_fields.get("global_steps")
    d_step = decode.extra_fields.get("global_steps")
    if (p_step, d_step) != (global_steps, global_steps):
        raise ValueError(
            f"SGLang PD weight version mismatch (dispatch={global_steps}, prefill={p_step}, decode={d_step})"
        )
    if not replay:
        return decode

    # Prefill sampled the handoff token. Its last prompt row predicts that
    # token, and decode owns one row for each subsequent token.
    prefix = prefill.routed_experts
    suffix = decode.routed_experts
    decode_len = len(decode.token_ids) - 1
    if prefix is None or prefix.ndim != 3 or len(prefix) != prompt_len:
        raise ValueError(
            f"SGLang PD prefill routed_experts expected {prompt_len} rows, got {getattr(prefix, 'shape', None)}"
        )
    if suffix is None and decode_len == 0:
        decode.routed_experts = prefix
        return decode
    expected = (decode_len, *prefix.shape[1:])
    if suffix is None or suffix.shape != expected:
        raise ValueError(
            f"SGLang PD decode routed_experts expected shape {expected}, got {getattr(suffix, 'shape', None)}"
        )
    decode.routed_experts = np.concatenate((prefix, suffix), axis=0) if decode_len else prefix
    return decode
