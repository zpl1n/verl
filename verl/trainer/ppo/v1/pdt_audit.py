# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Identity checks at the replay and actor dispatch boundaries of a single-turn PDT run."""

import hashlib
import time
from contextlib import contextmanager


def trace_keys(stage, step, keys):
    # TQ keys include both session and trajectory indices. Never log raw UIDs.
    ids = [hashlib.sha256(key.encode()).hexdigest()[:32] for key in keys]
    print(f"UA_QWEN4_TRACE event=pdt_keys step={step} stage={stage} ids={','.join(ids)}", flush=True)


@contextmanager
def handoff(direction, step):
    start = time.perf_counter_ns()
    yield
    elapsed = time.perf_counter_ns() - start
    print(f"UA_QWEN4_TRACE event=pdt_handoff step={step} direction={direction} elapsed_ns={elapsed}", flush=True)


class BatchAudit:
    """Fail before an actor RPC if its non-padding rows differ from the sampled batch."""

    def __init__(self):
        self.seen = set()
        self.step = 0
        self.pending = None

    def sample(self, step, batch):
        keys = list(batch.keys)
        trace_keys("sampled", step, keys)
        if self.pending is not None or step != self.step + 1:
            raise RuntimeError("PDT requires exactly one batch per synchronous step")
        if len(keys) != 32 or len(set(keys)) != 32 or self.seen.intersection(keys):
            raise RuntimeError("Missing or repeated PDT trajectory in replay")
        if batch.partition_id != "train" or len(batch.tags) != len(keys) or any(
            tag.get("is_padding") or tag.get("min_global_steps") != step - 1 or tag.get("max_global_steps") != step - 1
            for tag in batch.tags
        ):
            raise RuntimeError("Invalid PDT partition or stale trajectory")
        self.step = step
        self.pending = set(keys)

    def dispatch(self, train, batch):
        keys = [k for k, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding")]
        trace_keys("dispatch", self.step, keys)
        if (
            self.pending is None
            or batch.partition_id != "train"
            or len(keys) != len(self.pending)
            or set(keys) != self.pending
            or batch.extra_info.get("epochs") != 1
        ):
            raise RuntimeError("Lost, repeated or unexpected PDT trajectory at actor dispatch")
        self.seen.update(keys)
        self.pending = None
        result = train(batch)
        trace_keys("trained", self.step, keys)
        return result
