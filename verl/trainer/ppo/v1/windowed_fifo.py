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
"""Bounded FIFO for async training with one trajectory per rollout session."""

import math
import time
from collections import defaultdict

import transfer_queue as tq
from tensordict.tensorclass import NonTensorData

from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync


class WindowedFIFO(StreamingDataloaderAsync):
    """Select complete groups in dispatch order, allowing bounded overtaking.

    Configure trainer.v1.sampler.custom_sampler with path
    pkg://verl.trainer.ppo.v1.windowed_fifo and name WindowedFIFO. Use wait
    with a version threshold >= 2. sampler_kwargs.window_groups bounds both
    outstanding groups and how far ahead of an unfinished group we can
    dispatch or sample. The upper dispatch ordinal is exclusive.
    wait_timeout_s bounds a pending train request, excluding optimizer time.
    total_groups optionally caps dispatch for finite runs on cycling datasets.
    """

    def _init_refill_policy(self):
        super()._init_refill_policy()
        if self.max_off_policy_strategy != "wait" or self.max_off_policy_threshold is None:
            raise ValueError("WindowedFIFO requires max_off_policy_strategy=wait and max_off_policy_threshold >= 2")
        batch = self.config.data.train_batch_size
        options = self.sampler_kwargs
        self.window_groups = options.get("window_groups", 2 * batch)
        self.total_groups = options.get("total_groups")
        self.wait_timeout_s = options.get("wait_timeout_s", 600)
        if type(self.window_groups) is not int or self.window_groups < batch:
            raise ValueError("window_groups must cover a full training batch")
        if self.total_groups is not None and (
            type(self.total_groups) is not int or self.total_groups <= 0 or self.total_groups % batch
        ):
            raise ValueError("total_groups must be a positive multiple of train_batch_size")
        if type(self.wait_timeout_s) not in (int, float) or not 0 < self.wait_timeout_s < math.inf:
            raise ValueError("wait_timeout_s must be finite and positive")
        self.max_outstanding_groups = min(self.max_outstanding_groups or self.window_groups, self.window_groups)
        self._order = {}
        self._seen_uids = set()
        self._issued = 0
        self._last_sampled_step = 0
        self._waiting_since = None

    def _admission_room(self):
        # The coordinator attempts a refill immediately after sampling, before
        # the colocated trainer has paused generation or published new weights.
        # Keep polling existing groups, but wait for the next trainer request
        # before consuming any more input. Step zero is initial warmup.
        if self.trainer_mode == "colocate_async" and 0 < self._last_sampled_step >= self.global_steps:
            return 0
        # Consuming younger groups does not advance the oldest unfinished
        # dispatch ordinal. Bound the fetch itself so no input rows are lost.
        first = min(
            (seq for uid, (seq, _) in self._order.items() if uid not in self.finished_keys["train"]),
            default=self._issued,
        )
        room = min(self.max_outstanding_groups - len(self._order), first + self.window_groups - self._issued)
        if self.total_groups is not None:
            room = min(room, self.total_groups - self._issued)
        return max(0, room)

    def _refill_exact(self, num_prompts):
        submitted = super()._refill_exact(min(num_prompts, self._admission_room()))
        if self._issued == self.total_groups:
            self.input_exhausted = True
        return submitted

    def _register_prompts(self, batch, partition_id):
        if partition_id != "train":
            return super()._register_prompts(batch, partition_id)
        keys = list(batch["uid"])
        if (
            len(set(keys)) != len(keys)
            or self._seen_uids.intersection(keys)
            or any(not uid or "_" in uid for uid in keys)
        ):
            raise ValueError("Expected distinct new prompt UIDs without underscores")
        if len(keys) > self._admission_room():
            raise RuntimeError("Prompt dispatch exceeds the WindowedFIFO admission window")
        # Background refill runs immediately after sampling, sometimes before
        # the first step. Age requests from the first batch they can enter.
        step = max(self.global_steps, self._last_sampled_step + 1)
        dispatch = {uid: (self._issued + i, step) for i, uid in enumerate(keys)}
        tags = [
            dict(tq_schema.prompt_tag(tq_schema.PROMPT_PENDING, self.global_steps), fifo_seq=seq, fifo_step=step)
            for seq, _ in dispatch.values()
        ]
        # Persist ordinals with the prompt in the same TQ write as its fields.
        fields = batch.select(*[k for k in batch.keys() if not isinstance(batch.get(k), NonTensorData)])
        tq.kv_batch_put(keys=keys, partition_id=partition_id, tags=tags, fields=fields)
        self._order.update(dispatch)
        self._seen_uids.update(keys)
        self._issued += len(keys)

    def _reissue_inflight_prompts(self, partition_id="train"):
        items = (tq.kv_list(partition_id) or {}).get(partition_id, {})
        prompts = {key: tag for key, tag in items.items() if tq_schema.is_prompt_tag(tag)}
        self._order = {uid: (tag.get("fifo_seq"), tag.get("fifo_step")) for uid, tag in prompts.items()}
        self._last_sampled_step = self.global_steps
        self._issued = self.global_steps * self.config.data.train_batch_size + len(prompts)
        if any(
            type(seq) is not int or not 0 <= seq < self._issued or type(step) is not int or step < 1
            for seq, step in self._order.values()
        ) or len({seq for seq, _ in self._order.values()}) != len(prompts):
            raise ValueError("Cannot restore missing or invalid WindowedFIFO dispatch order")
        if self.total_groups is not None and self._issued > self.total_groups:
            raise ValueError("Restored dispatch count exceeds total_groups")
        self._seen_uids.update(prompts)
        self._waiting_since = None
        return super()._reissue_inflight_prompts(partition_id)

    def _keys(self, uid):
        return [tq_schema.trajectory_key(uid, sid, 0) for sid in range(self.default_rollout_n)]

    def _complete_groups(self):
        failed = self.failure_keys["train"] | self.failure_session_keys["train"]
        if failed:
            raise RuntimeError(f"WindowedFIFO rollout failure: {sorted(failed)[:3]}")
        active = self.pending_keys["train"] | self.running_keys["train"]
        finished = self.finished_keys["train"]
        if active | finished != self._order.keys():
            raise RuntimeError("WindowedFIFO lost or unexpected prompt markers")
        # A framework can mark a prompt finished after only one successful
        # session. Never treat this as a complete GRPO group.
        done = defaultdict(set)
        for key in self.finished_session_keys["train"]:
            done[tq_schema.uid_of(key)].add(key)
        running = {tq_schema.uid_of(key) for key in self.running_session_keys["train"]}
        rows = defaultdict(set)
        for key in self.partitions["train"]:
            rows[tq_schema.uid_of(key)].add(key)
        for uid in finished:
            sessions = {tq_schema.session_key(uid, sid) for sid in range(self.default_rollout_n)}
            if uid in running or sessions != done[uid] or rows[uid] != set(self._keys(uid)):
                raise RuntimeError(f"Incomplete or unexpected terminal group {uid}")
            for key in rows[uid]:
                tag = self.partitions["train"][key]
                lo, hi = tag.get("min_global_steps"), tag.get("max_global_steps")
                if (
                    tag.get("status") != "success"
                    or tag.get("uid") != uid
                    or tag.get("is_padding")
                    or type(lo) is not int
                    or type(hi) is not int
                    or not 0 <= lo <= hi
                ):
                    raise RuntimeError(f"Invalid trajectory metadata for {key}")
        return active, finished

    def poll_once(self, global_steps, partition_id, target_count):
        if partition_id != "train":
            return super().poll_once(global_steps, partition_id, target_count)
        if target_count > self.max_outstanding_groups:
            raise ValueError("Requested group count exceeds the FIFO window")
        # Skip default failure/staleness eviction. Pending work can cross a
        # step boundary, but failed or incomplete terminal groups are errors.
        self._sync_metadata_from_transfer_queue()
        active, ready = self._complete_groups()
        if active:
            first, step = min(self._order[uid] for uid in active)
            ceiling = first + self.window_groups
            ready = {uid for uid in ready if self._order[uid][0] < ceiling}
            if global_steps - step + 1 >= self.max_off_policy_threshold:
                ready = set()
        enough = len(ready) >= target_count
        if target_count and not enough:
            if self.input_exhausted and not active and ready:
                raise RuntimeError("WindowedFIFO input exhausted with an incomplete final batch")
            now = time.monotonic()
            if self._waiting_since is None:
                self._waiting_since = now
            if now - self._waiting_since >= self.wait_timeout_s:
                raise TimeoutError(
                    f"WindowedFIFO timed out at step {global_steps}: ready={len(ready)}/{target_count}, "
                    f"unfinished={sorted(active, key=self._order.get)[:3]}"
                )
        else:
            self._waiting_since = None
        return ready, {}, enough

    def materialize_sampleable(self, global_steps, partition_id, sampleable_keys, batch_size):
        if partition_id != "train":
            return super().materialize_sampleable(global_steps, partition_id, sampleable_keys, batch_size)
        if not sampleable_keys <= self.finished_keys["train"] or len(sampleable_keys) < batch_size:
            raise RuntimeError("WindowedFIFO requires a complete batch from the current poll")
        selected = sorted(sampleable_keys, key=self._order.get)[:batch_size]
        keys = [key for uid in selected for key in self._keys(uid)]
        snapshot = {key: self.partitions[partition_id][key] for key in keys}
        # The newest published weights at the start of trainer step t are t-1.
        # A resumed request can end on fresh weights yet contain older tokens.
        # Reject the entire batch before consuming any out-of-budget group.
        latest = global_steps - 1
        for key, tag in snapshot.items():
            lo, hi = tag["min_global_steps"], tag["max_global_steps"]
            if hi > latest or latest - lo >= self.max_off_policy_threshold:
                raise RuntimeError(
                    f"WindowedFIFO version budget exceeded for {key}: weights={lo}..{hi}, "
                    f"latest={latest}, max_lag={self.max_off_policy_threshold - 1}"
                )
        # Presence of a success tag alone does not prove there is a readable
        # trajectory. Check the payload before clearing any prompt markers.
        fields = tq.kv_exists(keys=keys, partition_id=partition_id)
        required = {"uid", "session_id", "input_ids", "responses", "response_mask"}
        for key in keys:
            if not required.issubset(fields.get(key, ())):
                raise RuntimeError(f"Missing training fields for {key}")
        data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["uid", "session_id"])
        # TensorDict may return a NonTensorStack for either identity column.
        uids, sids = (v.tolist() if hasattr(v, "tolist") else v for v in (data["uid"], data["session_id"]))
        actual = [tq_schema.trajectory_key(uid, sid, 0) for uid, sid in zip(uids, sids, strict=True)]
        if actual != keys:
            raise RuntimeError("WindowedFIFO trajectory payload count or identity mismatch")
        batch = self._materialize_batch(partition_id, selected, snapshot)
        for uid in selected:
            del self._order[uid]
        self._last_sampled_step = global_steps
        return batch
