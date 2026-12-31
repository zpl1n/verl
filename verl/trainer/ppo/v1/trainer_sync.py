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
import logging
import os
from contextlib import nullcontext
from functools import partial

import ray

from verl.trainer.ppo.v1.pdt_audit import BatchAudit, handoff
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.profiler import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    """Synchronous PPO trainer
    1. Trainer and rollout are colocated
    2. Partial rollout is disabled
    """

    _pdt_audit = None

    def on_init_end(self):
        rollout = self.config.actor_rollout_ref.rollout
        if (rollout.get("custom") or {}).get("qwen4_pdt_mode"):
            if self.parameter_sync_step != 1 or not rollout.free_cache_engine:
                raise ValueError("PDT needs a synchronous full batch and free_cache_engine")
            self._pdt_audit = BatchAudit()
        # update weights after loading checkpoint
        self.checkpoint_manager.update_weights(self.global_steps)

    def _sample_replay(self, **kwargs):
        result = super()._sample_replay(**kwargs)
        if self._pdt_audit and kwargs["partition_id"] == "train":
            self._pdt_audit.sample(self.global_steps, result[0])
        return result

    def _run_role_updates(self, batch, train, **dispatch_kwargs):
        if self._pdt_audit and dispatch_kwargs["mesh_name"] == "actor":
            train = partial(self._pdt_audit.dispatch, train)
        return super()._run_role_updates(batch, train, **dispatch_kwargs)

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            # wake up all replicas to update weights
            if self._pdt_audit and (self._pdt_audit.pending is not None or self._pdt_audit.step != self.global_steps):
                raise RuntimeError("No completed PDT actor dispatch for this step")
            with handoff("to_rollout", self.global_steps) if self._pdt_audit else nullcontext():
                self.checkpoint_manager.update_weights(self.global_steps)

    def on_train_end(self):
        """Drain this run's four PDT engines after the final synchronous publication."""
        if self._pdt_audit is None:
            return
        rollout = self.config.actor_rollout_ref.rollout
        custom = rollout.custom or {}
        if not (
            custom.get("qwen4_npu_pd") is True
            and custom.get("qwen4_pdt_mode") == "cycle"
            and rollout.name == "sglang"
            and rollout.tensor_model_parallel_size == 2
        ):
            return

        # Only the prefill ingress is registered. It already owns the three decode handles.
        registry = ray.get(self.llm_server_manager.get_server_registry.remote(), timeout=30)
        if len(registry) != 1:
            raise RuntimeError(f"Expected one PDT ingress at shutdown, got {len(registry)}")
        ingress = next(iter(registry.values()))
        version = self.global_steps - 1  # fit increments the step before on_train_end
        receipts = ray.get(ingress.shutdown_pd_group.remote(version), timeout=60)
        if receipts != [[0, 0]] * 4:
            raise RuntimeError(f"Incomplete PDT scheduler shutdown: {receipts}")
        for slot, codes in enumerate(receipts):
            print(
                f"UA_QWEN4_TRACE event=pd_shutdown version={version} slot={slot} exitcodes={codes[0]},{codes[1]}",
                flush=True,
            )

    def on_sample_end(self):
        # sleep all replicas to discard weights and kv cache
        with handoff("to_train", self.global_steps) if self._pdt_audit else nullcontext():
            self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()
