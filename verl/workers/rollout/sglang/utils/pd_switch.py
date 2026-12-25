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

"""Synchronous rollout routing with stable actor identities across SGLang role changes."""

import asyncio
from contextlib import asynccontextmanager


class PDRouteTable:
    """Keep actor/IPC slots fixed. Publish the next roles only after every affected engine has switched."""

    def __init__(self, ports, interval):
        if type(interval) is not int or interval < 1:
            raise ValueError("PD switch interval must be a positive integer")
        if len(ports) < 2 or len(set(ports)) != len(ports) or not all(0 < p < 65536 for p in ports):
            raise ValueError("Each switchable server needs its own bootstrap port")
        self.ports = tuple(ports)
        self.interval = interval
        self.roles = ("prefill",) + ("decode",) * (len(ports) - 1)
        self.step = None
        self.failed = False
        self.active = 0
        self.sequence = 0
        self._lock = asyncio.Lock()

    def _layout(self, step):
        base = ("prefill",) + ("decode",) * (len(self.ports) - 1)
        if not (step // self.interval) % 2:
            return base
        if len(base) == 2:
            return ("decode", "prefill")
        return (*base[:-1], "prefill")

    async def _advance(self, step, switch):
        if type(step) is not int or step < 0 or (self.step is not None and step < self.step):
            raise RuntimeError(f"Invalid PD weight version {step}, previous={self.step}")
        if self.active:
            raise RuntimeError("Outstanding PD requests at a synchronous weight boundary")
        desired = self._layout(step)
        # Check every peer's weight version, including engines that keep their role.
        # Once a commit RPC is in flight an exception may leave a partial change.
        # Never route to this replica again if we cannot establish its actual state.
        try:
            for prepare in (True, False):
                for slot, (old, new) in enumerate(zip(self.roles, desired, strict=True)):
                    if prepare or old != new:
                        await switch(slot, old, new, step, prepare)
        except BaseException:
            self.failed = True
            raise
        self.roles = desired
        self.step = step
        self.sequence = 0

    @asynccontextmanager
    async def pair(self, step, switch):
        async with self._lock:
            if self.failed:
                raise RuntimeError("PD role switch failed. Restart the replica before dispatch.")
            if step is None or self.step != step:
                await self._advance(step, switch)
            ps = [i for i, role in enumerate(self.roles) if role == "prefill"]
            ds = [i for i, role in enumerate(self.roles) if role == "decode"]
            p, d = ps[(self.sequence // len(ds)) % len(ps)], ds[self.sequence % len(ds)]
            self.sequence += 1
            self.active += 1
        try:
            yield p, d, self.ports[p]
        finally:
            self.active -= 1
