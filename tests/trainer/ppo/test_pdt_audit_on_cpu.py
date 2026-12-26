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
"""No Ray, torch or accelerator required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

path = Path(__file__).resolve().parents[3] / "verl/trainer/ppo/v1/pdt_audit.py"
spec = importlib.util.spec_from_file_location("pdt_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def batch(version=0):
    return SimpleNamespace(
        keys=[f"uid-{i // 2}_{i % 2}_0" for i in range(32)],
        tags=[{"min_global_steps": version, "max_global_steps": version} for _ in range(32)],
        partition_id="train",
        extra_info={"epochs": 1},
    )


def test_padding_order_and_exactly_once(capsys):
    check = audit.BatchAudit()
    b = batch()
    check.sample(1, b)
    b.keys.reverse()
    b.keys.append("padding")
    b.tags.append({"is_padding": True})
    train = Mock(return_value={"metrics": {}})
    assert check.dispatch(train, b) == {"metrics": {}}
    with pytest.raises(RuntimeError, match="dispatch"):
        check.dispatch(train, b)
    train.assert_called_once_with(b)
    with pytest.raises(RuntimeError, match="replay"):
        check.sample(2, batch(1))
    out = capsys.readouterr().out
    assert "uid-" not in out and "stage=trained" in out


@pytest.mark.parametrize("fault", ["drop", "replace", "foreign", "epoch"])
def test_wrong_dispatch_never_reaches_actor(fault):
    check = audit.BatchAudit()
    b = batch()
    check.sample(1, b)
    if fault == "drop":
        b.keys.pop()
        b.tags.pop()
    elif fault == "replace":
        b.keys[0] = b.keys[1]
    elif fault == "foreign":
        b.keys[0] = "unplanned"
    else:
        b.extra_info["epochs"] = 2
    train = Mock()
    with pytest.raises(RuntimeError, match="dispatch"):
        check.dispatch(train, b)
    train.assert_not_called()


def test_stale_or_failed_training_never_acknowledged(capsys):
    check = audit.BatchAudit()
    with pytest.raises(RuntimeError, match="stale"):
        check.sample(1, batch(1))
    check.sample(1, batch())
    with pytest.raises(ValueError):
        check.dispatch(Mock(side_effect=ValueError), batch())
    assert "stage=trained" not in capsys.readouterr().out
