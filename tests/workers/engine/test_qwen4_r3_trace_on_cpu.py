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
"""Exercise FSDP-Turbo's packed route input and trace without initializing a distributed job."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def engine(monkeypatch):
    class Base:
        def prepare_model_inputs(self, batch):
            return {"input_ids": batch["input_ids"]}, {"pad_size": 1}

    registry = NS(register=lambda **kwargs: lambda cls: cls)
    tu = NS(get_non_tensor_data=lambda data, key, default: data.get(key, default))
    imports = {
        "verl.utils.tensor": NS(tensordict_utils=tu),
        "verl.utils.tensor.torch_dtypes": NS(PrecisionType=None),
        "verl.workers.config.model": NS(get_hf_head_dtype=None),
        "verl.workers.engine.fsdp.models.monkey_patch": NS(supports_packed_cu_seqlens=None),
        "verl.workers.engine.fsdp.utils.fsdp_utils": NS(fsdp2_load_full_state_dict=None),
        "verl.workers.engine.base": NS(EngineRegistry=registry),
        "verl.workers.engine.fsdp.transformer_impl": NS(FSDPEngineWithLMHead=Base),
    }
    for key, value in imports.items():
        monkeypatch.setitem(sys.modules, key, value)
    path = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp/fsdp_turbo_impl.py"
    spec = importlib.util.spec_from_file_location("verl.workers.engine.fsdp.trace_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = module.FSDPTurboEngineWithLMHead()
    engine.model_config = NS(hf_config=NS(model_type="qwen4_moe"))
    engine.rank, engine.mode, engine.use_ulysses_sp = 0, "eval", False
    return engine


def test_r3_trace_only_for_rank_zero_and_first_batch_per_phase(engine, monkeypatch, capsys):
    batch = {
        "input_ids": torch.ones((1, 4), dtype=torch.long),
        "routed_experts": torch.zeros((3, 40, 8), dtype=torch.int16),
        "enable_routing_replay": True,
    }
    monkeypatch.delenv("UA_QWEN4_TRACE", raising=False)
    engine.prepare_model_inputs(batch)
    monkeypatch.setenv("UA_QWEN4_TRACE", "1")
    engine.rank = 1
    engine.prepare_model_inputs(batch)
    engine.rank = 0
    engine.prepare_model_inputs({**batch, "enable_routing_replay": False})
    assert not capsys.readouterr().out
    for phase in ("eval", "train", "eval"):
        engine.mode = phase
        for _ in range(2):
            inputs, _ = engine.prepare_model_inputs(batch)
            assert inputs["routed_experts"].shape == (1, 4, 40, 8)
            assert inputs["routed_experts"].dtype == torch.int32
            assert torch.all(inputs["routed_experts"][0, -1] == -1)
        assert capsys.readouterr().out == (
            f"UA_QWEN4_TRACE event=r3 rank=0 phase={phase} rows=4 layers=40 topk=8 pad=1\n"
        )
