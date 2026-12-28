# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The driver `ultrasim calibrate --type cpu` runs for prefill and decode instances, on a fake vLLM
that its child processes import: the engines it starts, their GPUs and which one it hooks."""

import json

import pytest

from tests.builders import serving_mapping, tiny_hf_config, workload_file
from ultrasim.experiment import Experiment
from ultrasim.frontend.host_spans.drivers import serving

pytestmark = pytest.mark.cpu_only

# Each engine writes the GPUs it sees and whether it is hooked, then finishes a request a step.
_FAKE_VLLM = """
import json, os, pathlib, types

class SamplingParams:
    def __init__(self, **fields):
        pass

class LLM:
    def __init__(self, **options):
        record = {
            "gpus": os.environ["CUDA_VISIBLE_DEVICES"], "is_hooked": "HOST_SPANS_DIR" in os.environ
        }
        directory = pathlib.Path(os.environ["ENGINE_RECORDS"])
        (directory / f"{os.getpid()}.json").write_text(json.dumps(record))
        self.llm_engine = Engine()

class Engine:
    model_config = types.SimpleNamespace(get_vocab_size=lambda: 100)

    def __init__(self):
        self.waiting = []

    def add_request(self, request_id, prompt, params):
        self.waiting.append(request_id)

    def has_unfinished_requests(self):
        return bool(self.waiting)

    def step(self):
        request_id = self.waiting.pop(0)
        return [types.SimpleNamespace(finished=True, request_id=request_id, kv_transfer_params={})]
"""


@pytest.mark.parametrize(
    ("visible", "expected"),
    [
        (None, [("0,1", False), ("2,3", True)]),
        ("7,5,3,1", [("7,5", False), ("3,1", True)]),
    ],
)
def test_disaggregated_driver_runs_engine_per_role(tmp_path, monkeypatch, visible, expected):
    package, records = tmp_path / "fake" / "vllm", tmp_path / "records"
    package.mkdir(parents=True)
    records.mkdir()
    (package / "__init__.py").write_text(_FAKE_VLLM, encoding="utf-8")
    (package / "config.py").write_text("KVTransferConfig = dict\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setenv("ENGINE_RECORDS", str(records))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    # two decode instances on servers this host is not: their GPU nodes name none of its GPUs
    mapping = serving_mapping(
        [
            {"role": "decode", "gpus": [8, 9]},
            {"role": "decode", "gpus": [16, 17]},
            {"role": "prefill", "gpus": [0, 1]},
        ],
        options={"tensor_parallel_size": 2},
    )
    requests = [{"prompt_length": 4, "response_length": 2, "arrival_ns": 0} for _ in range(3)]
    mapping["model"] = str(tiny_hf_config(tmp_path, "qwen3"))
    mapping["workload"]["file"] = str(workload_file(tmp_path, [{"sequences": requests}]))

    spans = serving(Experiment.from_dict(mapping), tmp_path)

    assert spans == tmp_path / "spans"
    engines = [json.loads(path.read_text(encoding="utf-8")) for path in records.iterdir()]
    assert sorted((each["gpus"], each["is_hooked"]) for each in engines) == sorted(expected)
