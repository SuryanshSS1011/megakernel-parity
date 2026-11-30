"""env_report must write nothing but the JSON report to stdout."""

import importlib.util
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_mirage_prints_do_not_reach_stdout(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "env_report", REPO / "scripts/env_report.py"
    )
    env_report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env_report)

    def get_configurations_from_gpu(index):
        print("sm_cnt: ", 84)
        return 64, 80

    fake = types.SimpleNamespace(
        get_configurations_from_gpu=get_configurations_from_gpu
    )
    monkeypatch.setitem(sys.modules, "mirage", fake)
    monkeypatch.setattr(env_report, "gpu_info", lambda: [{"index": 0}])
    out = env_report.report()
    assert out["mpk_workers_schedulers"] == [[64, 80]]
    assert capsys.readouterr().out == ""
