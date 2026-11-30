"""CPU checks for the MPK kernel parity harness; the GPU work is faked."""

import importlib.util
import sys
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "kernel_parity", REPO / "experiments/mpk/kernel_parity.py"
    )
    kp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kp)
    return kp


def test_make_pk_gives_each_request_a_page(monkeypatch):
    kp = load()
    seen = {}

    class FakePK:
        @staticmethod
        def get_default_init_parameters():
            return {"max_num_pages": 1}

        def __init__(self, **params):
            seen.update(params)

    mirage = types.SimpleNamespace(get_configurations_from_gpu=lambda i: (64, 80))
    monkeypatch.setitem(sys.modules, "mirage", mirage)
    monkeypatch.setitem(sys.modules, "mirage.mpk", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "mirage.mpk.persistent_kernel",
        types.SimpleNamespace(PersistentKernel=FakePK),
    )
    kp.make_pk(8, 8)
    assert seen["max_num_pages"] == 8
    kp.make_pk(4, 1, max_num_pages=4)
    assert seen["max_num_pages"] == 4


def test_attention_falls_back_when_the_largest_size_fails(monkeypatch):
    kp = load()
    monkeypatch.setattr(kp.torch, "randn", lambda *a, **k: torch.zeros(16, 4))

    def prefill(qkv, n, page, max_seq):
        if n == 16:
            raise RuntimeError("static assertion failed")
        return torch.ones(n, 4)

    monkeypatch.setattr(kp, "prefill", prefill)
    report = kp.check_attention(None)
    assert report["prefill_16_error"].startswith("RuntimeError")
    assert sorted(k for k in report if "_vs_" in k) == [
        "prefill_1_vs_8",
        "prefill_2_vs_8",
        "prefill_4_vs_8",
    ]
    assert report["prefill_4_vs_8"]["all_equal"]
