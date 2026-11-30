"""CPU checks for the MPK kernel parity harness; the GPU work is faked."""

import importlib.util
import json
import subprocess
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


def test_make_pk_uses_one_request_with_room_for_its_tokens(monkeypatch):
    kp = load()
    seen = {}

    class FakePK:
        @staticmethod
        def get_default_init_parameters():
            return {"max_seq_length": 1, "max_num_pages": 1, "page_size": 1}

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
    kp.make_pk(8)
    assert seen["max_num_batched_requests"] == 1
    assert seen["max_num_batched_tokens"] == 8
    assert seen["max_seq_length"] == kp.MAX_SEQ >= 8
    assert seen["page_size"] % 128 == 0
    kp.make_pk(4, max_num_pages=2)
    assert seen["max_num_pages"] == 2


def test_attention_falls_back_when_the_largest_size_fails(monkeypatch):
    kp = load()
    monkeypatch.setattr(kp.torch, "randn", lambda *a, **k: torch.zeros(16, 4))

    def prefill(qkv, n):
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


def test_reference_with_one_key_returns_its_value():
    kp = load()
    qkv = torch.randn(1, (kp.QH + 2 * kp.KVH) * kp.HD)
    cos, sin = kp.rope_tables(4)
    w = torch.ones(kp.HD)
    empty = torch.zeros(0, kp.KVH, kp.HD)
    out = kp.attention_reference(qkv, 0, empty, empty, w, w, cos, sin)
    _, _, v = kp.split_qkv(qkv)
    expected = v.repeat_interleave(kp.QH // kp.KVH, 1).reshape(1, -1)
    assert torch.allclose(out, expected)


def test_reference_is_causal():
    kp = load()
    qkv = torch.randn(3, (kp.QH + 2 * kp.KVH) * kp.HD)
    later = qkv.clone()
    later[2] = torch.randn_like(later[2])
    cos, sin = kp.rope_tables(16)
    w = torch.ones(kp.HD)
    hist = torch.randn(5, kp.KVH, kp.HD)
    a = kp.attention_reference(qkv, 5, hist, hist, w, w, cos, sin)
    b = kp.attention_reference(later, 5, hist, hist, w, w, cos, sin)
    assert torch.equal(a[:2], b[:2])
    assert not torch.equal(a[2], b[2])


def test_isolated_check_reports_a_crashed_process(monkeypatch):
    kp = load()
    crashed = subprocess.CompletedProcess(
        [], 1, stdout="", stderr="RuntimeError: CUDA error: an illegal memory access\n"
    )
    monkeypatch.setattr(kp.subprocess, "run", lambda *a, **k: crashed)
    assert kp.run_isolated("linear", 0) == {
        "error": "check process exited 1: RuntimeError: CUDA error: an illegal memory access"
    }


def test_isolated_check_returns_the_child_report(monkeypatch):
    kp = load()

    def child(cmd, **kwargs):
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(
            json.dumps({"checks": {"lm_head": {"tasks_64_vs_96": {"all_equal": True}}}})
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(kp.subprocess, "run", child)
    assert kp.run_isolated("lm_head", 0) == {"tasks_64_vs_96": {"all_equal": True}}


def test_reference_takes_other_head_counts():
    kp = load()
    qkv = torch.randn(1, (4 + 2) * kp.HD)
    cos, sin = kp.rope_tables(4)
    w = torch.ones(kp.HD)
    empty = torch.zeros(0, 1, kp.HD)
    out = kp.attention_reference(qkv, 0, empty, empty, w, w, cos, sin, qh=4, kvh=1)
    _, _, v = kp.split_qkv(qkv, 4, 1)
    assert torch.allclose(out, v.repeat_interleave(4, 1).reshape(1, -1))
