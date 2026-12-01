"""Arm selection, resume rules and results roots in the MPK runner."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "mpk"))
import run_mpk  # noqa: E402


def test_arms_accept_commas_and_colons():
    assert run_mpk.parse_arms("ns,ns_rep") == ["ns", "ns_rep"]
    assert run_mpk.parse_arms("ns:ns_nocache:torch") == ["ns", "ns_nocache", "torch"]


def test_unknown_arm_is_rejected():
    with pytest.raises(SystemExit):
        run_mpk.parse_arms("ns:spec_k9")


def _record(tmp_path, rc, tokens):
    f = tmp_path / "p00__r0.json"
    f.write_text(json.dumps({"returncode": rc, "config": {"max_new_tokens": tokens}}))
    return f


def test_a_launch_is_done_only_with_rc_0_and_the_profile_token_count(tmp_path):
    assert run_mpk.launch_state(_record(tmp_path, 0, 512), 512) == "done"
    assert run_mpk.launch_state(_record(tmp_path, 1, 512), 512) == "failed"
    assert run_mpk.launch_state(_record(tmp_path, 0, 64), 512) == "mismatch"


def test_smoke_and_full_default_to_separate_trees(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_mpk, "run", lambda args: seen.setdefault(args.profile, args.out) and 0)
    for profile in ("smoke", "full"):
        try:
            run_mpk.main(["--mirage-root", ".", "--profile", profile])
        except SystemExit:
            pass
    assert seen["smoke"].endswith("results/mpk_smoke")
    assert seen["full"].endswith("results/mpk")
