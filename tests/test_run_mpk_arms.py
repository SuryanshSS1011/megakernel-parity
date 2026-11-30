"""Arm selection in the MPK runner."""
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
