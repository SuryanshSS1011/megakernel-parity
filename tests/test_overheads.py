"""CPU tests for scripts/overheads.py on tiny synthetic arms and records."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import overheads


def test_median_ratio_pools_records_of_common_prompts():
    base = {"a": [1.0, 3.0], "b": [2.0], "only_base": [100.0]}
    var = {"a": [2.0], "b": [4.0, 6.0], "only_var": [0.0]}
    r = overheads.compare(base, var, resamples=200)
    # common prompts a, b: base pool [1, 3, 2] -> 2, variant pool [2, 4, 6] -> 4
    assert r["n_prompts"] == 2
    assert r["baseline_ms"] == 2.0 and r["variant_ms"] == 4.0
    assert abs(r["overhead"] - 1.0) < 1e-12


def test_bootstrap_of_a_uniform_slowdown_is_exact():
    base = {f"p{i}": [1.0 + i, 2.0 + i] for i in range(10)}
    var = {p: [1.25 * v for v in vs] for p, vs in base.items()}
    r = overheads.compare(base, var, resamples=500)
    assert abs(r["overhead"] - 0.25) < 1e-12
    assert abs(r["ci_lo"] - 0.25) < 1e-12 and abs(r["ci_hi"] - 0.25) < 1e-12


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    base = {f"p{i}": [10.0] for i in range(20)}
    var = {f"p{i}": [10.0 + (i % 5)] for i in range(20)}
    prompts = sorted(base)
    ci1 = overheads.bootstrap_ci(base, var, prompts, resamples=400)
    ci2 = overheads.bootstrap_ci(base, var, list(reversed(prompts)), resamples=400)
    assert ci1 == ci2
    est = overheads.median_ratio(base, var, prompts)
    assert ci1[0] <= est <= ci1[1] and ci1[0] < ci1[1]


def test_loaders_read_the_committed_record_shapes(tmp_path):
    hz = tmp_path / "hazy" / overheads.H100 / "e3_x"
    hz.mkdir(parents=True)
    (hz / "mk__p00__r0.json").write_text(
        json.dumps({"prompt_id": "p00", "returncode": 0, "seconds": 0.512})
    )
    (hz / "mk__p00__r1.json").write_text(
        json.dumps({"prompt_id": "p00", "returncode": 1, "seconds": 9.0})
    )
    (hz / "torch__p00__r0.json").write_text(
        json.dumps({"prompt_id": "p00", "returncode": 0, "seconds": 9.0})
    )
    assert overheads.load_hazy(tmp_path) == {"e3_x": {"p00": [2.0]}}

    co = tmp_path / "cohere" / overheads.H100 / "stock_bs8"
    co.mkdir(parents=True)
    entry = {
        "prompt_id": "p00",
        "reps": [{"tpot_ms": 4.0}, {"tpot_ms": 5.0}],
        "bs8": {"tpot_ms": 9.0},
    }
    (co / "run.json").write_text(json.dumps({"meta": {}, "results": [entry]}))
    bs1, bs8 = overheads.load_cohere_repeat(tmp_path)
    assert bs1 == {"stock_bs8": {"p00": [4.0, 5.0]}}
    assert bs8 == {"stock_bs8": {"p00": [9.0]}}

    mp = tmp_path / "mpk_3b0132d" / "GPU" / "Model" / "ns"
    mp.mkdir(parents=True)
    rec = {
        "prompt_id": "p00",
        "returncode": 0,
        "latency_ms_per_token": 3.5,
        "kernel_seconds": 17.0,
    }
    (mp / "p00__r0.json").write_text(json.dumps(rec))
    (mp / "p01__r0.json").write_text(
        json.dumps(rec | {"prompt_id": "p01", "latency_ms_per_token": None})
    )
    lat, ks = overheads.load_mpk(tmp_path)[("GPU", "Model", "ns")]
    assert lat == {"p00": [3.5]} and ks == {"p00": [17.0]}
