import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "margins"))
import margin_at_divergence as m  # noqa: E402


def test_divergence_row_ranks_margin_against_prefix():
    # positions 0..2 agree with wide margins, position 3 is a near-tie between tokens 1 and 2
    logits = torch.zeros(4, 8)
    logits[0, 0], logits[1, 1], logits[2, 2] = 5.0, 4.0, 3.0
    logits[3, 1], logits[3, 2] = 2.0, 1.9
    row = m.divergence_row(logits, 3, [0, 1, 2, 1], [0, 1, 2, 2])
    assert row["fp32_rank_a"] == 0 and row["fp32_rank_b"] == 1
    assert row["fp32_top2_margin"] == pytest.approx(0.1)
    assert row["margin_percentile_in_prefix"] == 0.0
    assert row["prefix_margin_median"] == pytest.approx(4.0)


def test_pick_filters_arm_rep_and_failures():
    runs = [
        dict(arm="ns_rep", rep=0, prompt_id="p0", returncode=0),
        dict(arm="ns_rep", rep=1, prompt_id="p0", returncode=0),
        dict(arm="ns_rep", rep=1, prompt_id="p1", returncode=1),
        dict(arm="ns", rep=1, prompt_id="p2", returncode=0),
    ]
    assert list(m.pick(runs, "ns_rep", 1)) == ["p0"]


def test_summarize_counts_near_ties():
    rows = [dict(fp32_rank_a=0, fp32_rank_b=1, first_divergence=10, fp32_top2_margin=0.1,
                 margin_percentile_in_prefix=0.0, prompt_length_matches=True),
            dict(fp32_rank_a=0, fp32_rank_b=7, first_divergence=30, fp32_top2_margin=3.0,
                 margin_percentile_in_prefix=0.5, prompt_length_matches=False)]
    s = m.summarize(rows)
    assert s["divergences"] == 2 and s["both_in_fp32_top2"] == 1
    assert s["median_first_divergence"] == 20 and s["prompt_length_mismatches"] == 1
