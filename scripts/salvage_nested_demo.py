"""Backfill run records whose demo output landed in a nested path.

run_mpk.py ran the demo with cwd = the arm directory but passed a relative
--save-tokens path when --out was relative, so the demo wrote
<arm>/<relative arm path>/<name>.demo.json and the runner recorded the run
as failed without token ids. This copies the same fields the runner would
have added into each record. Nested files are left in place.
"""

import argparse
import json
from pathlib import Path

FIELDS = (
    "token_ids",
    "all_token_ids",
    "prompt_length",
    "latency_ms_per_token",
    "num_workers",
    "kernel_source",
    "kernel_seconds",
    "run_time_ms",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="results root passed as --out, e.g. results/mpk_lmfix")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    fixed = missing = ok = 0
    for rec_path in sorted(root.glob("*/*/*/*__r*.json")):
        if rec_path.name.endswith(".demo.json"):
            continue
        rec = json.loads(rec_path.read_text())
        if rec.get("token_ids") is not None:
            ok += 1
            continue
        arm_dir = rec_path.parent
        nested = arm_dir / arm_dir / rec_path.with_suffix(".demo.json").name
        if rec.get("returncode") != 0 or not nested.exists():
            missing += 1
            print(f"no nested output: {rec_path}")
            continue
        demo = json.loads(nested.read_text())
        rec.update({k: demo.get(k) for k in FIELDS})
        rec["salvaged_from"] = str(nested.relative_to(arm_dir))
        if args.write:
            rec_path.write_text(json.dumps(rec))
        fixed += 1
    print(f"fixed={fixed} already_ok={ok} missing={missing} write={args.write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
