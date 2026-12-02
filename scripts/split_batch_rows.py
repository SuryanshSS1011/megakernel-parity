"""Write each row of a multi-request arm as its own arm, for per-row comparisons.

A multi-request record (for example ns_B4) keeps row 0 in token_ids and every row in
all_token_ids. This writes <out>/<gpu>/<model>/<arm>_row<r>/<name>.json with token_ids
set to row r, so margin_at_divergence.py and analyze.py can treat each row as an arm.
Existing output files are never overwritten.
"""

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="results root, e.g. results/mpk_lmfix")
    ap.add_argument("--arm", default="ns_B4")
    ap.add_argument(
        "--out", required=True, help="output root, e.g. results/mpk_lmfix_rows"
    )
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    written = skipped = 0
    for rec_path in sorted(root.glob(f"*/*/{args.arm}/*__r*.json")):
        if rec_path.name.endswith(".demo.json"):
            continue
        rec = json.loads(rec_path.read_text())
        rows = rec.get("all_token_ids")
        if rec.get("returncode") != 0 or not rows or not isinstance(rows[0], list):
            continue
        gpu_dir, model_dir = (
            rec_path.parent.parent.parent.name,
            rec_path.parent.parent.name,
        )
        for r, toks in enumerate(rows):
            arm = f"{args.arm}_row{r}"
            dst = out / gpu_dir / model_dir / arm / rec_path.name
            if dst.exists():
                skipped += 1
                continue
            row_rec = {k: v for k, v in rec.items() if k != "all_token_ids"}
            row_rec.update(
                arm=arm, token_ids=toks, derived_from=str(rec_path), batch_row=r
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(row_rec))
            written += 1
    print(f"written={written} skipped_existing={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
