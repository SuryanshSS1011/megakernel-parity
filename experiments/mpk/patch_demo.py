"""Runtime patch for MPK's demo/qwen3/demo.py, at mirage ed771bd or 3b0132d.

The upstream demo saves only the first 100 tokens of request 0 and always
recompiles the megakernel. The runner needs every generated token of every
request, and it needs to reuse a compiled kernel across prompts, so it writes
a patched copy of demo.py next to the original and runs that copy.

Each edit is an exact string replacement that must match once. If upstream
changes those lines, patching fails loudly instead of silently running the
unpatched demo.
"""
from __future__ import annotations

from pathlib import Path

PATCHED_NAME = "_mkparity_demo.py"

EDITS = [
    (
        "MAX_SAVE_TOKENS = 100\n",
        'MAX_SAVE_TOKENS = int(os.environ.get("MKP_MAX_SAVE_TOKENS", "1000000"))\n',
    ),
    (
        "        mpk.compile(output_dir=args.output_dir)\n",
        "        import time as _mkp_time\n"
        "        _mkp_t0 = _mkp_time.time()\n"
        '        _mkp_reuse = os.environ.get("MKP_REUSE_KERNEL_DIR")\n'
        "        if _mkp_reuse and os.path.isdir(_mkp_reuse) and any(\n"
        '                f.startswith("mpk_launcher_rank") for f in os.listdir(_mkp_reuse)):\n'
        "            mpk.load_mpk_kernel(output_dir=_mkp_reuse)\n"
        '            _mkp_kernel_source = "load"\n'
        "        else:\n"
        "            mpk.compile(output_dir=args.output_dir)\n"
        '            _mkp_kernel_source = "compile"\n'
        "        _mkp_kernel_seconds = _mkp_time.time() - _mkp_t0\n",
    ),
    (
        '                "mode": "mpk",\n'
        "            }\n"
        '            with open(save_path, "w") as f:\n',
        '                "mode": "mpk",\n'
        "            }\n"
        '            out["all_token_ids"] = [\n'
        "                tokens[r, prompt_lengths[r].item(): step[r].item() + 1].tolist()\n"
        "                for r in range(total_num_requests)]\n"
        '            out["num_workers"] = int(mpk.num_workers)\n'
        '            out["kernel_source"] = _mkp_kernel_source\n'
        '            out["kernel_seconds"] = float(_mkp_kernel_seconds)\n'
        '            out["run_time_ms"] = float(run_time)\n'
        '            with open(save_path, "w") as f:\n',
    ),
]


# demo.py at mirage 3b0132d (MIRAGE_LEGACY_COMMIT), the E1 build. It has no runner
# flags, and it ends a request at EOS or when step + 2 >= max_seq_length. The patch
# adds the flags, passes eos_token_id = -1 under --ignore-eos, keeps max_seq_length
# fixed so every prompt runs the same kernel, and saves the first max_new_tokens
# generated tokens. Torch runs the prefill and the first token in every arm, as
# upstream does, so arms differ only in MPK's decode or verify step.
# --decode-via-extend is the H3 mitigation (M2, experiment E4): plain decode runs its
# attention through single_batch_extend with extend_num 0, the kernel verify uses, so
# decode and verify share one attention kernel and KV tiling.
# --spec-never-accept builds with -DMKP_SPEC_NEVER_ACCEPT (patches-3b0132d-ablation), so
# prompt lookup proposes only -1 drafts and every verify step keeps row 0 alone: plain
# decode semantics through the full K + 1 row spec graph.
# --extend-as-decode builds with -DMKP_EXTEND_AS_DECODE (m2_row_invariant.patch): the
# verify attention runs each query token through the decode attention in order (M2).
# --norm-linear-no-tail builds with -DMKP_NORM_LINEAR_NO_TAIL: norm_linear picks an
# atom size that divides its output size, so the faulty partial tail atom never runs.
# --argmax-lowest-index builds with -DMKP_ARGMAX_LOWEST_INDEX (argmax_lowest_index.patch):
# exact ties in the argmax go to the lower token id whatever the vocabulary chunking.
LEGACY_MARKER = "meta_tensors=[step, tokens, num_new_tokens],"
LEGACY_EDITS = [
    (
        "    args = parser.parse_args()\n"
        "    try:\n",
        "    # Flags the megakernel-parity runner passes (experiments/mpk/run_mpk.py).\n"
        '    parser.add_argument("--prompt", type=str, default=None)\n'
        '    parser.add_argument("--save-tokens", type=str, default=None)\n'
        '    parser.add_argument("--max-new-tokens", type=int, default=None)\n'
        '    parser.add_argument("--ignore-eos", action="store_true")\n'
        '    parser.add_argument("--max-num-batched-tokens", type=int, default=1)\n'
        '    parser.add_argument("--max-num-batched-requests", type=int, default=1)\n'
        '    parser.add_argument("--decode-via-extend", action="store_true")\n'
        '    parser.add_argument("--spec-never-accept", action="store_true")\n'
        '    parser.add_argument("--extend-as-decode", action="store_true")\n'
        '    parser.add_argument("--norm-linear-no-tail", action="store_true")\n'
        '    parser.add_argument("--argmax-lowest-index", action="store_true")\n'
        "    args = parser.parse_args()\n"
        '    assert args.max_num_batched_requests == 1, "this mirage build serves one request"\n'
        "    try:\n",
    ),
    (
        "            if spec_decode_config:\n"
        "                mpk.single_batch_extend_attention_layer(\n",
        "            if spec_decode_config or args.decode_via_extend:\n"
        "                mpk.single_batch_extend_attention_layer(\n",
    ),
    (
        '    prompt = code_text + "\\n" + question\n',
        '    prompt = args.prompt if args.prompt is not None else code_text + "\\n" + question\n',
    ),
    (
        "            eos_token_id=model.config.eos_token_id,\n",
        "            eos_token_id=-1 if args.ignore_eos else model.config.eos_token_id,\n",
    ),
    (
        "        mpk.compile(output_dir=args.output_dir)\n",
        "        import time as _mkp_time\n"
        "        _mkp_defines = [d for f, d in ((args.spec_never_accept, \"MKP_SPEC_NEVER_ACCEPT\"),\n"
        "                                       (args.extend_as_decode, \"MKP_EXTEND_AS_DECODE\"),\n"
        "                                       (args.norm_linear_no_tail, \"MKP_NORM_LINEAR_NO_TAIL\"),\n"
        "                                       (args.argmax_lowest_index, \"MKP_ARGMAX_LOWEST_INDEX\")) if f]\n"
        "        if _mkp_defines:\n"
        "            import os as _mkp_os\n"
        '            _mkp_os.environ["NVCC_APPEND_FLAGS"] = (_mkp_os.environ.get("NVCC_APPEND_FLAGS", "")\n'
        '                                                   + "".join(" -D" + d for d in _mkp_defines)).strip()\n'
        "        _mkp_t0 = _mkp_time.time()\n"
        "        mpk.compile(output_dir=args.output_dir)\n"
        "        _mkp_kernel_seconds = _mkp_time.time() - _mkp_t0\n",
    ),
    (
        "    if world_size > 1:\n"
        "        dist.destroy_process_group()\n",
        "    if args.use_mirage and args.save_tokens and rank == 0:\n"
        "        import json as _mkp_json\n"
        "        _mkp_end = step[0].item() + 1\n"
        "        if args.max_new_tokens is not None:\n"
        "            _mkp_end = min(_mkp_end, prompt_len + args.max_new_tokens)\n"
        "        _mkp_ids = tokens[0, prompt_len:_mkp_end].tolist()\n"
        '        with open(args.save_tokens, "w") as f:\n'
        "            _mkp_json.dump({\n"
        '                "token_ids": _mkp_ids, "all_token_ids": [_mkp_ids],\n'
        '                "prompt_length": prompt_len, "generate_length": len(_mkp_ids),\n'
        '                "latency_ms_per_token": run_time / max(step[0].item() - prompt_len, 1),\n'
        '                "num_workers": int(num_workers), "kernel_source": "compile",\n'
        '                "kernel_seconds": float(_mkp_kernel_seconds), "run_time_ms": float(run_time),\n'
        '                "mode": "mpk"}, f)\n'
        "    if world_size > 1:\n"
        "        dist.destroy_process_group()\n",
    ),
]


class PatchError(RuntimeError):
    pass


def patch_source(src: str) -> str:
    # The 3b0132d demo still passes meta tensors as a list; the current one uses a dict.
    edits = LEGACY_EDITS if LEGACY_MARKER in src else EDITS
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            raise PatchError(
                f"expected exactly one match for {old.splitlines()[0].strip()!r}, found {n}. "
                "The upstream demo changed; update experiments/mpk/patch_demo.py.")
        src = src.replace(old, new)
    return src


def write_patched_demo(mirage_root: str | Path) -> Path:
    demo = Path(mirage_root) / "demo" / "qwen3" / "demo.py"
    if not demo.exists():
        raise FileNotFoundError(f"{demo} not found; pass --mirage-root pointing at a mirage checkout")
    out = demo.with_name(PATCHED_NAME)
    out.write_text(patch_source(demo.read_text()))
    return out


if __name__ == "__main__":
    import sys

    print(write_patched_demo(sys.argv[1] if len(sys.argv) > 1 else "."))
