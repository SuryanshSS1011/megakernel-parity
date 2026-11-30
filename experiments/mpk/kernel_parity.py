"""E2: kernel-level parity checks for MPK tasks, built with PersistentKernel
test mode. Needs a CUDA GPU and an installed mirage.

Each check builds the same task several times with a different row count, task
count or attention path and asks whether a given row comes out bit-identical.
Shapes match Qwen3-1.7B (hidden 2048, intermediate 6144, 16 query heads, 8 KV
heads, head_dim 128).

  python experiments/mpk/kernel_parity.py --out results/mpk_kernels/$(hostname).json
  python experiments/mpk/kernel_parity.py --only verify_vs_decode

Checks:
  linear            linear_layer and linear_with_residual_layer at M = 1, 2, 4, 6, 8
                    versus M = 8, row by row
  lm_head           the vocab projection split into 64 tasks (A40 worker count) and
                    96 tasks (A100 worker count) on the same GPU
  attention         paged_attention_layer causal prefill at n = 1, 2, 4, 8, 16 tokens;
                    row i of prefill(n) versus row i of prefill(16), or of the
                    largest size that builds when 16 does not (Ampere at ed771bd)
  verify_vs_decode  the spec-decode verify path against plain decode on the same
                    inputs: single_batch_extend_attention with K + 1 query rows at
                    positions s .. s + K versus paged_attention decoding one token at
                    a time at s, s + 1, ..., each reading the KV rows the earlier
                    decode steps wrote. Real Qwen3 RoPE and QK-norm, K = 1, 3, 5, 7,
                    history s = 37 and 300. An fp32 PyTorch reference checks that
                    both kernels compute the intended attention.

Test mode runs one request for one iteration. It builds a token buffer of
[1, max_seq_length] and, unless told otherwise, a prompt as long as
max_num_batched_tokens, so every check uses one request with a sequence and
page layout that holds its tokens. The 4096-token page matches demo.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mkparity.bits import bitwise_equal  # noqa: E402

DT = torch.bfloat16
HIDDEN, INTER, QH, KVH, HD, VOCAB = 2048, 6144, 16, 8, 128, 153600
MAX_SEQ, PAGE, PAGES = 512, 4096, 4  # single_batch_extend hard-codes a 512-row cache
ROPE_THETA, NORM_EPS = 1_000_000.0, 1e-6


def make_pk(tokens, requests=1, **extra):
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel

    workers, scheds = mirage.get_configurations_from_gpu(0)
    params = PersistentKernel.get_default_init_parameters()
    meta = extra.pop("meta_tensors", None)
    for key, value in dict(max_seq_length=MAX_SEQ, page_size=PAGE, max_num_pages=PAGES).items():
        extra.setdefault(key, value)
    params.update(test_mode=True, num_workers=workers, num_local_schedulers=scheds, mpi_rank=0,
                  world_size=1, max_num_batched_tokens=tokens, max_num_batched_requests=requests, **extra)
    if meta is not None:
        params["meta_tensors"] = meta
    return PersistentKernel(**params)


def i32(*values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def block_dim(pk):
    return (256, 1, 1) if pk.target_cc >= 90 else (128, 1, 1)


def linear_grid(n):
    return n // 96 if n % 96 == 0 else n // 64


def run_pk(pk):
    with tempfile.TemporaryDirectory() as d:
        pk.compile(output_dir=d)
        pk()
        torch.cuda.synchronize()
    pk.finalize()


def row_report(ref, out, rows):
    eq = [bitwise_equal(out[i], ref[i]) for i in range(rows)]
    diff = (out[:rows].float() - ref[:rows].float()).abs().max().item()
    return dict(rows=rows, rows_bitwise_equal=sum(eq), all_equal=all(eq), max_abs_diff=diff)


def error_text(e):
    return f"{type(e).__name__}: {e}"[:500]


def check_linear(g):
    """Same weights and rows, different M. Returns per-layer, per-M reports."""
    X2 = torch.randn(8, HIDDEN, dtype=DT, device="cuda", generator=g)
    X6 = torch.randn(8, INTER, dtype=DT, device="cuda", generator=g)
    R = torch.randn(8, HIDDEN, dtype=DT, device="cuda", generator=g)
    W = {
        "qkv": torch.randn((QH + 2 * KVH) * HD, HIDDEN, dtype=DT, device="cuda", generator=g) * 0.02,
        "o_proj": torch.randn(HIDDEN, QH * HD, dtype=DT, device="cuda", generator=g) * 0.02,
        "gate_up": torch.randn(2 * INTER, HIDDEN, dtype=DT, device="cuda", generator=g) * 0.02,
        "down_res": torch.randn(HIDDEN, INTER, dtype=DT, device="cuda", generator=g) * 0.02,
    }
    outs = {}
    for M in (8, 1, 2, 4, 6):
        pk = make_pk(M)
        bd = block_dim(pk)
        res = {}
        for name, w in W.items():
            n = w.shape[0]
            o = torch.zeros(M, n, dtype=DT, device="cuda")
            wdt = pk.attach_input(w, name=f"w_{name}")
            odt = pk.attach_input(o, name=f"o_{name}")
            if name == "down_res":
                pk.linear_with_residual_layer(
                    input=pk.attach_input(X6[:M].clone(), name="x6"), weight=wdt,
                    residual=pk.attach_input(R[:M].clone(), name="res"), output=odt,
                    grid_dim=(HIDDEN // 64, 1, 1), block_dim=bd)
            else:
                xin = X2 if w.shape[1] == HIDDEN else X6
                pk.linear_layer(input=pk.attach_input(xin[:M].clone(), name=f"x_{name}"),
                                weight=wdt, output=odt, grid_dim=(linear_grid(n), 1, 1), block_dim=bd)
            res[name] = o
        run_pk(pk)
        outs[M] = {k: v.clone() for k, v in res.items()}
    report = {}
    for name in W:
        ref = outs[8][name]
        fp32 = (X6 if name == "down_res" else X2).float() @ W[name].float().T
        if name == "down_res":
            fp32 = fp32 + R.float()
        report[name] = dict(
            kernel_vs_fp32_max_abs=(ref.float() - fp32).abs().max().item(),
            by_M={str(M): row_report(ref, outs[M][name], M) for M in (1, 2, 4, 6)},
        )
    return report


def check_lm_head(g):
    X = torch.randn(8, HIDDEN, dtype=DT, device="cuda", generator=g)
    W = torch.randn(VOCAB, HIDDEN, dtype=DT, device="cuda", generator=g) * 0.02
    pk = make_pk(8)
    bd = block_dim(pk)
    xdt, wdt = pk.attach_input(X, name="x"), pk.attach_input(W, name="lm_head")
    outs = {}
    for tasks in (64, 96):
        o = torch.zeros(8, VOCAB, dtype=DT, device="cuda")
        pk.linear_layer(input=xdt, weight=wdt, output=pk.attach_input(o, name=f"o{tasks}"),
                        grid_dim=(tasks, 1, 1), block_dim=bd)
        outs[tasks] = o
    run_pk(pk)
    r = row_report(outs[96], outs[64], 8)
    r["argmax_equal"] = bool(torch.equal(outs[64].argmax(-1), outs[96].argmax(-1)))
    return {"tasks_64_vs_96": r}


def check_attention(g):
    n_max = 16
    qkv = torch.randn(n_max, (QH + 2 * KVH) * HD, dtype=DT, device="cuda", generator=g)
    outs, report = {}, {}
    for n in (n_max, 1, 2, 4, 8):
        try:
            outs[n] = prefill(qkv, n)
        except Exception as e:  # e.g. a token count whose attention variant does not fit this GPU
            report[f"prefill_{n}_error"] = error_text(e)
    if not outs:
        raise RuntimeError(f"no prefill size built: {report}")
    # Compare against prefill(n_max) when it builds, else against the largest size that did.
    ref_n = max(outs)
    report.update({f"prefill_{n}_vs_{ref_n}": row_report(outs[ref_n], outs[n], n)
                   for n in sorted(outs) if n < ref_n})
    return report


def prefill(qkv, n):
    pk = make_pk(n, meta_tensors={"prompt_lengths": i32(n)})
    cos = torch.ones(MAX_SEQ, HD, dtype=DT, device="cuda")
    sin = torch.zeros(MAX_SEQ, HD, dtype=DT, device="cuda")
    norm = torch.ones(HD, dtype=DT, device="cuda")
    kc = torch.zeros(PAGES, PAGE, KVH, HD, dtype=DT, device="cuda")
    out = torch.zeros(n, QH * HD, dtype=DT, device="cuda")
    nd = pk.attach_input(norm, name="norm")
    pk.paged_attention_layer(
        input=pk.attach_input(qkv[:n].clone(), name="qkv"),
        k_cache=pk.attach_input(kc, name="k_cache"),
        v_cache=pk.attach_input(torch.zeros_like(kc), name="v_cache"),
        q_norm=nd, k_norm=nd,
        cos_pos_embed=pk.attach_input(cos, name="cos"), sin_pos_embed=pk.attach_input(sin, name="sin"),
        output=pk.attach_input(out, name="out"),
        grid_dim=(1, KVH, 1), block_dim=block_dim(pk), enable_qk_norm=False)
    run_pk(pk)
    return out.clone()


def rope_tables(n=MAX_SEQ, theta=ROPE_THETA):
    inv_freq = 1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    freqs = torch.outer(torch.arange(n, dtype=torch.float64), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(DT), emb.sin().to(DT)


def split_qkv(qkv, qh=QH, kvh=KVH, hd=HD):
    """Split fused rows laid out per KV group as [q heads of the group, k, v],
    which is what shuffle_tensors(num_groups=num_kv_heads) produces in demo.py."""
    per = qh // kvh
    x = qkv.float().view(qkv.shape[0], kvh, per + 2, hd)
    return x[:, :, :per].reshape(qkv.shape[0], qh, hd), x[:, :, per], x[:, :, per + 1]


def rms_norm(x, w, eps=NORM_EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.float()[:, None, :] + rot * sin.float()[:, None, :]


def attention_reference(qkv, s, hist_k, hist_v, q_norm, k_norm, cos, sin, qh=QH, kvh=KVH):
    """fp32 causal attention for rows at positions s, s + 1, ..., with history
    K/V for positions 0 .. s - 1 taken as already normed and rotated."""
    q, k, v = split_qkv(qkv, qh, kvh)
    pos = torch.arange(s, s + qkv.shape[0], device=qkv.device)
    q = rotate(rms_norm(q, q_norm), cos[pos], sin[pos])
    k = rotate(rms_norm(k, k_norm), cos[pos], sin[pos])
    keys = torch.cat((hist_k.float(), k), 0)
    values = torch.cat((hist_v.float(), v), 0)
    per = q.shape[1] // keys.shape[1]
    keys, values = keys.repeat_interleave(per, 1), values.repeat_interleave(per, 1)
    scores = torch.einsum("qhd,khd->hqk", q, keys) / q.shape[-1] ** 0.5
    query_pos = s + torch.arange(qkv.shape[0], device=qkv.device)
    mask = torch.arange(keys.shape[0], device=qkv.device)[None, :] > query_pos[:, None]
    scores = scores.masked_fill(mask[None], float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).reshape(qkv.shape[0], -1)


def decode_step(qkv_row, step, kc, vc, q_norm, k_norm, cos, sin):
    """One plain-decode attention step at position `step`, reading and extending
    the paged cache in kc and vc (page 0 holds every position)."""
    pk = make_pk(1, meta_tensors={"step": i32(step), "prompt_lengths": i32(step + 1)})
    out = torch.zeros(1, QH * HD, dtype=DT, device="cuda")
    pk.paged_attention_layer(
        input=pk.attach_input(qkv_row.clone(), name="qkv"),
        k_cache=pk.attach_input(kc, name="k_cache"), v_cache=pk.attach_input(vc, name="v_cache"),
        q_norm=pk.attach_input(q_norm, name="q_norm"), k_norm=pk.attach_input(k_norm, name="k_norm"),
        cos_pos_embed=pk.attach_input(cos, name="cos"), sin_pos_embed=pk.attach_input(sin, name="sin"),
        output=pk.attach_input(out, name="out"),
        grid_dim=(1, KVH, 1), block_dim=block_dim(pk), enable_qk_norm=True)
    run_pk(pk)
    return out.clone()


def verify_step(qkv_rows, s, ek, ev, q_norm, k_norm, cos, sin):
    """The spec-decode verify attention for K + 1 rows at positions s .. s + K,
    reading and extending the non-paged cache in ek and ev."""
    pk = make_pk(qkv_rows.shape[0], meta_tensors={"step": i32(s), "prompt_lengths": i32(s)})
    out = torch.zeros(qkv_rows.shape[0], QH * HD, dtype=DT, device="cuda")
    pk.single_batch_extend_attention_layer(
        input=pk.attach_input(qkv_rows.clone(), name="qkv"),
        k_cache=pk.attach_input(ek, name="k_cache"), v_cache=pk.attach_input(ev, name="v_cache"),
        q_norm=pk.attach_input(q_norm, name="q_norm"), k_norm=pk.attach_input(k_norm, name="k_norm"),
        cos_pos_embed=pk.attach_input(cos, name="cos"), sin_pos_embed=pk.attach_input(sin, name="sin"),
        output=pk.attach_input(out, name="out"),
        grid_dim=(1, KVH, 1), block_dim=block_dim(pk))
    run_pk(pk)
    return out.clone()


def check_verify_vs_decode(g, histories=(37, 300), ks=(1, 3, 5, 7)):
    cos, sin = (t.cuda() for t in rope_tables())
    q_norm = (1 + 0.1 * torch.randn(HD, generator=g, device="cuda")).to(DT)
    k_norm = (1 + 0.1 * torch.randn(HD, generator=g, device="cuda")).to(DT)
    k_max = max(ks)
    report = {}
    for s in histories:
        qkv = torch.randn(k_max + 1, (QH + 2 * KVH) * HD, dtype=DT, device="cuda", generator=g)
        hist_k = torch.randn(s, KVH, HD, dtype=DT, device="cuda", generator=g)
        hist_v = torch.randn(s, KVH, HD, dtype=DT, device="cuda", generator=g)
        ref = attention_reference(qkv, s, hist_k, hist_v, q_norm, k_norm, cos, sin)

        kc = torch.zeros(PAGES, PAGE, KVH, HD, dtype=DT, device="cuda")
        vc = torch.zeros_like(kc)
        kc[0, :s], vc[0, :s] = hist_k, hist_v
        decoded = []
        for i in range(k_max + 1):
            try:
                decoded.append(decode_step(qkv[i:i + 1], s + i, kc, vc, q_norm, k_norm, cos, sin))
            except Exception as e:
                report[f"s{s}_decode_{i}_error"] = error_text(e)
                break
        if decoded:
            dec = torch.cat(decoded)
            report[f"s{s}_decode_vs_fp32_max_abs"] = (dec.float() - ref[:len(decoded)]).abs().max().item()

        for k in ks:
            key = f"s{s}_k{k}"
            ek = torch.zeros(1, MAX_SEQ, KVH, HD, dtype=DT, device="cuda")
            ev = torch.zeros_like(ek)
            ek[0, :s], ev[0, :s] = hist_k, hist_v
            try:
                ver = verify_step(qkv[:k + 1], s, ek, ev, q_norm, k_norm, cos, sin)
            except Exception as e:
                report[f"{key}_error"] = error_text(e)
                continue
            entry = dict(verify_vs_fp32_max_abs=(ver.float() - ref[:k + 1]).abs().max().item())
            rows = min(k + 1, len(decoded))
            if rows:
                entry["verify_vs_decode"] = row_report(dec, ver, rows)
                entry["k_cache_rows_equal"] = sum(
                    bitwise_equal(ek[0, s + i], kc[0, s + i]) for i in range(rows))
                entry["v_cache_rows_equal"] = sum(
                    bitwise_equal(ev[0, s + i], vc[0, s + i]) for i in range(rows))
            report[key] = entry
    return report


CHECKS = {"linear": check_linear, "lm_head": check_lm_head, "attention": check_attention,
          "verify_vs_decode": check_verify_vs_decode}


def run_isolated(name, seed):
    """Run one check in a fresh process. A CUDA fault such as an illegal memory
    access poisons the whole CUDA context, so it would otherwise abort every
    later check and lose the report."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "check.json"
        proc = subprocess.run([sys.executable, __file__, "--only", name, "--seed", str(seed), "--out", str(out)],
                              capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if out.exists():
            return json.loads(out.read_text())["checks"][name]
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        return dict(error=f"check process exited {proc.returncode}: {tail[-1] if tail else 'no output'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(CHECKS), action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "mpk_kernels" / "kernel_parity.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        sys.exit("kernel_parity.py needs a CUDA GPU")
    p = torch.cuda.get_device_properties(0)
    report = dict(gpu=dict(name=p.name, capability=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count),
                  seed=args.seed, checks={})
    names = args.only or list(CHECKS)
    for name in names:
        if len(names) > 1:
            report["checks"][name] = run_isolated(name, args.seed)
        else:
            g = torch.Generator(device="cuda").manual_seed(args.seed)
            try:
                report["checks"][name] = CHECKS[name](g)
            except Exception as e:  # record it, so the report still gets written
                report["checks"][name] = dict(error=error_text(e))
        print(name, json.dumps(report["checks"][name])[:400], flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
