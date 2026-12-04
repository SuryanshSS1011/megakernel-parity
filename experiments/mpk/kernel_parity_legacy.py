"""E2 on mirage 3b0132d: MPK's verify attention against its decode attention, called
as standalone kernels through tests/runtime_python/runtime_kernel_wrapper.cu.

At this commit the plain-decode graph uses single_batch_decoding and the spec-decode
graph uses single_batch_extend. Inside the persistent kernel both get the full RoPE
table and seq_len = step + 1 and index the table at seq_len - 1 themselves, so they
get the same here. Decode steps through seq_len = s + 1, s + 2, ..., carrying the
cache it writes. As MPK's own test_decoding_w_norm.py does, the raw K and V of each
new token are written to cache row seq_len - 1 before the call. Verify runs
single_batch_extend once with valid_len = s + 1 and extend_num = K over the same
positions and history. Verify token i is compared with decode step i, bit for bit,
and both with an fp32 reference.

single_batch_extend reads token i of its qkv input at i * GLOBAL_QKVS_OFFSET, which is
HEAD_DIM * (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * 8: the row of a model with 8 KV-head
groups, which is Qwen3's full qkv row inside the persistent kernel. A packed
[K + 1, row] tensor (as upstream's test_extend_w_norm.py passes) makes it read past the
buffer for every token after the first, so verify gets token i at row 8 * i of a
padded buffer instead.

The wrappers fix 4 query heads per KV head, head_dim 128 and extend_num <= 5, and the
extend wrapper requests 150000 bytes of shared memory, so this runs on the A100.

  python experiments/mpk/kernel_parity_legacy.py --out results/mpk_kernels/A100-3b0132d.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kernel_parity import attention_reference, bitwise_equal, rope_tables  # noqa: E402

DT = torch.bfloat16
QH, KVH, HD, MAX_SEQ = 4, 1, 128, 512
EPS = 1e-6
QKV_GROUPS = 8  # the token stride single_batch_extend assumes, in packed rows


def decode_chain(rk, qkv, s, hist_k, hist_v, qn, kn, cos, sin):
    kc = torch.zeros(MAX_SEQ, HD, dtype=DT, device="cuda")
    vc = torch.zeros_like(kc)
    kc[:s], vc[:s] = hist_k, hist_v
    outs = []
    for i in range(qkv.shape[0]):
        seq_len = s + i + 1
        row = qkv[i].view(QH + 2, HD)
        kc[seq_len - 1], vc[seq_len - 1] = row[QH], row[QH + 1]
        out = torch.empty(QH, HD, dtype=DT, device="cuda")
        rk.single_batch_decoding(row.clone(), kc, vc, out, seq_len, True, True,
                                 qn, kn, cos, sin, EPS, EPS)
        torch.cuda.synchronize()
        outs.append(out.reshape(-1))
    return torch.stack(outs), kc, vc


def strided(qkv: torch.Tensor, groups: int = QKV_GROUPS) -> torch.Tensor:
    """Token i at row groups * i, the layout single_batch_extend reads."""
    buf = torch.zeros(qkv.shape[0] * groups, qkv.shape[1], dtype=qkv.dtype, device=qkv.device)
    buf[::groups] = qkv
    return buf


def verify(rk, qkv, s, hist_k, hist_v, qn, kn, cos, sin):
    kc = torch.zeros(MAX_SEQ, HD, dtype=DT, device="cuda")
    vc = torch.zeros_like(kc)
    kc[:s], vc[:s] = hist_k, hist_v
    k = qkv.shape[0] - 1
    out = torch.empty((k + 1) * QH, HD, dtype=DT, device="cuda")
    rk.single_batch_extend(strided(qkv), kc, vc, out, s + 1, k, True, True,
                           qn, kn, cos, sin, EPS, EPS)
    torch.cuda.synchronize()
    return out.view(k + 1, QH * HD), kc, vc


def compare(dec, ver, dk, dv, vk, vv, s, rows):
    eq = [bitwise_equal(ver[i], dec[i]) for i in range(rows)]
    return dict(
        rows=rows, rows_bitwise_equal=sum(eq), all_equal=all(eq),
        first_unequal_row=next((i for i, e in enumerate(eq) if not e), None),
        max_abs_diff=(ver[:rows].float() - dec[:rows].float()).abs().max().item(),
        k_cache_rows_equal=sum(bitwise_equal(vk[s + i], dk[s + i]) for i in range(rows)),
        v_cache_rows_equal=sum(bitwise_equal(vv[s + i], dv[s + i]) for i in range(rows)),
    )


def run(seed=0, histories=(37, 64, 65, 100, 300), ks=(1, 3, 5)):
    import runtime_kernel as rk

    g = torch.Generator(device="cuda").manual_seed(seed)
    cos, sin = (t.cuda() for t in rope_tables(MAX_SEQ + 8))
    qn = (1 + 0.1 * torch.randn(1, HD, generator=g, device="cuda")).to(DT)
    kn = (1 + 0.1 * torch.randn(1, HD, generator=g, device="cuda")).to(DT)
    k_max = max(ks)
    report = {}
    for s in histories:
        qkv = torch.randn(k_max + 1, (QH + 2 * KVH) * HD, dtype=DT, device="cuda", generator=g)
        hist_k = torch.randn(s, HD, dtype=DT, device="cuda", generator=g)
        hist_v = torch.randn(s, HD, dtype=DT, device="cuda", generator=g)
        ref = attention_reference(qkv, s, hist_k[:, None], hist_v[:, None], qn[0], kn[0], cos, sin,
                                  qh=QH, kvh=KVH)
        dec, dk, dv = decode_chain(rk, qkv, s, hist_k, hist_v, qn, kn, cos, sin)
        report[f"s{s}_decode_vs_fp32_max_abs"] = (dec.float() - ref).abs().max().item()
        report[f"s{s}_decode_vs_fp32_per_step"] = (dec.float() - ref).abs().amax(1).tolist()
        for k in ks:
            ver, vk, vv = verify(rk, qkv[:k + 1], s, hist_k, hist_v, qn, kn, cos, sin)
            entry = compare(dec, ver, dk, dv, vk, vv, s, k + 1)
            entry["verify_vs_fp32_max_abs"] = (ver.float() - ref[:k + 1]).abs().max().item()
            report[f"s{s}_k{k}"] = entry
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten, pick a new --out")
    p = torch.cuda.get_device_properties(0)
    report = dict(gpu=dict(name=p.name, capability=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count),
                  mirage="3b0132d", seed=args.seed, checks={})
    try:
        report["checks"]["verify_vs_decode"] = run(args.seed)
    except Exception as e:  # record it, so the report still gets written
        report["checks"]["verify_vs_decode"] = dict(error=f"{type(e).__name__}: {e}"[:500])
    print(json.dumps(report["checks"], indent=1)[:3000])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
