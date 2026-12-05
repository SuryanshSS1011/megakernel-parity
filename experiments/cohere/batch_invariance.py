#!/usr/bin/env python3
# ============================================================================
# UNVERIFIED -- NEITHER THIS FILE NOR build_cohere_h100.sh HAS EVER BEEN RUN.
#
# They were written against the upstream source at commit 67d0b9ca (read, not
# executed) on a Windows host with an RTX 5060 (sm_120) and torch 2.15.0+cpu.
# No Hopper GPU was available. The only checks performed were `bash -n` on the
# shell script, `python -m py_compile` on this file, and a line-by-line re-read
# of every upstream call site, shape and constant used below.
#
# Most likely to need adjustment on first contact with an H100:
#   1. VRAM. make_fast_nmc_weights allocates roughly 64 GiB of synthetic bf16
#      weights (W_moe_upgate alone is 6272 x 1536 x 2048 bf16 ~= 39 GiB), and
#      the KV arena then takes FRAC_VRAM_UTILIZATION of what is left. On an
#      80 GiB H100 this is tight. If allocation fails, lower --prompt-len or
#      lower FRAC_VRAM_UTILIZATION below.
#   2. The private-API coupling: _activate_nmc_decode_variant, _refresh_attn_drain_queue,
#      _reset, _seed, _launch_nmc_decode and _upgate_weight_chunks_for_tiling are
#      underscore-prefixed upstream. Their signatures were read at 67d0b9ca and
#      are asserted at startup, but a different commit will break them.
#   3. The sliding-window page-table expectation in DeterministicKvFill. The
#      exact eviction boundary lives in C++ (src/kv/cache.cpp), so the Python
#      side predicts it as max(0, seqlen - sliding_window + 1). If the assertion
#      "unallocated page inside the live window" fires on a geometry you believe
#      is correct, that prediction is what to re-derive -- not the fill.
#   4. Wall-clock. The first launch at each batch width JIT-compiles a kernel
#      (src/decode/runtime.cu is slow), and the deterministic fill plus the KV
#      fingerprint walk 49 layers per row in Python.
#   5. Whether build_attn_drain_queue tolerates masked rows carrying position 0
#      at batch width 8 (the k=5 padded arm). Upstream's own runner does exactly
#      this, so it should, but it is the one path here with no local evidence.
# ============================================================================
"""Batch-invariance and determinism measurement for the Cohere megakernel (H100 / sm_90a).

WHAT THIS MEASURES

Three experiments, run in this order because the first one gates the other two:

  (a) noise_floor   Run-to-run determinism. One fixture, one token, N repeated
                    launches, every logit row compared bitwise against launch 0.
                    A difference reported by (b) or (c) only counts if it exceeds
                    this floor. Mirrors docs/evaluation.md section 4.1.
  (b) batch_width   The headline experiment. For each k, the same logical window
                    token is scored at batch width 1 and at batch width k+1, and
                    the two logit rows are compared bitwise.
  (c) sm_count      The same work at several --num-sms values, compared bitwise.

WHAT "BATCH-WIDTH INVARIANCE" MEANS HERE, AND WHAT IT DOES NOT

This is batch-width invariance at a fixed query row. It is NOT the same axis as
the verify-vs-decode test in the repository's harness/parity_hf.py, and the two
must not be conflated. parity_hf compares "one forward with k+1 query rows"
against "k+1 forwards with one query row each". The Cohere megakernel cannot
express the former: it is decode-only and processes exactly one query row per
sequence per launch. The faithful translation maps the k+1 window positions onto
the BATCH dimension instead, so every record carries
`"verify_semantics": "batch-width"`.

One consequence has to be stated plainly, because it bounds what a null result
means. default_nmc_tiling_for_bs is parameterised by batch: it sets
moe_prefetch_stages = 0 for batch 1 and 1 otherwise, and the tiling is the JIT
cache key. The width-1 arm and the width-(k+1) arm therefore run DIFFERENT
compiled kernels. That cannot be equalised without modifying upstream, and a
real speculative verify step would use the wide tiling anyway, so the comparison
is between two whole configurations that differ in batch width and in everything
the tiling derives from it. Each record carries both arms' moe_prefetch_stages
and tiling_key so a reader can see exactly what differed.

THE FIXTURE INVARIANT (the reason this script is not a thin wrapper)

Upstream's synthetic fixture is neither reproducible nor batch-width independent:

  * make_fast_nmc_weights draws through torch.empty(...).normal_(0, 0.01) on the
    unseeded global RNG (src/prefill/torch_prefill.py, make_fast_nmc_weights).
  * make_synthetic_kv_prefill refills the ENTIRE shared K/V arena with
    k_pool.normal_() / v_pool.normal_(), and the arena is a process-global
    singleton (src/kv/pool.py, get_nmc_shared_kv_arena) whose block count comes
    from free VRAM (_vram_sized_block_count).
  * The width-1 and width-(k+1) page tables map the same logical position to
    DIFFERENT physical blocks.

So identical draws into a differently-mapped arena still yield different attended
content, and a naive run measures the fixture rather than the kernel.

INVARIANT I: the K/V content attended at (layer, logical position) is identical
across every arm of every comparison, independent of batch width, arena size and
page mapping; the weights are bit-identical across every arm; and no arm consumes
K/V produced by a previous launch.

It is established, not assumed:

  * Weights are built ONCE per process after torch.manual_seed(seed), and the
    same tensors are handed to every arm. No arm rebuilds them.
  * DeterministicKvFill overwrites the live window of every row. Page content is
    generated from a CPU torch.Generator seeded by (seed, layer, logical page) --
    keyed by LOGICAL POSITION, never by draw order, arena size, row index or
    batch width -- and scattered through the page table, so position p holds
    identical bytes in every arm. The key deliberately excludes the row index:
    row 0 of the width-1 arm and row j of the width-(k+1) arm must agree.
  * After filling, each row's live window is gathered back out of the pools and
    fingerprinted. The fingerprints of the two arms of every comparison are
    asserted equal before any logit difference is believed. A fingerprint
    mismatch aborts the comparison and is reported as
    `"status": "fixture-mismatch"`, never as a kernel divergence.
  * Experiment (b)'s width-1 arm builds a FRESH fixture per window index j with
    fake_prompt_len = start + j and performs exactly ONE launch. No cache is
    threaded forward. If launch j-1 were allowed to write K/V that launch j read,
    the narrow arm would attend to kernel-written K/V while the wide arm attended
    to fixture content, and the comparison would measure the fixture again.

Sliding-window caveat: NmcConfig.release() sets sliding_window=4096 and
layer_types alternates full_attention at indices 0, 4, 8, ... with
sliding_attention elsewhere. On a sliding layer, logical pages older than the
window are LEGITIMATELY -1 in the page table while still inside cache_seqlens.
Those positions are skipped, not asserted on, and every skipped span is recorded
in the JSON under "evicted_spans". A sentinel INSIDE the predicted live window is
still a fatal fixture bug.

WHY THE LAUNCH IS DRIVEN DIRECTLY

run_mk_decode_from_prefill is not used. It draws a fresh random sampling_seed per
call, it never exposes logits to Python on the C++ driver path, and its
decode_timeout_sec overrun check does `raise SystemExit(124)` -- a library-level
process exit that is unacceptable inside a test. Driving the launch directly also
means decode_timeout_sec is never consulted. The cost is a deliberate coupling to
upstream private functions; see the UNVERIFIED note above.

Temperature is 0 (greedy) throughout: upstream's _sample at temperature 0.0 is a
plain argmax that ignores the sampling seed, so no arm consumes randomness.

Comparison is on bf16 BITS. lm_logits is allocated in the model dtype (bf16), and
upcasting to fp32 before comparing would hide the thing being measured. fp32 is
used only to report difference magnitudes and top-2 margins.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

# ---------------------------------------------------------------------------
# Pins and constants.
# ---------------------------------------------------------------------------

SCHEMA = "cohere-batch-invariance/1"
UPSTREAM_COMMIT = "67d0b9ca22ea3652796b715d1d1863459e0e2c3c"

# schedule.SUPPORTED_BATCH_SIZES. Restated so the padding plan can be computed
# before the megakernel is importable; asserted against upstream at load time.
SUPPORTED_BATCH_SIZES = (1, 2, 4, 8)

# src/kv/pool.py: page_table is torch.full((num_layers, batch, max_pages), -1).
PAGE_TABLE_SENTINEL = -1

# src/prefill/torch_prefill.py SYNTHETIC_WEIGHT_STDDEV. The deterministic fill
# matches upstream's distribution so attention stays in the same numeric regime.
KV_STDDEV = 0.01

# Scheduling knobs pinned identically across every arm of every experiment, so
# that the only differences are the axis under test plus whatever the batch-keyed
# tiling derives from it. Values are upstream's own defaults (src/runner.py).
PINNED = {
    "page_block": 64,                 # runner.DEFAULT_PAGE_BLOCK
    "max_attn_splits": 32,            # schedule.DEFAULT_MAX_ATTN_SPLITS
    "min_attn_chunk": 512,            # schedule.DEFAULT_MIN_ATTN_CHUNK
    "attn_drain": True,               # runner --attn-drain default
    "attn_drain_sms": None,           # None => defaults to num_sms
    "moe_drain_sms": None,            # None => defaults to num_sms
    "moe_combine_atomic_tma": False,  # runner default
    "rr_dependency_affinity": False,  # runner store_true default
    "ablation": False,                # runner store_true default
    "launch_mode": "all",             # the only value the release registry accepts
    "temperature": 0.0,               # greedy; _sample at 0.0 is argmax
    "frac_vram_utilization": 0.80,    # runner.DEFAULT_VRAM_UTILIZATION
    "debug": False,                   # native.bind(debug=...)
}
FRAC_VRAM_UTILIZATION = PINNED["frac_vram_utilization"]

# Numeric activations in dataflow order, read from NmcDecodeState.tensors.
#
# Deliberately NOT schedule._RESET_NAMES. That tuple is 36 entries, 20 of which
# are barriers (bar_*), MoE task cursors (moe_*_task_head) and expert counters --
# scheduling bookkeeping that is EXPECTED to differ across batch widths, so
# "first differing name in _RESET_NAMES order" would report bar_qkv on nearly
# every run and never reach a stage. It also omits x_raw, x_resid, o_partial and
# lse_partial entirely (those are allocated by make_decode_state but not reset).
#
# The value is the batch axis of each tensor, verified against make_decode_state:
#   x_raw, x_resid, x_attn, x_ffn  (batch, hidden)
#   o_partial                      (max(1, num_sms), batch, Hq * head_dim)
#   lse_partial                    (max(1, num_sms), batch, Hq)
#   router_logits                  (batch, num_experts)
#   topk_scores                    (layers, batch, topk)
#   moe_x, moe_hidden, moe_down_out (max_routed, *) -- indexed by ROUTED SLOT,
#       not by batch row, so there is no row to align. max_routed is
#       num_experts * ceil(batch/moe_bm) * moe_bm with moe_bm == 16 for every
#       supported width, so the shapes happen to match across arms even though
#       the rows do not correspond. They are compared only between arms of equal
#       batch width, and skipped (with a reason) otherwise.
#   lm_logits                      (batch, vocab_size)
#
# This yields STAGE-level attribution (attention vs MoE vs LM head), not
# per-kernel attribution: the tensors are read after the whole persistent launch
# completes, not between fused stages. docs/evaluation.md metric level 3 asks for
# the first differing kernel; reaching that would require dumping intermediates
# from megakernel.cuh, which is out of scope here.
LOCALIZE_ORDER: tuple[tuple[str, int | None], ...] = (
    ("x_raw", 0),
    ("x_resid", 0),
    ("o_partial", 1),
    ("lse_partial", 1),
    ("x_attn", 0),
    ("router_logits", 0),
    ("topk_scores", 1),
    ("moe_x", None),
    ("moe_hidden", None),
    ("moe_down_out", None),
    ("x_ffn", 0),
    ("lm_logits", 0),
)

# o_partial / lse_partial have leading dimension max(1, num_sms), so they are
# only comparable between arms that share num_sms.
NUM_SMS_SCALED = ("o_partial", "lse_partial")

Z95 = 1.959963984540054

# torch.cuda.OutOfMemoryError exists from torch 2.0; torch.OutOfMemoryError was
# added later. Both subclass RuntimeError, so the handler catches RuntimeError
# and uses this only to classify.
_OOM_ERRORS: tuple[type[BaseException], ...] = tuple(
    {
        err
        for err in (
            getattr(torch.cuda, "OutOfMemoryError", None),
            getattr(torch, "OutOfMemoryError", None),
        )
        if isinstance(err, type)
    }
)


def _is_oom(exc: BaseException) -> bool:
    return bool(_OOM_ERRORS and isinstance(exc, _OOM_ERRORS)) or (
        "out of memory" in str(exc).lower()
    )


# ---------------------------------------------------------------------------
# Bit-level helpers. Kept local on purpose: this script depends on nothing but
# the standard library, torch, and the built megakernel, so it can be copied to
# a bare H100 without installing the parity package.
# ---------------------------------------------------------------------------

_ORDERED_INT = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def as_bits(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret a float tensor as same-width ints so == is a bitwise test."""
    if t.dtype in _ORDERED_INT:
        return t.contiguous().view(_ORDERED_INT[t.dtype])
    return t.contiguous()


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(as_bits(a), as_bits(b)))


def ordered_key(t: torch.Tensor) -> torch.Tensor:
    """IEEE-754 sign-magnitude bits mapped to a monotone integer key.

    Lets |key(a) - key(b)| act as a ULP distance that is well defined across the
    sign boundary. +0 and -0 both map to 0.
    """
    itype = _ORDERED_INT[t.dtype]
    raw = t.contiguous().view(itype).to(torch.int64)
    sign_bit = 1 << (t.element_size() * 8 - 1)
    return torch.where(raw < 0, -(raw + sign_bit), raw)


def wilson(successes: int, trials: int, z: float = Z95) -> list[float] | None:
    """95% Wilson score interval for a proportion (docs/evaluation.md 4.5)."""
    if trials <= 0:
        return None
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


_FINGERPRINT_CHUNK_BYTES = 1 << 24  # 16 MiB of input per pass


def _fingerprint(t: torch.Tensor) -> tuple[int, int]:
    """Two exact integer reductions over the raw bytes of ``t``.

    Not a cryptographic hash. Integer arithmetic only, so the result is exact and
    the reduction order cannot change it (int64 overflow wraps, which is still
    deterministic). Used to compare the gathered live K/V window between arms,
    and to record that the weights really were built once.

    Chunked, because the int64 promotion costs 8x the input size and the inputs
    here include the 1 GiB embedding table.
    """
    flat = t.detach().contiguous().flatten().view(torch.uint8)
    n = flat.numel()
    if n == 0:
        return (0, 0)
    s1 = 0
    s2 = 0
    for start in range(0, n, _FINGERPRINT_CHUNK_BYTES):
        chunk = flat[start : start + _FINGERPRINT_CHUNK_BYTES].to(torch.int64)
        idx = torch.arange(
            start + 1, start + chunk.numel() + 1, device=chunk.device, dtype=torch.int64
        )
        s1 += int((chunk * idx).sum().item())
        s2 += int((chunk * idx * idx).sum().item())
    mask = (1 << 63) - 1
    return (s1 & mask, s2 & mask)


def _mix64(*values: int) -> int:
    """Stable 63-bit seed from a tuple of ints. blake2b, not hash(): must not
    depend on PYTHONHASHSEED or the interpreter build."""
    digest = hashlib.blake2b(
        b"".join(struct.pack("<q", int(v)) for v in values), digest_size=8
    ).digest()
    return struct.unpack("<Q", digest)[0] & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# Loading the megakernel.
# ---------------------------------------------------------------------------


class Unavailable(RuntimeError):
    """An environment precondition for running the megakernel is not met."""


@dataclass
class Megakernel:
    library: Any
    native: Any
    schedule: Any
    torch_prefill: Any
    pool: Any
    source_root: Path
    lib_path: Path


def load_megakernel(lib_path: Path) -> Megakernel:
    """Bind the process to one build and import the vendored python modules.

    The source root is derived from ``lib_path``: the build script produces
    ``<checkout>/build/libmk_release.so``, and src/decode/schedule.py computes
    its own _REPO_ROOT from __file__ and hands it to the runtime JIT as the root
    of the include search path, so the modules must be imported from the real
    checkout rather than from a copy.
    """
    if sys.platform != "linux":
        raise Unavailable(
            f"platform is {sys.platform!r}; the Cohere megakernel is Linux-only "
            "(src/jit.cpp includes <dlfcn.h>, <sys/wait.h> and <unistd.h>) and "
            "sm_90a-only (CMAKE_CUDA_ARCHITECTURES 90a, compute_90a in "
            "src/decode/runtime.cu, KITTENS_HOPPER in CMakeLists.txt). "
            "No sm_120 or sm_100 port exists."
        )
    lib_path = lib_path.expanduser().resolve()
    if not lib_path.is_file():
        raise Unavailable(
            f"--lib-path {lib_path} does not exist. Build it first:\n"
            "  bash build_cohere_h100.sh"
        )
    ext_path = lib_path.parent / "mk_ext.abi3.so"
    if not ext_path.is_file():
        raise Unavailable(
            f"{ext_path} is missing. src/native.py hard-codes that filename and "
            "mk_ext.abi3.so links libmk_release.so with RUNPATH=$ORIGIN, so the "
            "two must sit side by side. A missing '.abi3' infix means CMake did "
            "not find Python's Development.SABIModule at configure time."
        )
    source_root = lib_path.parent.parent
    schedule_py = source_root / "src" / "decode" / "schedule.py"
    if not schedule_py.is_file():
        raise Unavailable(
            f"could not find {schedule_py}. The source root is derived from "
            "--lib-path by assuming <checkout>/build/libmk_release.so; do not "
            "move the shared library away from its build directory."
        )
    sys.path.append(str(source_root / "src"))

    try:
        import native  # type: ignore
        from decode import schedule  # type: ignore
        from kv import pool  # type: ignore
        from prefill import torch_prefill  # type: ignore
    except ImportError as exc:  # pragma: no cover - needs the real tree
        raise Unavailable(
            f"importing the megakernel python modules failed: {exc}. "
            "src/prefill/torch_prefill.py imports triton at module scope and it "
            "is not in upstream's requirements.txt; install it explicitly."
        ) from exc

    try:
        library = native.bind(library_path=str(lib_path), debug=PINNED["debug"])
    except Exception as exc:  # pragma: no cover - needs the real tree
        raise Unavailable(f"native.bind({lib_path}) failed: {exc}") from exc

    # Assert the API surface this script couples to still exists, before any GPU
    # work. A missing name here means the checkout is not commit 67d0b9ca.
    required = (
        "SUPPORTED_BATCH_SIZES",
        "DEFAULT_MAX_ATTN_SPLITS",
        "DEFAULT_MIN_ATTN_CHUNK",
        "NMC_VOCAB_SIZE",
        "default_nmc_tiling_for_bs",
        "build_nmc_rr_decode_variant_registry",
        "make_decode_state",
        "_activate_nmc_decode_variant",
        "_refresh_attn_drain_queue",
        "_reset",
        "_seed",
        "_launch_nmc_decode",
        "_upgate_weight_chunks_for_tiling",
    )
    missing = [name for name in required if not hasattr(schedule, name)]
    if missing:
        raise Unavailable(
            "decode.schedule is missing names this script needs: "
            f"{missing}. Expected upstream commit {UPSTREAM_COMMIT}."
        )
    if tuple(schedule.SUPPORTED_BATCH_SIZES) != SUPPORTED_BATCH_SIZES:
        raise Unavailable(
            f"schedule.SUPPORTED_BATCH_SIZES is {schedule.SUPPORTED_BATCH_SIZES}, "
            f"this script assumes {SUPPORTED_BATCH_SIZES}."
        )
    for key, expected in (
        ("max_attn_splits", schedule.DEFAULT_MAX_ATTN_SPLITS),
        ("min_attn_chunk", schedule.DEFAULT_MIN_ATTN_CHUNK),
    ):
        if PINNED[key] != expected:
            raise Unavailable(
                f"pinned {key}={PINNED[key]} disagrees with upstream default {expected}."
            )
    if int(torch_prefill.DEFAULT_PAGE_BLOCK) != PINNED["page_block"]:
        raise Unavailable(
            f"pinned page_block={PINNED['page_block']} disagrees with upstream "
            f"DEFAULT_PAGE_BLOCK={torch_prefill.DEFAULT_PAGE_BLOCK}."
        )
    if float(torch_prefill.SYNTHETIC_WEIGHT_STDDEV) != KV_STDDEV:
        raise Unavailable(
            f"KV_STDDEV={KV_STDDEV} disagrees with upstream "
            f"SYNTHETIC_WEIGHT_STDDEV={torch_prefill.SYNTHETIC_WEIGHT_STDDEV}."
        )

    return Megakernel(
        library=library,
        native=native,
        schedule=schedule,
        torch_prefill=torch_prefill,
        pool=pool,
        source_root=source_root,
        lib_path=lib_path,
    )


def check_device(device: torch.device) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise Unavailable("torch reports no CUDA device.")
    if device.type != "cuda":
        raise Unavailable(f"--device must be a CUDA device, got {device}.")
    index = 0 if device.index is None else device.index
    props = torch.cuda.get_device_properties(index)
    capability = (props.major, props.minor)
    if capability != (9, 0):
        raise Unavailable(
            f"GPU is {props.name!r} with compute capability "
            f"sm_{props.major}{props.minor}, not sm_90a. The Cohere megakernel "
            "targets 90a only (CMAKE_CUDA_ARCHITECTURES 90a, compute_90a in "
            "src/decode/runtime.cu, KITTENS_HOPPER). Refusing to run."
        )
    driver_version = None
    try:  # not a public API in every torch release
        driver_version = int(torch._C._cuda_getDriverVersion())  # type: ignore[attr-defined]
    except Exception:
        driver_version = None
    return {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": int(props.multi_processor_count),
        "total_memory_bytes": int(props.total_memory),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_driver_version": driver_version,
        "cuda_driver_version_note": (
            "torch._C._cuda_getDriverVersion(); null means the private API was "
            "unavailable and the driver version is UNDETERMINED here"
        ),
    }


# ---------------------------------------------------------------------------
# The deterministic, batch-width-independent K/V fill.
# ---------------------------------------------------------------------------


@dataclass
class FillReport:
    evicted_spans: list[list[int]] = field(default_factory=list)
    filled_positions: int = 0
    pages_written: int = 0


class DeterministicKvFill:
    """Overwrite the live K/V window with content keyed by (layer, logical page).

    The key is deliberately (seed, layer, logical page) and NOTHING else. It does
    not include the row index, the batch width, the arena size, the physical
    block index, or any notion of draw order, which is exactly what makes
    position p of any row of any arm hold identical bytes.
    """

    def __init__(self, seed: int, page_block: int, n_kv_heads: int, head_dim: int):
        self.seed = int(seed)
        self.page_block = int(page_block)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self._cache: dict[tuple[int, int], torch.Tensor] = {}
        self._cache_limit = 4096

    def page_content(self, layer: int, logical_page: int) -> torch.Tensor:
        """``(2, page_block, n_kv_heads, head_dim)`` bf16: index 0 is K, 1 is V."""
        key = (int(layer), int(logical_page))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_mix64(self.seed, layer, logical_page))
        # fp32 then cast: normal_ coverage for bf16 on CPU varies by torch
        # release, and the narrowing cast is itself deterministic.
        raw = torch.empty(
            (2, self.page_block, self.n_kv_heads, self.head_dim), dtype=torch.float32
        )
        raw.normal_(0.0, KV_STDDEV, generator=generator)
        content = raw.to(torch.bfloat16)
        if len(self._cache) < self._cache_limit:
            self._cache[key] = content
        return content

    def apply(self, kv_cache: Any, cfg: Any, row_lengths: Sequence[int]) -> FillReport:
        report = FillReport()
        page_block = int(kv_cache.page_block)
        if page_block != self.page_block:
            raise AssertionError(
                f"page_block mismatch: fill={self.page_block} cache={page_block}"
            )
        device = kv_cache.k_pool.device
        # One host copy of the whole page table; the scatter is then index math.
        table = kv_cache.page_table.detach().to("cpu")
        num_layers = int(cfg.num_hidden_layers)
        sliding_window = int(cfg.sliding_window)
        lengths = [int(v) for v in row_lengths]

        for layer in range(num_layers):
            sliding = cfg.layer_types[layer] == "sliding_attention"
            max_pages = max(
                (length + page_block - 1) // page_block for length in lengths
            ) if lengths else 0
            for logical_page in range(max_pages):
                lo = logical_page * page_block
                # Destination physical blocks for this (layer, logical page),
                # grouped by how many slots of the page are live.
                by_span: dict[int, list[int]] = {}
                for row, length in enumerate(lengths):
                    if length <= 0 or lo >= length:
                        continue
                    hi = min(lo + page_block, length)
                    window_lo = max(0, length - sliding_window + 1) if sliding else 0
                    block = int(table[layer, row, logical_page])
                    if block == PAGE_TABLE_SENTINEL:
                        if hi > window_lo:
                            raise AssertionError(
                                "unallocated page inside the live window: "
                                f"layer={layer} ({cfg.layer_types[layer]}) row={row} "
                                f"logical_page={logical_page} positions=[{lo},{hi}) "
                                f"seqlen={length} window_lo={window_lo}. "
                                "Either the fixture is wrong or the predicted "
                                "sliding-window boundary needs re-deriving."
                            )
                        report.evicted_spans.append([layer, row, lo, hi])
                        continue
                    by_span.setdefault(hi - lo, []).append(block)
                if not by_span:
                    continue
                content = self.page_content(layer, logical_page)
                for span, blocks in by_span.items():
                    index = torch.tensor(blocks, dtype=torch.long, device=device)
                    kv_cache.k_pool[index, :span] = content[0, :span].to(device)
                    kv_cache.v_pool[index, :span] = content[1, :span].to(device)
                    report.pages_written += len(blocks)
                    report.filled_positions += span * len(blocks)
        return report


def live_window_fingerprint(kv_cache: Any, cfg: Any, row: int, seqlen: int) -> str:
    """Fingerprint the K/V actually readable at row ``row``'s live positions.

    Gathered back out of the pools rather than taken from the fill source, so a
    scatter that wrote the right bytes to the wrong block is caught. Walks one
    layer at a time to bound peak memory.
    """
    digest = hashlib.blake2b(digest_size=16)
    digest.update(struct.pack("<q", int(seqlen)))
    if seqlen <= 0:
        return digest.hexdigest()
    page_block = int(kv_cache.page_block)
    table = kv_cache.page_table[:, row, :].detach().to("cpu")
    num_pages = (int(seqlen) + page_block - 1) // page_block
    for layer in range(int(cfg.num_hidden_layers)):
        spans: list[tuple[int, int]] = []
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for logical_page in range(num_pages):
            block = int(table[layer, logical_page])
            if block == PAGE_TABLE_SENTINEL:
                continue
            lo = logical_page * page_block
            hi = min(lo + page_block, int(seqlen))
            spans.append((lo, hi))
            k_parts.append(kv_cache.k_pool[block, : hi - lo])
            v_parts.append(kv_cache.v_pool[block, : hi - lo])
        digest.update(struct.pack("<q", layer))
        for lo, hi in spans:
            digest.update(struct.pack("<qq", lo, hi))
        if not k_parts:
            continue
        for part in (torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0)):
            s1, s2 = _fingerprint(part)
            digest.update(struct.pack("<qq", s1, s2))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Arm planning: mapping k+1 window positions onto the batch dimension.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmPlan:
    """Everything a single launch needs, including the padding bookkeeping."""

    rows: int                   # logically meaningful rows
    width: int                  # actual batch width handed to the kernel
    fake_lengths: list[int]     # per-row prefill lengths, 0 on masked rows
    row_active: list[int]
    positions: list[int]        # this step's write positions; masked rows stay 0
    tokens: list[int]
    context_len: int
    padded: bool

    def record(self) -> dict[str, Any]:
        out = {
            "rows_read": self.rows,
            "batch_width": self.width,
            "fake_lengths": list(self.fake_lengths),
            "row_active": list(self.row_active),
            "positions": list(self.positions),
            "context_len": self.context_len,
        }
        # Only present when the measurement used a wider kernel than the number
        # of logical rows, so it is never misread as a true width-N measurement.
        out["padded_batch"] = self.width if self.padded else None
        return out


def plan_arm(lengths: Sequence[int], tokens: Sequence[int]) -> ArmPlan:
    """Build the launch vectors for ``len(lengths)`` logical rows.

    k = 5 needs width 6, which is not in SUPPORTED_BATCH_SIZES, so it launches at
    width 8 with two masked rows. make_synthetic_kv_prefill requires a masked row
    to have fake_prompt_len == 0 and forbids masking every row; masked rows keep
    position 0, mirroring upstream's own `(base + step) if active else base` rule
    with base 0.
    """
    rows = len(lengths)
    if rows != len(tokens):
        raise ValueError("lengths and tokens must have equal length")
    if rows < 1:
        raise ValueError("at least one row is required")
    candidates = [w for w in SUPPORTED_BATCH_SIZES if w >= rows]
    if not candidates:
        raise ValueError(
            f"{rows} rows exceed the widest supported batch size "
            f"{max(SUPPORTED_BATCH_SIZES)}; k must be <= 7."
        )
    width = min(candidates)
    pad = width - rows
    lengths = [int(v) for v in lengths]
    return ArmPlan(
        rows=rows,
        width=width,
        fake_lengths=lengths + [0] * pad,
        row_active=[1] * rows + [0] * pad,
        positions=lengths + [0] * pad,
        tokens=[int(t) for t in tokens] + [0] * pad,
        context_len=max(lengths) + 1,
        padded=pad > 0,
    )


# ---------------------------------------------------------------------------
# Running one arm.
# ---------------------------------------------------------------------------


@dataclass
class ArmResult:
    plan: ArmPlan
    num_sms: int
    tiling_key: str
    moe_prefetch_stages: int
    bucket_upper: int
    logits: list[torch.Tensor]          # one per launch, [width, vocab] bf16, CPU
    stages: list[dict[str, torch.Tensor]]
    kv_fingerprints: list[str]          # one per logical row
    fill: FillReport
    launch_ms: list[float]

    def record(self) -> dict[str, Any]:
        out = self.plan.record()
        out.update(
            num_sms=self.num_sms,
            tiling_key=self.tiling_key,
            moe_prefetch_stages=self.moe_prefetch_stages,
            schedule_bucket_upper=self.bucket_upper,
            kv_fingerprints=list(self.kv_fingerprints),
            kv_positions_filled=self.fill.filled_positions,
            kv_pages_written=self.fill.pages_written,
            evicted_spans=self.fill.evicted_spans,
            launches=len(self.logits),
            launch_ms=[round(v, 4) for v in self.launch_ms],
        )
        return out


class Runner:
    """Owns the process-global state: the bound library, the weights, the JIT."""

    def __init__(self, mk: Megakernel, device: torch.device, seed: int):
        self.mk = mk
        self.device = device
        self.seed = int(seed)
        self.cfg = mk.torch_prefill.NmcConfig.release()
        if int(self.cfg.vocab_size) != int(mk.schedule.NMC_VOCAB_SIZE):
            raise Unavailable(
                f"cfg.vocab_size={self.cfg.vocab_size} disagrees with "
                f"schedule.NMC_VOCAB_SIZE={mk.schedule.NMC_VOCAB_SIZE}."
            )
        self._registries: dict[tuple[int, int, int, int], Any] = {}
        self._jit_handles: dict[str, Any] = {}
        self._weights: dict[str, Any] | None = None
        self.weights_fingerprint: dict[str, list[int]] = {}

    # -- tiling / registry -------------------------------------------------

    def tiling(self, width: int) -> Any:
        return self.mk.schedule.default_nmc_tiling_for_bs(
            batch=int(width),
            moe_combine_atomic_tma=PINNED["moe_combine_atomic_tma"],
        )

    def registry(self, width: int, num_sms: int, min_ctx: int, max_ctx: int) -> Any:
        """One registry per (width, num_sms, context range), JIT handles shared.

        Registries own their jit_handles dict, so a handle compiled for one
        registry is injected into the next registry with the same tiling key
        before ensure_jit_handles runs. Without that, every fixture would trigger
        another JitKernel.compile of the very slow runtime.cu translation unit.
        """
        key = (int(width), int(num_sms), int(min_ctx), int(max_ctx))
        hit = self._registries.get(key)
        if hit is not None:
            return hit
        schedule = self.mk.schedule
        tiling = self.tiling(width)
        registry = schedule.build_nmc_rr_decode_variant_registry(
            cfg=self.cfg,
            batch=int(width),
            num_sms=int(num_sms),
            device=self.device,
            tiling=tiling,
            num_layers=int(self.cfg.num_hidden_layers),
            launch_mode=PINNED["launch_mode"],
            page_block=PINNED["page_block"],
            max_attn_splits=PINNED["max_attn_splits"],
            min_attn_chunk=PINNED["min_attn_chunk"],
            min_context_len=int(min_ctx),
            max_context_len=int(max_ctx),
            attn_drain=PINNED["attn_drain"],
            attn_drain_sms=PINNED["attn_drain_sms"],
            moe_drain_sms=PINNED["moe_drain_sms"],
            rr_dependency_affinity=PINNED["rr_dependency_affinity"],
            ablation=PINNED["ablation"],
        )
        for tiling_key in list(registry.tilings):
            cached = self._jit_handles.get(tiling_key)
            if cached is not None:
                registry.jit_handles[tiling_key] = cached
        registry.ensure_jit_handles(library=self.mk.library)
        self._jit_handles.update(registry.jit_handles)
        self._registries[key] = registry
        return registry

    # -- weights -----------------------------------------------------------

    def weights(self) -> dict[str, Any]:
        """Build the synthetic weights ONCE, seeded, and reuse them everywhere.

        Rebuilding per arm would be both ~64 GiB of churn and a second source of
        cross-arm difference. make_fast_nmc_weights draws through
        torch.empty(...).normal_(0, 0.01) on the global RNG and takes no
        generator argument, so the seed has to be set immediately before the call.

        The upgate interleave chunks come from the tiling, because
        make_decode_state rejects weights whose _upgate_chunk / _moe_upgate_chunk
        disagree with _upgate_weight_chunks_for_tiling(tiling). _validate_nmc_tiling
        forces upgate.bn == moe_upgate.bn == 128 for every supported width, so the
        chunks are (64, 64) at every batch width and one weight set serves all --
        asserted below rather than assumed.
        """
        if self._weights is not None:
            return self._weights
        schedule = self.mk.schedule
        chunks = {
            width: schedule._upgate_weight_chunks_for_tiling(self.tiling(width))
            for width in SUPPORTED_BATCH_SIZES
        }
        distinct = set(chunks.values())
        if len(distinct) != 1:
            raise Unavailable(
                "the fused UpGate interleave chunk is batch-width dependent "
                f"({chunks}); one shared weight set cannot serve every arm."
            )
        upgate_chunk, moe_upgate_chunk = distinct.pop()
        torch.manual_seed(self.seed)
        weights = self.mk.torch_prefill.make_fast_nmc_weights(
            cfg=self.cfg,
            device=self.device,
            dtype=torch.bfloat16,
            upgate_chunk=int(upgate_chunk),
            moe_upgate_chunk=int(moe_upgate_chunk),
        )
        torch.cuda.synchronize(self.device)
        # Cheap evidence in the artifact that every arm saw the same weights:
        # these tensors are built once and never rewritten.
        for name in ("model.embed_tokens.weight", "W_qkv", "W_router", "input_layernorm.weight"):
            s1, s2 = _fingerprint(weights[name])
            self.weights_fingerprint[name] = [s1, s2]
        self._weights = weights
        return weights

    # -- fixtures ----------------------------------------------------------

    @contextlib.contextmanager
    def fixture(self, plan: ArmPlan) -> Iterator[Any]:
        """Build one synthetic fixture and guarantee its KV handle is closed.

        NmcPagedKvCache.close() drops the native handle and returns its blocks to
        the process-global arena. Handles are independent allocators over one
        pool, so a fixture that is merely dropped leaks its blocks for the
        process lifetime; with a fresh fixture per arm that would exhaust the
        arena inside one run.
        """
        prefill = self.mk.torch_prefill.make_synthetic_kv_prefill(
            cfg=self.cfg,
            device=self.device,
            dtype=torch.bfloat16,
            batch=plan.width,
            fake_prompt_len=plan.fake_lengths,
            max_new_tokens=1,
            page_block=PINNED["page_block"],
            frac_vram_utilization=FRAC_VRAM_UTILIZATION,
            row_active=plan.row_active,
        )
        try:
            yield prefill
        finally:
            try:
                prefill.kv_cache.close()
            except Exception as exc:  # pragma: no cover
                print(f"  warning: kv_cache.close() raised: {exc}", file=sys.stderr)

    def prime_arena(self, width: int, length: int) -> None:
        """Size the process-global K/V arena from the widest arm up front.

        get_nmc_shared_kv_arena allocates once and returns the same pool forever
        after, and allocate_nmc_paged_kv_cache prices its floor as
        num_layers * batch_size * floor_pages. If a narrow arm allocated first,
        a later wide arm could hit upstream's
        "fixed NMC KV arena is too small for this request". Allocating the widest
        geometry first also means the arena is sized while free VRAM is at its
        maximum (the weights are allocated before this call, deliberately).
        """
        plan = plan_arm([length] * width, [0] * width)
        with self.fixture(plan):
            pass

    # -- the launch --------------------------------------------------------

    def run(
        self,
        plan: ArmPlan,
        *,
        num_sms: int,
        ctx_range: tuple[int, int],
        launches: int = 1,
        want_stages: bool = True,
    ) -> ArmResult:
        """Build a fixture, fill it deterministically, and launch ``launches`` times.

        ``launches > 1`` repeats the IDENTICAL launch: step_decode_positions and
        the drain-queue refresh happen once, then each launch is
        _reset -> _seed -> _launch, which is exactly how upstream's own profiler
        calibration repeats a step at a fixed KV position. ``launches == 1`` is
        what every batch-width and SM-count arm uses.
        """
        schedule = self.mk.schedule
        cfg = self.cfg
        weights = self.weights()
        vocab = int(cfg.vocab_size)
        for token in plan.tokens:
            if not 0 <= token < vocab:
                raise ValueError(
                    f"token id {token} outside [0, {vocab}); _seed does an "
                    "unchecked embed_tokens.index_select, so an out-of-range id "
                    "is an out-of-bounds device read rather than an exception."
                )
        tiling = self.tiling(plan.width)
        registry = self.registry(plan.width, num_sms, ctx_range[0], ctx_range[1])
        fill = DeterministicKvFill(
            seed=self.seed,
            page_block=PINNED["page_block"],
            n_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim),
        )
        logits: list[torch.Tensor] = []
        stages: list[dict[str, torch.Tensor]] = []
        launch_ms: list[float] = []

        with self.fixture(plan) as prefill:
            report = fill.apply(prefill.kv_cache, cfg, plan.fake_lengths)
            torch.cuda.synchronize(self.device)
            # Fingerprint BEFORE the launch: the launch writes K/V at the current
            # position, and step_decode_positions may allocate a page for it.
            fingerprints = [
                live_window_fingerprint(
                    prefill.kv_cache, cfg, row, plan.fake_lengths[row]
                )
                for row in range(plan.rows)
            ]
            state = schedule.make_decode_state(
                library=self.mk.library,
                prefill=prefill,
                weights=weights,
                cfg=cfg,
                num_sms=int(num_sms),
                tiling=tiling,
                decode_registry=registry,
            )
            # Order below is not negotiable:
            #   _activate_nmc_decode_variant must run or state.active_variant
            #     stays None and jit_handle_for has nothing to look up.
            #   step_decode_positions must precede the drain refresh, because
            #     attention includes the current token and the refresh reads the
            #     just-written cache_seqlens.
            #   _refresh_attn_drain_queue must run or desc.attn_queue_len stays
            #     stale; upstream's own _RESET_NAMES comment says a consumed
            #     queue makes the combine wait HANG.
            #   _reset must precede _seed, since _reset zeroes lm_logits.
            variant, _ = schedule._activate_nmc_decode_variant(
                state, context_len=plan.context_len
            )
            handle = registry.jit_handle_for(variant)
            prefill.kv_cache.step_decode_positions(plan.positions, plan.row_active)
            schedule._refresh_attn_drain_queue(state, cache_seqlens=plan.positions)
            tokens = torch.tensor(plan.tokens, dtype=torch.long, device=self.device)
            for _ in range(launches):
                schedule._reset(state)
                schedule._seed(state, weights, cfg, tokens)
                started = time.perf_counter()
                schedule._launch_nmc_decode(
                    handle=handle, state=state, device=self.device
                )
                torch.cuda.synchronize(self.device)
                launch_ms.append((time.perf_counter() - started) * 1000.0)
                # lm_logits is scratch that the next _reset zeroes, so clone
                # immediately. Snapshots go to host memory: the weights and the
                # arena already dominate VRAM.
                logits.append(state.tensors["lm_logits"].detach().clone().cpu())
                if want_stages:
                    # ~32 MiB of host memory per launch at width 8 (moe_x,
                    # moe_down_out and o_partial dominate). With --reps 20 that
                    # is ~640 MiB held while one geometry is measured.
                    stages.append(
                        {
                            name: state.tensors[name].detach().clone().cpu()
                            for name, _axis in LOCALIZE_ORDER
                            if name in state.tensors
                        }
                    )
            del state
        return ArmResult(
            plan=plan,
            num_sms=int(num_sms),
            tiling_key=tiling.as_json(),
            moe_prefetch_stages=int(tiling.moe_upgate.prefetch_stages),
            bucket_upper=int(variant.bucket_upper),
            logits=logits,
            stages=stages,
            kv_fingerprints=fingerprints,
            fill=report,
            launch_ms=launch_ms,
        )


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------


def compare_logit_rows(
    ref: torch.Tensor, test: torch.Tensor, labels: Sequence[str]
) -> dict[str, Any]:
    """Compare matched logit rows. ``ref``/``test`` are [R, V] bf16 on the host.

    Bitwise equality is decided on the bf16 bits. fp32 appears only in the
    magnitude metrics, which cannot create or hide a bit difference but do make
    the size of one readable.
    """
    if ref.shape != test.shape or ref.dtype != test.dtype:
        return {
            "status": "shape-mismatch",
            "ref_shape": list(ref.shape),
            "test_shape": list(test.shape),
            "ref_dtype": str(ref.dtype),
            "test_dtype": str(test.dtype),
        }
    rows = int(ref.shape[0])
    ref_bits, test_bits = as_bits(ref), as_bits(test)
    equal_mask = (ref_bits == test_bits).all(dim=-1)
    ref_f, test_f = ref.float(), test.float()
    max_abs = (ref_f - test_f).abs().amax(dim=-1)
    ulps = (ordered_key(ref) - ordered_key(test)).abs()
    max_ulp = ulps.amax(dim=-1)
    diff_elements = (ref_bits != test_bits).sum(dim=-1)
    ref_arg = ref_f.argmax(dim=-1)
    test_arg = test_f.argmax(dim=-1)
    flips = ref_arg != test_arg
    top2 = ref_f.topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]

    identical = int(equal_mask.sum().item())
    per_row = []
    for i in range(rows):
        per_row.append(
            {
                "label": labels[i] if i < len(labels) else str(i),
                "bit_identical": bool(equal_mask[i]),
                "differing_elements": int(diff_elements[i].item()),
                "max_abs_diff": float(max_abs[i].item()),
                "max_ulp_diff": int(max_ulp[i].item()),
                "argmax_ref": int(ref_arg[i].item()),
                "argmax_test": int(test_arg[i].item()),
                "argmax_flip": bool(flips[i]),
                # Reported for every row, but only meaningful where a flip
                # happened: it is how close the reference call already was.
                "top2_margin": float(margin[i].item()),
            }
        )
    flip_count = int(flips.sum().item())
    return {
        "status": "ok",
        "rows": rows,
        "vocab": int(ref.shape[-1]),
        "dtype": str(ref.dtype),
        "rows_bit_identical": identical,
        "fraction_bit_identical": identical / rows if rows else None,
        "fraction_bit_identical_wilson95": wilson(identical, rows),
        "max_abs_diff": float(max_abs.max().item()),
        "max_ulp_diff": int(max_ulp.max().item()),
        "argmax_flips": flip_count,
        "argmax_flip_rate": flip_count / rows if rows else None,
        "argmax_flip_rate_wilson95": wilson(flip_count, rows),
        "top2_margin_at_flips": [
            float(margin[i].item()) for i in range(rows) if bool(flips[i])
        ],
        "first_divergent_row": (
            int((~equal_mask).nonzero()[0].item()) if bool((~equal_mask).any()) else -1
        ),
        "per_row": per_row,
    }


def localize_stages(
    ref: dict[str, torch.Tensor],
    test: dict[str, torch.Tensor],
    *,
    ref_row: int,
    test_row: int,
    same_width: bool,
    same_num_sms: bool,
) -> dict[str, Any]:
    """First differing activation stage, in dataflow order.

    Gives stage-level attribution -- attention output vs MoE vs LM head -- not
    per-kernel attribution. See the LOCALIZE_ORDER comment.
    """
    checked: list[str] = []
    skipped: list[dict[str, str]] = []
    first: dict[str, Any] | None = None
    for name, axis in LOCALIZE_ORDER:
        if name not in ref or name not in test:
            skipped.append({"tensor": name, "reason": "absent from state.tensors"})
            continue
        a, b = ref[name], test[name]
        if name in NUM_SMS_SCALED and not same_num_sms:
            skipped.append(
                {
                    "tensor": name,
                    "reason": "leading dim is max(1, num_sms); arms differ in num_sms",
                }
            )
            continue
        if axis is None:
            if not same_width:
                skipped.append(
                    {
                        "tensor": name,
                        "reason": "indexed by routed slot, not batch row; "
                                  "not row-alignable across batch widths",
                    }
                )
                continue
        else:
            if a.shape[axis] <= ref_row or b.shape[axis] <= test_row:
                skipped.append(
                    {"tensor": name, "reason": f"row out of range on axis {axis}"}
                )
                continue
            a = a.narrow(axis, ref_row, 1)
            b = b.narrow(axis, test_row, 1)
        if a.shape != b.shape or a.dtype != b.dtype:
            skipped.append(
                {
                    "tensor": name,
                    "reason": f"shape/dtype still disagree after alignment: "
                              f"{tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}",
                }
            )
            continue
        checked.append(name)
        if bitwise_equal(a, b):
            continue
        entry: dict[str, Any] = {
            "tensor": name,
            "elements": int(a.numel()),
            "differing_elements": int((as_bits(a) != as_bits(b)).sum().item()),
        }
        if a.dtype in _ORDERED_INT:
            entry["max_abs_diff"] = float((a.float() - b.float()).abs().max().item())
            entry["max_ulp_diff"] = int(
                (ordered_key(a) - ordered_key(b)).abs().max().item()
            )
        first = entry
        break
    return {
        "first_differing_stage": first,
        "stages_checked": checked,
        "stages_skipped": skipped,
        "attribution": "stage-level (attention / MoE / LM head), not per-kernel",
    }


def fixture_guard(ref: ArmResult, test: ArmResult, pairs: Sequence[tuple[int, int]]) -> dict[str, Any] | None:
    """Reject a comparison whose two arms did not see identical K/V.

    This is the gate that stops a fixture artefact from being reported as a
    kernel divergence. ``pairs`` is (ref_row, test_row).
    """
    bad = []
    for ref_row, test_row in pairs:
        a = ref.kv_fingerprints[ref_row]
        b = test.kv_fingerprints[test_row]
        if a != b:
            bad.append(
                {
                    "ref_row": ref_row,
                    "test_row": test_row,
                    "ref_fingerprint": a,
                    "test_fingerprint": b,
                }
            )
    if not bad:
        return None
    return {
        "status": "fixture-mismatch",
        "note": (
            "the two arms did not see identical K/V at identical logical "
            "positions, so no conclusion about the kernel can be drawn from "
            "this comparison. Invariant I is violated: investigate "
            "DeterministicKvFill, not the megakernel."
        ),
        "mismatches": bad,
    }


# ---------------------------------------------------------------------------
# Experiments.
# ---------------------------------------------------------------------------


_TOKEN_DOMAIN = 0x77696E  # "win": keeps the token stream out of the fill's keyspace


def window_tokens(seed: int, count: int, vocab: int) -> list[int]:
    """Deterministic window token ids, independent of batch width and arm order.

    ``count`` is part of the key, so the k=1 and k=7 windows are different token
    sequences. Every arm of a single comparison asks for the same ``count`` and
    therefore gets the same tokens, which is the only property that matters.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_mix64(seed, _TOKEN_DOMAIN, count))
    return [
        int(v) for v in torch.randint(0, vocab, (count,), generator=generator).tolist()
    ]


def geometries_for(start: int, ks: Sequence[int]) -> list[tuple[str, list[int]]]:
    """Every (name, per-row-lengths) geometry the batch-width experiment uses."""
    out: list[tuple[str, list[int]]] = [("width1", [start])]
    for k in ks:
        out.append((f"verify_k{k}", [start + j for j in range(k + 1)]))
    return out


def experiment_noise_floor(
    runner: Runner, *, start: int, ks: Sequence[int], reps: int, num_sms: int
) -> list[dict[str, Any]]:
    """(a) Run-to-run determinism. Runs first; gates (b) and (c).

    One fixture per geometry, ``reps`` identical launches, every logit row
    compared bitwise against launch 0. The geometries are exactly the arms that
    experiment (b) will use, so the floor applies to the comparison that needs it.
    """
    vocab = int(runner.cfg.vocab_size)
    records: list[dict[str, Any]] = []
    # Widest geometry first: see Runner.prime_arena.
    geometries = sorted(geometries_for(start, ks), key=lambda g: -len(g[1]))
    for name, lengths in geometries:
        tokens = window_tokens(runner.seed, len(lengths), vocab)
        plan = plan_arm(lengths, tokens)
        ctx = (start + 1, start + max(ks, default=0) + 1)
        print(f"  [a] {name}: width={plan.width} rows={plan.rows} reps={reps}")
        arm = runner.run(
            plan, num_sms=num_sms, ctx_range=ctx, launches=reps, want_stages=True
        )
        labels = [f"row{j}" for j in range(plan.rows)]
        comparisons = []
        for i in range(1, len(arm.logits)):
            metrics = compare_logit_rows(
                arm.logits[0][: plan.rows], arm.logits[i][: plan.rows], labels
            )
            entry: dict[str, Any] = {"launch": i, **metrics}
            if metrics.get("status") == "ok" and metrics["rows_bit_identical"] < plan.rows:
                row = max(0, int(metrics["first_divergent_row"]))
                entry["localization"] = localize_stages(
                    arm.stages[0],
                    arm.stages[i],
                    ref_row=row,
                    test_row=row,
                    same_width=True,
                    same_num_sms=True,
                )
            comparisons.append(entry)
        total_rows = sum(c["rows"] for c in comparisons if c.get("status") == "ok")
        identical = sum(
            c["rows_bit_identical"] for c in comparisons if c.get("status") == "ok"
        )
        flips = sum(c["argmax_flips"] for c in comparisons if c.get("status") == "ok")
        records.append(
            {
                "experiment": "noise_floor",
                "geometry": name,
                "arm": arm.record(),
                "reference_launch": 0,
                "comparisons": comparisons,
                "aggregate": {
                    "row_comparisons": total_rows,
                    "rows_bit_identical": identical,
                    "fraction_bit_identical": identical / total_rows if total_rows else None,
                    "fraction_bit_identical_wilson95": wilson(identical, total_rows),
                    "argmax_flips": flips,
                    "deterministic": total_rows > 0 and identical == total_rows,
                },
                "note": (
                    "one fixture, one token, repeated launches. "
                    "step_decode_positions and _refresh_attn_drain_queue run "
                    "once; each launch is _reset -> _seed -> _launch at a fixed "
                    "KV position, which is how upstream repeats a step for its "
                    "own profiler calibration. The GEOMETRY matches the "
                    "correspondingly named arm of experiment (b) -- same batch "
                    "width, same per-row lengths, same pinned knobs -- so the "
                    "floor applies to that arm. The token ids are "
                    "window_tokens(seed, rows), which for the 'width1' geometry "
                    "is not the same token experiment (b)'s narrow arms use; the "
                    "floor characterises the configuration, not one token."
                ),
            }
        )
    return records


def experiment_batch_width(
    runner: Runner, *, start: int, ks: Sequence[int], num_sms: int
) -> list[dict[str, Any]]:
    """(b) Batch-width invariance -- the headline experiment.

    For each k: the wide arm (one launch at batch width k+1, row j scoring window
    token j against a cache of length start+j) is run FIRST, then k+1 independent
    narrow arms (a FRESH width-1 fixture per window index j at
    fake_prompt_len = start + j, exactly one launch each) are compared against it
    row by row.

    The wide arm runs first for two reasons: the K/V arena is sized on the first
    allocation, and keeping a single wide snapshot in host memory while narrow
    arms stream past costs less than the reverse.
    """
    vocab = int(runner.cfg.vocab_size)
    records: list[dict[str, Any]] = []
    for k in sorted(ks, reverse=True):
        tokens = window_tokens(runner.seed, k + 1, vocab)
        wide_plan = plan_arm([start + j for j in range(k + 1)], tokens)
        ctx = (start + 1, start + k + 1)
        print(f"  [b] k={k}: wide arm width={wide_plan.width} rows={wide_plan.rows}")
        wide = runner.run(wide_plan, num_sms=num_sms, ctx_range=ctx, launches=1)
        comparisons = []
        for j in range(k + 1):
            narrow_plan = plan_arm([start + j], [tokens[j]])
            print(f"  [b] k={k}: narrow arm j={j} length={start + j}")
            narrow = runner.run(
                narrow_plan, num_sms=num_sms, ctx_range=ctx, launches=1
            )
            guard = fixture_guard(narrow, wide, [(0, j)])
            entry: dict[str, Any] = {
                "window_index": j,
                "logical_position": start + j,
                "token_id": tokens[j],
                "narrow_arm": narrow.record(),
            }
            if guard is not None:
                entry.update(guard)
                comparisons.append(entry)
                continue
            metrics = compare_logit_rows(
                narrow.logits[0][0:1], wide.logits[0][j : j + 1], [f"window{j}"]
            )
            entry.update(metrics)
            if metrics.get("status") == "ok" and metrics["rows_bit_identical"] < 1:
                entry["localization"] = localize_stages(
                    narrow.stages[0],
                    wide.stages[0],
                    ref_row=0,
                    test_row=j,
                    same_width=(narrow.plan.width == wide.plan.width),
                    same_num_sms=True,
                )
            comparisons.append(entry)
            del narrow
        ok = [c for c in comparisons if c.get("status") == "ok"]
        total = len(ok)
        identical = sum(int(bool(c["rows_bit_identical"])) for c in ok)
        flips = sum(c["argmax_flips"] for c in ok)
        records.append(
            {
                "experiment": "batch_width",
                "verify_semantics": "batch-width",
                "k": k,
                "window_size": k + 1,
                "start": start,
                "wide_arm": wide.record(),
                "comparisons": comparisons,
                "aggregate": {
                    "window_rows_compared": total,
                    "rows_bit_identical": identical,
                    "fraction_bit_identical": identical / total if total else None,
                    "fraction_bit_identical_wilson95": wilson(identical, total),
                    "argmax_flips": flips,
                    "fixture_mismatches": sum(
                        1 for c in comparisons if c.get("status") == "fixture-mismatch"
                    ),
                },
                "note": (
                    "batch-width invariance at a fixed query row. NOT the "
                    "query-row verify axis of harness/parity_hf.py: the "
                    "megakernel is decode-only and processes exactly one query "
                    "row per sequence per launch, so the k+1 window is mapped "
                    "onto the batch dimension."
                ),
                "tiling_caveat": (
                    "default_nmc_tiling_for_bs is batch-keyed and the tiling is "
                    "the JIT cache key, so the two arms run different compiled "
                    "kernels (moe_prefetch_stages 0 at width 1, 1 otherwise). "
                    "Compare the recorded tiling_key values."
                ),
            }
        )
        del wide
    return records


def experiment_sm_count(
    runner: Runner, *, start: int, sweep: Sequence[int], reference_sms: int
) -> list[dict[str, Any]]:
    """(c) SM-count invariance. Identical work at several --num-sms values."""
    vocab = int(runner.cfg.vocab_size)
    tokens = window_tokens(runner.seed, 1, vocab)
    plan = plan_arm([start], tokens)
    ctx = (start + 1, start + 1)
    print(f"  [c] reference num_sms={reference_sms}")
    reference = runner.run(plan, num_sms=reference_sms, ctx_range=ctx, launches=1)
    comparisons = []
    for num_sms in sweep:
        if int(num_sms) == int(reference_sms):
            continue
        print(f"  [c] num_sms={num_sms}")
        arm = runner.run(plan, num_sms=int(num_sms), ctx_range=ctx, launches=1)
        guard = fixture_guard(reference, arm, [(0, 0)])
        entry: dict[str, Any] = {"num_sms": int(num_sms), "arm": arm.record()}
        if guard is not None:
            entry.update(guard)
            comparisons.append(entry)
            continue
        metrics = compare_logit_rows(
            reference.logits[0][0:1], arm.logits[0][0:1], ["row0"]
        )
        entry.update(metrics)
        if metrics.get("status") == "ok" and metrics["rows_bit_identical"] < 1:
            entry["localization"] = localize_stages(
                reference.stages[0],
                arm.stages[0],
                ref_row=0,
                test_row=0,
                same_width=True,
                same_num_sms=False,
            )
        comparisons.append(entry)
        del arm
    ok = [c for c in comparisons if c.get("status") == "ok"]
    return [
        {
            "experiment": "sm_count",
            "reference_num_sms": int(reference_sms),
            "reference_arm": reference.record(),
            "sweep": [int(v) for v in sweep],
            "comparisons": comparisons,
            "aggregate": {
                "arms_compared": len(ok),
                "arms_bit_identical": sum(
                    int(bool(c["rows_bit_identical"])) for c in ok
                ),
                "argmax_flips": sum(c["argmax_flips"] for c in ok),
            },
            "note": (
                "o_partial and lse_partial have leading dimension "
                "max(1, num_sms), so they are comparable only between arms that "
                "share num_sms and are skipped in this experiment's "
                "localization. lm_logits is num_sms-independent in shape and is "
                "the comparison surface."
            ),
        }
    ]


# ---------------------------------------------------------------------------
# Reporting.
# ---------------------------------------------------------------------------


def print_summary(payload: dict[str, Any]) -> None:
    meta = payload["metadata"]
    print()
    print("=" * 78)
    print("Cohere megakernel batch-invariance summary")
    print("=" * 78)
    print(f"  gpu                : {meta['device']['gpu_name']} "
          f"(sm_{meta['device']['compute_capability'].replace('.', '')}, "
          f"{meta['device']['multi_processor_count']} SMs)")
    print(f"  upstream commit    : {meta['upstream']['expected_commit']} "
          f"(observed: {meta['upstream']['observed_commit']})")
    print(f"  num_sms            : {meta['num_sms']}")
    print(f"  prompt_len / start : {meta['prompt_len']}")
    print(f"  seed               : {meta['seed']}")
    print(f"  verify_semantics   : {payload['verify_semantics']}")
    print()
    header = f"  {'experiment':<14} {'arm':<14} {'rows':>6} {'bitwise':>9} {'maxULP':>8} {'flips':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for rec in payload["experiments"].get("noise_floor", []):
        agg = rec["aggregate"]
        max_ulp = max(
            [c.get("max_ulp_diff", 0) for c in rec["comparisons"] if c.get("status") == "ok"],
            default=0,
        )
        print(f"  {'noise_floor':<14} {rec['geometry']:<14} "
              f"{agg['row_comparisons']:>6} "
              f"{_pct(agg['fraction_bit_identical']):>9} {max_ulp:>8} "
              f"{agg['argmax_flips']:>6}")

    for rec in payload["experiments"].get("batch_width", []):
        agg = rec["aggregate"]
        max_ulp = max(
            [c.get("max_ulp_diff", 0) for c in rec["comparisons"] if c.get("status") == "ok"],
            default=0,
        )
        arm = f"k={rec['k']} w={rec['wide_arm']['batch_width']}"
        print(f"  {'batch_width':<14} {arm:<14} "
              f"{agg['window_rows_compared']:>6} "
              f"{_pct(agg['fraction_bit_identical']):>9} {max_ulp:>8} "
              f"{agg['argmax_flips']:>6}")
        if agg["fixture_mismatches"]:
            print(f"  {'':<14} {'':<14} FIXTURE MISMATCH on "
                  f"{agg['fixture_mismatches']} comparison(s) -- result not usable")

    for rec in payload["experiments"].get("sm_count", []):
        for comp in rec["comparisons"]:
            if comp.get("status") != "ok":
                print(f"  {'sm_count':<14} {comp['num_sms']:<14} "
                      f"{'-':>6} {comp.get('status', '?'):>9}")
                continue
            print(f"  {'sm_count':<14} {comp['num_sms']:<14} "
                  f"{comp['rows']:>6} {_pct(comp['fraction_bit_identical']):>9} "
                  f"{comp['max_ulp_diff']:>8} {comp['argmax_flips']:>6}")

    print()
    floor = payload["experiments"].get("noise_floor")
    if floor:
        clean = all(r["aggregate"]["deterministic"] for r in floor)
        print(f"  noise floor: {'bit-exact across all repeated launches' if clean else 'NOT bit-exact -- differences below this floor mean nothing'}")
    else:
        print("  noise floor: NOT MEASURED (experiment 'a' was not selected); "
              "treat any difference below with suspicion")
    print(f"  json: {payload['metadata']['out_path']}")
    print("  UNVERIFIED tooling: this script was written without ever being run; "
          "see the header comment for what is most likely to need adjustment.")
    print()


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.3f}%"


def observed_upstream_commit(source_root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--lib-path",
        required=True,
        type=Path,
        help="absolute path to the built libmk_release.so "
             "(mk_ext.abi3.so must sit beside it; the megakernel source root is "
             "derived as its grandparent directory)",
    )
    parser.add_argument(
        "--num-sms",
        type=int,
        default=None,
        help="persistent-kernel grid width. Default: the device's own "
             "multi_processor_count (SXM H100 is 132, PCIe H100 is 114); "
             "upstream's runner default is 132.",
    )
    parser.add_argument("--reps", type=int, default=20,
                        help="repeated identical launches in experiment (a) "
                             "(docs/evaluation.md 3.4 uses 20 on Hazy)")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 7],
                        help="speculative window sizes minus one; k+1 <= 8")
    parser.add_argument("--prompt-len", type=int, default=4096,
                        help="cache length of window position 0 (the 'start')")
    parser.add_argument("--seed", type=int, default=0,
                        help="seeds the weights, the K/V fill and the window tokens")
    parser.add_argument("--out", type=Path,
                        default=Path("results/cohere/batch_invariance.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--sm-sweep",
        type=int,
        nargs="+",
        default=None,
        help="num_sms values for experiment (c). Default: the device SM count "
             "plus 128, 108, 84, 66 and 32, filtered to <= the device count.",
    )
    parser.add_argument("--experiments", nargs="+", default=["a", "b", "c"],
                        choices=["a", "b", "c"],
                        help="a=noise floor, b=batch width, c=SM count")
    return parser


def validate(args: argparse.Namespace) -> None:
    bad_k = [k for k in args.k if k < 1 or k + 1 > max(SUPPORTED_BATCH_SIZES)]
    if bad_k:
        raise SystemExit(
            f"--k values {bad_k} are out of range: k must be >= 1 and k + 1 <= "
            f"{max(SUPPORTED_BATCH_SIZES)} (SUPPORTED_BATCH_SIZES is "
            f"{SUPPORTED_BATCH_SIZES})."
        )
    if args.reps < 2:
        raise SystemExit("--reps must be at least 2 to compare anything.")
    if args.prompt_len < 1:
        raise SystemExit("--prompt-len must be positive.")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative.")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate(args)

    device = torch.device(args.device)
    try:
        # Platform and library first: on a non-Linux or non-Hopper host the
        # actionable message is the one that names the sm_90a requirement, not
        # "no CUDA device".
        mk = load_megakernel(args.lib_path)
        device_info = check_device(device)
    except Unavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    device_sms = device_info["multi_processor_count"]
    num_sms = int(args.num_sms) if args.num_sms is not None else device_sms
    if not 1 <= num_sms <= device_sms:
        raise SystemExit(
            f"--num-sms {num_sms} must be in [1, {device_sms}]. The kernel is "
            "persistent with grid == num_sms and coordinates through cross-SM "
            "counters, so over-subscribing the device risks a hang."
        )
    if args.sm_sweep is not None:
        sweep = [int(v) for v in args.sm_sweep]
    else:
        sweep = [device_sms, 128, 108, 84, 66, 32]
    sweep = sorted({v for v in sweep if 1 <= v <= device_sms}, reverse=True)

    ks = sorted(set(int(k) for k in args.k))
    start = int(args.prompt_len)
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runner = Runner(mk, device, args.seed)
    cfg = runner.cfg

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "verify_semantics": "batch-width",
        "unverified_tooling": (
            "experiments/cohere/batch_invariance.py and build_cohere_h100.sh had "
            "never been executed when they were written; see the header comment."
        ),
        "metadata": {
            "out_path": str(out_path),
            "argv": list(sys.argv),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": device_info,
            "upstream": {
                "expected_commit": UPSTREAM_COMMIT,
                "observed_commit": observed_upstream_commit(mk.source_root),
                "source_root": str(mk.source_root),
                "lib_path": str(mk.lib_path),
            },
            "num_sms": num_sms,
            "device_multi_processor_count": device_sms,
            "sm_sweep": sweep,
            "prompt_len": start,
            "k": ks,
            "reps": args.reps,
            "seed": args.seed,
            "experiments": list(args.experiments),
            "batch_widths": sorted({plan_arm([start] * 1, [0]).width}
                                   | {plan_arm([start] * (k + 1), [0] * (k + 1)).width
                                      for k in ks}),
            "padded_batch_by_k": {
                str(k): (
                    plan_arm([start] * (k + 1), [0] * (k + 1)).width
                    if plan_arm([start] * (k + 1), [0] * (k + 1)).padded
                    else None
                )
                for k in ks
            },
            "pinned": {
                key: (value if not isinstance(value, tuple) else list(value))
                for key, value in PINNED.items()
            },
            "model": {
                "config": "NmcConfig.release() (baked North Mini Code geometry)",
                "num_hidden_layers": int(cfg.num_hidden_layers),
                "hidden_size": int(cfg.hidden_size),
                "num_experts": int(cfg.num_experts),
                "vocab_size": int(cfg.vocab_size),
                "sliding_window": int(cfg.sliding_window),
                "full_attention_layers": [
                    i for i, t in enumerate(cfg.layer_types) if t == "full_attention"
                ],
                "weights": "make_fast_nmc_weights (synthetic bf16, not a checkpoint)",
            },
            "logits_tensor": {
                "name": "lm_logits",
                "shape": ["batch", int(cfg.vocab_size)],
                "dtype": "bfloat16",
                "comparison": "bf16 bits; fp32 only for magnitudes and margins",
            },
        },
        "experiments": {},
    }

    try:
        print("Building synthetic weights once (seeded); this is the big allocation.")
        runner.weights()
        payload["metadata"]["weights_fingerprint"] = runner.weights_fingerprint

        widest = max([1] + [plan_arm([start] * (k + 1), [0] * (k + 1)).width for k in ks])
        longest = start + max(ks, default=0)
        print(f"Priming the shared K/V arena at width {widest}, length {longest}.")
        runner.prime_arena(widest, longest)

        if "a" in args.experiments:
            print("Experiment (a): run-to-run determinism (noise floor).")
            payload["experiments"]["noise_floor"] = experiment_noise_floor(
                runner, start=start, ks=ks, reps=args.reps, num_sms=num_sms
            )
        if "b" in args.experiments:
            print("Experiment (b): batch-width invariance.")
            payload["experiments"]["batch_width"] = experiment_batch_width(
                runner, start=start, ks=ks, num_sms=num_sms
            )
        if "c" in args.experiments:
            print("Experiment (c): SM-count invariance.")
            payload["experiments"]["sm_count"] = experiment_sm_count(
                runner, start=start, sweep=sweep, reference_sms=num_sms
            )
    except Unavailable as exc:
        payload["status"] = "unavailable"
        payload["reason"] = str(exc)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"ERROR: {exc}", file=sys.stderr)
        print(f"partial record written to {out_path}", file=sys.stderr)
        return 2
    except AssertionError as exc:  # pragma: no cover
        # DeterministicKvFill found a page-table state it cannot honour. That is
        # a fixture bug, never a kernel result, so it gets its own status.
        payload["status"] = "fixture-assertion"
        payload["reason"] = str(exc)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"ERROR (fixture-assertion): {exc}", file=sys.stderr)
        print(f"partial record written to {out_path}", file=sys.stderr)
        return 2
    except RuntimeError as exc:  # pragma: no cover
        # The two upstream K/V arena failures have OPPOSITE remedies, so they are
        # classified rather than collapsed into "out of memory". The OOM classes
        # subclass RuntimeError, which is why one clause covers all three.
        text = str(exc)
        if "fixed NMC KV arena is too small" in text:
            status = "kv-arena-too-small"
            advice = (
                "the process-global K/V arena was already sized by a NARROWER "
                "request and cannot be resized. Restart the process so the "
                "widest arm allocates first (that is what Runner.prime_arena "
                "exists for), or raise FRAC_VRAM_UTILIZATION in this file."
            )
        elif "KV arena is too small after VRAM sizing" in text:
            status = "kv-arena-vram"
            advice = (
                "free VRAM genuinely cannot hold the request. Reduce "
                "--prompt-len or drop the largest --k. Raise "
                "FRAC_VRAM_UTILIZATION only if VRAM really is free -- the "
                "~64 GiB of synthetic weights is allocated first by design."
            )
        elif _is_oom(exc):
            status = "oom"
            advice = (
                "make_fast_nmc_weights allocates roughly 64 GiB of synthetic "
                "bf16 weights and the K/V arena then takes "
                f"{FRAC_VRAM_UTILIZATION:.0%} of what remains. Lower "
                "--prompt-len, drop the largest --k, or reduce "
                "FRAC_VRAM_UTILIZATION in this file."
            )
        else:
            raise
        payload["status"] = status
        payload["reason"] = text
        payload["advice"] = advice
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"ERROR ({status}): {text}\n{advice}", file=sys.stderr)
        print(f"partial record written to {out_path}", file=sys.stderr)
        return 2

    payload["status"] = "ok"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_summary(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
