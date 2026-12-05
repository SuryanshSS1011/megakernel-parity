#!/usr/bin/env bash
#
# build_cohere_h100.sh -- get a working Cohere megakernel build on an H100 from nothing.
#
# PURPOSE
#   Clone cohere-ai/cohere-megakernel at a pinned commit (with its two pinned
#   submodules), check every toolchain prerequisite, install the Python packages
#   the synthetic decode path actually needs, build the sm_90a shared library and
#   the nanobind extension, and print the exact command that runs
#   batch_invariance.py against the result.
#
# RUN FROM
#   Anywhere. The script does not read the current directory; it clones into
#   $COHERE_WORK_DIR (default "$HOME/cohere-mk") and resolves batch_invariance.py
#   relative to its own location, so keep the two files side by side.
#
# PREREQUISITES (checked, not installed, except for the Python packages)
#   * Linux on an NVIDIA H100 (compute capability 9.0 / sm_90a). The kernel is
#     Hopper-only: CMAKE_CUDA_ARCHITECTURES is 90a, the JIT emits
#     compute_90a/sm_90a, and KITTENS_HOPPER is defined unconditionally.
#   * CUDA toolkit >= 13 with nvcc on PATH, CMake >= 3.24, Ninja.
#   * OpenSSL development headers (CMakeLists.txt does find_package(OpenSSL REQUIRED)
#     because src/jit.cpp includes <openssl/evp.h>). On Ubuntu: sudo apt install libssl-dev.
#     This script does NOT install it -- a system-wide install needs its own approval.
#   * CPython >= 3.12 with development headers, and gcc able to compile C++20.
#   * git, and network access to github.com.
#
# WHAT IT DOES NOT DO
#   No system packages are installed. Nothing is deleted. If the clone directory
#   already exists at the wrong commit the script stops and tells you, rather
#   than resetting or removing it.
#
# UNVERIFIED: this script has never been executed. It was syntax-checked with
# `bash -n` only. See the UNVERIFIED notes at the top of batch_invariance.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Pins. Changing any of these invalidates the API assumptions in
# batch_invariance.py, which couples to upstream private functions.
# ---------------------------------------------------------------------------
UPSTREAM_URL="https://github.com/cohere-ai/cohere-megakernel.git"
UPSTREAM_COMMIT="67d0b9ca22ea3652796b715d1d1863459e0e2c3c"
THUNDERKITTENS_COMMIT="0a3ce9a949fb520ba10cda09cb5ffad7f6a1cc0a"
NANOBIND_COMMIT="e889bcecf39ef6c4cb1b21fb59a97939b3555623"

WORK_DIR="${COHERE_WORK_DIR:-$HOME/cohere-mk}"
SRC_DIR="$WORK_DIR/cohere-megakernel"
BUILD_DIR="$SRC_DIR/build"
PYTHON_BIN="${PYTHON:-$(command -v python3 || true)}"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

# Compare two dotted versions: version_ge 13.3 13 -> true.
version_ge() {
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]
}

echo "=== [0/6] Configuration ==================================================="
echo "  upstream           : $UPSTREAM_URL"
echo "  upstream commit    : $UPSTREAM_COMMIT"
echo "  ThunderKittens pin : $THUNDERKITTENS_COMMIT"
echo "  nanobind pin       : $NANOBIND_COMMIT"
echo "  work dir           : $WORK_DIR"
echo "  source dir         : $SRC_DIR"
echo "  build dir          : $BUILD_DIR"
echo "  python             : ${PYTHON_BIN:-<not found>}"
echo "  this script        : $SCRIPT_DIR"

echo
echo "=== [1/6] Preflight ======================================================="

# -- platform ---------------------------------------------------------------
UNAME_S="$(uname -s)"
echo "  uname -s           : $UNAME_S"
[ "$UNAME_S" = "Linux" ] || fail "this build is Linux-only: src/jit.cpp includes <dlfcn.h>, <sys/wait.h> and <unistd.h>."

# -- GPU --------------------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found; an NVIDIA driver is required."
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')"
GPU_SMS="$(nvidia-smi --query-gpu=count --format=csv,noheader | head -n1 | tr -d '[:space:]')"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d '[:space:]')"
echo "  gpu                : $GPU_NAME"
echo "  compute capability : $GPU_CC"
echo "  driver             : $DRIVER_VER"
echo "  gpu count          : $GPU_SMS"
if [ "$GPU_CC" != "9.0" ]; then
    fail "compute capability is '$GPU_CC', not 9.0.
       The Cohere megakernel targets sm_90a (Hopper / H100) only:
         CMakeLists.txt       set(CMAKE_CUDA_ARCHITECTURES 90a)
         CMakeLists.txt       target_compile_definitions(mk_release PRIVATE KITTENS_HOPPER)
         src/decode/runtime.cu --generate-code=arch=compute_90a,code=[compute_90a,sm_90a]
       There is no sm_120 (consumer Blackwell) or sm_100 port. Refusing to continue."
fi

# -- CUDA -------------------------------------------------------------------
command -v nvcc >/dev/null 2>&1 || fail "nvcc not on PATH. Add the CUDA toolkit, e.g. export PATH=/usr/local/cuda/bin:\$PATH"
NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)"
echo "  nvcc               : $NVCC_VER ($(command -v nvcc))"
[ -n "$NVCC_VER" ] || fail "could not parse the nvcc version."
version_ge "$NVCC_VER" "13" || fail "CUDA $NVCC_VER is too old; >= 13 is required."

# -- CMake / Ninja ----------------------------------------------------------
command -v cmake >/dev/null 2>&1 || fail "cmake not found."
CMAKE_VER="$(cmake --version | sed -n 's/^cmake version \([0-9.]*\).*/\1/p' | head -n1)"
echo "  cmake              : $CMAKE_VER"
version_ge "$CMAKE_VER" "3.24" || fail "CMake $CMAKE_VER is too old; CMakeLists.txt declares cmake_minimum_required(VERSION 3.24)."
command -v ninja >/dev/null 2>&1 || fail "ninja not found (the build uses the Ninja generator)."
echo "  ninja              : $(ninja --version)"

# -- compiler ---------------------------------------------------------------
command -v g++ >/dev/null 2>&1 || fail "g++ not found."
echo "  g++                : $(g++ -dumpversion)"
printf 'int main(){return 0;}\n' | g++ -std=c++20 -fsyntax-only -x c++ - \
    || fail "g++ cannot compile C++20; CMAKE_CXX_STANDARD and CMAKE_CUDA_STANDARD are both 20."

# -- OpenSSL headers --------------------------------------------------------
printf '#include <openssl/evp.h>\nint main(void){return 0;}\n' | g++ -fsyntax-only -x c++ - \
    || fail "<openssl/evp.h> not found. CMakeLists.txt line 10 is find_package(OpenSSL REQUIRED)
       because src/jit.cpp uses EVP for the content-addressed JIT cache.
       Install it yourself (system-wide, so not bundled into this script):
         sudo apt install libssl-dev        # Debian/Ubuntu
         sudo dnf install openssl-devel     # Fedora/RHEL"

# -- Python -----------------------------------------------------------------
[ -n "$PYTHON_BIN" ] || fail "no python3 on PATH; set PYTHON=/path/to/python."
PY_VER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "  python             : $PY_VER ($PYTHON_BIN)"
version_ge "$PY_VER" "3.12" || fail "CPython $PY_VER is too old; CMakeLists.txt requires find_package(Python 3.12 ...)."
"$PYTHON_BIN" -c 'import sysconfig, os, sys; p = sysconfig.get_paths()["include"]; sys.exit(0 if os.path.exists(os.path.join(p, "Python.h")) else 1)' \
    || fail "CPython development headers (Python.h) not found for $PYTHON_BIN.
       nanobind needs them (Development.Module). On Ubuntu: sudo apt install python3-dev"

command -v git >/dev/null 2>&1 || fail "git not found."
echo "  git                : $(git --version)"
echo "  preflight OK"

echo
echo "=== [2/6] Source checkout at the pinned commit ============================"
mkdir -p "$WORK_DIR"
if [ -d "$SRC_DIR/.git" ]; then
    HEAD_SHA="$(git -C "$SRC_DIR" rev-parse HEAD)"
    if [ "$HEAD_SHA" = "$UPSTREAM_COMMIT" ]; then
        echo "  reusing existing checkout at the pinned commit (no clone needed)"
    else
        fail "$SRC_DIR exists but is at $HEAD_SHA, not $UPSTREAM_COMMIT.
       Not touching it. Either move it aside yourself, or point this script
       elsewhere:  COHERE_WORK_DIR=/some/other/dir bash $0"
    fi
    echo "  refreshing submodules to their pinned commits"
    git -C "$SRC_DIR" submodule update --init --recursive
else
    [ -e "$SRC_DIR" ] && fail "$SRC_DIR exists but is not a git checkout. Not touching it."
    echo "  cloning (this pulls ThunderKittens and nanobind too; several minutes)"
    git clone --recurse-submodules "$UPSTREAM_URL" "$SRC_DIR"
    git -C "$SRC_DIR" checkout --quiet "$UPSTREAM_COMMIT"
    git -C "$SRC_DIR" submodule update --init --recursive
fi

echo "  asserting pinned SHAs"
ACTUAL_UPSTREAM="$(git -C "$SRC_DIR" rev-parse HEAD)"
[ "$ACTUAL_UPSTREAM" = "$UPSTREAM_COMMIT" ] \
    || fail "upstream HEAD is $ACTUAL_UPSTREAM, expected $UPSTREAM_COMMIT."
ACTUAL_TK="$(git -C "$SRC_DIR/ext/ThunderKittens" rev-parse HEAD)"
[ "$ACTUAL_TK" = "$THUNDERKITTENS_COMMIT" ] \
    || fail "ext/ThunderKittens is at $ACTUAL_TK, expected $THUNDERKITTENS_COMMIT."
ACTUAL_NB="$(git -C "$SRC_DIR/ext/nanobind" rev-parse HEAD)"
[ "$ACTUAL_NB" = "$NANOBIND_COMMIT" ] \
    || fail "ext/nanobind is at $ACTUAL_NB, expected $NANOBIND_COMMIT."
[ -f "$SRC_DIR/ext/ThunderKittens/include/kittens.cuh" ] \
    || fail "ext/ThunderKittens/include/kittens.cuh missing; the submodule is empty."
[ -f "$SRC_DIR/ext/nanobind/CMakeLists.txt" ] \
    || fail "ext/nanobind/CMakeLists.txt missing; the submodule is empty."
echo "  upstream       $ACTUAL_UPSTREAM"
echo "  ThunderKittens $ACTUAL_TK"
echo "  nanobind       $ACTUAL_NB"

echo
echo "=== [3/6] Asserting the sm_90a targeting is intact ========================"
grep -q 'set(CMAKE_CUDA_ARCHITECTURES 90a)' "$SRC_DIR/CMakeLists.txt" \
    || fail "CMakeLists.txt no longer sets CMAKE_CUDA_ARCHITECTURES to 90a."
grep -q 'KITTENS_HOPPER' "$SRC_DIR/CMakeLists.txt" \
    || fail "CMakeLists.txt no longer defines KITTENS_HOPPER."
grep -q 'compute_90a' "$SRC_DIR/src/decode/runtime.cu" \
    || fail "src/decode/runtime.cu no longer emits compute_90a for the runtime JIT."
echo "  CMAKE_CUDA_ARCHITECTURES 90a : ok"
echo "  KITTENS_HOPPER               : ok"
echo "  runtime JIT compute_90a      : ok"

echo
echo "=== [4/6] Python packages ================================================="
# batch_invariance.py needs exactly three things beyond the standard library:
#
#   torch   -- used everywhere.
#   triton  -- a MODULE-SCOPE import in src/prefill/torch_prefill.py (lines 20-21),
#              which the synthetic path imports unconditionally. It is NOT in
#              upstream's requirements.txt; it normally arrives bundled with the
#              Linux torch wheel. Installed explicitly here so a torch build
#              without it fails now rather than at the first import.
#   ninja   -- the CMake generator (already checked above as a binary; the wheel
#              is what upstream's requirements.txt actually lists).
#
# Deliberately NOT installed, and upstream's requirements.txt is NOT edited:
#   transformers, safetensors -- lazy imports, real-weight / real-prompt paths only.
#   fastapi, uvicorn, cohere-melody==0.9.0 -- imported only by src/serving/,
#       which nothing here touches.
#   einops -- listed upstream but imported nowhere in src/.
#   flash-attn 3 -- NOT needed for the synthetic path. _require_flash_attention()
#       in src/prefill/torch_prefill.py is called only from the real reference
#       prefill, the chunked prefill and --fast-prefill. If you later want
#       real-weight prefill, this is the command (CUDA 13 wheel index):
#         # "$PYTHON_BIN" -m pip install flash-attn-3 --index-url https://download.pytorch.org/whl/cu130
#
# Existing packages are left alone: an unsolicited torch upgrade on a machine
# that already has a working wheel is not this script's business.
for pkg in torch triton ninja; do
    if "$PYTHON_BIN" -c "import $pkg" >/dev/null 2>&1; then
        VER="$("$PYTHON_BIN" -c "import $pkg; print(getattr($pkg, '__version__', 'unknown'))")"
        echo "  $pkg already present ($VER); leaving it as is"
    else
        echo "  installing $pkg"
        "$PYTHON_BIN" -m pip install "$pkg"
    fi
done
"$PYTHON_BIN" - <<'PYEOF'
import torch
print(f"  torch {torch.__version__}  cuda={torch.version.cuda}  "
      f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: this torch build cannot see a CUDA device.")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
sms = torch.cuda.get_device_properties(0).multi_processor_count
print(f"  device {name}  capability sm_{cap[0]}{cap[1]}  multi_processor_count={sms}")
if cap != (9, 0):
    raise SystemExit(f"ERROR: torch reports capability {cap}, not (9, 0).")
PYEOF

echo
echo "=== [5/6] Build (src/decode/runtime.cu is slow; expect many minutes) ======"
CONFIGURE_ARGS=(
    -S "$SRC_DIR"
    -B "$BUILD_DIR"
    -G Ninja
    -DPython_EXECUTABLE="$PYTHON_BIN"
    -DCMAKE_BUILD_TYPE=Release
)
if ! cmake "${CONFIGURE_ARGS[@]}"; then
    # CMake 4 dropped compatibility with cmake_minimum_required(VERSION <3.5).
    # Upstream's own CMakeLists declares 3.24, but ext/nanobind and its nested
    # robin_map may declare a lower floor at the pinned commit. Retry once with
    # the compatibility policy rather than editing any vendored file.
    echo "  configure failed; retrying once with -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    cmake "${CONFIGURE_ARGS[@]}" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
fi
cmake --build "$BUILD_DIR"

echo
echo "=== [6/6] Verifying build artifacts ======================================="
LIB_PATH="$BUILD_DIR/libmk_release.so"
EXT_PATH="$BUILD_DIR/mk_ext.abi3.so"
[ -f "$LIB_PATH" ] || fail "$LIB_PATH was not produced."
echo "  $LIB_PATH"
if [ ! -f "$EXT_PATH" ]; then
    echo "  found instead:" >&2
    ls -1 "$BUILD_DIR"/mk_ext*.so 2>/dev/null >&2 || echo "    (no mk_ext*.so at all)" >&2
    fail "$EXT_PATH was not produced.
       src/native.py hard-codes the filename 'mk_ext.abi3.so', while
       CMakeLists.txt makes Python's Development.SABIModule an OPTIONAL
       component. A missing '.abi3' infix means the stable ABI was silently
       disabled at configure time; native.bind() would fail at import, not here.
       Re-run configure with a CPython that has the stable-ABI module available."
fi
echo "  $EXT_PATH"
# mk_ext.abi3.so links libmk_release.so with RUNPATH=$ORIGIN, so the two must
# stay side by side. Confirm the pair actually imports.
"$PYTHON_BIN" - "$SRC_DIR" "$LIB_PATH" <<'PYEOF'
import sys, os
src_root, lib_path = sys.argv[1], sys.argv[2]
sys.path.append(os.path.join(src_root, "src"))
import native
native.bind(library_path=os.path.abspath(lib_path), debug=False)
ext = native.ext()
print(f"  native.bind() OK; mk_ext submodules: {sorted(n for n in dir(ext) if not n.startswith('_'))}")
PYEOF

if command -v cuobjdump >/dev/null 2>&1; then
    echo "  cuobjdump ELF architectures in libmk_release.so:"
    cuobjdump -lelf "$LIB_PATH" 2>/dev/null | sed -n 's/.*\(sm_[0-9]*[a-z]*\).*/    \1/p' | sort -u \
        || echo "    (cuobjdump reported nothing; not fatal)"
fi

echo
echo "=== NEXT: run the batch-invariance tests =================================="
echo
echo "  cd \"$SCRIPT_DIR\""
echo "  \"$PYTHON_BIN\" batch_invariance.py \\"
echo "      --lib-path \"$LIB_PATH\" \\"
echo "      --out \"\$PWD/results/cohere/batch_invariance.json\""
echo
echo "  Single experiments, if you want them one at a time:"
echo "      --experiments a      # run-to-run noise floor (run this first)"
echo "      --experiments b      # batch-width invariance, the headline result"
echo "      --experiments c      # SM-count invariance"
echo
echo "  The first launch JIT-compiles one kernel per batch width, which is slow."
echo "  batch_invariance.py derives the megakernel source root from --lib-path"
echo "  (it expects <checkout>/build/libmk_release.so), so do not move the .so."
echo
echo "ALL STEPS OK"
