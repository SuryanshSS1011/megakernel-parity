// Row-invariance check for the 3b0132d linear tasks: the same device functions the
// persistent kernel runs, launched as one 128-thread CTA (one task) with the template
// parameters MPK generates for Qwen3-1.7B. The Python driver compares row 0 across
// batch sizes 1..8.
#include "bfloat16.h"
#include "linear.cuh"
#include "norm_linear.cuh"
#include "silu_mul_linear.cuh"
#include <cuda_runtime.h>
#include <torch/extension.h>

using kernel::linear_kernel;
using kernel::norm_linear_task_impl;
using kernel::silu_mul_linear_task_impl;
using bfloat16 = type::bfloat16_t;

constexpr size_t kSmem = mirage::runtime::MAX_SHARE_MEMORY_SIZE;

template <int B, int OUT, int RED, int OS>
__global__ void norm_linear_k(void const *x, void const *nw, void const *w,
                              float eps, void *y) {
  norm_linear_task_impl<bfloat16, B, OUT, RED, OS>(x, nw, w, eps, y);
}
template <int B, int OUT, int RED, int OS>
__global__ void linear_k(void const *x, void const *w, void const *r, void *y) {
  linear_kernel<bfloat16, B, OUT, RED, OS>(x, w, r, y);
}
template <int B, int OUT, int RED, int OS>
__global__ void silu_mul_linear_k(void const *x, void const *w, void const *r,
                                  void *y) {
  silu_mul_linear_task_impl<bfloat16, B, OUT, RED, OS>(x, w, r, y);
}

template <typename K> void set_smem(K k) {
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
}

template <int B, int OUT, int RED, int OS>
void run_norm_linear(torch::Tensor x, torch::Tensor nw, torch::Tensor w,
                     torch::Tensor y) {
  auto k = norm_linear_k<B, OUT, RED, OS>;
  set_smem(k);
  k<<<1, 128, kSmem>>>(x.data_ptr(), nw.data_ptr(), w.data_ptr(), 1e-6f,
                       y.data_ptr());
}
template <int B, int OUT, int RED, int OS>
void run_linear(torch::Tensor x, torch::Tensor w, torch::Tensor r,
                torch::Tensor y) {
  auto k = linear_k<B, OUT, RED, OS>;
  set_smem(k);
  k<<<1, 128, kSmem>>>(x.data_ptr(), w.data_ptr(), r.data_ptr(), y.data_ptr());
}
template <int B, int OUT, int RED, int OS>
void run_silu(torch::Tensor x, torch::Tensor w, torch::Tensor r,
              torch::Tensor y) {
  auto k = silu_mul_linear_k<B, OUT, RED, OS>;
  set_smem(k);
  k<<<1, 128, kSmem>>>(x.data_ptr(), w.data_ptr(), r.data_ptr(), y.data_ptr());
}

#define BATCHES(F, ARGS, ...)                                                  \
  switch (b) {                                                                 \
  case 1: F<1, __VA_ARGS__> ARGS; break;                                       \
  case 2: F<2, __VA_ARGS__> ARGS; break;                                       \
  case 3: F<3, __VA_ARGS__> ARGS; break;                                       \
  case 4: F<4, __VA_ARGS__> ARGS; break;                                       \
  case 5: F<5, __VA_ARGS__> ARGS; break;                                       \
  case 6: F<6, __VA_ARGS__> ARGS; break;                                       \
  case 7: F<7, __VA_ARGS__> ARGS; break;                                       \
  case 8: F<8, __VA_ARGS__> ARGS; break;                                       \
  default: TORCH_CHECK(false, "batch must be 1..8");                           \
  }

// kind: 0 qkv norm_linear, 1 gate/up norm_linear, 2 lm_head norm_linear,
//       3 o-proj linear, 4 down silu_mul_linear (Qwen3-1.7B, as generated);
//       5 to 9 the same five tasks for Qwen3-0.6B.
void run(int kind, int b, torch::Tensor x, torch::Tensor aux, torch::Tensor w,
         torch::Tensor y) {
  switch (kind) {
  case 0: { BATCHES(run_norm_linear, (x, aux, w, y), 64, 2048, 4096) break; }
  case 1: { BATCHES(run_norm_linear, (x, aux, w, y), 128, 2048, 12288) break; }
  case 2: { BATCHES(run_norm_linear, (x, aux, w, y), 1600, 2048, 153600) break; }
  case 3: { BATCHES(run_linear, (x, w, aux, y), 64, 2048, 2048) break; }
  case 4: { BATCHES(run_silu, (x, w, aux, y), 64, 6144, 2048) break; }
  case 5: { BATCHES(run_norm_linear, (x, aux, w, y), 64, 1024, 4096) break; }
  case 6: { BATCHES(run_norm_linear, (x, aux, w, y), 64, 1024, 6144) break; }
  case 7: { BATCHES(run_norm_linear, (x, aux, w, y), 1600, 1024, 153600) break; }
  case 8: { BATCHES(run_linear, (x, w, aux, y), 64, 2048, 1024) break; }
  case 9: { BATCHES(run_silu, (x, w, aux, y), 64, 3072, 1024) break; }
  default: TORCH_CHECK(false, "unknown kind");
  }
  cudaError_t err = cudaDeviceSynchronize();
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
