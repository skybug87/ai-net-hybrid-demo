#include "cuda_infer.h"

#include <cuda_runtime.h>
#include <cstdio>

static __global__ void kInfer(const float* in, float* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * 1.001f + 0.123f;
}

bool cuda_available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

static double elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  return (double)ms;
}

bool cuda_infer(const float* h_in, float* h_out, size_t n,
                double* out_ms_h2d,
                double* out_ms_kernel,
                double* out_ms_d2h) {
  if (!cuda_available()) return false;

  float *d_in=nullptr, *d_out=nullptr;
  size_t bytes = n * sizeof(float);

  cudaEvent_t e0,e1,e2,e3,e4,e5;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventCreate(&e2); cudaEventCreate(&e3);
  cudaEventCreate(&e4); cudaEventCreate(&e5);

  if (cudaMalloc(&d_in, bytes) != cudaSuccess) return false;
  if (cudaMalloc(&d_out, bytes) != cudaSuccess) return false;

  cudaEventRecord(e0);
  cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
  cudaEventRecord(e1);

  int threads = 256;
  int blocks = (int)((n + threads - 1) / threads);

  cudaEventRecord(e2);
  kInfer<<<blocks, threads>>>(d_in, d_out, n);
  cudaEventRecord(e3);

  cudaEventRecord(e4);
  cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost);
  cudaEventRecord(e5);

  cudaEventSynchronize(e5);

  if (out_ms_h2d)    *out_ms_h2d    = elapsed_ms(e0, e1);
  if (out_ms_kernel) *out_ms_kernel = elapsed_ms(e2, e3);
  if (out_ms_d2h)    *out_ms_d2h    = elapsed_ms(e4, e5);

  cudaFree(d_in); cudaFree(d_out);
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaEventDestroy(e2); cudaEventDestroy(e3);
  cudaEventDestroy(e4); cudaEventDestroy(e5);

  return true;
}

#ifdef CUDA_BENCH_MAIN
int main() {
  if (!cuda_available()) {
    std::printf("CUDA not available\n");
    return 0;
  }

  const size_t n = 1u << 20; // 1,048,576 floats (~4MB)
  const size_t bytes = n * sizeof(float);

  // Use pinned memory to better reflect real transfer behavior
  float *h_in=nullptr, *h_out=nullptr;
  cudaMallocHost(&h_in, bytes);
  cudaMallocHost(&h_out, bytes);

  for (size_t i = 0; i < n; ++i) h_in[i] = (float)i;

  double ms_h2d=0, ms_k=0, ms_d2h=0;
  bool ok = cuda_infer(h_in, h_out, n, &ms_h2d, &ms_k, &ms_d2h);

  std::printf("ok=%d  H2D=%.3f ms  Kernel=%.3f ms  D2H=%.3f ms\n",
              ok ? 1 : 0, ms_h2d, ms_k, ms_d2h);

  cudaFreeHost(h_in);
  cudaFreeHost(h_out);
  return 0;
}
#endif

