#pragma once
#include <cstddef>

bool cuda_available();

// Returns true if CUDA executed.
// Also returns per-stage timings (ms) if pointers are non-null.
bool cuda_infer(const float* h_in, float* h_out, size_t n,
                double* out_ms_h2d,
                double* out_ms_kernel,
                double* out_ms_d2h);

