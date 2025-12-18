#include "cpu_infer.h"

// Dummy "inference": linear transform
void cpu_infer(const float* in, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = in[i] * 1.001f + 0.123f;
  }
}

