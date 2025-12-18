#include "cuda_infer.h"

bool cuda_available() { return false; }

bool cuda_infer(const float*, float*, size_t, double*, double*, double*) {
  return false;
}

