#pragma once
#include <chrono>

struct ScopedTimer {
  std::chrono::high_resolution_clock::time_point t0;
  ScopedTimer() : t0(std::chrono::high_resolution_clock::now()) {}
  double ms() const {
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
};

