#pragma once
#include <cstdint>

struct MsgHeader {
  uint32_t magic;     // constant marker
  uint32_t bytes;     // payload bytes
  uint32_t requestId; // correlates request/response
  uint32_t flags;     // reserved; response uses bit0 = usedCuda
};

static constexpr uint32_t kMagic = 0xA1B2C3D4;

