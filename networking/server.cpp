 #include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "common/protocol.h"
#include "common/timer.h"
#include "backends/cpu_infer.h"

#if ENABLE_CUDA
  #include "backends/cuda_infer.h"
#else
  // compiled stub provides same symbols
  #include "backends/cuda_infer.h"
#endif

static bool recv_all(int fd, void* buf, size_t n) {
  uint8_t* p = (uint8_t*)buf;
  while (n) {
    ssize_t r = ::recv(fd, p, n, 0);
    if (r <= 0) return false;
    p += (size_t)r;
    n -= (size_t)r;
  }
  return true;
}

static bool send_all(int fd, const void* buf, size_t n) {
  const uint8_t* p = (const uint8_t*)buf;
  while (n) {
    ssize_t s = ::send(fd, p, n, 0);
    if (s <= 0) return false;
    p += (size_t)s;
    n -= (size_t)s;
  }
  return true;
}

int main(int argc, char** argv) {
  int port = (argc >= 2) ? std::atoi(argv[1]) : 5001;
  bool preferCuda = (argc >= 3) ? (std::atoi(argv[2]) != 0) : false;

  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons((uint16_t)port);

  if (bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
    std::cerr << "bind failed\n";
    return 1;
  }
  if (listen(listen_fd, 32) != 0) {
    std::cerr << "listen failed\n";
    return 1;
  }

  std::cout << "Server listening on port " << port
            << " preferCuda=" << preferCuda
            << " cudaAvailable=" << (cuda_available() ? "yes" : "no")
            << "\n";

  while (true) {
    int client_fd = accept(listen_fd, nullptr, nullptr);
    if (client_fd < 0) continue;

    MsgHeader h{};
    if (!recv_all(client_fd, &h, sizeof(h)) || h.magic != kMagic) {
      close(client_fd);
      continue;
    }
    if (h.bytes == 0 || (h.bytes % sizeof(float) != 0)) {
      close(client_fd);
      continue;
    }

    size_t n = h.bytes / sizeof(float);
    std::vector<float> in(n), out(n);

    if (!recv_all(client_fd, in.data(), h.bytes)) {
      close(client_fd);
      continue;
    }

    double ms_h2d=0, ms_k=0, ms_d2h=0;
    ScopedTimer total;

    bool usedCuda = false;
    if (preferCuda && cuda_available()) {
      usedCuda = cuda_infer(in.data(), out.data(), n, &ms_h2d, &ms_k, &ms_d2h);
    }
    if (!usedCuda) {
      cpu_infer(in.data(), out.data(), n);
    }

    double total_ms = total.ms();

    MsgHeader rh{};
    rh.magic = kMagic;
    rh.bytes = (uint32_t)(n * sizeof(float));
    rh.requestId = h.requestId;
    rh.flags = usedCuda ? 1u : 0u;

    send_all(client_fd, &rh, sizeof(rh));
    send_all(client_fd, out.data(), rh.bytes);

    std::cout << "req=" << h.requestId
              << " n=" << n
              << " usedCuda=" << (usedCuda ? "yes" : "no")
              << " total_ms=" << total_ms;

    if (usedCuda) {
      std::cout << " (h2d=" << ms_h2d
                << " kernel=" << ms_k
                << " d2h=" << ms_d2h << ")";
    }
    std::cout << "\n";

    close(client_fd);
  }
}

