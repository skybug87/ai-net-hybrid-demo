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
  const char* host = (argc >= 2) ? argv[1] : "127.0.0.1";
  int port = (argc >= 3) ? std::atoi(argv[2]) : 5001;
  size_t n = (argc >= 4) ? (size_t)std::atoi(argv[3]) : (1u << 20); // floats

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
    std::cerr << "bad host ip\n";
    return 1;
  }

  if (connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
    std::cerr << "connect failed\n";
    return 1;
  }

  std::vector<float> in(n), out(n);
  for (size_t i = 0; i < n; ++i) in[i] = (float)i;

  MsgHeader h{};
  h.magic = kMagic;
  h.bytes = (uint32_t)(n * sizeof(float));
  h.requestId = 1;
  h.flags = 0;

  ScopedTimer rtt;
  send_all(fd, &h, sizeof(h));
  send_all(fd, in.data(), h.bytes);

  MsgHeader rh{};
  if (!recv_all(fd, &rh, sizeof(rh)) || rh.magic != kMagic) {
    std::cerr << "bad response header\n";
    return 1;
  }
  if (rh.bytes != h.bytes) {
    std::cerr << "unexpected response bytes\n";
    return 1;
  }
  if (!recv_all(fd, out.data(), rh.bytes)) {
    std::cerr << "bad response payload\n";
    return 1;
  }

  double rtt_ms = rtt.ms();
  std::cout << "RTT_ms=" << rtt_ms
            << " usedCuda=" << ((rh.flags & 1u) ? "yes" : "no")
            << "\n";

  close(fd);
  return 0;
}

