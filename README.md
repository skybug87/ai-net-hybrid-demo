# AI Networking Hybrid Demo (WSL + Colab)

This project demonstrates a simple "inference-like" pipeline with:
- TCP client/server for payload transport
- CPU backend (always available)
- Optional CUDA backend (compile-time enabled)

## Build CPU-only (WSL / Linux)
mkdir -p build && cd build
cmake .. -DENABLE_CUDA=OFF
cmake --build . -j

Run:
./server 5001 0
./client 127.0.0.1 5001 1048576

## Build with CUDA (PC w/ CUDA or Colab GPU runtime)
mkdir -p build && cd build
cmake .. -DENABLE_CUDA=ON
cmake --build . -j

Run server preferring CUDA:
./server 5001 1

Standalone CUDA timing bench:
./cuda_bench

