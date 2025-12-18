cmake_minimum_required(VERSION 3.18)
project(ai_net_hybrid_demo LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_CUDA "Build with CUDA backend" OFF)

# CPU backend
add_library(cpu_backend backends/cpu_infer.cpp)
target_include_directories(cpu_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Server + client
add_executable(server networking/server.cpp)
target_link_libraries(server PRIVATE cpu_backend)
target_include_directories(server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(client networking/client.cpp)
target_include_directories(client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# CUDA backend or stub
if(ENABLE_CUDA)
  enable_language(CUDA)
  add_library(cuda_backend backends/cuda_infer.cu)
  target_include_directories(cuda_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(server PRIVATE cuda_backend)
  target_compile_definitions(server PRIVATE ENABLE_CUDA=1)

  # Optional standalone benchmark executable (great for Colab)
  add_executable(cuda_bench backends/cuda_infer.cu)
  target_compile_definitions(cuda_bench PRIVATE CUDA_BENCH_MAIN=1)
  target_include_directories(cuda_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
else()
  target_sources(server PRIVATE backends/cuda_infer_stub.cpp)
  target_compile_definitions(server PRIVATE ENABLE_CUDA=0)
endif()

