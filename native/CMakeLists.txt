# H3 原生库（sm_70，4×V100 SXM2）：项目内自包含最小运行时 + H3 补充内核。
#
# 构建单一共享库 libh3rt_sm70.so：
# - native/onecat/*.cu：依据 src/runtime/ffi.rs 在本项目内重建的最小 CUDA
#   运行时实现（会话/流/事件/显存/锁页/拷贝、FP16 GEMM/RMSNorm/SwiGLU/
#   add/变长 SDPA），不依赖服务器上的 1CatRT 库或源码路径；
# - native/onecat_comm/*.cu：项目内自包含通信（LOCAL_P2P/NCCL dlopen、send/recv、
#   all_gather、pair_exchange）与固定桶 CUDA Graph 缓存、 ring-KV 内核；
# - native/sm70/*.cu：H3 补充内核
#   include/h3rt.h），只依赖 CUDA 运行时；
# - CUDA 架构固定 70，仅 FP16 数据路径（FP32 仅内部统计与累加），无 CPU 回退。
# - 系统级依赖仅 CUDA Toolkit（cudart + cuBLAS）；NCCL 在运行期 dlopen
#   libnccl.so.2，编译期不链接。
cmake_minimum_required(VERSION 3.18)

project(h3rt_sm70 LANGUAGES CUDA CXX)

set(CMAKE_CUDA_ARCHITECTURES 70)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(h3rt_sm70 SHARED
  onecat/runtime.cu
  onecat/ops.cu
  onecat_comm/onecat_nvlink.cu
  onecat_comm/onecat_graph.cu
  onecat_comm/ring_kv.cu
  sm70/adaln.cu
  sm70/adaln_fuse.cu
  sm70/flash.cu
  sm70/media_act.cu
  sm70/media_attn.cu
  sm70/media_conv.cu
  sm70/media_norm.cu
  sm70/media_vae_io.cu
  sm70/qk_rope.cu
  sm70/text_prefill.cu
  sm70/euler.cu
  sm70/patchify.cu
  sm70/adaln_project.cu
  sm70/sparse.cu
)
target_include_directories(h3rt_sm70 PRIVATE include onecat onecat_comm)
target_link_libraries(h3rt_sm70 PRIVATE CUDA::cudart CUDA::cublas ${CMAKE_DL_LIBS})
set_target_properties(h3rt_sm70 PROPERTIES POSITION_INDEPENDENT_CODE ON)
