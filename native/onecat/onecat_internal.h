// 项目内自包含 1CatRT 最小运行时的内部头（不对外暴露布局）。
//
// 不透明句柄约定（与 src/runtime/ffi.rs 对齐）：
// - OnecatSession 指向本文件定义的 OnecatSessionImpl（拥有三条内置流与
//   cuBLAS 句柄）；
// - OnecatStream 的指针值本身就是 cudaStream_t（ffi.rs 的
//   OnecatStream::as_raw 直接把它传给 H3 内核的 void* stream 参数）；
// - OnecatEvent 的指针值本身就是 cudaEvent_t；
// - OnecatComm / OnecatGraphCache 指向各自实现结构。
//
// 只依赖系统 CUDA runtime 与 cuBLAS。

#ifndef ONECAT_INTERNAL_H
#define ONECAT_INTERNAL_H

#include "onecat.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

struct OnecatSessionImpl {
  int32_t device_id;
  cudaStream_t compute;
  cudaStream_t copy;
  cudaStream_t comm;
  cublasHandle_t cublas;
};

inline cudaStream_t onecat_stream_raw(OnecatStream stream) {
  return reinterpret_cast<cudaStream_t>(stream);
}

inline OnecatStream onecat_stream_from_raw(cudaStream_t stream) {
  return reinterpret_cast<OnecatStream>(stream);
}

inline cudaEvent_t onecat_event_raw(OnecatEvent event) {
  return reinterpret_cast<cudaEvent_t>(event);
}

inline OnecatEvent onecat_event_from_raw(cudaEvent_t event) {
  return reinterpret_cast<OnecatEvent>(event);
}

// 运行时错误记录（runtime.cu 定义，线程局部）。
void onecat_set_last_error(const char* msg);
onecat_status_t onecat_cuda_status(cudaError_t err);
onecat_status_t onecat_cublas_status(cublasStatus_t status);

#endif  // ONECAT_INTERNAL_H
