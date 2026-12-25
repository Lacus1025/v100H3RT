// 项目内自包含 1CatRT 最小运行时：设备/会话/流/事件/显存/锁页/拷贝。
//
// 依据仅限本项目 src/runtime/ffi.rs 的类型布局与语义注释；不连接 v100、
// 不复制外部依赖树。仅依赖系统 CUDA runtime（与 cuBLAS 句柄创建）。
//
// 句柄语义：
// - OnecatStream 的指针值就是 cudaStream_t（ffi.rs `as_raw` 直接交给 H3
//   内核），因此不分配包装对象，内建流每次查询返回同一句柄；
// - OnecatEvent 的指针值就是 cudaEvent_t；
// - OnecatSession 拥有三条内置非默认流与 cuBLAS 句柄。
// 释放顺序由调用方保证：事件 -> 显存 -> 池 -> 自建流 -> 会话。
// 不检查、不终止、不驱逐其他用户 GPU 进程；设备由 CUDA_VISIBLE_DEVICES 选。

#include "onecat_internal.h"

#include <cstdio>

namespace {

thread_local char g_last_error[512] = "none";

}  // namespace

void onecat_set_last_error(const char* msg) {
  std::snprintf(g_last_error, sizeof(g_last_error), "%s",
                msg == nullptr ? "(null)" : msg);
}

onecat_status_t onecat_cuda_status(cudaError_t err) {
  if (err == cudaSuccess) {
    return ONECAT_OK;
  }
  onecat_set_last_error(cudaGetErrorString(err));
  if (err == cudaErrorMemoryAllocation) {
    return ONECAT_ERR_OOM;
  }
  return ONECAT_ERR_CUDA;
}

onecat_status_t onecat_cublas_status(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return ONECAT_OK;
  }
  if (status == CUBLAS_STATUS_ALLOC_FAILED) {
    onecat_set_last_error("cuBLAS 分配失败");
    return ONECAT_ERR_OOM;
  }
  if (status == CUBLAS_STATUS_NOT_INITIALIZED) {
    onecat_set_last_error("cuBLAS 未初始化");
    return ONECAT_ERR_CUDA;
  }
  if (status == CUBLAS_STATUS_INVALID_VALUE) {
    onecat_set_last_error("cuBLAS 参数非法");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat_set_last_error("cuBLAS 内部错误");
  return ONECAT_ERR_INTERNAL;
}

extern "C" {

uint32_t onecat_abi_version(void) {
  // 项目内 ABI 版本号（ffi.rs / algotable 键字段）。
  return 1u;
}

const char* onecat_last_error(void) { return g_last_error; }

onecat_status_t onecat_device_count(int32_t* out_count) {
  if (out_count == nullptr) {
    onecat_set_last_error("onecat_device_count: out_count 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  *out_count = static_cast<int32_t>(count);
  return ONECAT_OK;
}

onecat_status_t onecat_session_create(int32_t device_id,
                                      OnecatSession* out_sess) {
  if (out_sess == nullptr) {
    onecat_set_last_error("onecat_session_create: out_sess 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_sess = nullptr;
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  if (device_id < 0 || device_id >= count) {
    onecat_set_last_error("onecat_session_create: device_id 超出可见设备");
    return ONECAT_ERR_INVALID_ARG;
  }
  err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  OnecatSessionImpl* s = new OnecatSessionImpl();
  s->device_id = device_id;
  s->compute = nullptr;
  s->copy = nullptr;
  s->comm = nullptr;
  s->cublas = nullptr;
  // 三条内置流均为非默认流（ffi.rs 约定不得使用默认流）。
  err = cudaStreamCreateWithFlags(&s->compute, cudaStreamNonBlocking);
  if (err == cudaSuccess) {
    err = cudaStreamCreateWithFlags(&s->copy, cudaStreamNonBlocking);
  }
  if (err == cudaSuccess) {
    err = cudaStreamCreateWithFlags(&s->comm, cudaStreamNonBlocking);
  }
  if (err != cudaSuccess) {
    if (s->compute != nullptr) cudaStreamDestroy(s->compute);
    if (s->copy != nullptr) cudaStreamDestroy(s->copy);
    if (s->comm != nullptr) cudaStreamDestroy(s->comm);
    delete s;
    return onecat_cuda_status(err);
  }
  cublasStatus_t cst = cublasCreate(&s->cublas);
  if (cst == CUBLAS_STATUS_SUCCESS) {
    // Volta Tensor Core 允许 FP16 输入、FP32 累加。
    cst = cublasSetMathMode(s->cublas, CUBLAS_TENSOR_OP_MATH);
  }
  if (cst != CUBLAS_STATUS_SUCCESS) {
    if (s->cublas != nullptr) cublasDestroy(s->cublas);
    cudaStreamDestroy(s->compute);
    cudaStreamDestroy(s->copy);
    cudaStreamDestroy(s->comm);
    delete s;
    return onecat_cublas_status(cst);
  }
  *out_sess = s;
  return ONECAT_OK;
}

void onecat_session_destroy(OnecatSession sess) {
  if (sess == nullptr) {
    return;
  }
  if (sess->cublas != nullptr) {
    cublasDestroy(sess->cublas);
  }
  if (sess->compute != nullptr) cudaStreamDestroy(sess->compute);
  if (sess->copy != nullptr) cudaStreamDestroy(sess->copy);
  if (sess->comm != nullptr) cudaStreamDestroy(sess->comm);
  delete sess;
}

int32_t onecat_session_device_id(OnecatSession sess) {
  return sess == nullptr ? -1 : sess->device_id;
}

OnecatStream onecat_session_compute_stream(OnecatSession sess) {
  return sess == nullptr ? nullptr : onecat_stream_from_raw(sess->compute);
}

OnecatStream onecat_session_copy_stream(OnecatSession sess) {
  return sess == nullptr ? nullptr : onecat_stream_from_raw(sess->copy);
}

OnecatStream onecat_session_comm_stream(OnecatSession sess) {
  return sess == nullptr ? nullptr : onecat_stream_from_raw(sess->comm);
}

onecat_status_t onecat_session_bind_thread(OnecatSession sess) {
  if (sess == nullptr) {
    onecat_set_last_error("onecat_session_bind_thread: 会话为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaSetDevice(sess->device_id));
}

onecat_status_t onecat_stream_create(OnecatSession sess, int32_t high_priority,
                                     OnecatStream* out_stream) {
  if (sess == nullptr || out_stream == nullptr) {
    onecat_set_last_error("onecat_stream_create: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_stream = nullptr;
  cudaStream_t s = nullptr;
  cudaError_t err = cudaSetDevice(sess->device_id);
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  if (high_priority != 0) {
    int least = 0;
    int greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
      // 数值越小优先级越高；greatest 为高优先级端。
      err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest);
    } else {
      err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    }
  } else {
    err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  }
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  *out_stream = onecat_stream_from_raw(s);
  return ONECAT_OK;
}

void onecat_stream_destroy(OnecatStream stream) {
  if (stream == nullptr) {
    return;
  }
  // 约定：只销毁 onecat_stream_create 自建的流；会话内置流由会话释放。
  cudaStreamDestroy(onecat_stream_raw(stream));
}

onecat_status_t onecat_stream_sync(OnecatStream stream) {
  if (stream == nullptr) {
    onecat_set_last_error("onecat_stream_sync: 流为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaStreamSynchronize(onecat_stream_raw(stream)));
}

onecat_status_t onecat_event_create(OnecatSession sess, bool enable_timing,
                                    OnecatEvent* out_event) {
  if (sess == nullptr || out_event == nullptr) {
    onecat_set_last_error("onecat_event_create: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_event = nullptr;
  const cudaError_t dev = cudaSetDevice(sess->device_id);
  if (dev != cudaSuccess) {
    return onecat_cuda_status(dev);
  }
  cudaEvent_t e = nullptr;
  const unsigned int flags = enable_timing ? 0u : cudaEventDisableTiming;
  const cudaError_t err = cudaEventCreateWithFlags(&e, flags);
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  *out_event = onecat_event_from_raw(e);
  return ONECAT_OK;
}

void onecat_event_destroy(OnecatEvent event) {
  if (event == nullptr) {
    return;
  }
  cudaEventDestroy(onecat_event_raw(event));
}

onecat_status_t onecat_event_record(OnecatEvent event, OnecatStream stream) {
  if (event == nullptr || stream == nullptr) {
    onecat_set_last_error("onecat_event_record: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(
      cudaEventRecord(onecat_event_raw(event), onecat_stream_raw(stream)));
}

onecat_status_t onecat_stream_wait_event(OnecatStream stream,
                                         OnecatEvent event) {
  if (stream == nullptr || event == nullptr) {
    onecat_set_last_error("onecat_stream_wait_event: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaStreamWaitEvent(
      onecat_stream_raw(stream), onecat_event_raw(event), 0));
}

onecat_status_t onecat_event_sync(OnecatEvent event) {
  if (event == nullptr) {
    onecat_set_last_error("onecat_event_sync: 事件为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaEventSynchronize(onecat_event_raw(event)));
}

onecat_status_t onecat_event_query(OnecatEvent event, bool* out_ready) {
  if (event == nullptr || out_ready == nullptr) {
    onecat_set_last_error("onecat_event_query: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  const cudaError_t err = cudaEventQuery(onecat_event_raw(event));
  if (err == cudaSuccess) {
    *out_ready = true;
    return ONECAT_OK;
  }
  if (err == cudaErrorNotReady) {
    *out_ready = false;
    return ONECAT_OK;
  }
  return onecat_cuda_status(err);
}

onecat_status_t onecat_event_elapsed_us(OnecatEvent start, OnecatEvent end,
                                        float* out_us) {
  if (start == nullptr || end == nullptr || out_us == nullptr) {
    onecat_set_last_error("onecat_event_elapsed_us: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  float ms = 0.0f;
  const cudaError_t err = cudaEventElapsedTime(
      &ms, onecat_event_raw(start), onecat_event_raw(end));
  if (err != cudaSuccess) {
    return onecat_cuda_status(err);
  }
  *out_us = ms * 1000.0f;
  return ONECAT_OK;
}

onecat_status_t onecat_vram_alloc(OnecatSession sess, size_t nbytes,
                                  void** out_ptr) {
  if (sess == nullptr || out_ptr == nullptr) {
    onecat_set_last_error("onecat_vram_alloc: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  const cudaError_t dev = cudaSetDevice(sess->device_id);
  if (dev != cudaSuccess) {
    return onecat_cuda_status(dev);
  }
  void* p = nullptr;
  const cudaError_t err = cudaMalloc(&p, nbytes);
  if (err != cudaSuccess) {
    onecat_set_last_error(cudaGetErrorString(err));
    return err == cudaErrorMemoryAllocation ? ONECAT_ERR_OOM
                                            : ONECAT_ERR_CUDA;
  }
  *out_ptr = p;
  return ONECAT_OK;
}

void onecat_vram_free(OnecatSession sess, void* ptr) {
  if (sess == nullptr || ptr == nullptr) {
    return;
  }
  if (cudaSetDevice(sess->device_id) == cudaSuccess) {
    cudaFree(ptr);
  }
}

onecat_status_t onecat_pinned_alloc(void** out_ptr, size_t bytes) {
  if (out_ptr == nullptr) {
    onecat_set_last_error("onecat_pinned_alloc: out_ptr 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  void* p = nullptr;
  const cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
  if (err != cudaSuccess) {
    onecat_set_last_error(cudaGetErrorString(err));
    return err == cudaErrorMemoryAllocation ? ONECAT_ERR_OOM
                                            : ONECAT_ERR_CUDA;
  }
  *out_ptr = p;
  return ONECAT_OK;
}

void onecat_pinned_free(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  cudaFreeHost(ptr);
}

onecat_status_t onecat_memcpy_h2d_async(void* dst_dev, const void* src_host,
                                        size_t nbytes, OnecatStream stream) {
  if (dst_dev == nullptr || src_host == nullptr || stream == nullptr) {
    onecat_set_last_error("onecat_memcpy_h2d_async: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaMemcpyAsync(dst_dev, src_host, nbytes,
                                            cudaMemcpyHostToDevice,
                                            onecat_stream_raw(stream)));
}

onecat_status_t onecat_memcpy_d2h_async(void* dst_host, const void* src_dev,
                                        size_t nbytes, OnecatStream stream) {
  if (dst_host == nullptr || src_dev == nullptr || stream == nullptr) {
    onecat_set_last_error("onecat_memcpy_d2h_async: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaMemcpyAsync(dst_host, src_dev, nbytes,
                                            cudaMemcpyDeviceToHost,
                                            onecat_stream_raw(stream)));
}

onecat_status_t onecat_memcpy_d2d_async(void* dst_dev, const void* src_dev,
                                        size_t nbytes, OnecatStream stream) {
  if (dst_dev == nullptr || src_dev == nullptr || stream == nullptr) {
    onecat_set_last_error("onecat_memcpy_d2d_async: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(cudaMemcpyAsync(dst_dev, src_dev, nbytes,
                                            cudaMemcpyDeviceToDevice,
                                            onecat_stream_raw(stream)));
}

onecat_status_t onecat_memset_async(void* dst_dev, int32_t value, size_t nbytes,
                                    OnecatStream stream) {
  if (dst_dev == nullptr || stream == nullptr) {
    onecat_set_last_error("onecat_memset_async: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat_cuda_status(
      cudaMemsetAsync(dst_dev, static_cast<int>(value), nbytes,
                      onecat_stream_raw(stream)));
}

}  // extern "C"
