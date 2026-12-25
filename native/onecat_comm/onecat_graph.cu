// 项目内自包含固定桶 CUDA Graph 缓存。
//
// 对应 src/runtime/ffi.rs / src/runtime/graph.rs 的调用点：
// onecat_graph_cache_create / destroy / begin_capture / end_capture / has /
// launch / count。
//
// 语义：
// - 每个 bucket_key(u64) 对应一个已实例化 cudaGraphExec_t；重复 key 覆盖旧
//   实例并销毁旧 exec；捕获使用 cudaStreamBeginCapture(..., Relaxed)，结束
//   时 cudaStreamEndCapture + cudaGraphInstantiate，随后销毁临时 cudaGraph_t
//   （exec 独立持有图）。
// - 捕获必须在非默认流上进行（cudaStream_t 为 nullptr/0 时返回
//   ONECAT_ERR_INVALID_ARG）；只允许单线程驱动使用，内部互斥锁保护桶表。
// - 不捕获通信（由 engine 保证段内无 rendezvous）；失败时 end 仍会结束捕获
//   以避免流卡在捕获模式；若 instantiate 失败则保持原桶不变。
// - 系统依赖仅 CUDA runtime；不连接 v100/外部 1CatRT。

#include "onecat_comm.h"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

extern "C" int32_t onecat_session_device_id(OnecatSession sess);
extern "C" cudaStream_t onecat_stream_cuda_stream(OnecatStream stream);

namespace {

thread_local char g_graph_last_error[512] = "none";

void set_graph_error(const char* message) {
  std::snprintf(g_graph_last_error, sizeof(g_graph_last_error), "%s", message);
}

onecat_status_t graph_cuda_status(cudaError_t error, const char* where) {
  if (error == cudaSuccess) {
    return ONECAT_OK;
  }
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer), "%s: %s", where,
                cudaGetErrorString(error));
  set_graph_error(buffer);
  return ONECAT_ERR_CUDA;
}

struct GraphEntry {
  uint64_t key = 0;
  cudaGraphExec_t exec = nullptr;
};

}  // namespace

struct OnecatGraphCacheImpl {
  int device = -1;
  std::mutex mu;
  bool capturing = false;
  cudaStream_t capture_stream = nullptr;
  std::vector<GraphEntry> entries;
};

extern "C" {

const char* onecat_graph_last_error(void) { return g_graph_last_error; }

onecat_status_t onecat_graph_cache_create(OnecatSession sess,
                                          OnecatGraphCache* out_cache) {
  if (sess == nullptr || out_cache == nullptr) {
    set_graph_error("graph_cache_create: 参数为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat_session_device_id(sess);
  if (dev < 0) {
    set_graph_error("graph_cache_create: session 设备号无效");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatGraphCache cache = new OnecatGraphCacheImpl();
  cache->device = dev;
  *out_cache = cache;
  return ONECAT_OK;
}

void onecat_graph_cache_destroy(OnecatGraphCache cache) {
  if (cache == nullptr) {
    return;
  }
  if (cache->device >= 0) {
    cudaSetDevice(cache->device);
  }
  if (cache->capturing && cache->capture_stream != nullptr) {
    cudaGraph_t abandoned = nullptr;
    cudaStreamEndCapture(cache->capture_stream, &abandoned);
    if (abandoned != nullptr) {
      cudaGraphDestroy(abandoned);
    }
    cache->capturing = false;
  }
  for (GraphEntry& entry : cache->entries) {
    if (entry.exec != nullptr) {
      cudaGraphExecDestroy(entry.exec);
    }
  }
  delete cache;
}

onecat_status_t onecat_graph_begin_capture(OnecatGraphCache cache,
                                           OnecatStream stream) {
  if (cache == nullptr || stream == nullptr) {
    set_graph_error("graph_begin_capture: cache/stream 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cs = onecat_stream_cuda_stream(stream);
  if (cs == nullptr) {
    set_graph_error("graph_begin_capture: 捕获必须使用非默认流");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  if (cache->capturing) {
    set_graph_error("graph_begin_capture: 上一段捕获尚未 end");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaError_t err = cudaSetDevice(cache->device);
  if (err == cudaSuccess) {
    err = cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed);
  }
  if (err != cudaSuccess) {
    return graph_cuda_status(err, "cudaStreamBeginCapture");
  }
  cache->capturing = true;
  cache->capture_stream = cs;
  return ONECAT_OK;
}

onecat_status_t onecat_graph_end_capture(OnecatGraphCache cache,
                                         uint64_t bucket_key,
                                         OnecatStream stream) {
  if (cache == nullptr || stream == nullptr) {
    set_graph_error("graph_end_capture: cache/stream 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cs = onecat_stream_cuda_stream(stream);
  if (cs == nullptr) {
    set_graph_error("graph_end_capture: 捕获必须使用非默认流");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  if (!cache->capturing || cache->capture_stream != cs) {
    set_graph_error("graph_end_capture: 当前流不处于本缓存捕获中");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaError_t err = cudaSetDevice(cache->device);
  cudaGraph_t graph = nullptr;
  if (err == cudaSuccess) {
    err = cudaStreamEndCapture(cs, &graph);
  }
  cache->capturing = false;
  cache->capture_stream = nullptr;
  if (err != cudaSuccess) {
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    return graph_cuda_status(err, "cudaStreamEndCapture");
  }
  cudaGraphExec_t exec = nullptr;
  cudaGraphNode_t error_node = nullptr;
  char log_buffer[256] = {0};
  err = cudaGraphInstantiate(&exec, graph, &error_node, log_buffer,
                             sizeof(log_buffer));
  cudaGraphDestroy(graph);
  if (err != cudaSuccess || exec == nullptr) {
    if (exec != nullptr) {
      cudaGraphExecDestroy(exec);
    }
    return graph_cuda_status(err == cudaSuccess ? cudaErrorInvalidValue : err,
                             "cudaGraphInstantiate");
  }
  for (GraphEntry& entry : cache->entries) {
    if (entry.key == bucket_key) {
      if (entry.exec != nullptr) {
        cudaGraphExecDestroy(entry.exec);
      }
      entry.exec = exec;
      return ONECAT_OK;
    }
  }
  GraphEntry entry{};
  entry.key = bucket_key;
  entry.exec = exec;
  cache->entries.push_back(entry);
  return ONECAT_OK;
}

bool onecat_graph_has(OnecatGraphCache cache, uint64_t bucket_key) {
  if (cache == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  for (const GraphEntry& entry : cache->entries) {
    if (entry.key == bucket_key && entry.exec != nullptr) {
      return true;
    }
  }
  return false;
}

onecat_status_t onecat_graph_launch(OnecatGraphCache cache,
                                    uint64_t bucket_key, OnecatStream stream) {
  if (cache == nullptr || stream == nullptr) {
    set_graph_error("graph_launch: cache/stream 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cs = onecat_stream_cuda_stream(stream);
  if (cs == nullptr) {
    set_graph_error("graph_launch: stream 无效");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  cudaGraphExec_t exec = nullptr;
  for (const GraphEntry& entry : cache->entries) {
    if (entry.key == bucket_key) {
      exec = entry.exec;
      break;
    }
  }
  if (exec == nullptr) {
    set_graph_error("graph_launch: bucket_key 未命中（尚未捕获）");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaError_t err = cudaSetDevice(cache->device);
  if (err == cudaSuccess) {
    err = cudaGraphLaunch(exec, cs);
  }
  if (err != cudaSuccess) {
    return graph_cuda_status(err, "cudaGraphLaunch");
  }
  return ONECAT_OK;
}

uint32_t onecat_graph_count(OnecatGraphCache cache) {
  if (cache == nullptr) {
    return 0;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  return static_cast<uint32_t>(cache->entries.size());
}

}  // extern "C"
