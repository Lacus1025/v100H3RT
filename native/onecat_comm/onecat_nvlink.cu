// 项目内自包含四卡 LOCAL_P2P 通信与 NCCL 动态后端实现（sm_70）。
//
// 覆盖 src/runtime/ffi.rs / src/runtime/comm.rs 的真实调用点：
//   onecat_comm_create_local_p2p / destroy / rank / world_size /
//   all_reduce / barrier / get_nccl_unique_id / create / all_gather /
//   send / recv / pair_exchange / has_nvlink_p2p。
//
// LOCAL_P2P 协议（本文件自研，FP16 数据路径 + FP32 累加；不复制 1CatRT
// 源码，仅按公开 ABI 重实现，无外部 lib1cat_sm70.so）：
// 1. 设备侧每 rank 一个 CommControl（peer 可见 UVA 指针，创建时清零）：
//    barrier_epoch、ag_* 描述字段与 pair_exchange 环形描述符。
// 2. 原地 SUM 按元素划分唯一写者：每卡负责一个连续区间，读齐四份再写回
//    所有卡。前后两次跨卡事件栅栏，无不同长度消息间的累计计数或 CTA 自旋。
// 3. 单跳 pair_exchange 用设备端描述符收发，两个 rank 的 kernel 各自发布
//    本地 recv 指针后互拷，不依赖 host 同步。
// 4. send/recv 为本项目 ring RS / ring KV 的流式点对点服务：驱动线程先
//    recv 投递接收缓冲（host 侧登记），再 send 时用 cudaMemcpyPeerAsync +
//    cudaEventRecord/StreamWaitEvent 把对端拷贝排序到接收流；因此
//    reduce_scatter_ring 以「先全部 recv，再全部 send，再本地累加」入队。
//
// 约束：
// - 仅 sm_70 sm70 构建；仅 FP16/FP32 通信（FP16 主路径，FP32 仅内部
//   累加/测试）；无 CPU 计算回退。
// - 无 NVLink/P2P 全网格能力时 create_local_p2p 返回 UNSUPPORTED，不做
//   host-mapped PCIe 回退（调用方显式报错）。
// - 单驱动线程按 rank 顺序提交；内部互斥锁只保护 host 描述符。不检查、
//   终止或驱逐其他用户 GPU 进程。

#include "onecat_comm.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <dlfcn.h>
#include <mutex>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ops 侧 runtime 导出的会话设备查询（native/onecat/runtime.cu）。
extern "C" int32_t onecat_session_device_id(OnecatSession sess);

// 流句柄桥接：项目内 native/onecat/runtime.cu 约定 OnecatStream 的指针值
// 就是 cudaStream_t（与 src/runtime/ffi.rs 的 `as_raw` 及内部
// `onecat_stream_from_raw` 一致），不另分配包装对象。
extern "C" __attribute__((weak)) cudaStream_t onecat_stream_cuda_stream(
    OnecatStream stream) {
  return reinterpret_cast<cudaStream_t>(stream);
}

namespace {

constexpr int kMaxRanks = 8;
constexpr int kThreads = 256;
constexpr int kPostRing = 64;
constexpr int kXSlotRing = 64;

thread_local char g_comm_last_error[512] = "none";

void set_comm_error(const char* message) {
  std::snprintf(g_comm_last_error, sizeof(g_comm_last_error), "%s", message);
}

onecat_status_t cuda_status(cudaError_t error, const char* where) {
  if (error == cudaSuccess) {
    return ONECAT_OK;
  }
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer), "%s: %s", where,
                cudaGetErrorString(error));
  set_comm_error(buffer);
  if (error == cudaErrorMemoryAllocation) {
    return ONECAT_ERR_OOM;
  }
  return ONECAT_ERR_CUDA;
}

struct alignas(32) XSlot {
  unsigned long long posted;
  unsigned long long done;
  unsigned long long nbytes;
  void* recv_buf;
};

// 每 rank 一块设备侧控制块（通过 UVA/peer 访问其他 rank 的同一结构）。
struct alignas(128) CommControl {
  unsigned long long barrier_epoch;
  unsigned long long ag_ready_epoch;
  void* ag_src_ptr;
  unsigned long long ag_nbytes;
  unsigned long long ag_readers[kMaxRanks];
  XSlot xslot[kMaxRanks][kXSlotRing];
};

struct PostedRecv {
  void* buf = nullptr;
  size_t nbytes = 0;
  OnecatStream stream = nullptr;
};

struct PendingAllReduce {
  bool valid = false;
  const void* send = nullptr;
  void* recv = nullptr;
  cudaStream_t stream = nullptr;
  size_t count = 0;
  size_t elem_bytes = 0;
};

struct PendingAllGather {
  bool valid = false;
  const void* send = nullptr;
  void* recv = nullptr;
  cudaStream_t stream = nullptr;
  size_t count = 0;
  size_t elem_bytes = 0;
};

struct CommGroup {
  int world = 0;
  int devices[kMaxRanks]{};
  CommControl* ctrls[kMaxRanks]{};
  cudaEvent_t pair_events[kMaxRanks][kMaxRanks]{};
  std::mutex mu;

  // 集合 epoch（每个逻辑集合四 rank 各调用一次；调用计数按 world 轮转）。
  cudaEvent_t ar_events[kMaxRanks]{};
  int ar_calls = 0;
  unsigned long long ag_epoch = 0;
  int ag_calls = 0;
  unsigned long long bar_epoch = 0;
  int bar_calls = 0;

  PostedRecv posted[kMaxRanks][kMaxRanks][kPostRing];
  int post_head[kMaxRanks][kMaxRanks]{};
  int post_tail[kMaxRanks][kMaxRanks]{};

  unsigned long long x_send_seq[kMaxRanks][kMaxRanks]{};
  unsigned long long x_recv_seq[kMaxRanks][kMaxRanks]{};
  // 集合调用的 rank 顺序登记表：最后一个 rank 调用时统一向四卡流入队
  // （各 rank send 缓冲地址独立，不能依赖相同 VA）。
  PendingAllReduce pending_ar[kMaxRanks];
  int pending_ar_count = 0;
  PendingAllGather pending_ag[kMaxRanks];
  int pending_ag_count = 0;
  int refs = 0;
};

// 项目内不透明句柄实现（全局命名空间以匹配头文件 typedef）。
}  // namespace

struct OnecatCommImpl {
  CommGroup* group = nullptr;
  int rank = -1;
  int world = 0;
  int device = -1;
  bool nccl = false;
  bool owns_group = false;
  void* nccl_comm = nullptr;
  void* nccl_barrier_buf = nullptr;
};

namespace {

inline cudaStream_t stream_cuda(OnecatStream stream) {
  if (stream == nullptr) {
    return nullptr;
  }
  return onecat_stream_cuda_stream(stream);
}

inline bool dtype_bytes(onecat_dtype_t dtype, size_t* out) {
  switch (dtype) {
    case ONECAT_DTYPE_FP16:
      *out = 2;
      return true;
    case ONECAT_DTYPE_FP32:
      *out = 4;
      return true;
    default:
      return false;
  }
}

// --- 设备侧工具：system-scope 旗标读写 ---
__device__ __forceinline__ unsigned long long load_volatile(
    const unsigned long long* ptr) {
  return *reinterpret_cast<const volatile unsigned long long*>(ptr);
}

__device__ __forceinline__ void store_release(unsigned long long* ptr,
                                              unsigned long long value) {
  __threadfence_system();
  *reinterpret_cast<volatile unsigned long long*>(ptr) = value;
  __threadfence_system();
}

__device__ __forceinline__ void wait_ge(unsigned long long* ptr,
                                        unsigned long long target) {
  while (load_volatile(ptr) < target) {
  }
  __threadfence_system();
}

struct BarrierArgs {
  CommControl* ctrls[kMaxRanks];
  int world;
  int rank;
  unsigned long long epoch;
};

__global__ void barrier_kernel(BarrierArgs args) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  store_release(&args.ctrls[args.rank]->barrier_epoch, args.epoch);
  for (int s = 0; s < args.world; ++s) {
    wait_ge(&args.ctrls[s]->barrier_epoch, args.epoch);
  }
}

struct AllReduceArgs {
  const void* send[kMaxRanks];
  void* recv[kMaxRanks];
  size_t start, end;
  int world;
};

struct AllReduceVecArgs {
  const uint4* send[kMaxRanks];
  uint4* recv[kMaxRanks];
  size_t start, end;  // uint4（8 个 FP16）向量下标
  int world;
};

template <typename T>
__device__ __forceinline__ float load_as_float(const T* ptr, size_t idx);

template <>
__device__ __forceinline__ float load_as_float<__half>(const __half* ptr,
                                                       size_t idx) {
  return __half2float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_as_float<float>(const float* ptr,
                                                      size_t idx) {
  return ptr[idx];
}

template <typename T>
__device__ __forceinline__ void store_from_float(T* ptr, size_t idx, float v);

template <>
__device__ __forceinline__ void store_from_float<__half>(__half* ptr, size_t idx,
                                                         float v) {
  ptr[idx] = __float2half_rn(v);
}

template <>
__device__ __forceinline__ void store_from_float<float>(float* ptr, size_t idx,
                                                        float v) {
  ptr[idx] = v;
}

// 向量化 FP16 SUM：每个线程一次读 8 个 half（uint4），各 rank 按同一
// 顺序做 FP32 累加后写回全部 rank。每卡只处理全局不重叠的向量区间，
// 因而原地 SUM 无读写竞争；持久 grid-stride 避免数百万个短 CTA。
__global__ void __launch_bounds__(kThreads) allreduce_range_fp16x8(
    AllReduceVecArgs args) {
  for (size_t i = args.start + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < args.end; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v0 = args.send[0][i];
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&v0.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&v0.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&v0.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&v0.w));
    float s0 = a0.x, s1 = a0.y, s2 = a1.x, s3 = a1.y;
    float s4 = a2.x, s5 = a2.y, s6 = a3.x, s7 = a3.y;
    for (int r = 1; r < args.world; ++r) {
      const uint4 v = args.send[r][i];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    uint4 out;
    const half2 h0 = __floats2half2_rn(s0, s1);
    const half2 h1 = __floats2half2_rn(s2, s3);
    const half2 h2 = __floats2half2_rn(s4, s5);
    const half2 h3 = __floats2half2_rn(s6, s7);
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    for (int r = 0; r < args.world; ++r) {
      args.recv[r][i] = out;
    }
  }
}

template <typename T>
__global__ void allreduce_range(AllReduceArgs args) {
  const size_t i = args.start + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= args.end) return;
  float sum = 0.f;
  for (int s = 0; s < args.world; ++s)
    sum += load_as_float<T>(static_cast<const T*>(args.send[s]), i);
  for (int s = 0; s < args.world; ++s)
    store_from_float<T>(static_cast<T*>(args.recv[s]), i, sum);
}

struct AugReadyArgs {
  CommControl* ctrl;
  const void* src_ptr;
  unsigned long long nbytes;
  unsigned long long epoch;
  int rank;
  int world;
};

__global__ void ag_ready_kernel(AugReadyArgs args) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (args.epoch > 1) {
    // 等所有对端读完上一 epoch 的本地发送缓冲，再覆盖描述符。
    for (int r = 0; r < args.world; ++r) {
      wait_ge(&args.ctrl->ag_readers[r], args.epoch - 1);
    }
  }
  args.ctrl->ag_src_ptr = const_cast<void*>(args.src_ptr);
  args.ctrl->ag_nbytes = args.nbytes;
  store_release(&args.ctrl->ag_ready_epoch, args.epoch);
}

struct AugWaitArgs {
  CommControl* ctrls[kMaxRanks];
  int world;
  unsigned long long epoch;
};

__global__ void ag_wait_kernel(AugWaitArgs args) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  for (int s = 0; s < args.world; ++s) {
    wait_ge(&args.ctrls[s]->ag_ready_epoch, args.epoch);
  }
}

struct AugCopyArgs {
  CommControl* ctrls[kMaxRanks];
  void* recv;
  size_t bytes_per_rank;
  int world;
  int self;
};

__global__ void __launch_bounds__(kThreads) ag_copy_kernel(AugCopyArgs args) {
  const size_t vecs = (args.bytes_per_rank + 15) / 16;
  for (int s = 0; s < args.world; ++s) {
    const unsigned char* src =
        reinterpret_cast<const unsigned char*>(args.ctrls[s]->ag_src_ptr);
    unsigned char* dst = reinterpret_cast<unsigned char*>(args.recv) +
                         static_cast<size_t>(s) * args.bytes_per_rank;
    for (size_t v = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
         v < vecs; v += static_cast<size_t>(gridDim.x) * kThreads) {
      const size_t offset = v * 16;
      if (offset + 16 <= args.bytes_per_rank) {
        // 自身发送段与接收目标地址相同时跳过（避免对自身源缓冲写入）。
        if (src + offset == dst + offset) {
          continue;
        }
        *reinterpret_cast<uint4*>(dst + offset) =
            *reinterpret_cast<const uint4*>(src + offset);
      } else {
        for (size_t b = offset; b < args.bytes_per_rank; ++b) {
          if (src + b != dst + b) {
            dst[b] = src[b];
          }
        }
      }
    }
  }
}

struct AugAckArgs {
  CommControl* ctrls[kMaxRanks];
  int world;
  int rank;
  unsigned long long epoch;
};

__global__ void ag_ack_kernel(AugAckArgs args) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  for (int s = 0; s < args.world; ++s) {
    store_release(&args.ctrls[s]->ag_readers[args.rank], args.epoch);
  }
}

struct XArgs {
  CommControl* local_ctrl;
  CommControl* peer_ctrl;
  const void* send_buf;
  void* local_recv_buf;
  size_t nbytes;
  int self_rank;
  int peer_rank;
  int slot_s;
  int slot_r;
  unsigned long long seq_s;
  unsigned long long seq_r;
};

__global__ void __launch_bounds__(kThreads) pair_exchange_kernel(XArgs args) {
  __shared__ void* peer_dst_shared;
  XSlot* local_desc = &args.local_ctrl->xslot[args.peer_rank][args.slot_r];
  XSlot* peer_desc = &args.peer_ctrl->xslot[args.self_rank][args.slot_s];
  if (threadIdx.x == 0) {
    local_desc->recv_buf = args.local_recv_buf;
    local_desc->nbytes = args.nbytes;
    store_release(&local_desc->posted, args.seq_r);
    wait_ge(&peer_desc->posted, args.seq_s);
    peer_dst_shared = peer_desc->recv_buf;
  }
  __syncthreads();
  unsigned char* dst = reinterpret_cast<unsigned char*>(peer_dst_shared);
  const unsigned char* src = reinterpret_cast<const unsigned char*>(args.send_buf);
  const size_t vecs = args.nbytes / 16;
  for (size_t v = threadIdx.x; v < vecs; v += blockDim.x) {
    *reinterpret_cast<uint4*>(dst + v * 16) =
        *reinterpret_cast<const uint4*>(src + v * 16);
  }
  for (size_t b = vecs * 16 + threadIdx.x; b < args.nbytes; b += blockDim.x) {
    dst[b] = src[b];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    store_release(&peer_desc->done, args.seq_s);
    wait_ge(&local_desc->done, args.seq_r);
  }
}

// --- NCCL 运行期 dlopen（系统库 libnccl.so.2，不强制链接）---
struct NcclUniqueId {
  char internal[128];
};

using nccl_result_t = int;
using nccl_comm_t = void*;
using FnGetUniqueId = nccl_result_t (*)(NcclUniqueId*);
using FnCommInitRank = nccl_result_t (*)(nccl_comm_t*, int, NcclUniqueId, int);
using FnCommDestroy = nccl_result_t (*)(nccl_comm_t);
using FnAllReduce = nccl_result_t (*)(const void*, void*, size_t, int, int,
                                      nccl_comm_t, cudaStream_t);
using FnAllGather = nccl_result_t (*)(const void*, void*, size_t, int,
                                      nccl_comm_t, cudaStream_t);
using FnSend = nccl_result_t (*)(const void*, size_t, int, int, nccl_comm_t,
                                 cudaStream_t);
using FnRecv = nccl_result_t (*)(void*, size_t, int, int, nccl_comm_t,
                                 cudaStream_t);
using FnGroupStart = nccl_result_t (*)();
using FnGroupEnd = nccl_result_t (*)();

struct NcclApi {
  std::mutex mu;
  bool loaded = false;
  void* library = nullptr;
  FnGetUniqueId get_unique_id = nullptr;
  FnCommInitRank comm_init_rank = nullptr;
  FnCommDestroy comm_destroy = nullptr;
  FnAllReduce all_reduce = nullptr;
  FnAllGather all_gather = nullptr;
  FnSend send = nullptr;
  FnRecv recv = nullptr;
  FnGroupStart group_start = nullptr;
  FnGroupEnd group_end = nullptr;
};

NcclApi& nccl_api() {
  static NcclApi api;
  return api;
}

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn* out) {
  void* sym = dlsym(lib, name);
  *out = reinterpret_cast<Fn>(sym);
  return sym != nullptr;
}

bool ensure_nccl(NcclApi** out_api) {
  NcclApi& api = nccl_api();
  std::lock_guard<std::mutex> lock(api.mu);
  if (!api.loaded) {
    api.loaded = true;
    const char* candidates[] = {"libnccl.so.2", "libnccl.so"};
    for (const char* name : candidates) {
      api.library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (api.library != nullptr) {
        break;
      }
    }
    if (api.library == nullptr) {
      set_comm_error(
          "NCCL 不可用：运行期 dlopen 未找到 libnccl.so.2（系统库缺失）");
      return false;
    }
    bool ok = load_sym(api.library, "ncclGetUniqueId", &api.get_unique_id);
    ok = load_sym(api.library, "ncclCommInitRank", &api.comm_init_rank) && ok;
    ok = load_sym(api.library, "ncclCommDestroy", &api.comm_destroy) && ok;
    ok = load_sym(api.library, "ncclAllReduce", &api.all_reduce) && ok;
    ok = load_sym(api.library, "ncclAllGather", &api.all_gather) && ok;
    ok = load_sym(api.library, "ncclSend", &api.send) && ok;
    ok = load_sym(api.library, "ncclRecv", &api.recv) && ok;
    ok = load_sym(api.library, "ncclGroupStart", &api.group_start) && ok;
    ok = load_sym(api.library, "ncclGroupEnd", &api.group_end) && ok;
    if (!ok) {
      set_comm_error("NCCL 符号不完整：缺少 ncclCommInitRank/AllReduce 等入口");
      return false;
    }
  }
  if (api.library == nullptr) {
    return false;
  }
  *out_api = &api;
  return true;
}

// NCCL 数据类型枚举值（NCCL 2 ABI 固定）。
constexpr int kNcclUint8 = 1;
constexpr int kNcclUint32 = 3;
constexpr int kNcclFloat16 = 6;
constexpr int kNcclFloat32 = 7;
constexpr int kNcclSum = 0;

bool nccl_dtype(onecat_dtype_t dtype, int* out) {
  switch (dtype) {
    case ONECAT_DTYPE_FP16:
      *out = kNcclFloat16;
      return true;
    case ONECAT_DTYPE_FP32:
      *out = kNcclFloat32;
      return true;
    default:
      return false;
  }
}

void destroy_group(CommGroup* group) {
  if (group == nullptr) {
    return;
  }
  for (int i = 0; i < group->world; ++i) {
    if (group->devices[i] >= 0) {
      cudaSetDevice(group->devices[i]);
      if (group->ar_events[i]) cudaEventDestroy(group->ar_events[i]);
      for (int j = 0; j < group->world; ++j) {
        if (i != j && group->pair_events[i][j] != nullptr) {
          cudaEventDestroy(group->pair_events[i][j]);
        }
      }
      if (group->ctrls[i] != nullptr) {
        cudaFree(group->ctrls[i]);
        group->ctrls[i] = nullptr;
      }
    }
  }
  delete group;
}

onecat_status_t validate_comm_stream(OnecatComm comm, OnecatStream stream,
                                    cudaStream_t* out_stream) {
  if (comm == nullptr || comm->rank < 0 || comm->world <= 0) {
    set_comm_error("OnecatComm 为空或无效");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (stream == nullptr) {
    set_comm_error("OnecatStream 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cs = stream_cuda(stream);
  if (cs == nullptr) {
    set_comm_error("OnecatStream 无法解析为 cudaStream_t");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_stream = cs;
  return ONECAT_OK;
}

// 每轮先记录所有卡，再提交全部 wait；下次 record 不会改变已提交 wait 的目标。
static cudaError_t ar_fence(CommGroup* g) {
  for (int r = 0; r < g->world; ++r) {
    auto err = cudaSetDevice(g->devices[r]);
    if (err != cudaSuccess) return err;
    err = cudaEventRecord(g->ar_events[r], g->pending_ar[r].stream);
    if (err != cudaSuccess) return err;
  }
  for (int r = 0; r < g->world; ++r) {
    auto err = cudaSetDevice(g->devices[r]);
    if (err != cudaSuccess) return err;
    for (int s = 0; s < g->world; ++s) if (s != r) {
      err = cudaStreamWaitEvent(g->pending_ar[r].stream, g->ar_events[s], 0);
      if (err != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}

onecat_status_t flush_all_reduce(CommGroup* group) {
  std::lock_guard<std::mutex> lock(group->mu);
  AllReduceArgs args{};
  args.world = group->world;
  group->pending_ar_count = 0;
  for (int r = 0; r < group->world; ++r) {
    args.send[r] = group->pending_ar[r].send;
    args.recv[r] = group->pending_ar[r].recv;
    group->pending_ar[r].valid = false;
  }
  auto err = ar_fence(group);
  if (err != cudaSuccess) return cuda_status(err, "SUM input fence");
  const bool fp16 = group->pending_ar[0].elem_bytes == 2;
  const size_t count = group->pending_ar[0].count;
  const size_t vec_count = count / 8;
  bool aligned = fp16 && vec_count > 0;
  for (int r = 0; r < group->world && aligned; ++r) {
    const auto& op = group->pending_ar[r];
    aligned = (reinterpret_cast<uintptr_t>(op.send) & 15u) == 0 &&
              (reinterpret_cast<uintptr_t>(op.recv) & 15u) == 0;
  }
  if (aligned) {
    AllReduceVecArgs vargs{};
    vargs.world = group->world;
    for (int r = 0; r < group->world; ++r) {
      vargs.send[r] = static_cast<const uint4*>(group->pending_ar[r].send);
      vargs.recv[r] = static_cast<uint4*>(group->pending_ar[r].recv);
    }
    for (int r = 0; r < group->world; ++r) {
      const auto& op = group->pending_ar[r];
      vargs.start = vec_count * r / group->world;
      vargs.end = vec_count * (r + 1) / group->world;
      if (vargs.start == vargs.end) continue;
      err = cudaSetDevice(group->devices[r]);
      if (err != cudaSuccess) return cuda_status(err, "SUM vector device");
      const size_t work = vargs.end - vargs.start;
      // 320 CTA = 80 SM × 4；实测 1080p/5s 单次 816 MiB 归约在该驻留
      // 深度下 10.1 ms，继续增加 CTA 只增加调度开销（4096 CTA 为 10.7 ms）。
      const unsigned blocks = static_cast<unsigned>(
          std::min<size_t>((work + kThreads - 1) / kThreads, 320));
      allreduce_range_fp16x8<<<blocks, kThreads, 0, op.stream>>>(vargs);
      err = cudaGetLastError();
      if (err != cudaSuccess) return cuda_status(err, "SUM vector range");
    }
    if (count % 8 != 0) {
      const auto& op = group->pending_ar[group->world - 1];
      args.start = vec_count * 8;
      args.end = count;
      err = cudaSetDevice(group->devices[group->world - 1]);
      if (err != cudaSuccess) return cuda_status(err, "SUM tail device");
      const unsigned blocks = static_cast<unsigned>(
          (args.end - args.start + kThreads - 1) / kThreads);
      allreduce_range<__half><<<blocks, kThreads, 0, op.stream>>>(args);
      err = cudaGetLastError();
      if (err != cudaSuccess) return cuda_status(err, "SUM tail range");
    }
    return cuda_status(ar_fence(group), "SUM output fence");
  }
  for (int r = 0; r < group->world; ++r) {
    const auto& op = group->pending_ar[r];
    args.start = op.count * r / args.world;
    args.end = op.count * (r+1) / args.world;
    if (args.start == args.end) continue;
    err = cudaSetDevice(group->devices[r]);
    if (err != cudaSuccess) return cuda_status(err, "SUM device");
    const unsigned blocks = (args.end - args.start + kThreads - 1) / kThreads;
    if (op.elem_bytes == 2)
      allreduce_range<__half><<<blocks, kThreads, 0, op.stream>>>(args);
    else
      allreduce_range<float><<<blocks, kThreads, 0, op.stream>>>(args);
    err = cudaGetLastError();
    if (err != cudaSuccess) return cuda_status(err, "SUM range");
  }
  return cuda_status(ar_fence(group), "SUM output fence");
}

onecat_status_t flush_all_gather(CommGroup* group) {
  unsigned long long epoch = 0;
  {
    std::lock_guard<std::mutex> lock(group->mu);
    group->ag_epoch += 1;
    epoch = group->ag_epoch;
    group->pending_ag_count = 0;
  }
  const int world = group->world;
  const size_t bytes = group->pending_ag[0].count * group->pending_ag[0].elem_bytes;
  const unsigned int blocks = static_cast<unsigned int>(
      bytes == 0 ? 1 : std::min<size_t>((bytes + 16 * kThreads - 1) /
                                            (16 * kThreads),
                                        4096));
  for (int r = 0; r < world; ++r) {
    cudaError_t err = cudaSetDevice(group->devices[r]);
    if (err != cudaSuccess) {
      return cuda_status(err, "cudaSetDevice(flush all_gather)");
    }
    cudaStream_t cs = group->pending_ag[r].stream;
    AugReadyArgs ready{};
    ready.ctrl = group->ctrls[r];
    ready.src_ptr = group->pending_ag[r].send;
    ready.nbytes = bytes;
    ready.epoch = epoch;
    ready.rank = r;
    ready.world = world;
    ag_ready_kernel<<<1, 1, 0, cs>>>(ready);
    AugWaitArgs wait{};
    for (int s = 0; s < world; ++s) {
      wait.ctrls[s] = group->ctrls[s];
    }
    wait.world = world;
    wait.epoch = epoch;
    ag_wait_kernel<<<1, 1, 0, cs>>>(wait);
    AugCopyArgs copy{};
    for (int s = 0; s < world; ++s) {
      copy.ctrls[s] = group->ctrls[s];
    }
    copy.recv = group->pending_ag[r].recv;
    copy.bytes_per_rank = bytes;
    copy.world = world;
    copy.self = r;
    ag_copy_kernel<<<blocks, kThreads, 0, cs>>>(copy);
    AugAckArgs ack{};
    for (int s = 0; s < world; ++s) {
      ack.ctrls[s] = group->ctrls[s];
    }
    ack.world = world;
    ack.rank = r;
    ack.epoch = epoch;
    ag_ack_kernel<<<1, 1, 0, cs>>>(ack);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return cuda_status(err, "all_gather kernels launch");
    }
  }
  for (int r = 0; r < world; ++r) {
    group->pending_ag[r].valid = false;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" {

const char* onecat_comm_last_error(void) { return g_comm_last_error; }

bool onecat_comm_has_nvlink_p2p(OnecatSession sess_a, OnecatSession sess_b) {
  if (sess_a == nullptr || sess_b == nullptr) {
    return false;
  }
  int dev_a = onecat_session_device_id(sess_a);
  int dev_b = onecat_session_device_id(sess_b);
  if (dev_a < 0 || dev_b < 0) {
    return false;
  }
  // 与建组条件保持一致：仅能跨 PCIe peer copy 不代表是 NVLink 网格。
  if (dev_a == dev_b) return false;
  const auto linked = [](int src, int dst) {
    int access = 0, atomic = 0;
    return cudaDeviceCanAccessPeer(&access, src, dst) == cudaSuccess && access &&
           cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported,
                                     src, dst) == cudaSuccess && atomic;
  };
  return linked(dev_a, dev_b) && linked(dev_b, dev_a);
}

onecat_status_t onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                             int32_t world_size,
                                             OnecatComm* out_comms) {
  if (sessions == nullptr || out_comms == nullptr || world_size <= 0 ||
      world_size > kMaxRanks) {
    set_comm_error("create_local_p2p 参数非法");
    return ONECAT_ERR_INVALID_ARG;
  }
  CommGroup* group = new CommGroup();
  group->world = world_size;
  for (int i = 0; i < world_size; ++i) {
    group->devices[i] = -1;
  }
  // 先取设备号并去重（同设备多 rank 不支持 P2P 环）。
  for (int i = 0; i < world_size; ++i) {
    if (sessions[i] == nullptr) {
      destroy_group(group);
      set_comm_error("create_local_p2p: session 为空");
      return ONECAT_ERR_INVALID_ARG;
    }
    int dev = onecat_session_device_id(sessions[i]);
    if (dev < 0) {
      destroy_group(group);
      set_comm_error("create_local_p2p: session 设备号无效");
      return ONECAT_ERR_INVALID_ARG;
    }
    for (int j = 0; j < i; ++j) {
      if (group->devices[j] == dev) {
        destroy_group(group);
        set_comm_error("create_local_p2p: 多 rank 落在同一设备，不支持");
        return ONECAT_ERR_INVALID_ARG;
      }
    }
    group->devices[i] = dev;
  }
  // 检查/启用双向 P2P 与原生原子（NVLink 全网格要求）。
  for (int i = 0; i < world_size; ++i) {
    for (int j = 0; j < world_size; ++j) {
      if (i == j) {
        continue;
      }
      int can = 0;
      cudaError_t err = cudaSetDevice(group->devices[i]);
      if (err == cudaSuccess) {
        err = cudaDeviceCanAccessPeer(&can, group->devices[i], group->devices[j]);
      }
      if (err != cudaSuccess) {
        destroy_group(group);
        return cuda_status(err, "cudaDeviceCanAccessPeer");
      }
      if (!can) {
        destroy_group(group);
        set_comm_error(
            "LOCAL_P2P 不可用：设备间无 P2P 访问（无 NVLink/PCIe P2P 回退）");
        return ONECAT_ERR_UNSUPPORTED;
      }
      int native_atomic = 0;
      err = cudaDeviceGetP2PAttribute(
          &native_atomic, cudaDevP2PAttrNativeAtomicSupported,
          group->devices[i], group->devices[j]);
      if (err != cudaSuccess || !native_atomic) {
        destroy_group(group);
        set_comm_error("LOCAL_P2P 不支持 peer 原生原子（sm70 NVLink 要求）");
        return ONECAT_ERR_UNSUPPORTED;
      }
      err = cudaDeviceEnablePeerAccess(group->devices[j], 0);
      if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        destroy_group(group);
        return cuda_status(err, "cudaDeviceEnablePeerAccess");
      }
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      }
    }
  }
  for (int i = 0; i < world_size; ++i) {
    char bus[32] = {};
    cudaError_t err = cudaDeviceGetPCIBusId(bus, sizeof(bus), group->devices[i]);
    if (err != cudaSuccess) {
      destroy_group(group);
      return cuda_status(err, "cudaDeviceGetPCIBusId");
    }
    std::fprintf(stderr, "TP%d LOCAL_P2P (NVLink): rank %d -> CUDA %d -> PCI %s\n",
                 world_size, i, group->devices[i], bus);
  }
  // 分配/清零控制块与每对事件。
  for (int i = 0; i < world_size; ++i) {
    cudaError_t err = cudaSetDevice(group->devices[i]);
    if (err == cudaSuccess) {
      err = cudaMalloc(reinterpret_cast<void**>(&group->ctrls[i]),
                       sizeof(CommControl));
    }
    if (err == cudaSuccess) {
      err = cudaMemset(group->ctrls[i], 0, sizeof(CommControl));
      if (err == cudaSuccess) err = cudaEventCreateWithFlags(&group->ar_events[i], cudaEventDisableTiming);
    }
    if (err != cudaSuccess) {
      destroy_group(group);
      set_comm_error("LOCAL_P2P 控制块分配失败（每卡约 0.5 MiB）");
      return cuda_status(err, "LOCAL_P2P control alloc");
    }
    for (int j = 0; j < world_size; ++j) {
      if (i == j) {
        continue;
      }
      err = cudaEventCreateWithFlags(&group->pair_events[i][j],
                                     cudaEventDisableTiming);
      if (err != cudaSuccess) {
        destroy_group(group);
        return cuda_status(err, "cudaEventCreateWithFlags(pair)");
      }
    }
  }
  group->refs = world_size;
  for (int i = 0; i < world_size; ++i) {
    OnecatComm comm = new OnecatCommImpl();
    comm->group = group;
    comm->rank = i;
    comm->world = world_size;
    comm->device = group->devices[i];
    comm->nccl = false;
    comm->owns_group = false;
    out_comms[i] = comm;
  }
  return ONECAT_OK;
}

void onecat_comm_destroy(OnecatComm comm) {
  if (comm == nullptr) {
    return;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (ensure_nccl(&api) && comm->nccl_comm != nullptr) {
      cudaSetDevice(comm->device);
      // 销毁前尽量同步该设备，避免 NCCL 释放与在途 kernel 竞争。
      cudaDeviceSynchronize();
      api->comm_destroy(comm->nccl_comm);
      comm->nccl_comm = nullptr;
    }
    if (comm->nccl_barrier_buf != nullptr) {
      cudaSetDevice(comm->device);
      cudaFree(comm->nccl_barrier_buf);
      comm->nccl_barrier_buf = nullptr;
    }
  } else if (comm->group != nullptr) {
    bool last = false;
    {
      std::lock_guard<std::mutex> lock(comm->group->mu);
      comm->group->refs -= 1;
      last = comm->group->refs <= 0;
    }
    if (last) {
      destroy_group(comm->group);
    }
  }
  delete comm;
}

int32_t onecat_comm_rank(OnecatComm comm) { return comm ? comm->rank : -1; }

int32_t onecat_comm_world_size(OnecatComm comm) {
  return comm ? comm->world : 0;
}

onecat_status_t onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, size_t count,
                                       onecat_dtype_t dtype,
                                       OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  size_t elem_bytes = 0;
  if (!dtype_bytes(dtype, &elem_bytes) || send_buf == nullptr ||
      recv_buf == nullptr || count == 0) {
    set_comm_error("all_reduce: 仅支持非空 FP16/FP32 缓冲");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count > SIZE_MAX / elem_bytes) {
    set_comm_error("all_reduce: 字节数溢出");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    int nccl_dt = 0;
    if (!nccl_dtype(dtype, &nccl_dt)) {
      return ONECAT_ERR_INVALID_ARG;
    }
    cudaSetDevice(comm->device);
    int rc = api->all_reduce(send_buf, recv_buf, count, nccl_dt, kNcclSum,
                             comm->nccl_comm, cs);
    if (rc != 0) {
      set_comm_error("NCCL all_reduce 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  // range 内核没有旧 tile 控制表。按最大片段校验 CUDA grid.x 及分片乘法。
  const size_t world = static_cast<size_t>(comm->world);
  if (count > SIZE_MAX / world ||
      count / world + (count % world != 0) > size_t(0x7fffffff) * kThreads) {
    set_comm_error("all_reduce: 分片偏移或 CUDA grid.x 溢出");
    return ONECAT_ERR_INVALID_ARG;
  }
  {
    std::lock_guard<std::mutex> lock(group->mu);
    const int rank = comm->rank;
    if (group->pending_ar[rank].valid) {
      set_comm_error("all_reduce: 同一 rank 在上一逻辑集合未齐前重复调用");
      return ONECAT_ERR_COMM;
    }
    PendingAllReduce entry{};
    entry.valid = true;
    entry.send = send_buf;
    entry.recv = recv_buf;
    entry.stream = cs;
    entry.count = count;
    entry.elem_bytes = elem_bytes;
    group->pending_ar[rank] = entry;
    group->pending_ar_count += 1;
    if (group->pending_ar_count < group->world) {
      return ONECAT_OK;
    }
    for (int r = 0; r < group->world; ++r) {
      if (!group->pending_ar[r].valid ||
          group->pending_ar[r].count != group->pending_ar[0].count ||
          group->pending_ar[r].elem_bytes != group->pending_ar[0].elem_bytes) {
        set_comm_error("all_reduce: 四 rank 调用未齐或元素数/dtype 不一致");
        for (int k = 0; k < group->world; ++k) {
          group->pending_ar[k].valid = false;
        }
        group->pending_ar_count = 0;
        return ONECAT_ERR_INVALID_ARG;
      }
    }
  }
  return flush_all_reduce(group);
}

onecat_status_t onecat_comm_barrier(OnecatComm comm, OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    cudaSetDevice(comm->device);
    int rc = api->all_reduce(comm->nccl_barrier_buf, comm->nccl_barrier_buf, 1,
                             kNcclUint32, kNcclSum, comm->nccl_comm, cs);
    if (rc != 0) {
      set_comm_error("NCCL barrier(allreduce) 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  unsigned long long epoch = 0;
  {
    std::lock_guard<std::mutex> lock(group->mu);
    if (group->bar_calls == 0) {
      group->bar_epoch += 1;
    }
    epoch = group->bar_epoch;
    group->bar_calls = (group->bar_calls + 1) % group->world;
  }
  cudaError_t err = cudaSetDevice(comm->device);
  if (err != cudaSuccess) {
    return cuda_status(err, "cudaSetDevice(barrier)");
  }
  BarrierArgs args{};
  for (int s = 0; s < group->world; ++s) {
    args.ctrls[s] = group->ctrls[s];
  }
  args.world = group->world;
  args.rank = comm->rank;
  args.epoch = epoch;
  barrier_kernel<<<1, 1, 0, cs>>>(args);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return cuda_status(err, "barrier kernel launch");
  }
  return ONECAT_OK;
}

onecat_status_t onecat_comm_get_nccl_unique_id(uint8_t* out_id) {
  if (out_id == nullptr) {
    set_comm_error("get_nccl_unique_id: out_id 为空");
    return ONECAT_ERR_INVALID_ARG;
  }
  NcclApi* api = nullptr;
  if (!ensure_nccl(&api)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  NcclUniqueId uid{};
  const int rc = api->get_unique_id(&uid);
  if (rc != 0) {
    set_comm_error("ncclGetUniqueId 失败");
    return ONECAT_ERR_COMM;
  }
  std::memcpy(out_id, uid.internal, 128);
  return ONECAT_OK;
}

onecat_status_t onecat_comm_create(OnecatSession sess, int32_t rank,
                                   int32_t world_size, int32_t local_rank,
                                   int32_t local_world_size,
                                   const uint8_t* unique_id,
                                   const char* ipc_shm_prefix,
                                   OnecatComm* out_comm) {
  (void)local_rank;
  (void)local_world_size;
  (void)ipc_shm_prefix;
  if (sess == nullptr || out_comm == nullptr || rank < 0 || world_size <= 0 ||
      rank >= world_size || world_size > kMaxRanks) {
    set_comm_error("comm_create: 参数非法");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (world_size > 1 && unique_id == nullptr) {
    set_comm_error("comm_create: world>1 需要 128 字节 NCCL unique_id");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat_session_device_id(sess);
  if (dev < 0) {
    set_comm_error("comm_create: session 设备号无效");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (world_size == 1) {
    OnecatSession sessions[1] = {sess};
    OnecatComm one = nullptr;
    const onecat_status_t st = onecat_comm_create_local_p2p(sessions, 1, &one);
    if (st != ONECAT_OK) {
      return st;
    }
    *out_comm = one;
    return ONECAT_OK;
  }
  NcclApi* api = nullptr;
  if (!ensure_nccl(&api)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  OnecatComm comm = new OnecatCommImpl();
  comm->rank = rank;
  comm->world = world_size;
  comm->device = dev;
  comm->nccl = true;
  cudaError_t err = cudaSetDevice(dev);
  if (err != cudaSuccess) {
    delete comm;
    return cuda_status(err, "cudaSetDevice(comm_create)");
  }
  NcclUniqueId uid{};
  std::memcpy(uid.internal, unique_id, 128);
  nccl_comm_t nccl_comm = nullptr;
  int rc = api->comm_init_rank(&nccl_comm, world_size, uid, rank);
  if (rc != 0 || nccl_comm == nullptr) {
    delete comm;
    set_comm_error("ncclCommInitRank 失败");
    return ONECAT_ERR_COMM;
  }
  comm->nccl_comm = nccl_comm;
  void* barrier_buf = nullptr;
  err = cudaMalloc(&barrier_buf, sizeof(uint32_t));
  if (err == cudaSuccess) {
    err = cudaMemset(barrier_buf, 0, sizeof(uint32_t));
  }
  if (err != cudaSuccess) {
    api->comm_destroy(nccl_comm);
    delete comm;
    return cuda_status(err, "NCCL barrier buffer alloc");
  }
  comm->nccl_barrier_buf = barrier_buf;
  *out_comm = comm;
  return ONECAT_OK;
}

onecat_status_t onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, size_t send_count,
                                       onecat_dtype_t dtype,
                                       OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  size_t elem_bytes = 0;
  if (!dtype_bytes(dtype, &elem_bytes) || send_buf == nullptr ||
      recv_buf == nullptr || send_count == 0) {
    set_comm_error("all_gather: 仅支持非空 FP16/FP32 缓冲");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (send_count > SIZE_MAX / elem_bytes ||
      send_count * elem_bytes > SIZE_MAX / static_cast<size_t>(comm->world)) {
    set_comm_error("all_gather: 字节数溢出");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    int nccl_dt = 0;
    if (!nccl_dtype(dtype, &nccl_dt)) {
      return ONECAT_ERR_INVALID_ARG;
    }
    cudaSetDevice(comm->device);
    int rc = api->all_gather(send_buf, recv_buf, send_count, nccl_dt,
                             comm->nccl_comm, cs);
    if (rc != 0) {
      set_comm_error("NCCL all_gather 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  {
    std::lock_guard<std::mutex> lock(group->mu);
    const int rank = comm->rank;
    if (group->pending_ag[rank].valid) {
      set_comm_error("all_gather: 同一 rank 在上一逻辑集合未齐前重复调用");
      return ONECAT_ERR_COMM;
    }
    PendingAllGather entry{};
    entry.valid = true;
    entry.send = send_buf;
    entry.recv = recv_buf;
    entry.stream = cs;
    entry.count = send_count;
    entry.elem_bytes = elem_bytes;
    group->pending_ag[rank] = entry;
    group->pending_ag_count += 1;
    if (group->pending_ag_count < group->world) {
      return ONECAT_OK;
    }
    for (int r = 0; r < group->world; ++r) {
      if (!group->pending_ag[r].valid ||
          group->pending_ag[r].count != group->pending_ag[0].count ||
          group->pending_ag[r].elem_bytes != group->pending_ag[0].elem_bytes) {
        set_comm_error("all_gather: 四 rank 调用未齐或元素数/dtype 不一致");
        for (int k = 0; k < group->world; ++k) {
          group->pending_ag[k].valid = false;
        }
        group->pending_ag_count = 0;
        return ONECAT_ERR_INVALID_ARG;
      }
    }
  }
  return flush_all_gather(group);
}

onecat_status_t onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                                 int32_t peer_rank, OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  if (buf == nullptr || nbytes == 0 || peer_rank < 0 || peer_rank >= comm->world ||
      peer_rank == comm->rank) {
    set_comm_error("recv: 参数非法（缓冲为空/长度 0/对端越界或自身）");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    cudaSetDevice(comm->device);
    const int rc = api->recv(buf, nbytes, kNcclUint8, peer_rank,
                             comm->nccl_comm, cs);
    if (rc != 0) {
      set_comm_error("NCCL recv 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  // LOCAL_P2P：投递接收缓冲到 host 侧 FIFO；随后同 group 的 send 会把
  // 对端拷贝与接收流等待排入流中（本驱动线程先 post 全部 recv 再 send）。
  std::lock_guard<std::mutex> lock(group->mu);
  const int dst = comm->rank;
  const int src = peer_rank;
  const int head = group->post_head[dst][src];
  const int tail = group->post_tail[dst][src];
  if (tail - head >= kPostRing) {
    set_comm_error("recv: 点对点投递队列满（对端 send 落后超过 64 次）");
    return ONECAT_ERR_COMM;
  }
  PostedRecv& slot = group->posted[dst][src][tail % kPostRing];
  slot.buf = buf;
  slot.nbytes = nbytes;
  slot.stream = stream;
  group->post_tail[dst][src] = tail + 1;
  return ONECAT_OK;
}

onecat_status_t onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                                 int32_t peer_rank, OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  if (buf == nullptr || nbytes == 0 || peer_rank < 0 || peer_rank >= comm->world ||
      peer_rank == comm->rank) {
    set_comm_error("send: 参数非法（缓冲为空/长度 0/对端越界或自身）");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    cudaSetDevice(comm->device);
    const int rc = api->send(buf, nbytes, kNcclUint8, peer_rank,
                             comm->nccl_comm, cs);
    if (rc != 0) {
      set_comm_error("NCCL send 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  PostedRecv recv{};
  cudaEvent_t ev = nullptr;
  {
    std::lock_guard<std::mutex> lock(group->mu);
    const int src = comm->rank;
    const int dst = peer_rank;
    const int head = group->post_head[dst][src];
    const int tail = group->post_tail[dst][src];
    if (tail <= head) {
      set_comm_error("send: 对端尚未投递匹配 recv（驱动须先 post recv 再 send）");
      return ONECAT_ERR_COMM;
    }
    recv = group->posted[dst][src][head % kPostRing];
    if (recv.buf == nullptr || recv.nbytes != nbytes) {
      set_comm_error("send: 与已投递 recv 的长度/缓冲不一致");
      return ONECAT_ERR_INVALID_ARG;
    }
    group->post_head[dst][src] = head + 1;
    ev = group->pair_events[src][dst];
  }
  cudaStream_t dst_cs = stream_cuda(recv.stream);
  if (dst_cs == nullptr || ev == nullptr) {
    set_comm_error("send: 接收流/事件无效");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaError_t err = cudaSetDevice(comm->device);
  if (err == cudaSuccess) {
    err = cudaMemcpyPeerAsync(recv.buf, group->devices[peer_rank], buf,
                              group->devices[comm->rank], nbytes, cs);
  }
  if (err == cudaSuccess) {
    err = cudaEventRecord(ev, cs);
  }
  if (err == cudaSuccess) {
    err = cudaSetDevice(group->devices[peer_rank]);
  }
  if (err == cudaSuccess) {
    err = cudaStreamWaitEvent(dst_cs, ev, 0);
  }
  if (err != cudaSuccess) {
    return cuda_status(err, "send(cudaMemcpyPeerAsync/event)");
  }
  return ONECAT_OK;
}

onecat_status_t onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                          void* recv_buf, void* self_dst,
                                          size_t nbytes, int32_t peer_rank,
                                          OnecatStream stream) {
  cudaStream_t cs = nullptr;
  onecat_status_t st = validate_comm_stream(comm, stream, &cs);
  if (st != ONECAT_OK) {
    return st;
  }
  if (send_buf == nullptr || recv_buf == nullptr || nbytes == 0 ||
      peer_rank < 0 || peer_rank >= comm->world || peer_rank == comm->rank) {
    set_comm_error("pair_exchange: 参数非法");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->nccl) {
    NcclApi* api = nullptr;
    if (!ensure_nccl(&api)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    cudaSetDevice(comm->device);
    int rc = api->group_start();
    if (rc == 0) {
      rc = api->send(send_buf, nbytes, kNcclUint8, peer_rank, comm->nccl_comm,
                     cs);
    }
    if (rc == 0) {
      rc = api->recv(recv_buf, nbytes, kNcclUint8, peer_rank, comm->nccl_comm,
                     cs);
    }
    int rc_end = api->group_end();
    if (self_dst != nullptr && rc == 0 && rc_end == 0) {
      cudaError_t err = cudaMemcpyAsync(self_dst, send_buf, nbytes,
                                        cudaMemcpyDeviceToDevice, cs);
      if (err != cudaSuccess) {
        return cuda_status(err, "pair_exchange self_dst copy");
      }
    }
    if (rc != 0 || rc_end != 0) {
      set_comm_error("NCCL pair_exchange 失败");
      return ONECAT_ERR_COMM;
    }
    return ONECAT_OK;
  }
  CommGroup* group = comm->group;
  if (group == nullptr) {
    return ONECAT_ERR_COMM;
  }
  unsigned long long seq_s = 0;
  unsigned long long seq_r = 0;
  {
    std::lock_guard<std::mutex> lock(group->mu);
    const int self = comm->rank;
    seq_s = ++group->x_send_seq[self][peer_rank];
    seq_r = ++group->x_recv_seq[self][peer_rank];
  }
  cudaError_t err = cudaSetDevice(comm->device);
  if (err != cudaSuccess) {
    return cuda_status(err, "cudaSetDevice(pair_exchange)");
  }
  if (self_dst != nullptr) {
    err = cudaMemcpyAsync(self_dst, send_buf, nbytes, cudaMemcpyDeviceToDevice,
                          cs);
    if (err != cudaSuccess) {
      return cuda_status(err, "pair_exchange self_dst copy");
    }
  }
  XArgs args{};
  args.local_ctrl = group->ctrls[comm->rank];
  args.peer_ctrl = group->ctrls[peer_rank];
  args.send_buf = send_buf;
  args.local_recv_buf = recv_buf;
  args.nbytes = nbytes;
  args.self_rank = comm->rank;
  args.peer_rank = peer_rank;
  args.slot_s = static_cast<int>(seq_s % kXSlotRing);
  args.slot_r = static_cast<int>(seq_r % kXSlotRing);
  args.seq_s = seq_s;
  args.seq_r = seq_r;
  pair_exchange_kernel<<<1, kThreads, 0, cs>>>(args);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return cuda_status(err, "pair_exchange kernel launch");
  }
  return ONECAT_OK;
}

}  // extern "C"
