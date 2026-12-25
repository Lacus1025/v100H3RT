// 项目内自包含四卡通信与 CUDA Graph 缓存 C ABI（sm_70）。
//
// 本文件与 src/runtime/ffi.rs 的 bindings/c 以及 src/runtime/comm.rs、
// src/runtime/graph.rs 的真实调用点逐项对齐；不连接 v100，不引用任何
// 服务器绝对路径或外部 lib1cat_sm70.so。
//
// 依赖边界：
// - 会话/流/显存/GeoMM/锁页由项目内 native/onecat（ops 侧）提供；本模块
//   只调用 onecat_session_device_id 与流句柄桥接函数
//   onecat_stream_cuda_stream（后者在 onecat_nvlink.cu 中提供弱默认实现，
//   ops 若导出强符号则自动覆盖）。
// - 系统级 CUDA runtime 为唯一编译期依赖；NCCL 通过运行期 dlopen
//   (libnccl.so.2) 解析，构建期不强制链接。
//
// 线程约定：所有通信与 Graph API 由单一驱动线程按 rank 顺序提交（与
// engine 的锁步驱动一致）；内部只用互斥锁保护主机侧描述符队列，不在设备
// 上引入额外全设备同步。不检查/终止/驱逐其他用户的 GPU 进程。

#ifndef H3RT_ONECAT_COMM_H
#define H3RT_ONECAT_COMM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- 状态码（与 ffi.rs OnecatStatus 逐值一致）---
typedef int onecat_status_t;

#define ONECAT_OK 0
#define ONECAT_ERR_INVALID_ARG 1
#define ONECAT_ERR_CUDA 2
#define ONECAT_ERR_OOM 3
#define ONECAT_ERR_UNSUPPORTED 4
#define ONECAT_ERR_COMM 5
#define ONECAT_ERR_IO 6
#define ONECAT_ERR_CHECKSUM 7
#define ONECAT_ERR_ABORTED 8
#define ONECAT_ERR_FALLBACK_FORBIDDEN 9
#define ONECAT_ERR_INTERNAL 10

// --- 数据类型（与 ffi.rs OnecatDtype 逐值一致）---
typedef int onecat_dtype_t;

#define ONECAT_DTYPE_FP16 0
#define ONECAT_DTYPE_BF16 1
#define ONECAT_DTYPE_FP32 2
#define ONECAT_DTYPE_FP8_E4M3 3
#define ONECAT_DTYPE_FP8_E5M2 4
#define ONECAT_DTYPE_INT8 5
#define ONECAT_DTYPE_UINT8 6
#define ONECAT_DTYPE_INT32 7
#define ONECAT_DTYPE_INT64 8
#define ONECAT_DTYPE_NVFP4_E2M1 9
#define ONECAT_DTYPE_MXFP4_E2M1 10
#define ONECAT_DTYPE_INT4_AWQ 11
#define ONECAT_DTYPE_INT4_GPTQ 12
#define ONECAT_DTYPE_W8A16 13
#define ONECAT_DTYPE_GGUF_RAW 14

// --- 不透明句柄（与 ffi.rs 的 *mut *Impl 对应）---
typedef struct OnecatSessionImpl OnecatSessionImpl;
typedef OnecatSessionImpl* OnecatSession;
typedef struct OnecatStreamImpl OnecatStreamImpl;
typedef OnecatStreamImpl* OnecatStream;
typedef struct OnecatCommImpl OnecatCommImpl;
typedef OnecatCommImpl* OnecatComm;
typedef struct OnecatGraphCacheImpl OnecatGraphCacheImpl;
typedef OnecatGraphCacheImpl* OnecatGraphCache;

// --- 1CatRT comm.h 子集（ffi.rs 声明逐项对应）---
onecat_status_t onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                             int32_t world_size,
                                             OnecatComm* out_comms);
void onecat_comm_destroy(OnecatComm comm);
int32_t onecat_comm_rank(OnecatComm comm);
int32_t onecat_comm_world_size(OnecatComm comm);
onecat_status_t onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, size_t count,
                                       onecat_dtype_t dtype,
                                       OnecatStream stream);
onecat_status_t onecat_comm_barrier(OnecatComm comm, OnecatStream stream);

onecat_status_t onecat_comm_get_nccl_unique_id(uint8_t* out_id);
onecat_status_t onecat_comm_create(OnecatSession sess, int32_t rank,
                                   int32_t world_size, int32_t local_rank,
                                   int32_t local_world_size,
                                   const uint8_t* unique_id,
                                   const char* ipc_shm_prefix,
                                   OnecatComm* out_comm);
onecat_status_t onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, size_t send_count,
                                       onecat_dtype_t dtype,
                                       OnecatStream stream);
onecat_status_t onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                                 int32_t peer_rank, OnecatStream stream);
onecat_status_t onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                                 int32_t peer_rank, OnecatStream stream);
onecat_status_t onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                          void* recv_buf, void* self_dst,
                                          size_t nbytes, int32_t peer_rank,
                                          OnecatStream stream);

// 本项目新增：NVLink/P2P 能力查询（无外部 1CatRT 同名依赖）。
// V100 上须为不同设备且双向支持 peer 访问与原生原子，与 LOCAL_P2P 建组一致。
bool onecat_comm_has_nvlink_p2p(OnecatSession sess_a, OnecatSession sess_b);

// 通信模块最近一次错误文本（线程局部；供诊断，不替代 onecat_last_error）。
const char* onecat_comm_last_error(void);

// --- 固定桶 CUDA Graph 缓存（runtime.h 子集）---
onecat_status_t onecat_graph_cache_create(OnecatSession sess,
                                          OnecatGraphCache* out_cache);
void onecat_graph_cache_destroy(OnecatGraphCache cache);
onecat_status_t onecat_graph_begin_capture(OnecatGraphCache cache,
                                           OnecatStream stream);
onecat_status_t onecat_graph_end_capture(OnecatGraphCache cache,
                                         uint64_t bucket_key,
                                         OnecatStream stream);
bool onecat_graph_has(OnecatGraphCache cache, uint64_t bucket_key);
onecat_status_t onecat_graph_launch(OnecatGraphCache cache,
                                    uint64_t bucket_key, OnecatStream stream);
uint32_t onecat_graph_count(OnecatGraphCache cache);

// --- 补充内核（本模块新增，sm_70，FP16 数据路径 / FP32 统计）---
typedef int h3rt_status_t;

#define H3RT_OK 0
#define H3RT_ERR_INVALID_ARG 1
#define H3RT_ERR_CUDA 2
#define H3RT_ERR_OOM 3
#define H3RT_ERR_UNSUPPORTED 4
#define H3RT_ERR_INTERNAL 10

// 本 rank 局部 heads 的精确双向 attention partial。
// 形状/布局（行主序，设备端）：
//   q,k,v : [tokens, heads, head_dim] FP16；
//   m_out : [tokens, heads] FP32（每行最大 logits）；
//   l_out : [tokens, heads] FP32（Σ exp(s − m)）；
//   o_out : [tokens, heads, head_dim] FP16（Σ exp(s − m)·v，未归一）。
// scale 为 logits 缩放（通常 1/√head_dim）；stream 为 cudaStream_t。
// heads 是**本卡**头数（全局 heads/4），head_dim 支持 1..256。
h3rt_status_t h3rt_sdpa_partial_fp16(const void* q, const void* k,
                                     const void* v, void* m_out, void* l_out,
                                     void* o_out, int32_t tokens, int32_t heads,
                                     int32_t head_dim, float scale,
                                     void* stream);

// 归并（属主布局）。
// 布局：m_slots/l_slots 为 [4 groups, tokens, heads_per_rank] FP32；
//       o_slots 为 [4 groups, tokens, heads_per_rank, head_dim] FP16；
//       out 为 [tokens, 4*heads_per_rank, head_dim] FP16（全局头序）。
// 对全局头 h：g = h / hpr，local = h % hpr；只读取 group g 的槽位。
// 这与 comm.rs 的 ring_online_merge 在属主布局（非属主组 l=0）下等价：
// 非属主槽位装的是别的头，不能把不同头的 m/l/o 混入同一头。
h3rt_status_t h3rt_ring_kv_merge_fp16(const void* m_slots, const void* l_slots,
                                      const void* o_slots, void* out,
                                      int32_t tokens, int32_t heads,
                                      int32_t head_dim, int32_t heads_per_rank,
                                      void* stream);

// 归并全头输出 [tokens, heads, head_dim] → 本 rank 属主头局部连续缓冲
// [tokens, heads_per_rank, head_dim]（供列并行 out_proj 消费）。
h3rt_status_t h3rt_ring_kv_pack_local_fp16(const void* merged_full,
                                           void* local_out, int32_t tokens,
                                           int32_t heads, int32_t head_dim,
                                           int32_t heads_per_rank,
                                           int32_t rank, void* stream);

#ifdef __cplusplus
}
#endif

#endif  // H3RT_ONECAT_COMM_H
