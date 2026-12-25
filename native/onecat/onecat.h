// 项目内自包含 1CatRT 最小运行时 C ABI（sm_70）。
//
// 本头是 src/runtime/ffi.rs 的 `bindings` / `c` 模块在项目内的 C 侧对应物：
// 类型布局与字段序逐字段对齐 ffi.rs（repr(C)），只保留本项目实际引用的
// 符号最小子集。不连接 v100、不复制整棵 1CatRT 依赖树；系统级依赖仅
// CUDA runtime / cuBLAS（编译期链接）与 NCCL（运行期 dlopen，可缺省）。
//
// 约定：
// - 所有张量行主序、FP16（除注释标明 FP32/i32）；stream 为 cudaStream_t
//   （非空、不得为默认流）；返回 onecat_status_t（数值与 ffi.rs
//   OnecatStatus 逐值一致）。
// - 会话/流/事件/通信端点/图缓存均为不透明句柄（指针），由创建函数返回，
//   生命周期归调用方（释放顺序：事件 -> 显存 -> 池 -> 自建流 -> 会话）。
// - 本库不检查、不终止、不驱逐其他用户 GPU 进程；设备由调用方经
//   CUDA_VISIBLE_DEVICES 显式选择。

#ifndef ONECAT_H
#define ONECAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- 状态码（数值与 ffi.rs OnecatStatus 逐值一致） ---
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

// --- 数据类型（数值与 ffi.rs OnecatDtype 逐值一致） ---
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

// --- 不透明句柄（与 ffi.rs 的 *mut *Impl 对应） ---
typedef struct OnecatSessionImpl OnecatSessionImpl;
typedef OnecatSessionImpl* OnecatSession;

typedef struct OnecatStreamImpl OnecatStreamImpl;
typedef OnecatStreamImpl* OnecatStream;

typedef struct OnecatEventImpl OnecatEventImpl;
typedef OnecatEventImpl* OnecatEvent;

typedef struct OnecatCommImpl OnecatCommImpl;
typedef OnecatCommImpl* OnecatComm;

typedef struct OnecatGraphCacheImpl OnecatGraphCacheImpl;
typedef OnecatGraphCacheImpl* OnecatGraphCache;

// --- FP16 GEMM 描述符（字段序与 ffi.rs OnecatGemmFp16Desc 一致） ---
// 行主序语义：C[M,N] = A[M,K]·B[N,K]ᵀ，FP32 累加（accumulate_fp32 真），
// bias 在 GEMM 之后按列广播相加；k == 0 时只做 c = beta·c + alpha·bias。
typedef struct {
  const void* a;
  const void* b;
  const void* bias;
  void* c;
  int32_t m;
  int32_t n;
  int32_t k;
  float alpha;
  float beta;
  bool out_fp32;
  bool accumulate_fp32;
} OnecatGemmFp16Desc;

// --- RMSNorm 描述符（字段序与 ffi.rs OnecatRmsNormDesc 一致） ---
// 标准路径（gemma_style 假）：y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/H + eps)
// ·weight[d]，统计量 FP32；本项目只用 input/weight/output/num_tokens/
// hidden_size/eps 六字段，其余置空。
typedef struct {
  const void* input;
  void* hidden_inout;
  void* residual_inout;
  const void* gate_z;
  const void* weight;
  void* output;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t hidden_size;
  float eps;
  bool gemma_style;
} OnecatRmsNormDesc;

// --- 变长 SDPA 描述符（字段序与 ffi.rs OnecatVisionSdpaDesc 一致） ---
// q/k/v/output 均为 [total_tokens, num_heads, head_dim] FP16；cu_seqlens
// 为设备端 i32 数组（num_images + 1 个边界，含首尾）；四数据指针均 16 字节
// 对齐时走 D=128 快路径。softmax_scale <= 0 时库默认 1/√head_dim。
typedef struct {
  const void* q;
  const void* k;
  const void* v;
  const int32_t* cu_seqlens;
  void* output;
  int32_t total_tokens;
  int32_t num_images;
  int32_t num_heads;
  int32_t head_dim;
  float softmax_scale;
} OnecatVisionSdpaDesc;

// === 元信息 ===
uint32_t onecat_abi_version(void);
const char* onecat_last_error(void);

// === runtime：设备 / 会话 / 流 / 事件 ===
onecat_status_t onecat_device_count(int32_t* out_count);
onecat_status_t onecat_session_create(int32_t device_id,
                                      OnecatSession* out_sess);
void onecat_session_destroy(OnecatSession sess);
int32_t onecat_session_device_id(OnecatSession sess);
OnecatStream onecat_session_compute_stream(OnecatSession sess);
OnecatStream onecat_session_copy_stream(OnecatSession sess);
OnecatStream onecat_session_comm_stream(OnecatSession sess);
onecat_status_t onecat_session_bind_thread(OnecatSession sess);
onecat_status_t onecat_stream_create(OnecatSession sess, int32_t high_priority,
                                     OnecatStream* out_stream);
void onecat_stream_destroy(OnecatStream stream);
onecat_status_t onecat_stream_sync(OnecatStream stream);
onecat_status_t onecat_event_create(OnecatSession sess, bool enable_timing,
                                    OnecatEvent* out_event);
void onecat_event_destroy(OnecatEvent event);
onecat_status_t onecat_event_record(OnecatEvent event, OnecatStream stream);
onecat_status_t onecat_stream_wait_event(OnecatStream stream, OnecatEvent event);
onecat_status_t onecat_event_sync(OnecatEvent event);
onecat_status_t onecat_event_query(OnecatEvent event, bool* out_ready);
onecat_status_t onecat_event_elapsed_us(OnecatEvent start, OnecatEvent end,
                                        float* out_us);

// === runtime：显存 / 锁页 / 拷贝 ===
onecat_status_t onecat_vram_alloc(OnecatSession sess, size_t nbytes,
                                  void** out_ptr);
void onecat_vram_free(OnecatSession sess, void* ptr);
onecat_status_t onecat_pinned_alloc(void** out_ptr, size_t bytes);
void onecat_pinned_free(void* ptr);
onecat_status_t onecat_memcpy_h2d_async(void* dst_dev, const void* src_host,
                                        size_t nbytes, OnecatStream stream);
onecat_status_t onecat_memcpy_d2h_async(void* dst_host, const void* src_dev,
                                        size_t nbytes, OnecatStream stream);
onecat_status_t onecat_memcpy_d2d_async(void* dst_dev, const void* src_dev,
                                        size_t nbytes, OnecatStream stream);
onecat_status_t onecat_memset_async(void* dst_dev, int32_t value, size_t nbytes,
                                    OnecatStream stream);

// === comm：LOCAL_P2P 与 NCCL 后端 ===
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

// === 固定桶 CUDA Graph 缓存 ===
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

// === ops ===
// 同步：主机 packed = groups×256 个 I8 后接每组一个 F32；设备 scratch 比 packed 多 4 字节。
onecat_status_t onecat_convrot_i8(OnecatSession, OnecatStream, void*, void*, const uint8_t*, int);
// 同步：设备 W[N,K] += gain * B[N,r] A[r,K]，A/B 为主机 FP16，scratch 至少 16+2r(N+K) 字节。
onecat_status_t onecat_lora_merge(OnecatSession, OnecatStream, void*, void*, const uint16_t*, const uint16_t*, int, int, int, float);
onecat_status_t onecat_gemm_fp16(OnecatSession sess,
                                 const OnecatGemmFp16Desc* desc,
                                 OnecatStream stream);
onecat_status_t onecat_rms_norm_fp16(const OnecatRmsNormDesc* desc,
                                     OnecatStream stream);
onecat_status_t onecat_silu_and_mul_fp16(const void* gate_up, void* output,
                                         int32_t num_tokens,
                                         int32_t intermediate_size, float limit,
                                         OnecatStream stream);
// H3 内部残差表示：写回 FP16 前缩放，不截断。
onecat_status_t h3rt_scale_fp16(void* data, long long count, float scale, OnecatStream stream);
onecat_status_t h3rt_swiglu_scaled_fp16(const void* gate_up, void* output, int32_t rows,
                                        int32_t width, float scale, OnecatStream stream);
onecat_status_t onecat_add_fp16(const void* a, const void* b, void* output,
                                long long numel, OnecatStream stream);
onecat_status_t onecat_vision_varlen_sdpa_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_H
