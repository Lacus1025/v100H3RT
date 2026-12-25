// 补充内核（sm_70）：局部精确 attention partial、属主布局环形归并
// 本 rank 局部头打包。
//
// 功能与公式：
// - h3rt_sdpa_partial_fp16：本 rank 对自身 heads/4 个完整头做双向稠密
//   attention（静态段内全可见，无因果掩码），输出未归一统计：
//     m[t,h] = max_i s[t,i]
//     l[t,h] = Σ_i exp(s[t,i] − m)
//     o[t,h,d] = Σ_i exp(s[t,i] − m)·v[i,h,d]（FP16 存储）
//   其中 s = (q·k)/scale 逆（scale 作为乘数显式传入），全部统计 FP32，
//   仅数据读写 FP16。
// - h3rt_ring_kv_merge_fp16：环形交换 3 跳后每卡持 4 个 group 槽位
//   [m/l/o]；在线归并公式
//     M = max_j m_j,  L = Σ_j exp(m_j − M)·l_j,
//     õ = Σ_j exp(m_j − M)·o_j / L
//   在属主头布局下，全局头 h 只属于 group g=h/hpr：slot g 的
//   m/l/o 是该头的真实统计，其它 group 槽位装的是别的头（对该头应为
//   l=0，但槽位内存里是别的头，不能跨 group 混读）。因此每个头只读
//   slot g 的 row(t, local)，输出 õ = o/l（l=0 输出 0），与主机参考
//   ring_online_merge 的 owner-only 语义一致。
// - h3rt_ring_kv_pack_local_fp16：将全头输出 [T,H,D] 中本 rank 属主头
//   行段打包为连续 [T,hpr,D] 供列并行 out_proj 消费。
//
// 约束：仅 sm_70；仅 FP16 数据/存储、FP32 内部统计与累加；无 CPU 计算
// 回退。缓冲由调用方持有，只在传入 stream 上入队。不检查/终止/驱逐其他
// 用户 GPU 进程。

#include "onecat_comm.h"

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxDim = 256;
constexpr int kMaxDimsPerLane = kMaxDim / 32;

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return __shfl_sync(0xffffffffu, v, 0);
}

__global__ void __launch_bounds__(kThreads) sdpa_partial_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, float* __restrict__ m_out,
    float* __restrict__ l_out, __half* __restrict__ o_out, int tokens,
    int heads, int head_dim, float scale) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= tokens * heads) {
    return;
  }
  const int t = row / heads;
  const int h = row % heads;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
  const __half* q_row = q + q_off;

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][kMaxDim];

  float m = -INFINITY;
  float l = 0.0f;
  float o_acc[kMaxDimsPerLane];
  for (int j = 0; j < kMaxDimsPerLane; ++j) {
    o_acc[j] = 0.0f;
  }
  for (int i = warp; i < tokens; i += kWarps) {
    const size_t k_off = (static_cast<size_t>(i) * heads + h) * head_dim;
    const __half* k_row = k + k_off;
    const __half* v_row = v + k_off;
    float dot = 0.0f;
    int j = 0;
    for (int d = lane; d < head_dim; d += 32, ++j) {
      dot += __half2float(q_row[d]) * __half2float(k_row[d]);
    }
    dot = warp_sum(dot);
    const float score = dot * scale;
    if (score > m) {
      const float rescale = (m == -INFINITY) ? 0.0f : expf(m - score);
      l = l * rescale + 1.0f;
      j = 0;
      for (int d = lane; d < head_dim; d += 32, ++j) {
        o_acc[j] = o_acc[j] * rescale + __half2float(v_row[d]);
      }
      m = score;
    } else {
      const float w = expf(score - m);
      l += w;
      j = 0;
      for (int d = lane; d < head_dim; d += 32, ++j) {
        o_acc[j] += w * __half2float(v_row[d]);
      }
    }
  }
  if (lane == 0) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
  {
    int j = 0;
    for (int d = lane; d < head_dim; d += 32, ++j) {
      s_o[warp][d] = o_acc[j];
    }
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  float big_m = -INFINITY;
  for (int w = 0; w < kWarps; ++w) {
    if (s_l[w] > 0.0f && s_m[w] > big_m) {
      big_m = s_m[w];
    }
  }
  if (big_m == -INFINITY) {
    big_m = 0.0f;
  }
  float big_l = 0.0f;
  float rw[kWarps];
  for (int w = 0; w < kWarps; ++w) {
    rw[w] = s_l[w] > 0.0f ? expf(s_m[w] - big_m) : 0.0f;
    big_l += rw[w] * s_l[w];
  }
  if (lane == 0) {
    m_out[row] = big_m;
    l_out[row] = big_l;
  }
  for (int d = lane; d < head_dim; d += 32) {
    float num = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      num += rw[w] * s_o[w][d];
    }
    o_out[static_cast<size_t>(row) * head_dim + d] = __float2half_rn(num);
  }
}

__global__ void __launch_bounds__(kThreads) ring_kv_merge_kernel(
    const float* __restrict__ l_slots, const __half* __restrict__ o_slots,
    __half* __restrict__ out, int tokens, int heads, int head_dim,
    int heads_per_rank, size_t total) {
  for (size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * kThreads) {
    const int d = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t rem = idx / static_cast<size_t>(head_dim);
    const int h = static_cast<int>(rem % static_cast<size_t>(heads));
    const int t = static_cast<int>(rem / static_cast<size_t>(heads));
    const int group = h / heads_per_rank;
    const int local = h % heads_per_rank;
    const size_t row = (static_cast<size_t>(group) * tokens + t) *
                           static_cast<size_t>(heads_per_rank) +
                       local;
    const float l = l_slots[row];
    float value = 0.0f;
    if (l > 0.0f) {
      const __half o = o_slots[row * static_cast<size_t>(head_dim) + d];
      value = __half2float(o) / l;
    }
    out[idx] = __float2half_rn(value);
  }
}

__global__ void __launch_bounds__(kThreads) pack_local_kernel(
    const __half* __restrict__ full, __half* __restrict__ local_out,
    int tokens, int heads, int head_dim, int heads_per_rank, int rank,
    size_t total) {
  for (size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * kThreads) {
    const int d = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t rem = idx / static_cast<size_t>(head_dim);
    const int lh = static_cast<int>(rem % static_cast<size_t>(heads_per_rank));
    const int t = static_cast<int>(rem / static_cast<size_t>(heads_per_rank));
    const int gh = rank * heads_per_rank + lh;
    local_out[idx] =
        full[(static_cast<size_t>(t) * heads + gh) * head_dim + d];
  }
}

inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline int grid_for(size_t total, int max_blocks = 65535) {
  const size_t blocks = (total + kThreads - 1) / kThreads;
  return static_cast<int>(blocks == 0 ? 1 : (blocks > static_cast<size_t>(max_blocks) ? static_cast<size_t>(max_blocks) : blocks));
}

}  // namespace

extern "C" h3rt_status_t h3rt_sdpa_partial_fp16(
    const void* q, const void* k, const void* v, void* m_out, void* l_out,
    void* o_out, int32_t tokens, int32_t heads, int32_t head_dim, float scale,
    void* stream) {
  if (q == nullptr || k == nullptr || v == nullptr || m_out == nullptr ||
      l_out == nullptr || o_out == nullptr || stream == nullptr || tokens <= 0 ||
      heads <= 0 || head_dim <= 0 || head_dim > kMaxDim || !(scale > 0.0f) ||
      !std::isfinite(scale) || !aligned16(q) || !aligned16(k) ||
      !aligned16(v) || !aligned16(m_out) || !aligned16(l_out) ||
      !aligned16(o_out)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int64_t rows = static_cast<int64_t>(tokens) * heads;
  if (rows <= 0 || rows > 2147483647LL) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  sdpa_partial_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, cs>>>(
      reinterpret_cast<const __half*>(q), reinterpret_cast<const __half*>(k),
      reinterpret_cast<const __half*>(v), reinterpret_cast<float*>(m_out),
      reinterpret_cast<float*>(l_out), reinterpret_cast<__half*>(o_out), tokens,
      heads, head_dim, scale);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_ring_kv_merge_fp16(
    const void* m_slots, const void* l_slots, const void* o_slots, void* out,
    int32_t tokens, int32_t heads, int32_t head_dim, int32_t heads_per_rank,
    void* stream) {
  if (m_slots == nullptr || l_slots == nullptr || o_slots == nullptr ||
      out == nullptr || stream == nullptr || tokens <= 0 || heads <= 0 ||
      head_dim <= 0 || heads_per_rank <= 0 ||
      heads != heads_per_rank * 4 || !aligned16(l_slots) ||
      !aligned16(o_slots) || !aligned16(out)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const size_t total = static_cast<size_t>(tokens) * heads * head_dim;
  if (total == 0 || total > static_cast<size_t>(INT64_MAX)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  ring_kv_merge_kernel<<<grid_for(total), kThreads, 0, cs>>>(
      reinterpret_cast<const float*>(l_slots),
      reinterpret_cast<const __half*>(o_slots), reinterpret_cast<__half*>(out),
      tokens, heads, head_dim, heads_per_rank, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_ring_kv_pack_local_fp16(
    const void* merged_full, void* local_out, int32_t tokens, int32_t heads,
    int32_t head_dim, int32_t heads_per_rank, int32_t rank, void* stream) {
  if (merged_full == nullptr || local_out == nullptr || stream == nullptr ||
      tokens <= 0 || heads <= 0 || head_dim <= 0 || heads_per_rank <= 0 ||
      heads != heads_per_rank * 4 || rank < 0 || rank >= 4 ||
      !aligned16(merged_full) || !aligned16(local_out)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const size_t total =
      static_cast<size_t>(tokens) * heads_per_rank * head_dim;
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  pack_local_kernel<<<grid_for(total), kThreads, 0, cs>>>(
      reinterpret_cast<const __half*>(merged_full),
      reinterpret_cast<__half*>(local_out), tokens, heads, head_dim,
      heads_per_rank, rank, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
