// 补充内核（sm_70）：QKV 拆分 + Q/K 按头 RMSNorm + 三维 RoPE。
//
// 功能：h3rt_qkv_split_qk_rope_fp16
//   输入 qkv [tokens, 3·heads·head_dim] FP16 行主序：每 token 前段 Q、中段 K、
//   后段 V（行跨度 3·heads·head_dim，拆段必须逐 token 处理，不能只移动三个
//   基址）。输出：
//     1. 连续 q/k/v [tokens, heads, head_dim] FP16（V 原样拷贝）；
//     2. Q/K 每头 RMSNorm（每头 FP32 统计、ε、权重 q_norm/k_norm
//        [head_dim] FP16）：n[d] = x[d]·rsqrt(Σ_d x[d]²/D + ε)·w[d]；
//     3. 对 Q/K 前缀 2·rope_half 维按对 (i, i+rope_half)（i < rope_half）
//        旋转，角度 angles[t, i]（FP32，[tokens, rope_half] 行主序，
//        轴主序：3 坐标 × 频率数）：
//        new[i] = old[i]·cos − old[i+rope_half]·sin
//        new[i+rope_half] = old[i]·sin + old[i+rope_half]·cos
//        （符号约定与 src/dit/model.rs 的 apply_rope 一致：
//        (sin, cos) = angle.sin_cos()）
//   Q/K 尾维 [2·rope_half, head_dim) 与 V 全部原样。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器。
//   - 形状/布局/单位/所有权：qkv 为 [tokens, 3·heads·head_dim] FP16，
//     q/k/v 为 [tokens, heads, head_dim] FP16，q_norm/k_norm 为 [head_dim]
//     FP16，angles 为 [tokens, rope_half] FP32；tokens/heads/head_dim/
//     rope_half 为元素数，ε 为 RMS 统计偏置；缓冲由调用方持有，本文件
//     只在传入 stream 上入队。
//   - 调用方保证：2·rope_half ≤ head_dim、rope_half = 3×频率数、数据指针
//     16 字节对齐、stream 非空且非默认流；本文件做防御性校验（含对齐与
//     前缀/倍数检查），失败返回 H3RT_ERR_INVALID_ARG；CUDA 错误返回
//     H3RT_ERR_CUDA。
//   - 每个 (token, head) 一个 block；head_dim 为 8 的倍数时 RMSNorm 与
//     V 拷贝走 uint4（8×FP16）快路径，RoPE 恒为标量路径（前缀 ≤ head_dim）。
//   - 不检查、不终止、不驱逐其他用户 GPU 进程；调用方显式传
//     CUDA_VISIBLE_DEVICES。

#include "h3rt.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;  // 每 block 线程数（8 warp）

/// uint4（8×FP16）转 FP32 求平方和。
__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
  float s = f0.x * f0.x + f0.y * f0.y;
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  s = fmaf(f3.y, f3.y, s);
  return s;
}

/// warp 内求和（shfl_down 归约，值留在 lane 0）。
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

/// 块内 FP32 求和；结果全块可见，末尾同步，可连续调用。
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    v = (lane < warps) ? smem[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

/// 按头 RMSNorm 的元素运算（FP32）：x·inv_rms·w。
__device__ __forceinline__ uint4 rms_u4(uint4 xv, uint4 wv, float inv_rms) {
  auto proc = [inv_rms](uint32_t xb, uint32_t wb) -> uint32_t {
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
    const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
    const half2 o = __floats2half2_rn(xf.x * inv_rms * wf.x,
                                      xf.y * inv_rms * wf.y);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc(xv.x, wv.x), proc(xv.y, wv.y), proc(xv.z, wv.z),
                    proc(xv.w, wv.w));
}

/// 拆 Q/K/V + Q/K 按头 RMSNorm + RoPE：一个 block 处理一个 (token, head)。
template <bool Vec8>
__global__ void __launch_bounds__(kThreads) qkv_split_qk_rope_kernel(
    const half* __restrict__ qkv, const half* __restrict__ q_norm,
    const half* __restrict__ k_norm, const float* __restrict__ angles,
    half* __restrict__ q, half* __restrict__ k, half* __restrict__ v,
    int heads, int head_dim, int rope_half, float eps) {
  const int idx = blockIdx.x;
  const int h = idx % heads;
  const int t = idx / heads;
  __shared__ float smem[kThreads / 32];

  const size_t inner = static_cast<size_t>(heads) * head_dim;
  const size_t qkv_base = static_cast<size_t>(t) * 3u * inner;
  const size_t dst_base =
      static_cast<size_t>(t) * inner + static_cast<size_t>(h) * head_dim;
  const half* q_src = qkv + qkv_base + static_cast<size_t>(h) * head_dim;
  const half* k_src = qkv + qkv_base + inner + static_cast<size_t>(h) * head_dim;
  const half* v_src =
      qkv + qkv_base + 2u * inner + static_cast<size_t>(h) * head_dim;
  half* q_dst = q + dst_base;
  half* k_dst = k + dst_base;
  half* v_dst = v + dst_base;

  // Q/K 各自头的平方和（FP32 累加），一次扫描同时统计。
  float sum_sq_q = 0.0f;
  float sum_sq_k = 0.0f;
  if constexpr (Vec8) {
    const int vec_d = head_dim >> 3;
    const uint4* q_v = reinterpret_cast<const uint4*>(q_src);
    const uint4* k_v = reinterpret_cast<const uint4*>(k_src);
    for (int i = threadIdx.x; i < vec_d; i += kThreads) {
      sum_sq_q += sum_sq_u4(q_v[i]);
      sum_sq_k += sum_sq_u4(k_v[i]);
    }
  } else {
    for (int i = threadIdx.x; i < head_dim; i += kThreads) {
      const float qv = __half2float(q_src[i]);
      const float kv = __half2float(k_src[i]);
      sum_sq_q = fmaf(qv, qv, sum_sq_q);
      sum_sq_k = fmaf(kv, kv, sum_sq_k);
    }
  }
  sum_sq_q = block_reduce_sum(sum_sq_q, smem);
  __syncthreads();  // 所有 warp 读完 Q 的结果，才能复用 smem 做 K 归约。
  sum_sq_k = block_reduce_sum(sum_sq_k, smem);
  const float inv_q = rsqrtf(sum_sq_q / static_cast<float>(head_dim) + eps);
  const float inv_k = rsqrtf(sum_sq_k / static_cast<float>(head_dim) + eps);

  // Q/K RMSNorm 写 q/k，V 原样拷贝。
  if constexpr (Vec8) {
    const int vec_d = head_dim >> 3;
    const uint4* qn_v = reinterpret_cast<const uint4*>(q_norm);
    const uint4* kn_v = reinterpret_cast<const uint4*>(k_norm);
    const uint4* q_v = reinterpret_cast<const uint4*>(q_src);
    const uint4* k_v = reinterpret_cast<const uint4*>(k_src);
    const uint4* v_v = reinterpret_cast<const uint4*>(v_src);
    uint4* qo_v = reinterpret_cast<uint4*>(q_dst);
    uint4* ko_v = reinterpret_cast<uint4*>(k_dst);
    uint4* vo_v = reinterpret_cast<uint4*>(v_dst);
    for (int i = threadIdx.x; i < vec_d; i += kThreads) {
      qo_v[i] = rms_u4(q_v[i], __ldg(qn_v + i), inv_q);
      ko_v[i] = rms_u4(k_v[i], __ldg(kn_v + i), inv_k);
      vo_v[i] = v_v[i];
    }
  } else {
    for (int i = threadIdx.x; i < head_dim; i += kThreads) {
      q_dst[i] =
          __float2half_rn(__half2float(q_src[i]) * inv_q *
                          __half2float(__ldg(q_norm + i)));
      k_dst[i] =
          __float2half_rn(__half2float(k_src[i]) * inv_k *
                          __half2float(__ldg(k_norm + i)));
      v_dst[i] = v_src[i];
    }
  }

  // RoPE：前缀 2·rope_half 维按对 (i, i+rope_half) 旋转，Q/K 各一次。
  // q_dst/k_dst 由本 block 刚写出，先同步再读。
  __syncthreads();
  const float* a_row = angles + static_cast<size_t>(t) * rope_half;
  for (int i = threadIdx.x; i < rope_half; i += kThreads) {
    float c, s;
    sincosf(a_row[i], &s, &c);
    const float q0 = __half2float(q_dst[i]);
    const float q1 = __half2float(q_dst[i + rope_half]);
    q_dst[i] = __float2half_rn(q0 * c - q1 * s);
    q_dst[i + rope_half] = __float2half_rn(q0 * s + q1 * c);
    const float k0 = __half2float(k_dst[i]);
    const float k1 = __half2float(k_dst[i + rope_half]);
    k_dst[i] = __float2half_rn(k0 * c - k1 * s);
    k_dst[i + rope_half] = __float2half_rn(k0 * s + k1 * c);
  }
}

// H3 DiT 真实形状特化：D=128、rope_half=48。一个 block 4 warp，每 warp
// 处理一个 (token, head)。只让 lane<16 各搬一个 uint4，FP32 平方和沿与原
// 内核相同的 lane0..15 归约顺序；归一化结果先写 shared FP16，再按原
// split-half 顺序旋转并写回，保持与通用内核逐位一致的舍入边界。
__global__ void __launch_bounds__(128) qkv_split_qk_rope_d128_kernel(
    const half* __restrict__ qkv, const half* __restrict__ q_norm,
    const half* __restrict__ k_norm, const float* __restrict__ angles,
    half* __restrict__ q_out, half* __restrict__ k_out,
    half* __restrict__ v_out, int heads, int tokens, float eps) {
  constexpr int D = 128;
  constexpr int RH = 48;
  __shared__ __align__(16) half nq[4][D];
  __shared__ __align__(16) half nk[4][D];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // CUDA gridDim.y 上限为 65535，而长片 token 可超过（720p/10s 五图
  // 序列 77734）；token 放 x 轴，head 组（≤4）放 y 轴。
  const int head = blockIdx.y * 4 + warp;
  const int token = blockIdx.x;
  if (head >= heads || token >= tokens) return;
  const size_t inner = static_cast<size_t>(heads) * D;
  const size_t qkv_base = static_cast<size_t>(token) * 3u * inner;
  const size_t off = static_cast<size_t>(head) * D;
  const half* q_src = qkv + qkv_base + off;
  const half* k_src = qkv + qkv_base + inner + off;
  const half* v_src = qkv + qkv_base + 2u * inner + off;
  const size_t dst_off = static_cast<size_t>(token) * inner + off;
  half* q_dst = q_out + dst_off;
  half* k_dst = k_out + dst_off;
  half* v_dst = v_out + dst_off;
  float sq_q = 0.0f, sq_k = 0.0f;
  uint4 qv{}, kv{};
  if (lane < D / 8) {
    qv = reinterpret_cast<const uint4*>(q_src)[lane];
    kv = reinterpret_cast<const uint4*>(k_src)[lane];
    sq_q = sum_sq_u4(qv);
    sq_k = sum_sq_u4(kv);
  }
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
    sq_q += __shfl_down_sync(0xffffffffu, sq_q, delta);
    sq_k += __shfl_down_sync(0xffffffffu, sq_k, delta);
  }
  sq_q = __shfl_sync(0xffffffffu, sq_q, 0);
  sq_k = __shfl_sync(0xffffffffu, sq_k, 0);
  const float inv_q = rsqrtf(sq_q / float(D) + eps);
  const float inv_k = rsqrtf(sq_k / float(D) + eps);
  if (lane < D / 8) {
    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(q_norm) + lane);
    const uint4 kw = __ldg(reinterpret_cast<const uint4*>(k_norm) + lane);
    reinterpret_cast<uint4*>(&nq[warp][0])[lane] = rms_u4(qv, qw, inv_q);
    reinterpret_cast<uint4*>(&nk[warp][0])[lane] = rms_u4(kv, kw, inv_k);
    reinterpret_cast<uint4*>(v_dst)[lane] =
        reinterpret_cast<const uint4*>(v_src)[lane];
  }
  __syncwarp();
  const float* arow = angles + static_cast<size_t>(token) * RH;
  auto rotate_pair = [&](int i) {
    float s, c;
    sincosf(__ldg(arow + i), &s, &c);
    const float q0 = __half2float(nq[warp][i]);
    const float q1 = __half2float(nq[warp][i + RH]);
    const float k0 = __half2float(nk[warp][i]);
    const float k1 = __half2float(nk[warp][i + RH]);
    q_dst[i] = __float2half_rn(q0 * c - q1 * s);
    q_dst[i + RH] = __float2half_rn(q0 * s + q1 * c);
    k_dst[i] = __float2half_rn(k0 * c - k1 * s);
    k_dst[i + RH] = __float2half_rn(k0 * s + k1 * c);
  };
  if (lane < RH) rotate_pair(lane);
  if (lane < 16) rotate_pair(lane + 32);
  // 尾部 [96,128) 不旋转，沿用归一化后的 FP16。
  q_dst[96 + lane] = nq[warp][96 + lane];
  k_dst[96 + lane] = nk[warp][96 + lane];
}

/// 数据指针 16 字节对齐检查（调用方契约，防御性复核）。
inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool valid_qkv_args(const h3rt_qkv_split_qk_rope_desc* d) {
  if (d == nullptr) {
    return false;
  }
  if (d->qkv == nullptr || d->q_norm == nullptr || d->k_norm == nullptr ||
      d->angles == nullptr || d->q == nullptr || d->k == nullptr ||
      d->v == nullptr || d->stream == nullptr) {
    return false;
  }
  if (d->tokens <= 0 || d->heads <= 0 || d->head_dim <= 0) {
    return false;
  }
  if (d->rope_half <= 0 || d->rope_half % 3 != 0) {
    return false;
  }
  if (static_cast<long long>(d->rope_half) * 2 > d->head_dim) {
    return false;
  }
  if (!std::isfinite(d->eps) || d->eps < 0.0f) {
    return false;
  }
  const long long grid =
      static_cast<long long>(d->tokens) * d->heads;
  if (grid > INT_MAX) {
    return false;  // gridDim.x 上限
  }
  return aligned16(d->qkv) && aligned16(d->q_norm) && aligned16(d->k_norm) &&
         aligned16(d->angles) && aligned16(d->q) && aligned16(d->k) &&
         aligned16(d->v);
}

}  // namespace

extern "C" h3rt_status_t h3rt_qkv_split_qk_rope_fp16(
    const h3rt_qkv_split_qk_rope_desc* desc) {
  if (!valid_qkv_args(desc)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const unsigned grid =
      static_cast<unsigned>(static_cast<long long>(desc->tokens) * desc->heads);
  const half* qkv = reinterpret_cast<const half*>(desc->qkv);
  const half* q_norm = reinterpret_cast<const half*>(desc->q_norm);
  const half* k_norm = reinterpret_cast<const half*>(desc->k_norm);
  const float* angles = desc->angles;
  half* q = reinterpret_cast<half*>(desc->q);
  half* k = reinterpret_cast<half*>(desc->k);
  half* v = reinterpret_cast<half*>(desc->v);
  if (desc->head_dim % 8 == 0) {
    if (desc->head_dim == 128 && desc->rope_half == 48) {
      // x 轴容纳任意合法 token 数；y 轴仅为 head 组数
      //（$(14+3)/4=4$，远低于 gridDim.y 的 65535 上限）。
      const dim3 fast_grid(static_cast<unsigned>(desc->tokens),
                           (desc->heads + 3) / 4);
      qkv_split_qk_rope_d128_kernel<<<fast_grid, 128, 0, stream>>>(
          qkv, q_norm, k_norm, angles, q, k, v, desc->heads, desc->tokens,
          desc->eps);
      return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
    }
    qkv_split_qk_rope_kernel<true><<<grid, kThreads, 0, stream>>>(
        qkv, q_norm, k_norm, angles, q, k, v, desc->heads, desc->head_dim,
        desc->rope_half, desc->eps);
  } else {
    qkv_split_qk_rope_kernel<false><<<grid, kThreads, 0, stream>>>(
        qkv, q_norm, k_norm, angles, q, k, v, desc->heads, desc->head_dim,
        desc->rope_half, desc->eps);
  }
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
