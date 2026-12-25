// 补充内核（sm_70）：融合门控残差 + 调制 RMSNorm。
//
// H≤6144 且 8 对齐时，每线程以三个 uint4 寄存器保留舍入结果，省去两次全局重读。
//
// 功能：h3rt_adaln_fused_gated_norm_fp16 —— 单内核 3 遍（每 token 一
// block，256 线程）：
//   ① FP32 乘加写 x'（FP16）到 hidden_inout：
//        x'[t,d] = hidden[t,d] + delta[t,d]·gate[row(t),d]
//   ② `__syncthreads()` 后重读 x'（FP16）做 RMS 平方和（FP32 累加）；
//   ③ 写 norm_output = x'·rsqrt(Σ x'²/H + ε)·w[d]·(1 + s[row(t),d])
//      + sh[row(t),d]。
//   ①/② 与“先 h3rt_adaln_gated_add_fp16 再 h3rt_adaln_modulated_rms_fp16”
//   两步流水共用同一 FP16 舍入边界：x' 只舍入一次，RMS 在重读 x' 上
//   计算，未归一化残差留在 hidden_inout 供下一支路使用。
//
// 约束（与 adaln.cu 一致）：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器。
//   - 形状/布局/单位/所有权：hidden_inout/delta/norm_output 为
//     [tokens, hidden] FP16，weight 为 [hidden] FP16，mod_table 为
//     [rows, 6, hidden] FP16（块序 shift/scale/attn-gate/shift/scale/
//     ffn-gate），rows 为 [tokens] i32；tokens/hidden 为元素数，ε 为
//     RMS 统计偏置；缓冲由调用方持有，本文件只在传入 stream 上入队。
//   - 调用方保证：数据指针 16 字节对齐、stream 非空且非默认流、
//     hidden 与 delta 不重叠、norm_output 与全部输入不重叠（Rust 侧
//     已做别名检查）；本文件做防御性校验（含对齐），失败返回
//     H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
//   - hidden 为 8 的倍数时走 uint4（8×FP16）快路径，否则标量。
//   - 不检查、不终止、不驱逐其他用户 GPU 进程；调用方显式传
//     CUDA_VISIBLE_DEVICES。

#include "h3rt.h"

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

/// 门控残差的元素运算（FP32）：h + d·g。
__device__ __forceinline__ uint4 gated_add_u4(uint4 hv, uint4 dv, uint4 gv) {
  auto proc = [](uint32_t hb, uint32_t db, uint32_t gb) -> uint32_t {
    const float2 hf = __half22float2(*reinterpret_cast<const half2*>(&hb));
    const float2 df = __half22float2(*reinterpret_cast<const half2*>(&db));
    const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
    const half2 o = __floats2half2_rn(hf.x + df.x * gf.x, hf.y + df.y * gf.y);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc(hv.x, dv.x, gv.x), proc(hv.y, dv.y, gv.y),
                    proc(hv.z, dv.z, gv.z), proc(hv.w, dv.w, gv.w));
}

/// 调制 RMSNorm 的元素运算（FP32）：x·inv_rms·w·(1+s) + sh。
__device__ __forceinline__ uint4 modulated_rms_u4(uint4 xv, uint4 wv,
                                                  uint4 scv, uint4 shv,
                                                  float inv_rms) {
  auto proc = [inv_rms](uint32_t xb, uint32_t wb, uint32_t scb, uint32_t shb)
      -> uint32_t {
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
    const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
    const float2 scf = __half22float2(*reinterpret_cast<const half2*>(&scb));
    const float2 shf = __half22float2(*reinterpret_cast<const half2*>(&shb));
    const float y0 = xf.x * inv_rms * wf.x * (1.0f + scf.x) + shf.x;
    const float y1 = xf.y * inv_rms * wf.y * (1.0f + scf.y) + shf.y;
    const half2 o = __floats2half2_rn(y0, y1);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc(xv.x, wv.x, scv.x, shv.x),
                    proc(xv.y, wv.y, scv.y, shv.y),
                    proc(xv.z, wv.z, scv.z, shv.z),
                    proc(xv.w, wv.w, scv.w, shv.w));
}

/// 融合门控残差 + 调制 RMSNorm：一个 block 处理一个 token，3 遍。
template <bool Vec8>
__global__ void __launch_bounds__(kThreads) fused_gated_norm_kernel(
    half* __restrict__ hidden, const half* __restrict__ delta,
    const half* __restrict__ mod_table, const int* __restrict__ rows,
    const half* __restrict__ gate_mod_table, int gate_chunk,
    const half* __restrict__ weight, int scale_chunk,
    int shift_chunk, half* __restrict__ norm_out, int hidden_dim, float eps) {
  const int tok = blockIdx.x;
  __shared__ float smem[kThreads / 32];
  const int row = __ldg(rows + tok);
  const half* gate_row =
      gate_mod_table +
      (static_cast<size_t>(row) * 6u + gate_chunk) * hidden_dim;
  const half* scale_row =
      mod_table + (static_cast<size_t>(row) * 6u + scale_chunk) * hidden_dim;
  const half* shift_row =
      mod_table + (static_cast<size_t>(row) * 6u + shift_chunk) * hidden_dim;
  half* h_row = hidden + static_cast<size_t>(tok) * hidden_dim;
  const half* d_row = delta + static_cast<size_t>(tok) * hidden_dim;
  half* n_row = norm_out + static_cast<size_t>(tok) * hidden_dim;

  if constexpr (Vec8) {
    if (hidden_dim <= 3 * kThreads * 8) {
      const int n = hidden_dim / 8;
      uint4 saved[3];
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < n) {
          saved[j] =
              gated_add_u4(reinterpret_cast<uint4*>(h_row)[i],
                           __ldg(reinterpret_cast<const uint4*>(d_row) + i),
                           __ldg(reinterpret_cast<const uint4*>(gate_row) + i));
          reinterpret_cast<uint4*>(h_row)[i] = saved[j];
          sum += sum_sq_u4(saved[j]);
        }
      }
      const float inv =
          rsqrtf(block_reduce_sum(sum, smem) / float(hidden_dim) + eps);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < n) {
          reinterpret_cast<uint4*>(n_row)[i] = modulated_rms_u4(
              saved[j], __ldg(reinterpret_cast<const uint4*>(weight) + i),
              __ldg(reinterpret_cast<const uint4*>(scale_row) + i),
              __ldg(reinterpret_cast<const uint4*>(shift_row) + i), inv);
        }
      }
      return;
    }
  }

  // ① FP32 乘加写 x'（FP16）。
  if constexpr (Vec8) {
    const int vec_h = hidden_dim >> 3;
    uint4* h_v = reinterpret_cast<uint4*>(h_row);
    const uint4* d_v = reinterpret_cast<const uint4*>(d_row);
    const uint4* g_v = reinterpret_cast<const uint4*>(gate_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      h_v[i] = gated_add_u4(h_v[i], __ldg(d_v + i), __ldg(g_v + i));
    }
  } else {
    for (int i = threadIdx.x; i < hidden_dim; i += kThreads) {
      const float hf = __half2float(h_row[i]);
      const float df = __half2float(__ldg(d_row + i));
      const float gf = __half2float(__ldg(gate_row + i));
      h_row[i] = __float2half_rn(hf + df * gf);
    }
  }
  // ② 同步后重读 x'（FP16）做 RMS 平方和（FP32）。
  __syncthreads();
  float sum_sq = 0.0f;
  if constexpr (Vec8) {
    const int vec_h = hidden_dim >> 3;
    const uint4* h_v = reinterpret_cast<const uint4*>(h_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      sum_sq += sum_sq_u4(h_v[i]);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_dim; i += kThreads) {
      const float x = __half2float(h_row[i]);
      sum_sq = fmaf(x, x, sum_sq);
    }
  }
  sum_sq = block_reduce_sum(sum_sq, smem);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
  // ③ 写调制归一化结果。
  if constexpr (Vec8) {
    const int vec_h = hidden_dim >> 3;
    const uint4* h_v = reinterpret_cast<const uint4*>(h_row);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    const uint4* sc_v = reinterpret_cast<const uint4*>(scale_row);
    const uint4* sh_v = reinterpret_cast<const uint4*>(shift_row);
    uint4* n_v = reinterpret_cast<uint4*>(n_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      n_v[i] = modulated_rms_u4(h_v[i], __ldg(w_v + i), __ldg(sc_v + i),
                                __ldg(sh_v + i), inv_rms);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_dim; i += kThreads) {
      const float xf = __half2float(h_row[i]);
      const float w = __half2float(__ldg(weight + i));
      const float sc = __half2float(__ldg(scale_row + i));
      const float sh = __half2float(__ldg(shift_row + i));
      n_row[i] = __float2half_rn(xf * inv_rms * w * (1.0f + sc) + sh);
    }
  }
}

/// 数据指针 16 字节对齐检查（调用方契约，防御性复核）。
inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool valid_fused_gated_norm_args(
    const h3rt_adaln_fused_gated_norm_desc* d) {
  return d != nullptr && d->hidden_inout != nullptr && d->delta != nullptr &&
         d->mod_table != nullptr && d->rows != nullptr &&
         d->weight != nullptr && d->norm_output != nullptr &&
         d->stream != nullptr && d->tokens > 0 && d->hidden > 0 &&
         d->gate_chunk >= 0 && d->gate_chunk <= 5 &&
         d->scale_chunk >= 0 && d->scale_chunk <= 5 &&
         d->shift_chunk >= 0 && d->shift_chunk <= 5 &&
         std::isfinite(d->eps) && d->eps >= 0.0f &&
         aligned16(d->hidden_inout) && aligned16(d->delta) &&
         aligned16(d->mod_table) && aligned16(d->rows) &&
         aligned16(d->weight) && aligned16(d->norm_output) &&
         (d->gate_mod_table == nullptr || aligned16(d->gate_mod_table));
}

}  // namespace

extern "C" h3rt_status_t h3rt_adaln_fused_gated_norm_fp16(
    const h3rt_adaln_fused_gated_norm_desc* desc) {
  if (!valid_fused_gated_norm_args(desc)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const dim3 grid(desc->tokens);
  const half* mod_table = reinterpret_cast<const half*>(desc->mod_table);
  const half* gate_table = desc->gate_mod_table == nullptr
                               ? mod_table
                               : reinterpret_cast<const half*>(desc->gate_mod_table);
  if (desc->hidden % 8 == 0) {
    fused_gated_norm_kernel<true><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<half*>(desc->hidden_inout),
        reinterpret_cast<const half*>(desc->delta),
        mod_table, desc->rows, gate_table, desc->gate_chunk,
        reinterpret_cast<const half*>(desc->weight),
        desc->scale_chunk, desc->shift_chunk,
        reinterpret_cast<half*>(desc->norm_output), desc->hidden, desc->eps);
  } else {
    fused_gated_norm_kernel<false><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<half*>(desc->hidden_inout),
        reinterpret_cast<const half*>(desc->delta),
        mod_table, desc->rows, gate_table, desc->gate_chunk,
        reinterpret_cast<const half*>(desc->weight),
        desc->scale_chunk, desc->shift_chunk,
        reinterpret_cast<half*>(desc->norm_output), desc->hidden, desc->eps);
  }
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
