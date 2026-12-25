// 补充内核（sm_70）：AdaLN 调制 RMSNorm 与门控残差。
//
// 功能：
//   - h3rt_adaln_modulated_rms_fp16：按 token 的调制行做
//       y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/H + ε)·w[d]·(1 + s[row(t),d])
//                 + sh[row(t),d]
//     RMS 平方和 FP32 累加；x/weight/mod_table/output 为 FP16 行主序，
//     rows 为设备端 i32；scale/shift 行取 mod_table[row·6 + chunk, :]。
//   - h3rt_adaln_gated_add_fp16：组内 SUM 完成后的门控残差
//       hidden[t,d] += delta[t,d]·g[row(t),d]
//     乘加用 FP32（先转 FP32 累加再写回）；hidden 原地更新。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器。
//   - 形状/布局/单位/所有权：x/output 与 hidden/delta 为 [tokens, hidden]
//     FP16，weight 为 [hidden] FP16，mod_table 为 [rows, 6, hidden] FP16
//     （块序 shift/scale/attn-gate/shift/scale/ffn-gate），rows 为
//     [tokens] i32；tokens/hidden 为元素数，ε 为 RMS 统计偏置；缓冲由
//     调用方持有，本文件只在传入 stream 上入队。
//   - 调用方保证：数据指针 16 字节对齐、stream 非空且非默认流、
//     调制块索引在 0..5；本文件做防御性校验（含对齐），失败返回
//     H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
//   - 每个 token 一个 block；hidden 为 8 的倍数时走 uint4（8×FP16）快路径。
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

/// 调制 RMSNorm：一个 block 处理一个 token。
template <bool Vec8>
__global__ void __launch_bounds__(kThreads) modulated_rms_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    const half* __restrict__ mod_table, const int* __restrict__ rows,
    half* __restrict__ output, int hidden, int scale_chunk, int shift_chunk,
    float eps) {
  const int tok = blockIdx.x;
  __shared__ float smem[kThreads / 32];
  const int row = __ldg(rows + tok);
  const size_t row_base = static_cast<size_t>(row) * 6u * hidden;
  const half* x_row = x + static_cast<size_t>(tok) * hidden;
  const half* scale_row = mod_table + row_base + static_cast<size_t>(scale_chunk) * hidden;
  const half* shift_row = mod_table + row_base + static_cast<size_t>(shift_chunk) * hidden;
  half* out_row = output + static_cast<size_t>(tok) * hidden;

  // 真实主干 H=5376 时每线程最多持有 3 个 uint4（24 个 FP16）；把输入
  // 缓存在寄存器里，省掉归一化阶段的第二次全局读取。归约顺序与通用路径
  // 完全一致，输出逐位不变。
  if constexpr (Vec8) {
    if (hidden <= 3 * kThreads * 8) {
      const int vec_h = hidden >> 3;
      const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
      uint4 saved[3];
      float sum_sq = 0.0f;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < vec_h) {
          saved[j] = x_v[i];
          sum_sq += sum_sq_u4(saved[j]);
        }
      }
      sum_sq = block_reduce_sum(sum_sq, smem);
      const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden) + eps);
      const uint4* w_v = reinterpret_cast<const uint4*>(weight);
      const uint4* sc_v = reinterpret_cast<const uint4*>(scale_row);
      const uint4* sh_v = reinterpret_cast<const uint4*>(shift_row);
      uint4* o_v = reinterpret_cast<uint4*>(out_row);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < vec_h) {
          o_v[i] = modulated_rms_u4(saved[j], __ldg(w_v + i), __ldg(sc_v + i),
                                    __ldg(sh_v + i), inv_rms);
        }
      }
      return;
    }
  }

  float sum_sq = 0.0f;
  if constexpr (Vec8) {
    const int vec_h = hidden >> 3;
    const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      sum_sq += sum_sq_u4(x_v[i]);
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
      const float v = __half2float(x_row[i]);
      sum_sq = fmaf(v, v, sum_sq);
    }
  }
  sum_sq = block_reduce_sum(sum_sq, smem);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden) + eps);

  if constexpr (Vec8) {
    const int vec_h = hidden >> 3;
    const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    const uint4* sc_v = reinterpret_cast<const uint4*>(scale_row);
    const uint4* sh_v = reinterpret_cast<const uint4*>(shift_row);
    uint4* o_v = reinterpret_cast<uint4*>(out_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      o_v[i] = modulated_rms_u4(x_v[i], __ldg(w_v + i), __ldg(sc_v + i),
                                __ldg(sh_v + i), inv_rms);
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
      const float xf = __half2float(x_row[i]);
      const float w = __half2float(__ldg(weight + i));
      const float sc = __half2float(__ldg(scale_row + i));
      const float sh = __half2float(__ldg(shift_row + i));
      out_row[i] = __float2half_rn(xf * inv_rms * w * (1.0f + sc) + sh);
    }
  }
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

/// 门控残差：一个 block 处理一个 token，hidden 原地更新。
template <bool Vec8>
__global__ void __launch_bounds__(kThreads) gated_add_kernel(
    half* __restrict__ hidden, const half* __restrict__ delta,
    const half* __restrict__ mod_table, const int* __restrict__ rows,
    int hidden_dim, int gate_chunk) {
  const int tok = blockIdx.x;
  const int row = __ldg(rows + tok);
  const half* gate_row =
      mod_table + (static_cast<size_t>(row) * 6u + gate_chunk) * hidden_dim;
  half* h_row = hidden + static_cast<size_t>(tok) * hidden_dim;
  const half* d_row = delta + static_cast<size_t>(tok) * hidden_dim;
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
}

/// 数据指针 16 字节对齐检查（调用方契约，防御性复核）。
inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool valid_modulated_rms_args(const h3rt_adaln_modulated_rms_desc* d) {
  return d != nullptr && d->x != nullptr && d->weight != nullptr &&
         d->mod_table != nullptr && d->rows != nullptr &&
         d->output != nullptr && d->stream != nullptr && d->tokens > 0 &&
         d->hidden > 0 && d->scale_chunk >= 0 && d->scale_chunk <= 5 &&
         d->shift_chunk >= 0 && d->shift_chunk <= 5 &&
         std::isfinite(d->eps) && d->eps >= 0.0f && aligned16(d->x) &&
         aligned16(d->weight) && aligned16(d->mod_table) &&
         aligned16(d->rows) && aligned16(d->output);
}

inline bool valid_gated_add_args(const h3rt_adaln_gated_add_desc* d) {
  return d != nullptr && d->hidden_inout != nullptr && d->delta != nullptr &&
         d->mod_table != nullptr && d->rows != nullptr &&
         d->stream != nullptr && d->tokens > 0 && d->hidden > 0 &&
         d->gate_chunk >= 0 && d->gate_chunk <= 5 && aligned16(d->hidden_inout) &&
         aligned16(d->delta) && aligned16(d->mod_table) &&
         aligned16(d->rows);
}

}  // namespace

extern "C" h3rt_status_t h3rt_adaln_modulated_rms_fp16(
    const h3rt_adaln_modulated_rms_desc* desc) {
  if (!valid_modulated_rms_args(desc)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const dim3 grid(desc->tokens);
  const half* x = reinterpret_cast<const half*>(desc->x);
  const half* weight = reinterpret_cast<const half*>(desc->weight);
  const half* mod_table = reinterpret_cast<const half*>(desc->mod_table);
  half* output = reinterpret_cast<half*>(desc->output);
  if (desc->hidden % 8 == 0) {
    modulated_rms_kernel<true><<<grid, kThreads, 0, stream>>>(
        x, weight, mod_table, desc->rows, output, desc->hidden,
        desc->scale_chunk, desc->shift_chunk, desc->eps);
  } else {
    modulated_rms_kernel<false><<<grid, kThreads, 0, stream>>>(
        x, weight, mod_table, desc->rows, output, desc->hidden,
        desc->scale_chunk, desc->shift_chunk, desc->eps);
  }
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_adaln_gated_add_fp16(
    const h3rt_adaln_gated_add_desc* desc) {
  if (!valid_gated_add_args(desc)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const dim3 grid(desc->tokens);
  half* hidden = reinterpret_cast<half*>(desc->hidden_inout);
  const half* delta = reinterpret_cast<const half*>(desc->delta);
  const half* mod_table = reinterpret_cast<const half*>(desc->mod_table);
  if (desc->hidden % 8 == 0) {
    gated_add_kernel<true><<<grid, kThreads, 0, stream>>>(
        hidden, delta, mod_table, desc->rows, desc->hidden, desc->gate_chunk);
  } else {
    gated_add_kernel<false><<<grid, kThreads, 0, stream>>>(
        hidden, delta, mod_table, desc->rows, desc->hidden, desc->gate_chunk);
  }
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
