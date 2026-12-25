// 补充内核（sm_70）：VAE 归一化。
//
// 功能（与 src/vae/video.rs、src/vae/audio.rs 主机参考逐式对应）：
//   - h3rt_media_group_norm_silu_fp16：GroupNorm + SiLU（视频编码器）。
//       x [T,H,W,C] FP16（NHWC）；分组统计逐帧独立（每帧每组的
//       H·W·组内通道）；var = max(overline{x²} − overline{x}², 0)，
//       FP32 累加；y = silu((v−mean)·rsqrt(var+ε)·w[c] + b[c])。
//   - h3rt_media_rms_norm_fp16：y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/d + ε)·w[d]
//       （视频解码器 norm1/norm2）。
//   - h3rt_media_layer_norm_fp16：y[t,d] = (x[t,d]−mean)·rsqrt(var+ε)·w[d]
//       + b[d]（视频解码器 norm_out、音频编码器头各 LN）。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器。
//   - 权重/偏置为 FP32（统计量属内部数值，与主机参考一致口径）。
//   - 调用方保证数据指针 16 字节对齐、stream 非空且非默认流；本文件做
//     防御性校验，失败返回 H3RT_ERR_INVALID_ARG；CUDA 错误返回
//     H3RT_ERR_CUDA。
//   - 描述符结构为本文件私有
//     字段序与 src/vae/abi.rs 的 repr(C) 一一对应）。

#include "h3rt.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

h3rt_status_t check_cuda() {
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return H3RT_OK;
  return H3RT_ERR_CUDA;
}

__device__ __forceinline__ float silu_f(float x) {
  return x / (1.0f + expf(-x));
}

}  // namespace

// ---------------------------------------------------------------------------
// GroupNorm + SiLU：每帧、每组一个 block；组内元素 per_group = H·W·gc。
// 两次块内归约（和、平方和）+ 一次写回。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [t, h, w, c] FP16
  const float *weight;   // [c] FP32
  const float *bias;     // [c] FP32
  void *out;             // [t, h, w, c] FP16
  int t;
  int h;
  int w;
  int channels;
  int groups;
  float epsilon;
  void *stream;          // cudaStream_t
} h3rt_media_group_norm_silu_desc;

namespace {

constexpr int kGnThreads = 256;

__global__ void group_norm_silu_kernel(const half *x, const float *weight,
                                       const float *bias, half *out, int t,
                                       int h, int w, int channels,
                                       int groups, float epsilon,
                                       int per_group) {
  extern __shared__ float scratch[];
  const int tid = threadIdx.x;
  const int group = blockIdx.x;
  const int frame = blockIdx.y;
  const int gc = channels / groups;
  const int first = group * gc;
  const half *base =
      x + static_cast<long>(frame) * h * w * channels + first;

  // 第一遍：组内和（FP32）。
  float sum = 0.0f;
  for (int i = tid; i < per_group; i += kGnThreads) {
    const int pixel = i / gc;
    const int cg = i % gc;
    sum += __half2float(base[pixel * channels + cg]);
  }
  scratch[tid] = sum;
  __syncthreads();
  for (int offset = kGnThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  const float group_sum = scratch[0];
  __syncthreads();

  // 第二遍：平方和。
  scratch[tid] = 0.0f;
  __syncthreads();
  float sum_sq = 0.0f;
  for (int i = tid; i < per_group; i += kGnThreads) {
    const int pixel = i / gc;
    const int cg = i % gc;
    const float v = __half2float(base[pixel * channels + cg]);
    sum_sq += v * v;
  }
  scratch[tid] = sum_sq;
  __syncthreads();
  for (int offset = kGnThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  const float group_sum_sq = scratch[0];

  const float count = static_cast<float>(per_group);
  const float mean = group_sum / count;
  const float variance =
      fmaxf(group_sum_sq / count - mean * mean, 0.0f);
  const float inv = rsqrtf(variance + epsilon);

  half *obase = out + (static_cast<long>(frame) * h * w * channels +
                       first);
  for (int i = tid; i < per_group; i += kGnThreads) {
    const int pixel = i / gc;
    const int cg = i % gc;
    const float v = __half2float(base[pixel * channels + cg]);
    const int c = first + cg;
    const float normalized = (v - mean) * inv * weight[c] + bias[c];
    obase[pixel * channels + cg] = __float2half(silu_f(normalized));
  }
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_group_norm_silu_fp16(
    const h3rt_media_group_norm_silu_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->bias == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->t == 0 || desc->h == 0 ||
      desc->w == 0 || desc->channels <= 0 || desc->groups <= 0 ||
      desc->channels % desc->groups != 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int gc = desc->channels / desc->groups;
  const int per_group = desc->h * desc->w * gc;
  dim3 grid(static_cast<unsigned>(desc->groups),
            static_cast<unsigned>(desc->t), 1);
  const int smem = kGnThreads * static_cast<int>(sizeof(float));
  group_norm_silu_kernel<<<grid, kGnThreads, smem,
                           static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), desc->weight, desc->bias,
      reinterpret_cast<half *>(desc->out), desc->t, desc->h, desc->w,
      desc->channels, desc->groups, desc->epsilon, per_group);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// RMSNorm（逐行；一行一个 block）。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [rows, dim] FP16
  const float *weight;   // [dim] FP32
  void *out;             // [rows, dim] FP16
  int rows;
  int dim;
  float epsilon;
  void *stream;          // cudaStream_t
} h3rt_media_rms_norm_desc;

namespace {

constexpr int kRowThreads = 256;

__global__ void rms_norm_kernel(const half *x, const float *weight, half *out,
                                int rows, int dim, float epsilon) {
  extern __shared__ float scratch[];
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const half *xrow = x + static_cast<long>(row) * dim;

  float sum_sq = 0.0f;
  for (int d = tid; d < dim; d += kRowThreads) {
    const float v = __half2float(xrow[d]);
    sum_sq += v * v;
  }
  scratch[tid] = sum_sq;
  __syncthreads();
  for (int offset = kRowThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  const float inv = rsqrtf(scratch[0] / static_cast<float>(dim) + epsilon);

  half *orow = out + static_cast<long>(row) * dim;
  for (int d = tid; d < dim; d += kRowThreads) {
    const float v = __half2float(xrow[d]);
    orow[d] = __float2half(v * inv * weight[d]);
  }
}

__global__ void layer_norm_kernel(const half *x, const float *weight,
                                  const float *bias, half *out, int rows,
                                  int dim, float epsilon) {
  extern __shared__ float scratch[];
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const half *xrow = x + static_cast<long>(row) * dim;

  // 第一遍：和。
  float sum = 0.0f;
  for (int d = tid; d < dim; d += kRowThreads) {
    sum += __half2float(xrow[d]);
  }
  scratch[tid] = sum;
  __syncthreads();
  for (int offset = kRowThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  const float mean = scratch[0] / static_cast<float>(dim);
  __syncthreads();

  // 第二遍：平方和。
  scratch[tid] = 0.0f;
  __syncthreads();
  float sum_sq = 0.0f;
  for (int d = tid; d < dim; d += kRowThreads) {
    const float v = __half2float(xrow[d]) - mean;
    sum_sq += v * v;
  }
  scratch[tid] = sum_sq;
  __syncthreads();
  for (int offset = kRowThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  const float inv =
      rsqrtf(scratch[0] / static_cast<float>(dim) + epsilon);

  half *orow = out + static_cast<long>(row) * dim;
  for (int d = tid; d < dim; d += kRowThreads) {
    const float v = __half2float(xrow[d]);
    orow[d] = __float2half((v - mean) * inv * weight[d] + bias[d]);
  }
}

__device__ __forceinline__ float row_block_sum(float v, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < 8 ? scratch[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

// 真实 VAE 宽 2048：256 线程每线程一个 uint4，输入只读一次并驻留寄存器。
__global__ void rms_norm_vec_kernel(const half* x, const float* weight, half* out,
                                    int dim, float epsilon) {
  extern __shared__ float scratch[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vec = dim >> 3;
  const half* xrow = x + static_cast<long>(row) * dim;
  half* orow = out + static_cast<long>(row) * dim;
  uint4 saved{};
  float sum = 0.0f;
  if (tid < vec) {
    saved = reinterpret_cast<const uint4*>(xrow)[tid];
    auto acc = [&](uint32_t bits) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&bits));
      sum = fmaf(f.x, f.x, sum);
      sum = fmaf(f.y, f.y, sum);
    };
    acc(saved.x); acc(saved.y); acc(saved.z); acc(saved.w);
  }
  const float total = row_block_sum(sum, scratch);
  const float inv = rsqrtf(total / static_cast<float>(dim) + epsilon);
  __syncthreads();
  if (tid < vec) {
    const float4 w0 = reinterpret_cast<const float4*>(weight)[2 * tid];
    const float4 w1 = reinterpret_cast<const float4*>(weight)[2 * tid + 1];
    const float w8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t* sb = reinterpret_cast<uint32_t*>(&saved);
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&sb[j]));
      const half2 o = __floats2half2_rn(xf.x * inv * w8[2 * j],
                                         xf.y * inv * w8[2 * j + 1]);
      sb[j] = *reinterpret_cast<const uint32_t*>(&o);
    }
    reinterpret_cast<uint4*>(orow)[tid] = saved;
  }
}

__global__ void layer_norm_vec_kernel(const half* x, const float* weight,
                                      const float* bias, half* out, int dim,
                                      float epsilon) {
  extern __shared__ float scratch[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vec = dim >> 3;
  const half* xrow = x + static_cast<long>(row) * dim;
  half* orow = out + static_cast<long>(row) * dim;
  float f[8] = {};
  float sum = 0.0f;
  if (tid < vec) {
    const uint4 v = reinterpret_cast<const uint4*>(xrow)[tid];
    const uint32_t* b = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 p = __half22float2(*reinterpret_cast<const half2*>(&b[j]));
      f[2 * j] = p.x;
      f[2 * j + 1] = p.y;
      sum += p.x + p.y;
    }
  }
  const float mean = row_block_sum(sum, scratch) / static_cast<float>(dim);
  __syncthreads();
  float s2 = 0.0f;
  if (tid < vec) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float dlt = f[j] - mean;
      s2 = fmaf(dlt, dlt, s2);
    }
  }
  const float inv = rsqrtf(row_block_sum(s2, scratch) / static_cast<float>(dim) + epsilon);
  __syncthreads();
  if (tid < vec) {
    const float4 w0 = reinterpret_cast<const float4*>(weight)[2 * tid];
    const float4 w1 = reinterpret_cast<const float4*>(weight)[2 * tid + 1];
    const float4 b0 = reinterpret_cast<const float4*>(bias)[2 * tid];
    const float4 b1 = reinterpret_cast<const float4*>(bias)[2 * tid + 1];
    const float w8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const float b8[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    uint4 o;
    uint32_t* ob = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const half2 hv = __floats2half2_rn(
          (f[2 * j] - mean) * inv * w8[2 * j] + b8[2 * j],
          (f[2 * j + 1] - mean) * inv * w8[2 * j + 1] + b8[2 * j + 1]);
      ob[j] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    reinterpret_cast<uint4*>(orow)[tid] = o;
  }
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_rms_norm_fp16(
    const h3rt_media_rms_norm_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->out == nullptr || desc->stream == nullptr || desc->rows == 0 ||
      desc->dim <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int smem = kRowThreads * static_cast<int>(sizeof(float));
  const cudaStream_t stream = static_cast<cudaStream_t>(desc->stream);
  if (desc->dim % 8 == 0 && desc->dim <= kRowThreads * 8) {
    rms_norm_vec_kernel<<<static_cast<unsigned>(desc->rows), kRowThreads, smem,
                          stream>>>(
        reinterpret_cast<const half *>(desc->x), desc->weight,
        reinterpret_cast<half *>(desc->out), desc->dim, desc->epsilon);
  } else {
    rms_norm_kernel<<<static_cast<unsigned>(desc->rows), kRowThreads, smem,
                      stream>>>(
        reinterpret_cast<const half *>(desc->x), desc->weight,
        reinterpret_cast<half *>(desc->out), desc->rows, desc->dim,
        desc->epsilon);
  }
  return check_cuda();
}

typedef struct {
  const void *x;         // [rows, dim] FP16
  const float *weight;   // [dim] FP32
  const float *bias;     // [dim] FP32
  void *out;             // [rows, dim] FP16
  int rows;
  int dim;
  float epsilon;
  void *stream;          // cudaStream_t
} h3rt_media_layer_norm_desc;

extern "C" h3rt_status_t h3rt_media_layer_norm_fp16(
    const h3rt_media_layer_norm_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->bias == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->rows == 0 || desc->dim <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int smem = kRowThreads * static_cast<int>(sizeof(float));
  const cudaStream_t stream = static_cast<cudaStream_t>(desc->stream);
  if (desc->dim % 8 == 0 && desc->dim <= kRowThreads * 8) {
    layer_norm_vec_kernel<<<static_cast<unsigned>(desc->rows), kRowThreads, smem,
                            stream>>>(
        reinterpret_cast<const half *>(desc->x), desc->weight, desc->bias,
        reinterpret_cast<half *>(desc->out), desc->dim, desc->epsilon);
  } else {
    layer_norm_kernel<<<static_cast<unsigned>(desc->rows), kRowThreads, smem,
                        stream>>>(
        reinterpret_cast<const half *>(desc->x), desc->weight, desc->bias,
        reinterpret_cast<half *>(desc->out), desc->rows, desc->dim,
        desc->epsilon);
  }
  return check_cuda();
}
