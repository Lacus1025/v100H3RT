// 补充内核（sm_70）：VAE 注意力与头池化。
//
// 功能（与 src/vae/video.rs、src/vae/audio.rs 主机参考逐式对应）：
//   - h3rt_media_qk_norm_rope_fp16：qkv [tokens, heads, 3, head_dim] FP16 原地，
//       Q(src=0)/K(src=1) 每 (token, head) 无权重 RMSNorm（FP32 统计，ε）后
//       split-half 旋转：前 pairs 维与 j+pairs 维配对，角 angles[t, j]
//       （FP32，[tokens, pairs]）；V 不动。对应 video.rs key_norm_rope /
//       attention_roped 的同式处理。
//   - h3rt_media_vit_attention_fp16：视频解码器双向注意力。qkv 同上布局
//       [tokens, heads, 3, head_dim]，softmax 跨全部 token，scale 显式
//       （1/√head_dim）；输出 [tokens, heads, head_dim] FP16。
//   - h3rt_media_causal_attention_fp16：音频编码器头因果注意力。qkv
//       [frames, 3, heads, head_dim]（每帧 q 段、k 段、v 段，段长
//       heads·head_dim），u ≤ t；输出 [frames, heads, head_dim]。
//   - h3rt_media_pool_heads_fp16：逐 latent 通道跨头均值池化：
//       pooled[t,o] = Σ_h Σ_{c∈[o·D/L, ⌈(o+1)·D/L⌉)} attn[t,h,c]
//                     / (heads·(end−start))。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计/累加；
//     无 CPU 回退、无精度选择器。
//   - 调用方保证指针 16 字节对齐、stream 非空且非默认流；本文件做防御性
//     校验，失败返回 H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
//   - 本实现为正确性优先的直接注意力（O(T²·D) 逐头逐查询），未做分块
//     在线 softmax / 共享内存 K/V 复用； 可评估换用分块实现。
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

constexpr int kThreads = 128;

// 128 线程块内求和（red 至少 kThreads 个 float）。返回结果对所有线程可见，
// 调用后含一次 __syncthreads。
__device__ __forceinline__ float block_sum(float value, float *red) {
  red[threadIdx.x] = value;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      red[threadIdx.x] += red[threadIdx.x + offset];
    }
    __syncthreads();
  }
  return red[0];
}

__device__ __forceinline__ float block_max(float value, float *red) {
  red[threadIdx.x] = value;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + offset]);
    }
    __syncthreads();
  }
  return red[0];
}

// ---------------------------------------------------------------------------
// Q/K 原地 RMSNorm + split-half 旋转
// ---------------------------------------------------------------------------
__global__ void qk_norm_rope_kernel(const half *x, const float *angles, int tokens,
                                    int heads, int head_dim, int pairs, float eps) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  if (token >= tokens || head >= heads) return;
  __shared__ float red[kThreads];
  const int tid = static_cast<int>(threadIdx.x);
  const long base = (static_cast<long>(token) * heads + head) * 3L * head_dim;
  for (int src = 0; src < 2; ++src) {
    half *row = const_cast<half *>(x) + base + static_cast<long>(src) * head_dim;
    float sum = 0.0f;
    for (int d = tid; d < head_dim; d += kThreads) {
      const float v = __half2float(row[d]);
      sum += v * v;
    }
    const float total = block_sum(sum, red);
    const float inverse = rsqrtf(total / static_cast<float>(head_dim) + eps);
    for (int d = tid; d < head_dim; d += kThreads) {
      row[d] = __float2half(__half2float(row[d]) * inverse);
    }
    __syncthreads();
    const float *angle_row = angles + static_cast<long>(token) * pairs;
    for (int j = tid; j < pairs; j += kThreads) {
      const float angle = angle_row[j];
      float s, c;
      sincosf(angle, &s, &c);
      const float first = __half2float(row[j]);
      const float second = __half2float(row[j + pairs]);
      row[j] = __float2half(first * c - second * s);
      row[j + pairs] = __float2half(first * s + second * c);
    }
    __syncthreads();
  }
}

// 真实 H3 VAE 形状特化：D=64、pairs=24、每卡 heads<=8。一个 block 处理
// 一个 token，每个 warp 独立处理一个 head。每 lane 成对缓存两个元素，Q/K
// 的平方和同时做 warp 归约；pairs 的 24 个角只由 lane<24 各算一次并同时
// 作用于 Q/K。归一化后先按 FP16 舍入再旋转，保持与原内核的舍入边界一致。
__global__ void __launch_bounds__(256) qk_norm_rope_d64_kernel(
    half* __restrict__ x, const float* __restrict__ angles, int tokens,
    int heads, float eps) {
  const int token = blockIdx.x;
  const int head = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (token >= tokens || head >= heads) return;
  half* q = x + (static_cast<size_t>(token) * heads + head) * 192u;
  half* k = q + 64;
  const bool rotate = lane < 24;
  const int i0 = rotate ? lane : 48 + (lane - 24) * 2;
  const int i1 = rotate ? lane + 24 : i0 + 1;
  const float q0 = __half2float(q[i0]);
  const float q1 = __half2float(q[i1]);
  const float k0 = __half2float(k[i0]);
  const float k1 = __half2float(k[i1]);
  float sq = q0 * q0 + q1 * q1;
  float sk = k0 * k0 + k1 * k1;
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
    sk += __shfl_xor_sync(0xffffffffu, sk, delta);
  }
  const float inv_q = rsqrtf(sq * (1.0f / 64.0f) + eps);
  const float inv_k = rsqrtf(sk * (1.0f / 64.0f) + eps);
  half hq0 = __float2half_rn(q0 * inv_q);
  half hq1 = __float2half_rn(q1 * inv_q);
  half hk0 = __float2half_rn(k0 * inv_k);
  half hk1 = __float2half_rn(k1 * inv_k);
  if (rotate) {
    float s, c;
    sincosf(__ldg(angles + static_cast<size_t>(token) * 24 + lane), &s, &c);
    const float a0 = __half2float(hq0), a1 = __half2float(hq1);
    const float b0 = __half2float(hk0), b1 = __half2float(hk1);
    hq0 = __float2half_rn(a0 * c - a1 * s);
    hq1 = __float2half_rn(a0 * s + a1 * c);
    hk0 = __float2half_rn(b0 * c - b1 * s);
    hk1 = __float2half_rn(b0 * s + b1 * c);
  }
  q[i0] = hq0;
  q[i1] = hq1;
  k[i0] = hk0;
  k[i1] = hk1;
}

// ---------------------------------------------------------------------------
// 视频解码器双向注意力（每 (token, head) 一个 block）
// ---------------------------------------------------------------------------
__global__ void vit_attention_kernel(const half *qkv, half *out, int tokens, int heads,
                                     int head_dim, float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  if (t >= tokens || h >= heads) return;
  extern __shared__ float dyn[];
  float *scores = dyn;            // [tokens]
  float *red = dyn + tokens;       // [kThreads]
  const int tid = static_cast<int>(threadIdx.x);
  const long row_stride = static_cast<long>(heads) * 3L * head_dim;
  const long q_base = static_cast<long>(t) * row_stride + static_cast<long>(h) * 3L * head_dim;
  const half *q = qkv + q_base;
  const half *k_base = qkv + static_cast<long>(h) * 3L * head_dim + head_dim;
  const half *v_base = k_base + head_dim;

  // scores[u] = (Σ_d q[d]·k[u,d])·scale
  for (int u = tid; u < tokens; u += kThreads) {
    const half *krow = k_base + static_cast<long>(u) * row_stride;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += __half2float(q[d]) * __half2float(krow[d]);
    }
    scores[u] = dot * scale;
  }
  __syncthreads();

  float local_max = -INFINITY;
  for (int u = tid; u < tokens; u += kThreads) local_max = fmaxf(local_max, scores[u]);
  const float max_score = block_max(local_max, red);

  float local_sum = 0.0f;
  for (int u = tid; u < tokens; u += kThreads) {
    const float e = expf(scores[u] - max_score);
    scores[u] = e;
    local_sum += e;
  }
  const float total = block_sum(local_sum, red);
  const float inverse = 1.0f / total;

  half *orow = out + (static_cast<long>(t) * heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += kThreads) {
    float acc = 0.0f;
    for (int u = 0; u < tokens; ++u) {
      const half *vrow = v_base + static_cast<long>(u) * row_stride;
      acc += scores[u] * __half2float(vrow[d]);
    }
    orow[d] = __float2half(acc * inverse);
  }
}

// ---------------------------------------------------------------------------
// 音频编码器头因果注意力（每 (frame, head) 一个 block）
// ---------------------------------------------------------------------------
__global__ void causal_attention_kernel(const half *qkv, half *out, int frames, int heads,
                                        int head_dim, float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  if (t >= frames || h >= heads) return;
  extern __shared__ float dyn[];
  float *scores = dyn;       // [frames]
  float *red = dyn + frames; // [kThreads]
  const int tid = static_cast<int>(threadIdx.x);
  const int feature = heads * head_dim;
  const long frame_stride = 3L * feature;
  const long q_base = static_cast<long>(t) * frame_stride + static_cast<long>(h) * head_dim;
  const half *q = qkv + q_base;
  const half *k_seg = qkv + feature + static_cast<long>(h) * head_dim;
  const half *v_seg = qkv + 2L * feature + static_cast<long>(h) * head_dim;

  for (int u = tid; u <= t; u += kThreads) {
    const half *krow = k_seg + static_cast<long>(u) * frame_stride;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += __half2float(q[d]) * __half2float(krow[d]);
    }
    scores[u] = dot * scale;
  }
  __syncthreads();

  float local_max = -INFINITY;
  for (int u = tid; u <= t; u += kThreads) local_max = fmaxf(local_max, scores[u]);
  const float max_score = block_max(local_max, red);

  float local_sum = 0.0f;
  for (int u = tid; u <= t; u += kThreads) {
    const float e = expf(scores[u] - max_score);
    scores[u] = e;
    local_sum += e;
  }
  const float total = block_sum(local_sum, red);
  const float inverse = 1.0f / total;

  half *orow = out + (static_cast<long>(t) * heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += kThreads) {
    float acc = 0.0f;
    for (int u = 0; u <= t; ++u) {
      const half *vrow = v_seg + static_cast<long>(u) * frame_stride;
      acc += scores[u] * __half2float(vrow[d]);
    }
    orow[d] = __float2half(acc * inverse);
  }
}

// ---------------------------------------------------------------------------
// 跨头均值池化到 latent 通道
// ---------------------------------------------------------------------------
__global__ void pool_heads_kernel(const half *attn, half *out, int frames, int heads,
                                  int head_dim, int latent) {
  const int t = blockIdx.x;
  if (t >= frames) return;
  for (int o = static_cast<int>(threadIdx.x); o < latent; o += kThreads) {
    const int start = o * head_dim / latent;
    const int end = (o * head_dim + head_dim + latent - 1) / latent;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
      const half *row = attn + (static_cast<long>(t) * heads + h) * head_dim;
      for (int c = start; c < end; ++c) acc += __half2float(row[c]);
    }
    out[static_cast<long>(t) * latent + o] =
        __float2half(acc / static_cast<float>(heads * (end - start)));
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 描述符（字段序同步 src/vae/abi.rs）
// ---------------------------------------------------------------------------
typedef struct {
  const void *x;        // [tokens, heads, 3, head_dim] FP16（原地读写）
  const float *angles;  // [tokens, pairs] FP32
  int tokens;
  int heads;
  int head_dim;
  int pairs;            // = 3 × 频率数，且 2·pairs ≤ head_dim
  float eps;
  void *stream;         // cudaStream_t
} h3rt_media_qk_norm_rope_desc;

typedef struct {
  const void *qkv;  // [tokens, heads, 3, head_dim] FP16
  void *out;        // [tokens, heads, head_dim] FP16
  int tokens;
  int heads;
  int head_dim;
  float scale;
  void *stream;     // cudaStream_t
} h3rt_media_vit_attention_desc;

typedef struct {
  const void *qkv;  // [frames, 3, heads, head_dim] FP16
  void *out;        // [frames, heads, head_dim] FP16
  int frames;
  int heads;
  int head_dim;
  float scale;
  void *stream;     // cudaStream_t
} h3rt_media_causal_attention_desc;

typedef struct {
  const void *attn;  // [frames, heads, head_dim] FP16
  void *out;         // [frames, latent] FP16
  int frames;
  int heads;
  int head_dim;
  int latent;
  void *stream;      // cudaStream_t
} h3rt_media_pool_heads_desc;

extern "C" h3rt_status_t h3rt_media_qk_norm_rope_fp16(const h3rt_media_qk_norm_rope_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->angles == nullptr ||
      desc->stream == nullptr || desc->tokens <= 0 || desc->heads <= 0 ||
      desc->head_dim <= 0 || desc->pairs < 0 || 2 * desc->pairs > desc->head_dim ||
      !(desc->eps > 0.0f)) {
    return H3RT_ERR_INVALID_ARG;
  }
  if (desc->head_dim == 64 && desc->pairs == 24 && desc->heads <= 8) {
    qk_norm_rope_d64_kernel<<<static_cast<unsigned>(desc->tokens), 256, 0,
                             static_cast<cudaStream_t>(desc->stream)>>>(
        reinterpret_cast<half*>(const_cast<void*>(desc->x)), desc->angles,
        desc->tokens, desc->heads, desc->eps);
    return check_cuda();
  }
  dim3 grid(static_cast<unsigned>(desc->tokens), static_cast<unsigned>(desc->heads));
  qk_norm_rope_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), desc->angles, desc->tokens, desc->heads,
      desc->head_dim, desc->pairs, desc->eps);
  return check_cuda();
}

h3rt_status_t h3rt_vit64(const half*, half*, int, int, float, cudaStream_t);
extern "C" h3rt_status_t h3rt_media_vit_attention_fp16(
    const h3rt_media_vit_attention_desc* desc) {
  if (desc == nullptr || desc->qkv == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->tokens <= 0 || desc->heads <= 0 ||
      desc->head_dim <= 0 || !(desc->scale > 0.0f)) {
    return H3RT_ERR_INVALID_ARG;
  }
  dim3 grid(static_cast<unsigned>(desc->tokens),
            static_cast<unsigned>(desc->heads));
  if (desc->head_dim == 64 && desc->tokens >= 64 &&
      (reinterpret_cast<size_t>(desc->qkv) & 31) == 0)
    return h3rt_vit64((const half*)desc->qkv, (half*)desc->out, desc->tokens,
                      desc->heads, desc->scale,
                      static_cast<cudaStream_t>(desc->stream));
  const size_t smem =
      static_cast<size_t>(desc->tokens + kThreads) * sizeof(float);
  vit_attention_kernel<<<grid, kThreads, smem,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half*>(desc->qkv),
      reinterpret_cast<half*>(desc->out), desc->tokens, desc->heads,
      desc->head_dim, desc->scale);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_causal_attention_fp16(
    const h3rt_media_causal_attention_desc *desc) {
  if (desc == nullptr || desc->qkv == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->frames <= 0 || desc->heads <= 0 ||
      desc->head_dim <= 0 || !(desc->scale > 0.0f)) {
    return H3RT_ERR_INVALID_ARG;
  }
  dim3 grid(static_cast<unsigned>(desc->frames), static_cast<unsigned>(desc->heads));
  const size_t smem = static_cast<size_t>(desc->frames + kThreads) * sizeof(float);
  causal_attention_kernel<<<grid, kThreads, smem, static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->qkv), reinterpret_cast<half *>(desc->out),
      desc->frames, desc->heads, desc->head_dim, desc->scale);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_pool_heads_fp16(const h3rt_media_pool_heads_desc *desc) {
  if (desc == nullptr || desc->attn == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->frames <= 0 || desc->heads <= 0 ||
      desc->head_dim <= 0 || desc->latent <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  pool_heads_kernel<<<static_cast<unsigned>(desc->frames), kThreads, 0,
                      static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->attn), reinterpret_cast<half *>(desc->out),
      desc->frames, desc->heads, desc->head_dim, desc->latent);
  return check_cuda();
}
