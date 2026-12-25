// Qwen TP4 本地头：原地旋转与因果分组注意力。FP16 存储、FP32 在线归约，
// 无额外工作区；流和指针均归调用者，参数错误或 launch 失败返回 H3RT 状态。
#include "h3rt.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cmath>
#include <climits>

namespace {
__global__ void rotate(h3rt_mrope_rotate_desc d) {
  const size_t row = blockIdx.x;
  half *x = static_cast<half *>(d.x) + row * d.head_dim;
  const float *angles = static_cast<const float *>(d.angles) + (row / d.heads) * d.half;
  for (int i = threadIdx.x; i < d.half; i += blockDim.x) {
    float s, c;
    sincosf(angles[i], &s, &c);
    const float a = __half2float(x[i]), b = __half2float(x[i + d.half]);
    x[i] = __float2half_rn(a * c - b * s);
    x[i + d.half] = __float2half_rn(a * s + b * c);
  }
}

// 一个 warp 处理一个 (token, Q 头)。每次遍历最多累加 128 个输出维，
// 对于真实 D=128 只遍历一次。每次更新最大值时同步重缩放分子和分母。
__global__ void attention(h3rt_causal_gqa_sdpa_desc d, const int *cu, int images) {
  const int lane = threadIdx.x % 32;
  const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  const size_t t = row / d.q_heads;
  if (t >= size_t(d.tokens)) return;
  size_t begin = 0, end = t + 1;
  if (cu) {
    int i = 0;
    while (i < images && cu[i+1] <= int(t)) ++i;
    if (i == images || cu[i] < 0 || cu[i] > int(t) || cu[i+1] > d.tokens) return;
    begin = cu[i];
    end = cu[i+1];
  }
  const size_t kv = (row % d.q_heads) / (d.q_heads / d.kv_heads);
  const size_t width = d.head_dim;
  const half *q = static_cast<const half *>(d.q) + row * width;
  half *out = static_cast<half *>(d.output) + row * width;
  for (size_t start = 0; start < width; start += 128) {
    float maximum = -CUDART_INF_F, mass = 0.f, acc[4] = {};
    for (size_t j = begin; j < end; ++j) {
      const size_t offset = (j * d.kv_heads + kv) * width;
      const half *k = static_cast<const half *>(d.k) + offset;
      const half *v = static_cast<const half *>(d.v) + offset;
      float dot = 0.f;
      for (size_t i = lane; i < width; i += 32)
        dot = fmaf(__half2float(q[i]), __half2float(k[i]), dot);
      for (int delta = 16; delta; delta >>= 1)
        dot += __shfl_xor_sync(0xffffffffu, dot, delta);
      const float score = dot * d.softmax_scale;
      const float next = fmaxf(maximum, score);
      const float old = expf(maximum - next), weight = expf(score - next);
      mass = mass * old + weight;
      maximum = next;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const size_t i = start + lane + p * 32;
        if (i < width) acc[p] = fmaf(weight, __half2float(v[i]), old * acc[p]);
      }
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const size_t i = start + lane + p * 32;
      if (i < width) out[i] = __float2half_rn(acc[p] / mass);
    }
  }
}
} // namespace

extern "C" h3rt_status_t h3rt_mrope_rotate_fp16(const h3rt_mrope_rotate_desc *d) {
  if (!d || !d->x || !d->angles || !d->stream || d->tokens <= 0 || d->heads <= 0 ||
      d->half <= 0 || d->half > d->head_dim / 2 || d->tokens > INT_MAX / d->heads)
    return H3RT_ERR_INVALID_ARG;
  rotate<<<d->tokens * d->heads, 128, 0, static_cast<cudaStream_t>(d->stream)>>>(*d);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_causal_gqa_sdpa_fp16(const h3rt_causal_gqa_sdpa_desc *d) {
  if (!d || !d->q || !d->k || !d->v || !d->output || !d->stream ||
      d->output == d->q || d->output == d->k || d->output == d->v ||
      d->tokens <= 0 || d->q_heads <= 0 || d->kv_heads <= 0 || d->head_dim <= 0 ||
      d->q_heads % d->kv_heads || !std::isfinite(d->softmax_scale) || d->softmax_scale <= 0)
    return H3RT_ERR_INVALID_ARG;
  const size_t blocks = (size_t(d->tokens) * d->q_heads + 3) / 4;
  if (blocks > INT_MAX) return H3RT_ERR_INVALID_ARG;
  attention<<<blocks, 128, 0, static_cast<cudaStream_t>(d->stream)>>>(*d, nullptr, 0);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

namespace {
__global__ void vision_norm(h3rt_layernorm_bias_desc d) {
  const size_t base = size_t(blockIdx.x) * d.width;
  const half *x = static_cast<const half *>(d.input) + base;
  __shared__ float sums[256];
  float mean = 0, scale = 0;
  for (int pass = 0; pass < 2; ++pass) {
    float sum = 0;
    for (int i = threadIdx.x; i < d.width; i += 256) {
      float a = __half2float(x[i]) - mean;
      sum += pass ? a * a : a;
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int n = 128; n; n /= 2) {
      if (threadIdx.x < n) sums[threadIdx.x] += sums[threadIdx.x + n];
      __syncthreads();
    }
    if (pass) scale = rsqrtf(sums[0] / d.width + d.eps);
    else mean = sums[0] / d.width;
    __syncthreads();
  }
  for (int i = threadIdx.x; i < d.width; i += 256) {
    float a = (__half2float(x[i]) - mean) * scale;
    static_cast<half *>(d.output)[base+i] = __float2half_rn(
        a * __half2float(static_cast<const half *>(d.weight)[i]) +
        __half2float(static_cast<const half *>(d.bias)[i]));
  }
}

__global__ void vision_gelu(h3rt_gelu_desc d) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= size_t(d.numel)) return;
  float x = __half2float(static_cast<const half *>(d.input)[i]);
  float v = d.tanh_approx ? tanhf(0.79788456f * x * (1.f + 0.044715f*x*x))
                          : erff(0.70710678f * x);
  static_cast<half *>(d.output)[i] = __float2half_rn(0.5f*x*(1.f+v));
}
}

extern "C" h3rt_status_t h3rt_layernorm_bias_fp16(const h3rt_layernorm_bias_desc *d) {
  if (!d || !d->stream || !d->input || !d->output || !d->weight || !d->bias ||
      d->rows <= 0 || d->width <= 0 || !(d->eps > 0)) return H3RT_ERR_INVALID_ARG;
  vision_norm<<<d->rows, 256, 0, static_cast<cudaStream_t>(d->stream)>>>(*d);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
extern "C" h3rt_status_t h3rt_gelu_fp16(const h3rt_gelu_desc *d) {
  if (!d || !d->stream || !d->input || !d->output || d->numel <= 0) return H3RT_ERR_INVALID_ARG;
  vision_gelu<<<(size_t(d->numel)+255)/256, 256, 0, static_cast<cudaStream_t>(d->stream)>>>(*d);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
extern "C" h3rt_status_t h3rt_vit_sdpa_fp16(const h3rt_vit_sdpa_desc *d) {
  if (!d || !d->stream || !d->q || !d->k || !d->v || !d->output || !d->cu_seqlens ||
      d->total_tokens <= 0 || d->num_images <= 0 || d->num_heads <= 0 || d->head_dim <= 0 ||
      !(d->softmax_scale > 0) || d->total_tokens > INT_MAX / d->num_heads)
    return H3RT_ERR_INVALID_ARG;
  h3rt_causal_gqa_sdpa_desc a{d->q,d->k,d->v,d->output,d->total_tokens,d->num_heads,
                              d->num_heads,d->head_dim,d->softmax_scale,d->stream};
  attention<<<(size_t(d->total_tokens)*d->num_heads+3)/4,128,0,
              static_cast<cudaStream_t>(d->stream)>>>(a,d->cu_seqlens,d->num_images);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
