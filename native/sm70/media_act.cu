// 补充内核（sm_70）：VAE 激活、重采样与逐元素变换。
//
// 功能（与 src/vae/audio.rs、src/vae/video.rs 主机参考逐式对应）：
//   - h3rt_media_silu_fp16：y = x·σ(x)（逐元素，FP32 计算后写回）。
//   - h3rt_media_swiglu_fp16：gate/up 对半（x [rows, 2·ffn]，前半 gate、
//       后半 up）→ y[t,i] = silu(gate)·up。
//   - h3rt_media_snake_encoder_fp16：x + sin²(α·x)/(α+1e-9)
//       （编码器 snake；raw α 同时作 α 与 β，逐通道 FP32 参数）。
//   - h3rt_media_snake_decoder_fp16：解码器 SnakeBeta（12-tap 抗混叠
//       重采样）：先 2× 上采样（12-tap、replicate、×2 增益、裁剪 15），
//       逐样本 v + sin²(α_c·v)·inv_β_c，再 2× 低通下采样（12-tap、
//       replicate）；支持范围 out[t] ← in[t−5, t+5]。
//   - h3rt_media_geglu_fp16：0.5·x·(1+tanh(γ(x+βx³)))·v，
//       γ = 0.7978845608028654、β = 0.044715（编码器头 GeGLU）。
//   - h3rt_media_posterior_split_fp16：视频编码器分布参数
//       moments [P, 2C] → mean [P,C]、std [P,C]（logvar 夹 [−30,20]、
//       σ = exp(0.5·logvar)）。
//   - h3rt_media_channel_scale_fp16：按通道的正/逆 latent 归一化
//       （forward: (x−μ_c)/σ_c；inverse: x·σ_c+μ_c；c = i/plane）。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部计算；
//     无 CPU 回退、无精度选择器。
//   - 逐通道参数（α/β/μ/σ/滤波器）为 FP32 设备数组（属内部数值）。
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

constexpr int kTaps = 12;    // 抗混叠重采样滤波器 tap 数
constexpr int kUpPad = 5;    // 上采样滤波器前置 padding（12/2 − 1）
constexpr int kUpCrop = 15;  // 上采样裁剪（2·5 + (12−2)/2）
constexpr int kDownPadLeft = 5;  // 低通下采样左 padding

}  // namespace

// ---------------------------------------------------------------------------
// SiLU / SwiGLU
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;   // [n] FP16
  void *out;       // [n] FP16（可等于 x）
  long n;
  void *stream;    // cudaStream_t
} h3rt_media_silu_desc;

namespace {

__global__ void silu_kernel(const half *x, half *out, long n) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2half(silu_f(__half2float(x[i])));
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_silu_fp16(const h3rt_media_silu_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->n <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long blocks = (desc->n + threads - 1) / threads;
  silu_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<half *>(desc->out), desc->n);
  return check_cuda();
}

typedef struct {
  const void *x;   // [rows, 2·ffn] FP16（前半 gate、后半 up）
  void *out;       // [rows, ffn] FP16
  int rows;
  int ffn;
  void *stream;    // cudaStream_t
} h3rt_media_swiglu_desc;

namespace {

__global__ void swiglu_kernel(const half *x, half *out, int rows, int ffn) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(rows) * ffn) return;
  const int t = i / ffn;
  const int j = i % ffn;
  const float gate = __half2float(x[static_cast<long>(t) * 2 * ffn + j]);
  const float up =
      __half2float(x[static_cast<long>(t) * 2 * ffn + ffn + j]);
  out[i] = __float2half(silu_f(gate) * up);
}

__device__ __forceinline__ uint32_t media_swiglu_pair(uint32_t gb, uint32_t ub) {
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&ub));
  auto one = [](float g, float u) {
    return __fdividef(g, 1.0f + __expf(-g)) * u;
  };
  const half2 o = __floats2half2_rn(one(gf.x, uf.x), one(gf.y, uf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}

__global__ void __launch_bounds__(256) swiglu_vec_kernel(
    const half* __restrict__ x, half* __restrict__ out, int ffn) {
  const int row = blockIdx.x;
  const int vec = ffn >> 3;
  const uint4* g = reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(row) * 2 * ffn);
  const uint4* u = g + vec;
  uint4* o = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * ffn);
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    const uint4 gv = g[i];
    const uint4 uv = u[i];
    uint4 ov;
    ov.x = media_swiglu_pair(gv.x, uv.x);
    ov.y = media_swiglu_pair(gv.y, uv.y);
    ov.z = media_swiglu_pair(gv.z, uv.z);
    ov.w = media_swiglu_pair(gv.w, uv.w);
    o[i] = ov;
  }
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_swiglu_fp16(
    const h3rt_media_swiglu_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->rows == 0 || desc->ffn <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  if (desc->ffn % 8 == 0 &&
      ((reinterpret_cast<size_t>(desc->x) | reinterpret_cast<size_t>(desc->out)) & 15) == 0) {
    swiglu_vec_kernel<<<static_cast<unsigned>(desc->rows), threads, 0,
                        static_cast<cudaStream_t>(desc->stream)>>>(
        reinterpret_cast<const half *>(desc->x),
        reinterpret_cast<half *>(desc->out), desc->ffn);
    return check_cuda();
  }
  const long total = static_cast<long>(desc->rows) * desc->ffn;
  const long blocks = (total + threads - 1) / threads;
  swiglu_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                  static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<half *>(desc->out), desc->rows, desc->ffn);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// snake（编码器 / 解码器两种参数化）
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [length, channels] FP16
  const float *alpha;    // [channels] FP32（raw 参数）
  void *out;             // [length, channels] FP16
  int length;
  int channels;
  void *stream;          // cudaStream_t
} h3rt_media_snake_encoder_desc;

namespace {

__global__ void snake_encoder_kernel(const half *x, const float *alpha,
                                     half *out, int length, int channels) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(length) * channels) return;
  const int c = i % channels;
  const float parameter = alpha[c];
  const float value = __half2float(x[i]);
  const float sine = sinf(parameter * value);
  out[i] = __float2half(value + sine * sine / (parameter + 1e-9f));
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_snake_encoder_fp16(
    const h3rt_media_snake_encoder_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->alpha == nullptr ||
      desc->out == nullptr || desc->stream == nullptr ||
      desc->length == 0 || desc->channels <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long total = static_cast<long>(desc->length) * desc->channels;
  const long blocks = (total + threads - 1) / threads;
  snake_encoder_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), desc->alpha,
      reinterpret_cast<half *>(desc->out), desc->length, desc->channels);
  return check_cuda();
}

typedef struct {
  const void *x;              // [length, channels] FP16
  const float *alpha_raw;     // [channels] FP32（α = exp(raw)）
  const float *beta_raw;      // [channels] FP32（inv_β = 1/(exp(raw)+1e-9)）
  const float *upsample_filter;   // [12] FP32
  const float *downsample_filter; // [12] FP32
  void *out;              // [length, channels] FP16
  int length;
  int channels;
  void *stream;           // cudaStream_t
} h3rt_media_snake_decoder_desc;

namespace {

__device__ __forceinline__ float upsampled_at(const half *signal,
                                               const float *up_filter,
                                               int position, int length,
                                               int channels, int channel) {
  const int shifted = position + kUpCrop;
  float sum = 0.0f;
  int tap = shifted % 2;
  for (; tap < kTaps; tap += 2) {
    int source = (shifted - tap) / 2;
    source -= kUpPad;
    if (source < 0) source = 0;
    const int last = length - 1;
    if (source > last) source = last;
    sum += up_filter[tap] *
           __half2float(signal[static_cast<long>(source) * channels +
                               channel]);
  }
  return 2.0f * sum;
}

__global__ void snake_decoder_kernel(
    const half *signal, const float *alpha_raw, const float *beta_raw,
    const float *up_filter, const float *down_filter, half *out,
    int length, int channels) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(length) * channels) return;
  const int t = i / channels;
  const int channel = i % channels;
  const float alpha = expf(alpha_raw[channel]);
  const float inv_beta = 1.0f / (expf(beta_raw[channel]) + 1e-9f);
  float sum = 0.0f;
  for (int tap = 0; tap < kTaps; ++tap) {
    int position = 2 * t + tap;
    position -= kDownPadLeft;
    if (position < 0) position = 0;
    const int max_pos = 2 * length - 1;
    if (position > max_pos) position = max_pos;
    const float value =
        upsampled_at(signal, up_filter, position, length, channels, channel);
    const float sine = sinf(alpha * value);
    sum += down_filter[tap] * (value + sine * sine * inv_beta);
  }
  out[i] = __float2half(sum);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_snake_decoder_fp16(
    const h3rt_media_snake_decoder_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->alpha_raw == nullptr ||
      desc->beta_raw == nullptr || desc->upsample_filter == nullptr ||
      desc->downsample_filter == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->length == 0 ||
      desc->channels <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long total = static_cast<long>(desc->length) * desc->channels;
  const long blocks = (total + threads - 1) / threads;
  snake_decoder_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), desc->alpha_raw,
      desc->beta_raw, desc->upsample_filter, desc->downsample_filter,
      reinterpret_cast<half *>(desc->out), desc->length, desc->channels);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// GeGLU（编码器头 MLP）
// ---------------------------------------------------------------------------

typedef struct {
  const void *gate;  // [n] FP16
  const void *value; // [n] FP16
  void *out;         // [n] FP16
  long n;
  void *stream;    // cudaStream_t
} h3rt_media_geglu_desc;

namespace {

constexpr float kGeluTanhA = 0.7978845608028654f;
constexpr float kGeluTanhB = 0.044715f;

__global__ void geglu_kernel(const half *gate, const half *value, half *out,
                             long n) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = __half2float(gate[i]);
  const float v = __half2float(value[i]);
  const float inner = kGeluTanhA * (x + kGeluTanhB * x * x * x);
  out[i] = __float2half(0.5f * x * (1.0f + tanhf(inner)) * v);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_geglu_fp16(
    const h3rt_media_geglu_desc *desc) {
  if (desc == nullptr || desc->gate == nullptr || desc->value == nullptr ||
      desc->out == nullptr || desc->stream == nullptr || desc->n <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long blocks = (desc->n + threads - 1) / threads;
  geglu_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                 static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->gate),
      reinterpret_cast<const half *>(desc->value),
      reinterpret_cast<half *>(desc->out), desc->n);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// 后验拆分（视频编码器 48 路分布参数）
// ---------------------------------------------------------------------------

typedef struct {
  const void *moments;  // [plane, dist] FP16（前 C mean、后 C logvar）
  void *mean;           // [plane, c] FP16
  void *std;            // [plane, c] FP16
  int plane;
  int c;
  int dist;
  void *stream;    // cudaStream_t
} h3rt_media_posterior_split_desc;

namespace {

__global__ void posterior_split_kernel(const half *moments, half *mean,
                                       half *std, int plane, int c,
                                       int dist) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(plane) * c) return;
  const int p = i / c;
  const int j = i % c;
  const float mv =
      __half2float(moments[static_cast<long>(p) * dist + j]);
  const float logvar =
      __half2float(moments[static_cast<long>(p) * dist + c + j]);
  mean[i] = __float2half(mv);
  std[i] = __float2half(expf(0.5f * fminf(fmaxf(logvar, -30.0f), 20.0f)));
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_posterior_split_fp16(
    const h3rt_media_posterior_split_desc *desc) {
  if (desc == nullptr || desc->moments == nullptr || desc->mean == nullptr ||
      desc->std == nullptr || desc->stream == nullptr || desc->plane == 0 ||
      desc->c <= 0 || desc->dist != 2 * desc->c) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long total = static_cast<long>(desc->plane) * desc->c;
  const long blocks = (total + threads - 1) / threads;
  posterior_split_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                           static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->moments),
      reinterpret_cast<half *>(desc->mean),
      reinterpret_cast<half *>(desc->std), desc->plane, desc->c,
      desc->dist);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// 按通道缩放（latent 正/逆归一化，各做一次）
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;   // [n] FP16（[C, …] 行主序）
  const float *mean;  // [c] FP32
  const float *std;   // [c] FP32
  void *out;     // [n] FP16
  long n;
  int c;
  long plane;   // 每通道元素数
  int forward;  // 1 = (x−μ)/σ；0 = x·σ+μ
  void *stream; // cudaStream_t
} h3rt_media_channel_scale_desc;

namespace {

__global__ void channel_scale_kernel(const half *x, const float *mean,
                                     const float *std, half *out, long n,
                                     int c, long plane, int forward) {
  const long i =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int channel = i / plane;
  const float v = __half2float(x[i]);
  const float y =
      forward ? (v - mean[channel]) / std[channel]
              : v * std[channel] + mean[channel];
  out[i] = __float2half(y);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_channel_scale_fp16(
    const h3rt_media_channel_scale_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->mean == nullptr ||
      desc->std == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->n <= 0 || desc->c <= 0 ||
      desc->plane <= 0 || desc->forward < 0 || desc->forward > 1) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int threads = 256;
  const long blocks = (desc->n + threads - 1) / threads;
  channel_scale_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), desc->mean, desc->std,
      reinterpret_cast<half *>(desc->out), desc->n, desc->c, desc->plane,
      desc->forward);
  return check_cuda();
}

// ---------------------------------------------------------------------------
// 逐元素线性组合、门控残差与夹取（VAE 残差/AMP 累加/输出夹取）
// ---------------------------------------------------------------------------

typedef struct {
  const void *a; // [n] FP16
  const void *b; // [n] FP16
  void *out;     // [n] FP16（可与 a 或 b 同址）
  long n;
  void *stream;  // cudaStream_t
} h3rt_media_add_desc;

typedef struct {
  const void *a; // [n] FP16
  const void *b; // [n] FP16
  void *out;     // [n] FP16（可与 a 或 b 同址）
  float alpha;
  float beta;
  long n;
  void *stream;  // cudaStream_t
} h3rt_media_axpby_desc;

typedef struct {
  const void *peers[3];
  const void *bias;
  void *x;           // [rows, dim] FP16（原地）
  const void *delta; // [rows, dim] FP16
  const float *scale; // [dim] FP32
  int rows;
  int dim;
  void *stream;      // cudaStream_t
} h3rt_media_gated_add_desc;

typedef struct {
  const void *x; // [n] FP16
  void *out;     // [n] FP16（可与 x 同址）
  long n;
  float lo;
  float hi;
  void *stream;  // cudaStream_t
} h3rt_media_clamp_desc;

namespace {

__global__ void add_kernel(const half *a, const half *b, half *out, long n) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void axpby_kernel(const half *a, const half *b, half *out, float alpha, float beta,
                             long n) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float value = alpha * __half2float(a[i]) + beta * __half2float(b[i]);
  out[i] = __float2half(value);
}

__global__ void gated_add_kernel(const half* p1, const half* p2, const half* p3,
                                 const half* bias, half* x, const half* delta,
                                 const float* scale, int rows, int dim) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long n = static_cast<long>(rows) * dim;
  if (i >= n) return;
  const int d = static_cast<int>(i % dim);
  float sum = __half2float(delta[i]);
  if (p1)
    sum = __half2float(__float2half(sum + __half2float(p1[i]) +
                                    __half2float(p2[i]) + __half2float(p3[i])));
  if (bias) sum = __half2float(__float2half(sum + __half2float(bias[d])));
  const float value = __half2float(x[i]) + sum * scale[d];
  x[i] = __float2half(value);
}

__device__ __forceinline__ uint32_t gated_pair(
    uint32_t xb, uint32_t db, uint32_t p1b, uint32_t p2b, uint32_t p3b,
    uint32_t bb, bool has_peers, bool has_bias, float s0, float s1) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const float2 df = __half22float2(*reinterpret_cast<const half2*>(&db));
  float sums[2] = {df.x, df.y};
  if (has_peers) {
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&p1b));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&p2b));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&p3b));
    const half2 r = __floats2half2_rn(sums[0] + f1.x + f2.x + f3.x,
                                       sums[1] + f1.y + f2.y + f3.y);
    const float2 rf = __half22float2(r);
    sums[0] = rf.x; sums[1] = rf.y;
  }
  if (has_bias) {
    const float2 bf = __half22float2(*reinterpret_cast<const half2*>(&bb));
    const half2 r = __floats2half2_rn(sums[0] + bf.x, sums[1] + bf.y);
    const float2 rf = __half22float2(r);
    sums[0] = rf.x; sums[1] = rf.y;
  }
  const half2 out = __floats2half2_rn(
      xf.x + sums[0] * s0, xf.y + sums[1] * s1);
  return *reinterpret_cast<const uint32_t*>(&out);
}

__global__ void __launch_bounds__(256) gated_add_vec_kernel(
    const half* __restrict__ p1, const half* __restrict__ p2,
    const half* __restrict__ p3, const half* __restrict__ bias,
    half* __restrict__ x, const half* __restrict__ delta,
    const float* __restrict__ scale, long long rows, int dim) {
  const int vec_dim = dim >> 3;
  const long long vecs = rows * vec_dim;
  const half* peers[3] = {p1, p2, p3};
  for (long long v = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < vecs; v += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int col = static_cast<int>(v % vec_dim);
    uint4 xv = reinterpret_cast<uint4*>(x)[v];
    const uint4 dv = __ldg(reinterpret_cast<const uint4*>(delta) + v);
    uint4 pv1{}, pv2{}, pv3{};
    if (p1 != nullptr) {
      pv1 = __ldg(reinterpret_cast<const uint4*>(p1) + v);
      pv2 = __ldg(reinterpret_cast<const uint4*>(p2) + v);
      pv3 = __ldg(reinterpret_cast<const uint4*>(p3) + v);
    }
    uint4 bv{};
    if (bias != nullptr) bv = __ldg(reinterpret_cast<const uint4*>(bias) + col);
    const float4 s0 = reinterpret_cast<const float4*>(scale)[2 * col];
    const float4 s1 = reinterpret_cast<const float4*>(scale)[2 * col + 1];
    const uint32_t* xb = reinterpret_cast<const uint32_t*>(&xv);
    const uint32_t* db = reinterpret_cast<const uint32_t*>(&dv);
    const uint32_t* p1b = reinterpret_cast<const uint32_t*>(&pv1);
    const uint32_t* p2b = reinterpret_cast<const uint32_t*>(&pv2);
    const uint32_t* p3b = reinterpret_cast<const uint32_t*>(&pv3);
    const uint32_t* bb = reinterpret_cast<const uint32_t*>(&bv);
    uint32_t ob[4];
    const float ss[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    for (int j = 0; j < 4; ++j) {
      ob[j] = gated_pair(xb[j], db[j], p1b[j], p2b[j], p3b[j], bb[j],
                         peers[0] != nullptr, bias != nullptr,
                         ss[2 * j], ss[2 * j + 1]);
    }
    uint4 ov;
    ov.x = ob[0]; ov.y = ob[1]; ov.z = ob[2]; ov.w = ob[3];
    reinterpret_cast<uint4*>(x)[v] = ov;
  }
}

__global__ void clamp_kernel(const half *x, half *out, long n, float lo, float hi) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float value = __half2float(x[i]);
  out[i] = __float2half(fminf(fmaxf(value, lo), hi));
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_add_fp16(const h3rt_media_add_desc *desc) {
  if (desc == nullptr || desc->a == nullptr || desc->b == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->n <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long blocks = (desc->n + 255) / 256;
  add_kernel<<<static_cast<unsigned>(blocks), 256, 0, static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->a), reinterpret_cast<const half *>(desc->b),
      reinterpret_cast<half *>(desc->out), desc->n);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_axpby_fp16(const h3rt_media_axpby_desc *desc) {
  if (desc == nullptr || desc->a == nullptr || desc->b == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->n <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long blocks = (desc->n + 255) / 256;
  axpby_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                 static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->a), reinterpret_cast<const half *>(desc->b),
      reinterpret_cast<half *>(desc->out), desc->alpha, desc->beta, desc->n);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_gated_add_fp16(
    const h3rt_media_gated_add_desc* desc) {
  if (desc == nullptr || desc->x == nullptr || desc->delta == nullptr ||
      (!!desc->peers[0] != !!desc->peers[1]) ||
      (!!desc->peers[0] != !!desc->peers[2]) || desc->scale == nullptr ||
      desc->stream == nullptr || desc->rows <= 0 || desc->dim <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long n = static_cast<long>(desc->rows) * desc->dim;
  if (desc->dim % 8 == 0 &&
      ((reinterpret_cast<size_t>(desc->x) | reinterpret_cast<size_t>(desc->delta) |
        reinterpret_cast<size_t>(desc->scale) | reinterpret_cast<size_t>(desc->peers[0]) |
        reinterpret_cast<size_t>(desc->bias)) & 15) == 0) {
    const long long vecs = static_cast<long long>(n / 8);
    const int blocks = static_cast<int>((vecs + 255) / 256 > 4096 ? 4096 : (vecs + 255) / 256);
    gated_add_vec_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(desc->stream)>>>(
        reinterpret_cast<const half*>(desc->peers[0]),
        reinterpret_cast<const half*>(desc->peers[1]),
        reinterpret_cast<const half*>(desc->peers[2]),
        reinterpret_cast<const half*>(desc->bias), reinterpret_cast<half*>(desc->x),
        reinterpret_cast<const half*>(desc->delta), desc->scale, desc->rows, desc->dim);
    return check_cuda();
  }
  const long blocks = (n + 255) / 256;
  gated_add_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                     static_cast<cudaStream_t>(desc->stream)>>>(
      (const half*)desc->peers[0], (const half*)desc->peers[1],
      (const half*)desc->peers[2], (const half*)desc->bias,
      reinterpret_cast<half*>(desc->x),
      reinterpret_cast<const half*>(desc->delta), desc->scale, desc->rows,
      desc->dim);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_clamp_fp16(const h3rt_media_clamp_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->n <= 0 || !(desc->lo <= desc->hi)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long blocks = (desc->n + 255) / 256;
  clamp_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                 static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), reinterpret_cast<half *>(desc->out), desc->n,
      desc->lo, desc->hi);
  return check_cuda();
}
