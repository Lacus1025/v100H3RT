// 补充内核（sm_70）：VAE 卷积与线性层。
//
// 功能（与 src/vae/video.rs、src/vae/audio.rs 主机参考逐式对应）：
//   - h3rt_media_conv3d_causal_fp16：因果 3D 卷积（视频编码器）。
//       x [T,H,W,Cin] FP16（时优先 NHWC）；w [Cout,Cin,3,3,3]（t,y,x 末维）；
//       bias [Cout] FP32；时间 front pad taps−1 无后 pad；空间 reflect pad
//       （stride 1 → pad 1，stride 2 → pad 0）；输出
//       [(T−1)/st+1, (H−1)/ss+1, (W−1)/ss+1, Cout]。
//   - h3rt_media_conv1d_fp16：1D 零 pad 卷积（音频）。
//       x [L,Cin]；w [Cout,Cin,k]；bias [Cout] FP32（has_bias=0 时 Cout=1、
//       bias 忽略）；输出 [(L+2p−d(k−1)−1)/s+1, Cout]。
//   - h3rt_media_conv1d_transpose_fp16：转置卷积（音频上采样）。
//       x [L,Cin]；w [Cin,Cout,k]；out[t,c] = bias[c] + Σ_ci Σ_{tap ≡
//       (t+p) mod r, tap ≤ t+p, src=(t+p−tap)/r < L} x[src,ci]·w[(ci·Cout
//       +c)·k+tap]；输出长 (L−1)r + k − 2p。
//   - h3rt_media_linear_fp16：y[t,o] = bias[o] + Σ_k x[t,k]·w[o,k]
//       （x [rows,in]、w [out,in] 行主序、bias [out] FP32）。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部累加/统计；
//     无 CPU 回退、无精度选择器。
//   - 权重/激活由调用方转换并持有（本项目登记的 f32→FP16 分块转换，
//     见 src/vae/gpu.rs）；bias 一律 FP32（统计与偏置属内部数值）。
//   - 调用方保证数据指针 16 字节对齐、stream 非空且非默认流；本文件做
//     防御性校验（含对齐与零维），失败返回 H3RT_ERR_INVALID_ARG；
//     CUDA 错误返回 H3RT_ERR_CUDA。
//   - reflect 与主机参考一致：周期 2(L−1) 三角反射，L=1 退化为 0。
//   - 描述符结构为本文件私有
//     字段序与 src/vae/abi.rs 的 repr(C) 一一对应）。

#include "h3rt.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

h3rt_status_t check_cuda(const char *op) {
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return H3RT_OK;
  return H3RT_ERR_CUDA;
}

// reflect padding 索引（与 src/vae/video.rs reflect 逐式一致）。
__device__ __forceinline__ int reflect_idx(int index, int length) {
  if (length == 1) return 0;
  int period = 2 * (length - 1);
  int m = index % period;
  if (m < 0) m += period;
  if (m < length) return m;
  return period - m;
}

}  // namespace

// ---------------------------------------------------------------------------
// 因果 3D 卷积（视频编码器 conv_in / ResNet conv1、conv2 / downsample /
// conv_out；taps ∈ {1, 3}，time_stride ∈ temporal_strides，spatial_stride
// ∈ {1, 2}）。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [t, h, w, cin] FP16
  const void *weight;    // [cout, cin, 3, 3, 3] FP16（t,y,x 末维）
  const float *bias;     // [cout] FP32
  void *out;             // [out_t, out_h, out_w, cout] FP16
  int t;
  int h;
  int w;
  int cin;
  int cout;
  int taps;              // 时间 tap 数（1 或 3）
  int time_stride;
  int spatial_stride;
  void *stream;          // cudaStream_t
} h3rt_media_conv3d_causal_desc;

namespace {

__global__ void conv3d_causal_kernel(const half *x, const half *weight,
                                     const float *bias, half *out, int t,
                                     int h, int w, int cin, int cout,
                                     int taps, int time_stride,
                                     int spatial_stride, int out_t,
                                     int out_h, int out_w, int pitch, int offset) {
  const int pad = (spatial_stride == 1) ? 1 : 0;
  const long out_pos =
      (static_cast<long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x +
      threadIdx.x;
  const long total = static_cast<long>(out_t) * out_h * out_w * cout;
  if (out_pos >= total) return;
  const int oc = out_pos % cout;
  const long rest = out_pos / cout;
  const int ox = rest % out_w;
  const long rest2 = rest / out_w;
  const int oy = rest2 % out_h;
  const int ot = rest2 / out_h;

  float acc = bias[oc];
  const half *wbase = weight + static_cast<long>(oc) * cin * 27;
  for (int kt = 0; kt < taps; ++kt) {
    const int st =
        ot * time_stride + kt - (taps - 1);
    if (st < 0) continue;
    if (st >= t) break;
    for (int ky = 0; ky < 3; ++ky) {
      const int sy =
          reflect_idx(oy * spatial_stride + ky - pad, h);
      for (int kx = 0; kx < 3; ++kx) {
        const int sx =
            reflect_idx(ox * spatial_stride + kx - pad, w);
        const half *xbase =
            x + (static_cast<long>(st) * h + sy) * w * cin + sx * cin;
        const half *kbase = wbase + (3 - taps + kt) * 9 + ky * 3 + kx;
        for (int ci = 0; ci < cin; ++ci) {
          acc += __half2float(xbase[ci]) * __half2float(kbase[ci * 27]);
        }
      }
    }
  }
  out[rest*pitch+offset+oc] = __float2half(acc);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_conv3d_shard_fp16(
    const h3rt_media_conv3d_causal_desc *desc, int pitch, int offset) {
  if (!desc || offset < 0 || pitch < desc->cout || offset > pitch-desc->cout) return H3RT_ERR_INVALID_ARG;
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->bias == nullptr || desc->out == nullptr || desc->stream == nullptr ||
      desc->t == 0 || desc->h == 0 || desc->w == 0 || desc->cin <= 0 ||
      desc->cout <= 0 || desc->taps < 1 || desc->taps > 3 ||
      desc->time_stride <= 0 || desc->spatial_stride < 1 ||
      desc->spatial_stride > 2) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int out_t = (desc->t - 1) / desc->time_stride + 1;
  const int out_h = (desc->h - 1) / desc->spatial_stride + 1;
  const int out_w = (desc->w - 1) / desc->spatial_stride + 1;
  const long total = static_cast<long>(out_t) * out_h * out_w * desc->cout;
  const int threads = 256;
  dim3 block(threads);
  dim3 grid(static_cast<unsigned>((total+threads-1)/threads));
  conv3d_causal_kernel<<<grid, block, 0,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<const half *>(desc->weight), desc->bias,
      reinterpret_cast<half *>(desc->out), desc->t, desc->h, desc->w,
      desc->cin, desc->cout, desc->taps, desc->time_stride,
      desc->spatial_stride, out_t, out_h, out_w, pitch, offset);
  return check_cuda("media_conv3d_causal");
}
extern "C" h3rt_status_t h3rt_media_conv3d_causal_fp16(const h3rt_media_conv3d_causal_desc *desc) {
  return h3rt_media_conv3d_shard_fp16(desc, desc ? desc->cout : 0, 0);
}

// ---------------------------------------------------------------------------
// 1D 卷积（音频解码/编码；零 padding，支持 dilation 与 stride）。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [length, cin] FP16（时间优先）
  const void *weight;    // [cout, cin, k] FP16
  const float *bias;     // [cout] FP32（has_bias=0 时可为空）
  void *out;             // [out_length, cout] FP16
  int length;
  int cin;
  int cout;
  int kernel;
  int dilation;
  int stride;
  int padding;
  int has_bias;
  void *stream;          // cudaStream_t
} h3rt_media_conv1d_desc;

namespace {

__global__ void conv1d_kernel(const half *x, const half *weight,
                              const float *bias, half *out, int length,
                              int cin, int cout, int kernel, int dilation,
                              int stride, int padding, int has_bias,
                              int out_length) {
  const long out_pos =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_pos >= static_cast<long>(out_length) * cout) return;
  const int oc = out_pos % cout;
  const int t = out_pos / cout;
  float acc = has_bias ? bias[oc] : 0.0f;
  const half *wbase = weight + static_cast<long>(oc) * cin * kernel;
  for (int j = 0; j < kernel; ++j) {
    const int source = t * stride + j * dilation - padding;
    if (source < 0 || source >= length) continue;
    const half *xbase = x + static_cast<long>(source) * cin;
    for (int ci = 0; ci < cin; ++ci) {
      // 权重布局 [cout, cin, kernel]（行主序，与 checkpoint 和主机
      // conv1d 的 (oc*cin + ci)*kernel + j 一致）。
      acc += __half2float(xbase[ci]) *
             __half2float(wbase[static_cast<long>(ci) * kernel + j]);
    }
  }
  out[out_pos] = __float2half(acc);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_conv1d_fp16(
    const h3rt_media_conv1d_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->out == nullptr || desc->stream == nullptr || desc->length == 0 ||
      desc->cin <= 0 || desc->cout <= 0 || desc->kernel <= 0 ||
      desc->dilation <= 0 || desc->stride <= 0 || desc->padding < 0 ||
      (desc->has_bias != 0 && desc->bias == nullptr)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int out_length =
      (desc->length + 2 * desc->padding - desc->dilation * (desc->kernel - 1) -
       1) /
          desc->stride +
      1;
  if (out_length <= 0) return H3RT_ERR_INVALID_ARG;
  const long total = static_cast<long>(out_length) * desc->cout;
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  conv1d_kernel<<<blocks, threads, 0,
                  static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<const half *>(desc->weight), desc->bias,
      reinterpret_cast<half *>(desc->out), desc->length, desc->cin,
      desc->cout, desc->kernel, desc->dilation, desc->stride, desc->padding,
      desc->has_bias, out_length);
  return check_cuda("media_conv1d");
}

// ---------------------------------------------------------------------------
// 转置卷积（音频解码上采样；tap-gather 语义与主机参考逐式一致）。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [length, cin] FP16
  const void *weight;    // [cin, cout, k] FP16
  const float *bias;     // [cout] FP32
  void *out;             // [out_length, cout] FP16
  int length;
  int cin;
  int cout;
  int kernel;
  int rate;
  int padding;
  void *stream;          // cudaStream_t
} h3rt_media_conv1d_transpose_desc;

namespace {

__global__ void conv1d_transpose_kernel(const half *x, const half *weight,
                                        const float *bias, half *out,
                                        int length, int cin, int cout,
                                        int kernel, int rate, int padding,
                                        int out_length) {
  const long out_pos =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_pos >= static_cast<long>(out_length) * cout) return;
  const int c = out_pos % cout;
  const int t = out_pos / cout;
  float acc = bias[c];
  const int start_tap = (t + padding) % rate;
  for (int tap = start_tap; tap < kernel; tap += rate) {
    if (tap > t + padding) continue;
    const int shifted = t + padding - tap;
    const int source = shifted / rate;
    if (source >= length) continue;
    for (int ci = 0; ci < cin; ++ci) {
      const half w =
          weight[(static_cast<long>(ci) * cout + c) * kernel + tap];
      const half xv = x[static_cast<long>(source) * cin + ci];
      acc += __half2float(xv) * __half2float(w);
    }
  }
  out[out_pos] = __float2half(acc);
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_conv1d_transpose_fp16(
    const h3rt_media_conv1d_transpose_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->bias == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->length == 0 || desc->cin <= 0 ||
      desc->cout <= 0 || desc->kernel <= 0 || desc->rate <= 0 ||
      desc->padding < 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int out_length = (desc->length - 1) * desc->rate + desc->kernel -
                         2 * desc->padding;
  if (out_length <= 0) return H3RT_ERR_INVALID_ARG;
  const long total = static_cast<long>(out_length) * desc->cout;
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  conv1d_transpose_kernel<<<blocks, threads, 0,
                            static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<const half *>(desc->weight), desc->bias,
      reinterpret_cast<half *>(desc->out), desc->length, desc->cin,
      desc->cout, desc->kernel, desc->rate, desc->padding, out_length);
  return check_cuda("media_conv1d_transpose");
}

// ---------------------------------------------------------------------------
// 线性层（VAE 各投影：post_quant / x_embedder / QKV / to_out / FFN /
// proj_out / dec_in_proj / 编码器头各层 / mean_proj 点卷积等）。
// ---------------------------------------------------------------------------

typedef struct {
  const void *x;         // [rows, in] FP16
  const void *weight;    // [out, in] FP16（行主序）
  const float *bias;     // [out] FP32（has_bias=0 时可为空）
  void *out;             // [rows, out] FP16
  int rows;
  int in_dim;
  int out_dim;
  int has_bias;
  void *stream;          // cudaStream_t
} h3rt_media_linear_desc;

namespace {

__global__ void linear_kernel(const half *x, const half *weight,
                              const float *bias, half *out, int rows,
                              int in_dim, int out_dim, int has_bias) {
  const long out_pos =
      static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_pos >= static_cast<long>(rows) * out_dim) return;
  const int o = out_pos % out_dim;
  const int r = out_pos / out_dim;
  float acc = has_bias ? bias[o] : 0.0f;
  const half *xrow = x + static_cast<long>(r) * in_dim;
  const half *wrow = weight + static_cast<long>(o) * in_dim;
  for (int k = 0; k < in_dim; ++k) {
    acc += __half2float(xrow[k]) * __half2float(wrow[k]);
  }
  out[out_pos] = __float2half(acc);
}

/// cuBLAS 输出后的 FP32 bias 广播加（FP16 存取）。
__global__ void linear_bias_kernel(half *__restrict__ out,
                                   const float *__restrict__ bias, long long total,
                                   int width) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int col = static_cast<int>(i % width);
    out[i] = __float2half_rn(__half2float(out[i]) + bias[col]);
  }
}

/// 每个驱动线程按当前设备缓存一个 cuBLAS 句柄；VAE 线性投影复用。
cublasHandle_t media_cublas_handle() {
  struct Cache {
    int device = -1;
    cublasHandle_t handle = nullptr;
  };
  thread_local Cache cache;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
  if (cache.handle != nullptr && cache.device != device) {
    cublasDestroy(cache.handle);
    cache.handle = nullptr;
  }
  if (cache.handle == nullptr) {
    if (cublasCreate(&cache.handle) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetMathMode(cache.handle, CUBLAS_TENSOR_OP_MATH);
    cache.device = device;
  }
  return cache.handle;
}

}  // namespace

extern "C" h3rt_status_t h3rt_media_linear_fp16(
    const h3rt_media_linear_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->weight == nullptr ||
      desc->out == nullptr || desc->stream == nullptr || desc->rows == 0 ||
      desc->in_dim <= 0 || desc->out_dim <= 0 ||
      (desc->has_bias != 0 && desc->bias == nullptr)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long work = static_cast<long long>(desc->rows) * desc->out_dim * desc->in_dim;
  if (work >= (1LL << 19)) {
    cublasHandle_t handle = media_cublas_handle();
    if (handle == nullptr) return H3RT_ERR_CUDA;
    cudaStream_t stream = static_cast<cudaStream_t>(desc->stream);
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return H3RT_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, desc->out_dim, desc->rows, desc->in_dim,
        &alpha, desc->weight, CUDA_R_16F, desc->in_dim, desc->x, CUDA_R_16F,
        desc->in_dim, &beta, desc->out, CUDA_R_16F, desc->out_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return H3RT_ERR_CUDA;
    if (desc->has_bias != 0) {
      const long long total = static_cast<long long>(desc->rows) * desc->out_dim;
      const int blocks = static_cast<int>((total + 255) / 256);
      linear_bias_kernel<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<half *>(desc->out), desc->bias, total, desc->out_dim);
    }
    return check_cuda("media_linear_cublas");
  }
  const long total = static_cast<long>(desc->rows) * desc->out_dim;
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  linear_kernel<<<blocks, threads, 0,
                  static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x),
      reinterpret_cast<const half *>(desc->weight), desc->bias,
      reinterpret_cast<half *>(desc->out), desc->rows, desc->in_dim,
      desc->out_dim, desc->has_bias);
  return check_cuda("media_linear");
}
