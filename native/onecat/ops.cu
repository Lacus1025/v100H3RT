// 项目内自包含 1CatRT 最小算子：FP16 GEMM / RMSNorm / SwiGLU / 加 / 变长 SDPA。
//
// 语义对齐 src/runtime/ffi.rs 的 OnecatGemmFp16Desc / OnecatRmsNormDesc /
// OnecatVisionSdpaDesc 注释：
// - gemm：行主序 C[M,N] = A[M,K]·B[N,K]ᵀ，FP32 累加；bias 在 GEMM 后按列
//   广播相加；k==0 时只做 c = beta·c（再 +alpha·bias）。
// - rms_norm：标准路径 y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/H + eps)·w[d]，
//   FP32 统计。
// - silu_and_mul：out[t,i] = SiLU(gate[t,i])·up[t,i]（gate 前 ffn 维、
//   up 后 ffn 维）；limit<=0 不限幅。
// - add：out[i] = a[i] + b[i]（FP32 累加）。
// - vision_varlen_sdpa：整段双向注意力，在线 softmax，FP32 行最大值与
//   归一化和；四数据指针 16 字节对齐走快路径（本项目恒满足）。
//
// 仅 sm_70（V100）；仅 FP16 数据路径，FP32 内部累加；无 CPU 回退、无精度
// 选择器。仅依赖 CUDA runtime 与 cuBLAS（系统级）。不检查/终止/驱逐其他
// 用户 GPU 进程。

#include "onecat_internal.h"

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

/// 行并行 bias 广播：c[m, n] += bias_scale·bias[n]（仅 k=0 时使用 alpha）（FP32 乘加、FP16 存取）。
/// 一维 grid-stride，每线程处理一个输出元素（无写竞争）。
__global__ void __launch_bounds__(kThreads) bias_add_kernel(
    half* __restrict__ c, const half* __restrict__ bias, long long total,
    int n, float bias_scale) {
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads +
                         static_cast<long long>(threadIdx.x);
       i < total; i += static_cast<long long>(gridDim.x) * kThreads) {
    const int col = static_cast<int>(i % n);
    const float b = __half2float(__ldg(bias + col));
    c[i] = __float2half_rn(__half2float(c[i]) + b * bias_scale);
  }
}

/// 向量化 bias 广播：每线程处理 8 个 FP16，FP32 加后写回。
__global__ void __launch_bounds__(kThreads) bias_add_vec_kernel(
    half* __restrict__ c, const half* __restrict__ bias, long long vecs,
    int n_vec, float bias_scale) {
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
       i < vecs; i += static_cast<long long>(gridDim.x) * kThreads) {
    const int col = static_cast<int>(i % n_vec);
    uint4 cv = reinterpret_cast<uint4*>(c)[i];
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias) + col);
    uint32_t* cb = reinterpret_cast<uint32_t*>(&cv);
    const uint32_t* bb = reinterpret_cast<const uint32_t*>(&bv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 cf = __half22float2(*reinterpret_cast<const half2*>(&cb[j]));
      const float2 bf = __half22float2(*reinterpret_cast<const half2*>(&bb[j]));
      const half2 o = __floats2half2_rn(cf.x + bf.x * bias_scale,
                                         cf.y + bf.y * bias_scale);
      cb[j] = *reinterpret_cast<const uint32_t*>(&o);
    }
    reinterpret_cast<uint4*>(c)[i] = cv;
  }
}

/// 缩放 c[m, n] *= beta（k==0 路径，FP32 乘、FP16 存取）。
__global__ void __launch_bounds__(kThreads) scale_kernel(
    half* __restrict__ c, float beta, long long total) {
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads +
                         static_cast<long long>(threadIdx.x);
       i < total; i += static_cast<long long>(gridDim.x) * kThreads) {
    c[i] = beta == 0.0f ? __float2half_rn(0.0f)
                        : __float2half_rn(__half2float(c[i]) * beta);
  }
}

/// RMSNorm：一 token 一 block，FP32 平方和，写 y。
template <bool Vec8>
__global__ void __launch_bounds__(kThreads) rms_norm_kernel(
    // 不标 __restrict__：tp4 refiner 允许 input == output（同一元素由同一
    // 线程在归约完成后读改写，跨线程无重叠）。
    const half* x, const half* weight, half* y, int hidden, float eps) {
  const int tok = blockIdx.x;
  __shared__ float smem[32];
  const half* x_row = x + static_cast<size_t>(tok) * hidden;
  half* y_row = y + static_cast<size_t>(tok) * hidden;
  float sum_sq = 0.0f;
  if constexpr (Vec8) {
    const int vec_h = hidden >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      const uint4 v = xv[i];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      sum_sq = fmaf(f0.x, f0.x, sum_sq);
      sum_sq = fmaf(f0.y, f0.y, sum_sq);
      sum_sq = fmaf(f1.x, f1.x, sum_sq);
      sum_sq = fmaf(f1.y, f1.y, sum_sq);
      sum_sq = fmaf(f2.x, f2.x, sum_sq);
      sum_sq = fmaf(f2.y, f2.y, sum_sq);
      sum_sq = fmaf(f3.x, f3.x, sum_sq);
      sum_sq = fmaf(f3.y, f3.y, sum_sq);
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
      const float v = __half2float(x_row[i]);
      sum_sq = fmaf(v, v, sum_sq);
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = kThreads / 32;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0) {
    smem[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    sum_sq = (lane < warps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) {
      smem[0] = sum_sq;
    }
  }
  __syncthreads();
  const float total = smem[0];
  const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
  if constexpr (Vec8) {
    const int vec_h = hidden >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    const uint4* wv = reinterpret_cast<const uint4*>(weight);
    uint4* yv = reinterpret_cast<uint4*>(y_row);
    for (int i = threadIdx.x; i < vec_h; i += kThreads) {
      const uint4 vx = xv[i];
      const uint4 vw = __ldg(wv + i);
      uint4 out;
      const uint32_t* xb = reinterpret_cast<const uint32_t*>(&vx);
      const uint32_t* wb = reinterpret_cast<const uint32_t*>(&vw);
      uint32_t* ob = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
      for (int h2 = 0; h2 < 4; ++h2) {
        const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb[h2]));
        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb[h2]));
        const half2 o = __floats2half2_rn(xf.x * inv_rms * wf.x,
                                          xf.y * inv_rms * wf.y);
        ob[h2] = *reinterpret_cast<const uint32_t*>(&o);
      }
      yv[i] = out;
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
      const float xf = __half2float(x_row[i]);
      const float w = __half2float(__ldg(weight + i));
      y_row[i] = __float2half_rn(xf * inv_rms * w);
    }
  }
}

/// SwiGLU：一行一 block，gate 前 ffn 维、up 后 ffn 维。
__global__ void __launch_bounds__(kThreads) silu_mul_kernel(
    const half* __restrict__ gate_up, half* __restrict__ out,
    int intermediate, float limit, float scale) {
  const int row = blockIdx.x;
  const half* g = gate_up + static_cast<size_t>(row) * (2 * intermediate);
  const half* u = g + intermediate;
  half* o = out + static_cast<size_t>(row) * intermediate;
  for (int i = threadIdx.x; i < intermediate; i += kThreads) {
    const float gate = __half2float(g[i]);
    const float up = __half2float(u[i]);
    float v = gate / (1.0f + expf(-gate)) * up;
    if (limit > 0.0f) {
      v = fminf(fmaxf(v, -limit), limit);
    }
    o[i] = __float2half_rn(v * scale);
  }
}

/// 向量化 SwiGLU：每次处理 8 个 FP16（uint4），FP16 存取、FP32 计算。
/// exp/除法使用单指令近似（误差远小于 FP16 舍入步长）；尾块在调用方走
/// 标量内核。
__device__ __forceinline__ uint32_t silu_mul_pair(uint32_t gb, uint32_t ub,
                                                   float limit, float scale) {
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&ub));
  auto one = [&](float g, float u) {
    const float sig = __fdividef(1.0f, 1.0f + __expf(-g));
    float v = g * sig * u;
    if (limit > 0.0f) {
      v = fminf(fmaxf(v, -limit), limit);
    }
    return v * scale;
  };
  const half2 o = __floats2half2_rn(one(gf.x, uf.x), one(gf.y, uf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}

__global__ void __launch_bounds__(kThreads) silu_mul_vec_kernel(
    const half* __restrict__ gate_up, half* __restrict__ out,
    int intermediate, float limit, float scale) {
  const int row = blockIdx.x;
  const int vec_w = intermediate >> 3;
  const uint4* g = reinterpret_cast<const uint4*>(
      gate_up + static_cast<size_t>(row) * (2 * intermediate));
  const uint4* u = g + vec_w;
  uint4* o = reinterpret_cast<uint4*>(
      out + static_cast<size_t>(row) * intermediate);
  for (int i = threadIdx.x; i < vec_w; i += kThreads) {
    const uint4 gv = g[i];
    const uint4 uv = u[i];
    uint4 ov;
    ov.x = silu_mul_pair(gv.x, uv.x, limit, scale);
    ov.y = silu_mul_pair(gv.y, uv.y, limit, scale);
    ov.z = silu_mul_pair(gv.z, uv.z, limit, scale);
    ov.w = silu_mul_pair(gv.w, uv.w, limit, scale);
    o[i] = ov;
  }
}

/// 逐元素加：out[i] = a[i] + b[i]（FP32 累加）。
__global__ void __launch_bounds__(kThreads) add_kernel(
    // 不标 __restrict__：调用方允许 out 与 a 或 b 同一缓冲（逐元素读后写）。
    const half* a, const half* b, half* out, long long total) {
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads +
                         static_cast<long long>(threadIdx.x);
       i < total; i += static_cast<long long>(gridDim.x) * kThreads) {
    out[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
  }
}

/// 变长整段双向 SDPA：一 (token, head) 一 block，在线 softmax。
/// threads 为 head_dim 向上取整到 32 的倍数；越界线程不写输出。
__global__ void __launch_bounds__(1024) sdpa_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, const int* __restrict__ cu_seqlens,
    half* __restrict__ out, int num_images, int num_heads, int head_dim,
    float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  __shared__ float red[32];
  // 定位 token t 所属段 [seg_start, seg_end)（cu_seqlens 长 num_images+1，
  // 段 i ∈ [cu[i], cu[i+1])）。
  int seg_start = 0, seg_end = 0;
  for (int i = 0; i < num_images; ++i) {
    if (t >= cu_seqlens[i] && t < cu_seqlens[i + 1]) {
      seg_start = cu_seqlens[i];
      seg_end = cu_seqlens[i + 1];
      break;
    }
  }
  const int threads = blockDim.x;
  const int lane = d & 31;
  const int warp = d >> 5;
  const int warps = threads / 32;
  const half* q_row = q + (static_cast<size_t>(t) * num_heads + h) * head_dim;
  const float qd = (d < head_dim) ? __half2float(q_row[d]) : 0.0f;
  float m = -FLT_MAX;
  float l = 0.0f;
  float o = 0.0f;
  for (int j = seg_start; j < seg_end; ++j) {
    const half* k_row = k + (static_cast<size_t>(j) * num_heads + h) * head_dim;
    const float kd = (d < head_dim) ? __half2float(k_row[d]) : 0.0f;
    float s = qd * kd;
    // 块内归约 s_j（越界线程贡献 0）。
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
      red[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
      s = (lane < warps) ? red[lane] : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
      }
      if (lane == 0) {
        red[0] = s;
      }
    }
    __syncthreads();
    s = red[0] * scale;
    // 所有线程读完 red[0] 后再进入下一轮写入，避免共享内存写后读竞争。
    __syncthreads();
    const float m_new = fmaxf(m, s);
    const float rescale = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
    l *= rescale;
    o *= rescale;
    const float p = expf(s - m_new);
    l += p;
    const half* v_row = v + (static_cast<size_t>(j) * num_heads + h) * head_dim;
    const float vd = (d < head_dim) ? __half2float(v_row[d]) : 0.0f;
    o += p * vd;
    m = m_new;
  }
  if (d < head_dim) {
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[(static_cast<size_t>(t) * num_heads + h) * head_dim + d] =
        __float2half_rn(o * inv);
  }
  __syncthreads();
}

}  // namespace

// 每个 CTA 还原一组，整数蝶形中间值绝对值不超过 32768，和主机 FP32 参考精确等价。
__global__ void convrot_i8_kernel(const int8_t* q, const float* scales, half* w, int* invalid) {
  __shared__ int x[256];
  const int i = threadIdx.x;
  const size_t base = size_t(blockIdx.x)*256;
  #pragma unroll
  for (int j=0;j<4;++j) x[i+j*64] = q[base+i+j*64];
  #pragma unroll
  for (int s=1;s<=64;s*=4) {
    __syncthreads();
    const int t = (i/s)*4*s+i%s;
    const int a=x[t], b=x[t+s], c=x[t+2*s], d=x[t+3*s];
    x[t]=a+b+c-d; x[t+s]=a+b-c+d; x[t+2*s]=a-b+c+d; x[t+3*s]=-a+b+c+d;
  }
  __syncthreads();
  #pragma unroll
  for (int j=0;j<4;++j) {
    const int t=i+j*64;
    const half v=__float2half_rn((float(x[t])*0.0625f)*scales[blockIdx.x]);
    if (!isfinite(__half2float(v))) atomicExch(invalid,1);
    w[base+t]=v;
  }
}

__global__ void lora_check(const half* w, size_t count, int* invalid) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && !isfinite(__half2float(w[i]))) atomicExch(invalid, 1);
}

extern "C" {

onecat_status_t onecat_convrot_i8(OnecatSession sess, OnecatStream stream,
    void* w, void* scratch, const uint8_t* packed, int groups) {
  if (!sess || !stream || !w || !scratch || !packed || groups<=0) return ONECAT_ERR_INVALID_ARG;
  auto err = cudaSetDevice(sess->device_id);
  if (err != cudaSuccess) return onecat_cuda_status(err);
  const auto raw = onecat_stream_raw(stream);
  auto q = static_cast<int8_t*>(scratch);
  auto scales = reinterpret_cast<float*>(q + size_t(groups)*256);
  auto invalid = reinterpret_cast<int*>(scales+groups);
  int bad = 0;
  err = cudaMemcpyAsync(q,packed,size_t(groups)*260,cudaMemcpyHostToDevice,raw);
  if (err == cudaSuccess) err = cudaMemsetAsync(invalid,0,sizeof(int),raw);
  if (err == cudaSuccess) {
    convrot_i8_kernel<<<groups,64,0,raw>>>(q,scales,static_cast<half*>(w),invalid);
    err = cudaGetLastError();
  }
  if (err == cudaSuccess) err = cudaMemcpyAsync(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost,raw);
  const auto sync = cudaStreamSynchronize(raw);
  if (err != cudaSuccess) return onecat_cuda_status(err);
  if (sync != cudaSuccess) return onecat_cuda_status(sync);
  return bad ? ONECAT_ERR_INVALID_ARG : ONECAT_OK;
}

onecat_status_t onecat_lora_merge(OnecatSession sess, OnecatStream stream,
    void* w, void* scratch, const uint16_t* a, const uint16_t* b,
    int n, int k, int r, float gain) {
  if (!sess || !stream || !w || !scratch || !a || !b || n<=0 || k<=0 || r<=0 || !isfinite(gain))
    return ONECAT_ERR_INVALID_ARG;
  auto err = cudaSetDevice(sess->device_id);
  if (err != cudaSuccess) return onecat_cuda_status(err);
  auto raw = onecat_stream_raw(stream);
  auto status = cublasSetStream(sess->cublas, raw);
  if (status != CUBLAS_STATUS_SUCCESS) return onecat_cublas_status(status);
  auto invalid = static_cast<int*>(scratch);
  auto da = reinterpret_cast<half*>(invalid+4);
  auto db = da + size_t(r)*k;
  int bad = 0;
  err = cudaMemsetAsync(invalid, 0, sizeof(int), raw);
  if (err == cudaSuccess) err = cudaMemcpyAsync(da,a,size_t(r)*k*2,cudaMemcpyHostToDevice,raw);
  if (err == cudaSuccess) err = cudaMemcpyAsync(db,b,size_t(r)*n*2,cudaMemcpyHostToDevice,raw);
  const float beta = 1.0f;
  // 行主序 Wᵀ = Aᵀ Bᵀ；FP32 累加，直接写本卡 FP16 权重。
  if (err == cudaSuccess) status = cublasGemmEx(sess->cublas,CUBLAS_OP_N,CUBLAS_OP_N,
      k,n,r,&gain,da,CUDA_R_16F,k,db,CUDA_R_16F,r,&beta,w,CUDA_R_16F,k,
      CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  if (err == cudaSuccess && status == CUBLAS_STATUS_SUCCESS) {
    const size_t count = size_t(n)*k;
    lora_check<<<(count+255)/256,256,0,raw>>>(static_cast<half*>(w),count,invalid);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpyAsync(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost,raw);
  }
  const auto sync = cudaStreamSynchronize(raw);
  if (err != cudaSuccess) return onecat_cuda_status(err);
  if (sync != cudaSuccess) return onecat_cuda_status(sync);
  if (status != CUBLAS_STATUS_SUCCESS) return onecat_cublas_status(status);
  return bad ? ONECAT_ERR_INVALID_ARG : ONECAT_OK;
}


onecat_status_t onecat_gemm_fp16(OnecatSession sess,
                                 const OnecatGemmFp16Desc* desc,
                                 OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || stream == nullptr ||
      desc->m <= 0 || desc->n <= 0 ||
      (desc->k < 0 || (desc->k == 0 && (desc->bias == nullptr)))) {
    return ONECAT_ERR_INVALID_ARG;
  }
  // 本项目仅 FP16 数据路径；out_fp32 保留在 ABI 中但明确不支持。
  if (desc->out_fp32) {
    onecat_set_last_error("onecat_gemm_fp16: out_fp32 不在 FP16 数据路径内");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->c == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  // 会话绑定设备（上下文按线程），并设置 cuBLAS 流。
  if (cudaSetDevice(sess->device_id) != cudaSuccess) {
    return onecat_cuda_status(cudaGetLastError());
  }
  const cudaStream_t raw_stream = onecat_stream_raw(stream);
  const cublasStatus_t set_stream = cublasSetStream(sess->cublas, raw_stream);
  if (set_stream != CUBLAS_STATUS_SUCCESS) {
    return onecat_cublas_status(set_stream);
  }
  const int m = desc->m, n = desc->n, k = desc->k;
  half* c = reinterpret_cast<half*>(desc->c);
  if (k > 0) {
    if (desc->a == nullptr || desc->b == nullptr) {
      return ONECAT_ERR_INVALID_ARG;
    }
    // 行主序 C[M,N] = A[M,K]·B[N,K]ᵀ（FP32 累加、FP16 存取）。
    const void* a = desc->a;
    const void* b = desc->b;
    const float alpha = desc->alpha, beta = desc->beta;
    const cublasStatus_t st = cublasGemmEx(
        sess->cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b,
        CUDA_R_16F, k, a, CUDA_R_16F, k, &beta, desc->c, CUDA_R_16F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
      return onecat_cublas_status(st);
    }
  } else {
    // k == 0：c = beta·c（beta==0 时置零），无 GEMM。
    const long long total = static_cast<long long>(m) * n;
    // add_bias 的常见形式是 beta=1 且只加 bias：直接在一个内核里完成，
    // 避免先把整个输出缓冲重写一遍再读回来加 bias。
    if (!(desc->beta == 1.0f && desc->bias != nullptr)) {
      const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
      scale_kernel<<<blocks, kThreads, 0, raw_stream>>>(c, desc->beta, total);
      if (cudaGetLastError() != cudaSuccess) {
        return onecat_cuda_status(cudaGetLastError());
      }
    }
  }
  if (desc->bias != nullptr) {
    const long long total = static_cast<long long>(m) * n;
    const half* bias = reinterpret_cast<const half*>(desc->bias);
    const float bias_scale = k == 0 ? desc->alpha : 1.0f;
    if (n % 8 == 0 && aligned16(c) && aligned16(bias)) {
      const long long vecs = total / 8;
      const int blocks = static_cast<int>(
          std::min<long long>((vecs + kThreads - 1) / kThreads, 4096));
      bias_add_vec_kernel<<<blocks, kThreads, 0, raw_stream>>>(
          c, bias, vecs, n / 8, bias_scale);
    } else {
      const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
      bias_add_kernel<<<blocks, kThreads, 0, raw_stream>>>(
          c, bias, total, n, bias_scale);
    }
    if (cudaGetLastError() != cudaSuccess) {
      return onecat_cuda_status(cudaGetLastError());
    }
  }
  return ONECAT_OK;
}

onecat_status_t onecat_rms_norm_fp16(const OnecatRmsNormDesc* desc,
                                     OnecatStream stream) {
  if (desc == nullptr || desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr || stream == nullptr ||
      desc->num_tokens <= 0 || desc->hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  // 本项目只用标准 RMSNorm 路径（其余融合字段置空、gemma_style 假）。
  if (desc->gemma_style || desc->hidden_inout != nullptr ||
      desc->residual_inout != nullptr || desc->gate_z != nullptr) {
    onecat_set_last_error(
        "onecat_rms_norm_fp16: 仅支持标准路径（gemma_style=false 且融合字段为空）");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const dim3 grid(desc->num_tokens);
  const half* x = reinterpret_cast<const half*>(desc->input);
  const half* w = reinterpret_cast<const half*>(desc->weight);
  half* y = reinterpret_cast<half*>(desc->output);
  const cudaStream_t raw_stream = onecat_stream_raw(stream);
  if (desc->hidden_size % 8 == 0 && aligned16(x) && aligned16(w) &&
      aligned16(y)) {
    rms_norm_kernel<true><<<grid, kThreads, 0, raw_stream>>>(
        x, w, y, desc->hidden_size, desc->eps);
  } else {
    rms_norm_kernel<false><<<grid, kThreads, 0, raw_stream>>>(
        x, w, y, desc->hidden_size, desc->eps);
  }
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK
                                           : ONECAT_ERR_CUDA;
}

onecat_status_t onecat_silu_and_mul_fp16(const void* gate_up, void* output,
                                         int32_t num_tokens,
                                         int32_t intermediate_size, float limit,
                                         OnecatStream stream) {
  if (gate_up == nullptr || output == nullptr || stream == nullptr ||
      num_tokens <= 0 || intermediate_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const dim3 grid(num_tokens);
  if (intermediate_size % 8 == 0 && aligned16(gate_up) && aligned16(output)) {
    silu_mul_vec_kernel<<<grid, kThreads, 0, onecat_stream_raw(stream)>>>(
        reinterpret_cast<const half*>(gate_up),
        reinterpret_cast<half*>(output), intermediate_size, limit, 1.0f);
  } else {
    silu_mul_kernel<<<grid, kThreads, 0, onecat_stream_raw(stream)>>>(
        reinterpret_cast<const half*>(gate_up),
        reinterpret_cast<half*>(output), intermediate_size, limit, 1.0f);
  }
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_CUDA;
}

onecat_status_t h3rt_scale_fp16(void* data, long long count, float scale, OnecatStream stream) {
  if (!data || !stream || count <= 0 || !isfinite(scale)) return ONECAT_ERR_INVALID_ARG;
  scale_kernel<<<(count+kThreads-1)/kThreads, kThreads, 0, onecat_stream_raw(stream)>>>(
      static_cast<half*>(data), scale, count);
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_CUDA;
}

onecat_status_t h3rt_swiglu_scaled_fp16(const void* gate_up, void* output, int32_t rows,
                                        int32_t width, float scale, OnecatStream stream) {
  if (!gate_up || !output || !stream || rows <= 0 || width <= 0 || !isfinite(scale))
    return ONECAT_ERR_INVALID_ARG;
  if (width % 8 == 0 && aligned16(gate_up) && aligned16(output)) {
    silu_mul_vec_kernel<<<rows, kThreads, 0, onecat_stream_raw(stream)>>>(
        static_cast<const half*>(gate_up), static_cast<half*>(output), width,
        0.0f, scale);
  } else {
    silu_mul_kernel<<<rows, kThreads, 0, onecat_stream_raw(stream)>>>(
        static_cast<const half*>(gate_up), static_cast<half*>(output), width,
        0.0f, scale);
  }
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_CUDA;
}

onecat_status_t onecat_add_fp16(const void* a, const void* b, void* output,
                                long long numel, OnecatStream stream) {
  if (a == nullptr || b == nullptr || output == nullptr || stream == nullptr ||
      numel <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
  add_kernel<<<blocks, kThreads, 0, onecat_stream_raw(stream)>>>(
      reinterpret_cast<const half*>(a), reinterpret_cast<const half*>(b),
      reinterpret_cast<half*>(output), numel);
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_CUDA;
}

onecat_status_t onecat_vision_varlen_sdpa_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->q == nullptr || desc->k == nullptr ||
      desc->v == nullptr || desc->output == nullptr || desc->cu_seqlens == nullptr ||
      stream == nullptr || desc->total_tokens <= 0 || desc->num_images < 0 ||
      desc->num_heads <= 0 || desc->head_dim <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  float scale = desc->softmax_scale;
  if (scale <= 0.0f) {
    scale = 1.0f / sqrtf(static_cast<float>(desc->head_dim));
  }
  const int threads = ((desc->head_dim + 31) / 32) * 32;
  if (threads > 1024) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const dim3 grid(desc->total_tokens, desc->num_heads);
  sdpa_kernel<<<grid, threads, 0, onecat_stream_raw(stream)>>>(
      reinterpret_cast<const half*>(desc->q),
      reinterpret_cast<const half*>(desc->k),
      reinterpret_cast<const half*>(desc->v), desc->cu_seqlens,
      reinterpret_cast<half*>(desc->output), desc->num_images,
      desc->num_heads, desc->head_dim, scale);
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_CUDA;
}

}  // extern "C"
