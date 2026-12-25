// 补充内核（sm_70）：GPU 常驻 latent 的 Euler 更新。
//
// 功能：
//   - h3rt_euler_update_fp16：平铺签名（与 src/runtime/ffi.rs 逐字段一致）
//       latent[i] += (sigma_next − sigma) · velocity[i]
//     FP32 乘加累加、FP16 存取；latent/velocity 均为元素数 tokens（i64）
//     的一维 FP16，调用方保证 velocity 与 latent 同元素序。
//   - h3rt_vel_sign_euler_video_fp16：融合「unpatchify + 速度取负 + Euler」
//     单内核（视频 2×2 patch）：
//       latent[i] += (sigma_next − sigma) · ( − unpatchify(velocity)[i] )
//     velocity 为 patch-packed 原始投影行 [F, H/2, W/2, C·4]（未取负，见
//     dit/tp4 终层投影「读回时取负一次」约定），latent 为 [C, F, H, W]
//     原地更新。解包后只舍入一次，与「unpatchify + 逐元素取负 +
//     h3rt_euler_update_fp16」三步流水共用同一 FP16 舍入边界。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器。
//   - 形状/布局/单位/所有权：见 h3rt.h 描述符注释；tokens 为元素数，
//     sigma/sigma_next 为无量纲时间步；缓冲由调用方持有，本文件只在传入
//     stream 上入队。
//   - 调用方保证：数据指针 16 字节对齐、stream 非空且非默认流、
//     height/width 为偶数、latent 与 velocity 不重叠（euler）；本文件做
//     防御性校验（含对齐与偶数），失败返回 H3RT_ERR_INVALID_ARG；CUDA
//     错误返回 H3RT_ERR_CUDA。
//   - 不检查、不终止、不驱逐其他用户 GPU 进程；调用方显式传
//     CUDA_VISIBLE_DEVICES。

#include "h3rt.h"

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;  // 每 block 线程数（8 warp）

/// 数据指针 16 字节对齐检查（调用方契约，防御性复核）。
inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

/// Euler 更新：一维元素数 total，grid-stride 循环。
__global__ void __launch_bounds__(kThreads) euler_kernel(
    half* __restrict__ latent, const half* __restrict__ velocity,
    float sigma, float sigma_next, long long total) {
  const float delta = sigma_next - sigma;
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads +
                        static_cast<long long>(threadIdx.x);
       i < total; i += static_cast<long long>(gridDim.x) * kThreads) {
    const float x = __half2float(latent[i]);
    const float v = __half2float(velocity[i]);
    latent[i] = __float2half_rn(x + delta * v);
  }
}

/// 视频 latent 索引分解：latent 一维下标 = ((c·F+f)·H+y)·W+x。
/// 返回 patch 坐标（py, px）与块内坐标（oy, ox）、通道 c、帧 f。
struct VideoLatentIdx {
  int c, f, y, x;
};

__device__ __forceinline__ VideoLatentIdx decompose_latent(
    long long idx, int C, int F, int H, int W) {
  VideoLatentIdx r;
  long long t = idx;
  r.x = static_cast<int>(t % W);
  t /= W;
  r.y = static_cast<int>(t % H);
  t /= H;
  r.f = static_cast<int>(t % F);
  t /= F;
  r.c = static_cast<int>(t);
  return r;
}

/// 视频 latent 一维下标（从 c/f/y/x 合成）。
/// 由 patch 坐标合成 velocity 行一维下标（row 行主序，块内列序）：
/// row = f·(H/2)·(W/2) + py·(W/2) + px，col = c·4 + oy·2 + ox。
__device__ __forceinline__ long long compose_velocity_row(
    int c, int f, int py, int px, int oy, int ox, int C, int H, int W) {
  const long long row =
      static_cast<long long>(f) * (H / 2) * (W / 2) +
      static_cast<long long>(py) * (W / 2) + px;
  const long long col = static_cast<long long>(c) * 4 + oy * 2 + ox;
  return row * (static_cast<long long>(C) * 4) + col;
}

/// 融合 unpatchify + 取负 + Euler：一维元素数 total（latent 元素数）。
__global__ void __launch_bounds__(kThreads) vel_sign_euler_kernel(
    half* __restrict__ latent, const half* __restrict__ velocity, int C,
    int F, int H, int W, float sigma, float sigma_next, long long total) {
  const float delta = sigma_next - sigma;
  for (long long i = static_cast<long long>(blockIdx.x) * kThreads +
                        static_cast<long long>(threadIdx.x);
       i < total; i += static_cast<long long>(gridDim.x) * kThreads) {
    const VideoLatentIdx p = decompose_latent(i, C, F, H, W);
    const int py = p.y >> 1;
    const int px = p.x >> 1;
    const int oy = p.y & 1;
    const int ox = p.x & 1;
    const long long vidx =
        compose_velocity_row(p.c, p.f, py, px, oy, ox, C, H, W);
    const float x = __half2float(latent[i]);
    const float v = __half2float(velocity[vidx]);
    latent[i] = __float2half_rn(x + delta * (-v));
  }
}

inline bool valid_video_dims(const int c, const int f, const int h,
                             const int w) {
  return c > 0 && f > 0 && h > 0 && w > 0 && (h % 2 == 0) && (w % 2 == 0);
}

}  // namespace

extern "C" h3rt_status_t h3rt_euler_update_fp16(void* latent,
                                                const void* velocity,
                                                float sigma, float sigma_next,
                                                long long tokens,
                                                void* stream) {
  if (latent == nullptr || velocity == nullptr || stream == nullptr ||
      tokens <= 0 || !aligned16(latent) || !aligned16(velocity)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const long long total = tokens;
  const int blocks =
      static_cast<int>((total + kThreads - 1) / kThreads);
  euler_kernel<<<blocks, kThreads, 0, cs>>>(
      reinterpret_cast<half*>(latent), reinterpret_cast<const half*>(velocity),
      sigma, sigma_next, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_vel_sign_euler_video_fp16(
    const h3rt_vel_sign_euler_video_desc* desc) {
  if (desc == nullptr || desc->latent_inout == nullptr ||
      desc->velocity == nullptr || desc->stream == nullptr ||
      !valid_video_dims(desc->channels, desc->frames, desc->height,
                        desc->width) ||
      !aligned16(desc->latent_inout) || !aligned16(desc->velocity)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long total =
      static_cast<long long>(desc->channels) * desc->frames * desc->height *
      desc->width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(desc->stream);
  vel_sign_euler_kernel<<<blocks, kThreads, 0, cs>>>(
      reinterpret_cast<half*>(desc->latent_inout),
      reinterpret_cast<const half*>(desc->velocity), desc->channels,
      desc->frames, desc->height, desc->width, desc->sigma,
      desc->sigma_next, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
