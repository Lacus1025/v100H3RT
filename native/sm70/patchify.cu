// 补充内核（sm_70）：视频 latent 的 2×2 patch 互逆变换。
//
// 功能：
//   - h3rt_patchify_video_fp16：latent [C, F, H, W] → token 行
//     [F, H/2, W/2, C·4]，行序 帧 → patch_y → patch_x → 通道 → 块内
//     (oy, ox)，元素 latent[((c·F+f)·H+y)·W+x]，y=py·2+oy，x=px·2+ox。
//   - h3rt_unpatchify_video_fp16：token 行 → latent [C, F, H, W]，
//     patchify 的逆（unpack(pack(x)) == x，元素数不变）。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径（纯搬运，无精度选择器）；
//     无 CPU 回退。
//   - 形状/布局/单位/所有权：见 h3rt.h 描述符注释；channels/frames/
//     height/width 为元素维，height/width 必须为偶数（2×2 patch）；
//     输出元素数 = C·F·H·W（与输入相同）。缓冲由调用方持有，本文件只在
//     传入 stream 上入队。
//   - 调用方保证：数据指针 16 字节对齐、stream 非空且非默认流、
//     height/width 为偶数；本文件做防御性校验（含对齐与偶数），失败返回
//     H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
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

inline bool valid_video_dims(const int c, const int f, const int h,
                             const int w) {
  return c > 0 && f > 0 && h > 0 && w > 0 && (h % 2 == 0) && (w % 2 == 0);
}

/// patchify：输出行一维下标 idx → latent 一维下标。
/// 输出布局 [F, H/2, W/2, C·4]：col = c·4 + oy·2 + ox，
/// row = f·(H/2)·(W/2) + py·(W/2) + px。
__global__ void __launch_bounds__(kThreads) patchify_kernel(
    const half* __restrict__ latent, half* __restrict__ rows, int C, int F,
    int H, int W, long long total) {
  const int Hp = H >> 1;
  const int Wp = W >> 1;
  const long long rowc = static_cast<long long>(C) * 4;
  for (long long idx = static_cast<long long>(blockIdx.x) * kThreads +
                           static_cast<long long>(threadIdx.x);
       idx < total; idx += static_cast<long long>(gridDim.x) * kThreads) {
    long long t = idx;
    const int col = static_cast<int>(t % rowc);
    t /= rowc;
    const int row = static_cast<int>(t);
    const int ox = col & 1;
    const int oy = (col >> 1) & 1;
    const int c = col >> 2;
    const int px = row % Wp;
    const int py = (row / Wp) % Hp;
    const int f = row / (Wp * Hp);
    const int y = py * 2 + oy;
    const int x = px * 2 + ox;
    const long long lidx = (((static_cast<long long>(c) * F + f) * H + y) *
                          W) +
                           x;
    rows[idx] = latent[lidx];
  }
}

/// unpatchify：latent 一维下标 idx → 输出行一维下标（patchify 的逆）。
__global__ void __launch_bounds__(kThreads) unpatchify_kernel(
    const half* __restrict__ rows, half* __restrict__ latent, int C, int F,
    int H, int W, long long total) {
  const int Hp = H >> 1;
  const int Wp = W >> 1;
  const long long rowc = static_cast<long long>(C) * 4;
  for (long long idx = static_cast<long long>(blockIdx.x) * kThreads +
                           static_cast<long long>(threadIdx.x);
       idx < total; idx += static_cast<long long>(gridDim.x) * kThreads) {
    long long t = idx;
    const int x = static_cast<int>(t % W);
    t /= W;
    const int y = static_cast<int>(t % H);
    t /= H;
    const int f = static_cast<int>(t % F);
    t /= F;
    const int c = static_cast<int>(t);
    const int py = y >> 1;
    const int px = x >> 1;
    const int oy = y & 1;
    const int ox = x & 1;
    const long long row =
        static_cast<long long>(f) * Wp * Hp + static_cast<long long>(py) * Wp +
        px;
    const int col = c * 4 + oy * 2 + ox;
    const long long ridx = row * rowc + col;
    latent[idx] = rows[ridx];
  }
}

}  // namespace

extern "C" h3rt_status_t h3rt_patchify_video_fp16(
    const h3rt_patchify_video_desc* desc) {
  if (desc == nullptr || desc->latent == nullptr || desc->rows == nullptr ||
      desc->stream == nullptr ||
      !valid_video_dims(desc->channels, desc->frames, desc->height,
                        desc->width) ||
      !aligned16(desc->latent) || !aligned16(desc->rows)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long total =
      static_cast<long long>(desc->channels) * desc->frames * desc->height *
      desc->width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(desc->stream);
  patchify_kernel<<<blocks, kThreads, 0, cs>>>(
      reinterpret_cast<const half*>(desc->latent),
      reinterpret_cast<half*>(desc->rows), desc->channels, desc->frames,
      desc->height, desc->width, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_unpatchify_video_fp16(
    const h3rt_unpatchify_video_desc* desc) {
  if (desc == nullptr || desc->rows == nullptr || desc->latent == nullptr ||
      desc->stream == nullptr ||
      !valid_video_dims(desc->channels, desc->frames, desc->height,
                        desc->width) ||
      !aligned16(desc->rows) || !aligned16(desc->latent)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long total =
      static_cast<long long>(desc->channels) * desc->frames * desc->height *
      desc->width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(desc->stream);
  unpatchify_kernel<<<blocks, kThreads, 0, cs>>>(
      reinterpret_cast<const half*>(desc->rows),
      reinterpret_cast<half*>(desc->latent), desc->channels, desc->frames,
      desc->height, desc->width, total);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
