// 补充内核（sm_70）：VAE 输入打包、像素反铺/融合/输出与布局转换。
//
// 功能（与 src/vae/video.rs、src/vae/audio.rs 主机参考逐式对应）：
//   - h3rt_media_tile_gather_fp16：latent [C,F,H,W]（已反归一化）→ 单 tile
//       行 [patches, C]，帧序 f→y→x；越界 latent 帧取末帧（TemporalPlan 补帧）。
//   - h3rt_media_unpatchify_blend_fp16：逐 tile 投影特征
//       [tiles*tile_tokens, features] → 原始 canvas [3, canvas_frames, H, W]；
//       像素归属最后一个 start ≤ 坐标的 tile，先与上方 tile 竖直线性融合
//       （w = 行/竖直重叠），再与左方 tile 水平融合（w = 列/水平重叠），
//       与 video.rs unpatchify_blend（mmh3 unpatchify_blend_kernel）一致。
//   - h3rt_media_temporal_emit_fp16：canvas 段 → 输出平面 [3, F_total, H, W]；
//       前 overlap_frames 帧与上片尾段按 w = 帧序/overlap_frames 线性融合，
//       再像素映射 clamp(v·σ_c + μ_c, 0, 1)（出处 mmh3 write_frames_kernel）。
//   - h3rt_media_overlap_save_fp16：保存本片尾段原始 canvas 到重叠缓冲。
//   - h3rt_media_audio_denorm_transpose_fp16：音频 latent [C,2,F] →
//       逐声道行 [sides, F, C]，融合反归一化 x·σ_c + μ_c。
//   - h3rt_media_encoder_scatter_fp16：音频编码器输出行 [F, C] 散布回
//       [C, sides, F]，可选融合归一化 (x−μ_c)/σ_c。
//   - h3rt_media_transpose_plane_channel_fp16：[plane, C] → [C, plane]
//       （视频编码器后验 mean 转通道优先 latent）。
//   - h3rt_media_pixel_norm_fp16：视频编码器输入像素 (v−μ_{i%3})/σ_{i%3}。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部累计/像素映射；
//     无 CPU 回退、无精度选择器。
//   - pixel_mean/std 等常量为 FP32 设备数组（内部数值）；调用方保证指针
//     16 字节对齐、stream 非空且非默认流；本文件做防御性校验，失败返回
//     H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
//   - 空间 patch 固定 16（SPATIAL_RATIO）；描述符结构为本文件私有
//     集成时并入 native/include/h3rt.h，字段序与 src/vae/abi.rs 一一对应）。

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

constexpr int kPatch = 16;
constexpr int kChannels = 3;

// ---------------------------------------------------------------------------
// tile_gather：latent [C,F,H,W] → [patches, C]
// ---------------------------------------------------------------------------
__global__ void tile_gather_kernel(const half *latent, half *out, int channels, int frames,
                                   int latent_h, int latent_w, int tile_h, int tile_w,
                                   int start_y, int start_x, int first, int count) {
  const long total = static_cast<long>(count) * tile_h * tile_w * channels;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % channels);
  const long token = i / channels;
  const int x = static_cast<int>(token % tile_w);
  const long tmp = token / tile_w;
  const int y = static_cast<int>(tmp % tile_h);
  const int f = static_cast<int>(tmp / tile_h);
  const int source = (first + f) < (frames - 1) ? (first + f) : (frames - 1);
  const long index =
      (((static_cast<long>(c) * frames + source) * latent_h + (start_y + y)) * latent_w +
       (start_x + x));
  out[i] = latent[index];
}

// ---------------------------------------------------------------------------
// unpatchify_blend：逐 tile 投影 → 原始 canvas（竖直后水平线性融合）
// ---------------------------------------------------------------------------
__device__ __forceinline__ float tile_pixel(const half *projected, long long tile,
                                            int tile_tokens, long long features, int tile_h,
                                            int tile_w, int patch_frames, int channel, int frame,
                                            int row, int col) {
  const long long token =
      (static_cast<long long>(frame / patch_frames) * tile_h + row / kPatch) * tile_w +
      col / kPatch;
  const long long feature =
      ((static_cast<long long>(channel) * patch_frames + frame % patch_frames) * kPatch +
       row % kPatch) *
          kPatch +
      col % kPatch;
  return __half2float(projected[(tile * tile_tokens + token) * features + feature]);
}

__global__ void unpatchify_blend_kernel(const half *projected, half *out, const int *row_starts,
                                        const int *row_overlaps, int tiles_y, const int *col_starts,
                                        const int *col_overlaps, int tiles_x, int canvas_frames,
                                        int height, int width, int tile_h, int tile_w,
                                        int tile_tokens, int patch_frames, int blend4) {
  const long long plane = static_cast<long long>(height) * width;
  const long long total = static_cast<long long>(kChannels) * canvas_frames * plane;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long pixel = i % plane;
  const long long cf = i / plane;
  const int frame = static_cast<int>(cf % canvas_frames);
  const int channel = static_cast<int>(cf / canvas_frames);
  const int y = static_cast<int>(pixel / width);
  const int x = static_cast<int>(pixel % width);
  const long long features = static_cast<long long>(kChannels) * patch_frames * kPatch * kPatch;

  int tile_row = 0;
  while (tile_row + 1 < tiles_y && row_starts[tile_row + 1] <= y) ++tile_row;
  int tile_col = 0;
  while (tile_col + 1 < tiles_x && col_starts[tile_col + 1] <= x) ++tile_col;
  const int row = y - row_starts[tile_row];
  const int col = x - col_starts[tile_col];
  const long long tile = static_cast<long long>(tile_row) * tiles_x + tile_col;
  float value = tile_pixel(projected, tile, tile_tokens, features, tile_h, tile_w, patch_frames,
                           channel, frame, row, col);
  if (tile_row > 0 && row < row_overlaps[tile_row - 1]) {
    const int extent = row_overlaps[tile_row - 1];
    const float above = tile_pixel(projected, tile - tiles_x, tile_tokens, features, tile_h,
                                   tile_w, patch_frames, channel, frame,
                                   tile_h * kPatch - extent + row, col);
    const float w = static_cast<float>(row) / static_cast<float>(extent);
    value = above * (1.0f - w) + value * w;
  }
  if (tile_col > 0 && col < col_overlaps[tile_col - 1]) {
    const int extent = col_overlaps[tile_col - 1];
    float left = tile_pixel(projected, tile - 1, tile_tokens, features, tile_h,
                            tile_w, patch_frames, channel, frame, row,
                            tile_w * kPatch - extent + col);
    // 交叉区左右两列均先做垂直插值，避免在新 tile 左上角跳过对角块。
    if (blend4 && tile_row > 0 && row < row_overlaps[tile_row - 1]) {
      int ey = row_overlaps[tile_row - 1];
      float diag = tile_pixel(projected, tile - tiles_x - 1, tile_tokens,
                              features, tile_h, tile_w, patch_frames, channel,
                              frame, tile_h * kPatch - ey + row,
                              tile_w * kPatch - extent + col);
      float wy = float(row) / ey;
      left = diag * (1.f - wy) + left * wy;
    }
    const float w = static_cast<float>(col) / static_cast<float>(extent);
    value = left * (1.0f - w) + value * w;
  }
  out[i] = __float2half(value);
}

// ---------------------------------------------------------------------------
// temporal_emit：canvas 段 → 输出平面（可选重叠融合 + 像素映射）
// ---------------------------------------------------------------------------
__global__ void temporal_emit_kernel(const half *canvas, half *out, const float *pixel_mean,
                                     const float *pixel_std, int canvas_frames, int height,
                                     int width, int first, int count, int out_frames,
                                     int out_offset, const half *overlap, int blend,
                                     int overlap_frames) {
  const long plane = static_cast<long>(height) * width;
  const long total = static_cast<long>(kChannels) * count * plane;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long pixel = i % plane;
  const long cf = i / plane;
  const int frame = static_cast<int>(cf % count);
  const int channel = static_cast<int>(cf / count);
  float value = __half2float(
      canvas[(static_cast<long>(channel) * canvas_frames + (first + frame)) * plane + pixel]);
  if (blend != 0 && overlap != nullptr && frame < overlap_frames) {
    const float w = static_cast<float>(frame) / static_cast<float>(overlap_frames);
    const float previous = __half2float(
        overlap[(static_cast<long>(channel) * overlap_frames + frame) * plane + pixel]);
    value = previous * (1.0f - w) + value * w;
  }
  const float mapped = value * pixel_std[channel] + pixel_mean[channel];
  const float clamped = isfinite(mapped) ? fminf(fmaxf(mapped, 0.0f), 1.0f) : mapped;
  out[(static_cast<long>(channel) * out_frames + (out_offset + frame)) * plane + pixel] =
      __float2half(clamped);
}

__global__ void overlap_save_kernel(const half *canvas, half *overlap, int canvas_frames,
                                    int height, int width, int tail_first, int tail_count,
                                    int overlap_frames) {
  const long plane = static_cast<long>(height) * width;
  const long total = static_cast<long>(kChannels) * tail_count * plane;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long pixel = i % plane;
  const long cf = i / plane;
  const int frame = static_cast<int>(cf % tail_count);
  const int channel = static_cast<int>(cf / tail_count);
  overlap[(static_cast<long>(channel) * overlap_frames + frame) * plane + pixel] =
      canvas[(static_cast<long>(channel) * canvas_frames + (tail_first + frame)) * plane + pixel];
}

// ---------------------------------------------------------------------------
// 音频 latent 反归一化 + [C, sides, F] → [sides, F, C]
// ---------------------------------------------------------------------------
__global__ void audio_denorm_transpose_kernel(const half *x, half *out, const float *mean,
                                              const float *std, int channels, int sides,
                                              int frames) {
  const long total = static_cast<long>(sides) * frames * channels;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % channels);
  const long row = i / channels;
  const int frame = static_cast<int>(row % frames);
  const int side = static_cast<int>(row / frames);
  const long source = (static_cast<long>(c) * sides + side) * frames + frame;
  const float value = __half2float(x[source]) * std[c] + mean[c];
  out[i] = __float2half(value);
}

// ---------------------------------------------------------------------------
// 音频编码器输出行 [F, C] → [C, sides, F]（可选归一化）
// ---------------------------------------------------------------------------
__global__ void encoder_scatter_kernel(const half *rows, half *out, const float *mean,
                                       const float *std, int channels, int sides, int frames,
                                       int side, int normalize) {
  const long total = static_cast<long>(frames) * channels;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % channels);
  const int frame = static_cast<int>(i / channels);
  float value = __half2float(rows[i]);
  if (normalize != 0) value = (value - mean[c]) / std[c];
  out[(static_cast<long>(c) * sides + side) * frames + frame] = __float2half(value);
}

// ---------------------------------------------------------------------------
// [plane, C] → [C, plane]
// ---------------------------------------------------------------------------
__global__ void transpose_plane_channel_kernel(const half *x, half *out, int rows, int cols) {
  const long total = static_cast<long>(rows) * cols;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % cols);
  const int r = static_cast<int>(i / cols);
  out[static_cast<long>(c) * rows + r] = x[i];
}

// ---------------------------------------------------------------------------
// 像素输入归一化（每 3 通道循环 μ/σ）
// ---------------------------------------------------------------------------
__global__ void pixel_norm_kernel(const half *x, half *out, long n, const float *mean3,
                                  const float *std3) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = static_cast<int>(i % 3);
  out[i] = __float2half((__half2float(x[i]) - mean3[c]) / std3[c]);
}

}  // namespace

// ---------------------------------------------------------------------------
// 描述符（字段序同步 src/vae/abi.rs）
// ---------------------------------------------------------------------------
typedef struct {
  const void *latent;  // [channels, frames, latent_h, latent_w] FP16
  void *out;           // [count·tile_h·tile_w, channels] FP16
  int channels;
  int frames;
  int latent_h;
  int latent_w;
  int tile_h;
  int tile_w;
  int start_y;
  int start_x;
  int first;
  int count;
  void *stream;
} h3rt_media_tile_gather_desc;

typedef struct {
  const void *projected;  // [tiles·tile_tokens, features] FP16
  void *out;              // [3, canvas_frames, height, width] FP16
  const int *row_starts;  // [tiles_y] 设备 i32
  const int *row_overlaps; // [tiles_y − 1] 设备 i32
  int tiles_y;
  const int *col_starts;  // [tiles_x]
  const int *col_overlaps; // [tiles_x − 1]
  int tiles_x;
  int canvas_frames;
  int height;
  int width;
  int tile_h;
  int tile_w;
  int tile_tokens;
  int patch_frames;
  int blend4;
  void *stream;
} h3rt_media_unpatchify_blend_desc;

typedef struct {
  const void *canvas;       // [3, canvas_frames, height, width] FP16
  void *out;                // [3, out_frames, height, width] FP16
  const float *pixel_mean;  // [3] FP32 设备数组
  const float *pixel_std;   // [3] FP32 设备数组
  int canvas_frames;
  int height;
  int width;
  int first;
  int count;
  int out_frames;
  int out_offset;
  const void *overlap;      // [3, overlap_frames, height, width] FP16（blend=0 时可空）
  int blend;
  int overlap_frames;
  void *stream;
} h3rt_media_temporal_emit_desc;

typedef struct {
  const void *canvas;  // [3, canvas_frames, height, width] FP16
  void *overlap;       // [3, overlap_frames, height, width] FP16
  int canvas_frames;
  int height;
  int width;
  int tail_first;
  int tail_count;
  int overlap_frames;
  void *stream;
} h3rt_media_overlap_save_desc;

typedef struct {
  const void *x;       // [channels, sides, frames] FP16
  void *out;           // [sides, frames, channels] FP16
  const float *mean;   // [channels] FP32
  const float *std;    // [channels] FP32
  int channels;
  int sides;
  int frames;
  void *stream;
} h3rt_media_audio_denorm_transpose_desc;

typedef struct {
  const void *rows;    // [frames, channels] FP16
  void *out;           // [channels, sides, frames] FP16
  const float *mean;   // [channels] FP32
  const float *std;    // [channels] FP32
  int channels;
  int sides;
  int frames;
  int side;
  int normalize;
  void *stream;
} h3rt_media_encoder_scatter_desc;

typedef struct {
  const void *x;  // [rows, cols] FP16
  void *out;      // [cols, rows] FP16
  int rows;
  int cols;
  void *stream;
} h3rt_media_transpose_plane_channel_desc;

typedef struct {
  const void *x;        // [n] FP16
  void *out;            // [n] FP16
  long n;
  const float *mean3;   // [3] FP32
  const float *std3;    // [3] FP32
  void *stream;
} h3rt_media_pixel_norm_desc;

extern "C" h3rt_status_t h3rt_media_tile_gather_fp16(const h3rt_media_tile_gather_desc *desc) {
  if (desc == nullptr || desc->latent == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->channels <= 0 || desc->frames <= 0 ||
      desc->latent_h <= 0 || desc->latent_w <= 0 || desc->tile_h <= 0 || desc->tile_w <= 0 ||
      desc->start_y < 0 || desc->start_x < 0 || desc->first < 0 || desc->count <= 0 ||
      desc->start_y + desc->tile_h > desc->latent_h ||
      desc->start_x + desc->tile_w > desc->latent_w || desc->first >= desc->frames) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(desc->count) * desc->tile_h * desc->tile_w * desc->channels;
  const long blocks = (total + 255) / 256;
  tile_gather_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                       static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->latent), reinterpret_cast<half *>(desc->out),
      desc->channels, desc->frames, desc->latent_h, desc->latent_w, desc->tile_h, desc->tile_w,
      desc->start_y, desc->start_x, desc->first, desc->count);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_unpatchify_blend_fp16(
    const h3rt_media_unpatchify_blend_desc *desc) {
  if (desc == nullptr || desc->projected == nullptr || desc->out == nullptr ||
      desc->row_starts == nullptr || desc->col_starts == nullptr || desc->stream == nullptr ||
      desc->tiles_y <= 0 || desc->tiles_x <= 0 || desc->canvas_frames <= 0 ||
      desc->height <= 0 || desc->width <= 0 || desc->tile_h <= 0 || desc->tile_w <= 0 ||
      desc->tile_tokens <= 0 || desc->patch_frames <= 0 ||
      (desc->tiles_y > 1 && desc->row_overlaps == nullptr) ||
      (desc->tiles_x > 1 && desc->col_overlaps == nullptr)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long plane = static_cast<long long>(desc->height) * desc->width;
  const long long total = static_cast<long long>(kChannels) * desc->canvas_frames * plane;
  const long long blocks = (total + 255) / 256;
  unpatchify_blend_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                            static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->projected), reinterpret_cast<half *>(desc->out),
      desc->row_starts, desc->row_overlaps, desc->tiles_y, desc->col_starts, desc->col_overlaps,
      desc->tiles_x, desc->canvas_frames, desc->height, desc->width, desc->tile_h, desc->tile_w,
      desc->tile_tokens, desc->patch_frames, desc->blend4);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_temporal_emit_fp16(const h3rt_media_temporal_emit_desc *desc) {
  if (desc == nullptr || desc->canvas == nullptr || desc->out == nullptr ||
      desc->pixel_mean == nullptr || desc->pixel_std == nullptr || desc->stream == nullptr ||
      desc->canvas_frames <= 0 || desc->height <= 0 || desc->width <= 0 || desc->first < 0 ||
      desc->count <= 0 || desc->first + desc->count > desc->canvas_frames ||
      desc->out_frames <= 0 || desc->out_offset < 0 ||
      desc->out_offset + desc->count > desc->out_frames || desc->blend < 0 || desc->blend > 1 ||
      (desc->blend != 0 && (desc->overlap == nullptr || desc->overlap_frames <= 0))) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(kChannels) * desc->count * desc->height * desc->width;
  const long blocks = (total + 255) / 256;
  temporal_emit_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                         static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->canvas), reinterpret_cast<half *>(desc->out),
      desc->pixel_mean, desc->pixel_std, desc->canvas_frames, desc->height, desc->width,
      desc->first, desc->count, desc->out_frames, desc->out_offset,
      reinterpret_cast<const half *>(desc->overlap), desc->blend, desc->overlap_frames);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_overlap_save_fp16(const h3rt_media_overlap_save_desc *desc) {
  if (desc == nullptr || desc->canvas == nullptr || desc->overlap == nullptr ||
      desc->stream == nullptr || desc->canvas_frames <= 0 || desc->height <= 0 ||
      desc->width <= 0 || desc->tail_first < 0 || desc->tail_count <= 0 ||
      desc->tail_count > desc->overlap_frames || desc->overlap_frames <= 0 ||
      desc->tail_first + desc->tail_count > desc->canvas_frames) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(kChannels) * desc->tail_count * desc->height * desc->width;
  const long blocks = (total + 255) / 256;
  overlap_save_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                        static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->canvas), reinterpret_cast<half *>(desc->overlap),
      desc->canvas_frames, desc->height, desc->width, desc->tail_first, desc->tail_count,
      desc->overlap_frames);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_audio_denorm_transpose_fp16(
    const h3rt_media_audio_denorm_transpose_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr || desc->mean == nullptr ||
      desc->std == nullptr || desc->stream == nullptr || desc->channels <= 0 ||
      desc->sides <= 0 || desc->frames <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(desc->sides) * desc->frames * desc->channels;
  const long blocks = (total + 255) / 256;
  audio_denorm_transpose_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                                  static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), reinterpret_cast<half *>(desc->out), desc->mean,
      desc->std, desc->channels, desc->sides, desc->frames);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_encoder_scatter_fp16(
    const h3rt_media_encoder_scatter_desc *desc) {
  if (desc == nullptr || desc->rows == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->channels <= 0 || desc->sides <= 0 || desc->frames <= 0 ||
      desc->side < 0 || desc->side >= desc->sides || desc->normalize < 0 ||
      desc->normalize > 1 || (desc->normalize != 0 && (desc->mean == nullptr || desc->std == nullptr))) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(desc->frames) * desc->channels;
  const long blocks = (total + 255) / 256;
  encoder_scatter_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                           static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->rows), reinterpret_cast<half *>(desc->out), desc->mean,
      desc->std, desc->channels, desc->sides, desc->frames, desc->side, desc->normalize);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_transpose_plane_channel_fp16(
    const h3rt_media_transpose_plane_channel_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr ||
      desc->stream == nullptr || desc->rows <= 0 || desc->cols <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long total = static_cast<long>(desc->rows) * desc->cols;
  const long blocks = (total + 255) / 256;
  transpose_plane_channel_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                                   static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), reinterpret_cast<half *>(desc->out), desc->rows,
      desc->cols);
  return check_cuda();
}

extern "C" h3rt_status_t h3rt_media_pixel_norm_fp16(const h3rt_media_pixel_norm_desc *desc) {
  if (desc == nullptr || desc->x == nullptr || desc->out == nullptr || desc->mean3 == nullptr ||
      desc->std3 == nullptr || desc->stream == nullptr || desc->n <= 0) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long blocks = (desc->n + 255) / 256;
  pixel_norm_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                      static_cast<cudaStream_t>(desc->stream)>>>(
      reinterpret_cast<const half *>(desc->x), reinterpret_cast<half *>(desc->out), desc->n,
      desc->mean3, desc->std3);
  return check_cuda();
}
