// E 组稀疏注意力 SM70 执行内核（自包含实现）。
//
// 状态：已实现、未在本机编译（Mac 无 nvcc）； 在 sm_70 上编译并做
// 数值/性能集成测试。本文件只包含项目内 C 头 `h3rt.h` 与标准 CUDA 头，不依赖
// 1CatRT 的私有实现或其它外部库。
//
// 功能：
//   - `h3rt_sparse_attention_fp16`：块稀疏注意力。每个 CTA 为一个
//     `(head, 序列位置)`，一个 warp（32 线程）处理一行查询，lane l 持有
//     维度 {l,l+32,l+64,l+96}。只沿 `selection_ptr/selection_blocks` 给出的
//     已选键块遍历 K/V；未选键块不计算 token 级 QK 点积（真实跳块）。
//   - `tile_starts/tile_lengths/head_key_blocks` 来自 TileMap（或 Veda 每头
//     tiling），由调用方映射为设备端 i32；零长块与 `valid_mask=0` 的 token
//     一律跳过，空选块列表写零行（空块保护）。条件前缀块与对角块只要在
//     selection CSR 中即原样执行，内核不丢弃任何已选块。
//   - `Compensation::Pooled`：设备端三个辅助内核计算每块 Q 均值、K 均值
//     V 和、全局 K 均值与池化分数（FP32 内部统计），主内核再对未选非空块
//     逐个加入一个池化项（不遍历未选块的 token，不生成完整分数矩阵）。
//   - 普通的 `Compensation::Excluded` 只走选块 CSR，不分配池化
//     工作区。
//
// 形状/布局（全部行主序、设备端）：
//   - q/k/v/output：`[tokens, heads, 128]` FP16；q/k/v/output 指针 16 字节对齐。
//   - `token_order` 为 NULL 时使用恒等序；否则布局 `[heads, tokens]` i32，
//     `token_order[head*tokens+pos]` 是 tile 序位置 `pos` 对应的 packed 行号
//     （Veda 每头重排）；输出按同一映射写回 packed 行。
//   - `tile_starts/tile_lengths` 布局 `[heads, max_key_blocks]` i32；
//     `head_key_blocks[heads]` 是每头有效键块数（≤ max_key_blocks）。
//   - `selection_ptr` 长度 `heads*tokens+1`，`selection_blocks` 为已选块号
//     （每行严格升序）。`pooled_ptr/pooled_blocks` 仅在 Pooled 补偿时非空，
//     只列未选且非空的键块（池化项，不计算块内 token 点积）。
//   - `valid_mask[tokens]`：0/1 有效序列位置；0 不参与打分也不产生输出。
//   - `query_tiles[heads*tokens]`：池化统计查询块号（仅 Pooled 使用）。
//   - `key_mean`、`pooled_scores`、`value_sum` 为内部 FP32 辅助缓冲，仅
//     池化补偿使用；Q/K/V/输出数据路径始终为 FP16，FP32 只用于内部统计、
//     在线 softmax 最大值/和与加权累加。
//
// 错误与所有权：数据缓冲归调用方，工作区由主机启动器分配并保持到流完成；
// 本函数只入队，返回 H3RT_ERR_INVALID_ARG（参数/对齐不合法）或
// H3RT_ERR_CUDA（CUDA 启动错误）。sm_70 固定 FP16，无 CPU 回退。
//
#include "h3rt.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ABI：`h3rt_sparse_attention_desc` 声明在 `native/include/h3rt.h`，与 Rust
// `src/ops/sparse/device.rs` 的本地 repr(C) 逐字段同步，修改须两侧同改。

namespace {

constexpr int kHeadDim = 128;
constexpr int kDimGroups = 4;  // lane l 持有 l, l+32, l+64, l+96
constexpr int kThreads = 32;   // 一个 warp = 一行查询

__device__ __forceinline__ float butterfly_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

__host__ __device__ __forceinline__ bool aligned16(const void* pointer) {
  return (reinterpret_cast<uintptr_t>(pointer) & 15u) == 0u;
}

// 在线 softmax 加入一个已打分项：`score` 与 `weight` 为 f32，value 的四个
// 寄存器分量由各 lane 持有；更新顺序与主机参考相同。
__device__ __forceinline__ void online_add(float score, float weight,
                                           float v0, float v1, float v2,
                                           float v3, float* m, float* l,
                                           float* o) {
  if (score > *m) {
    const float rescale = (*m == -INFINITY) ? 0.0f : expf(*m - score);
    *m = score;
    *l *= rescale;
#pragma unroll
    for (int c = 0; c < kDimGroups; ++c) {
      o[c] *= rescale;
    }
  }
  const float p = expf(score - *m);
  *l += p * weight;
  const float v[kDimGroups] = {v0, v1, v2, v3};
#pragma unroll
  for (int c = 0; c < kDimGroups; ++c) {
    // 池化输入已是块内 V 之和，块长只计入分母。
    o[c] = fmaf(p, v[c], o[c]);
  }
}

// 每块 FP16 行累加为 FP32 均值/和（Pooled 补偿内部统计，恒等 token 序）。
// `divide` 为 1 时除以块长（Q/K 均值），为 0 时保留块内 V 和。
__global__ void __launch_bounds__(kHeadDim) pool_tiles_kernel(
    const half* __restrict__ x, float* __restrict__ out, int tokens, int heads,
    int blocks, const int* __restrict__ starts,
    const int* __restrict__ lengths, int divide) {
  const int head = blockIdx.y;
  const int block = blockIdx.x;
  const int d = threadIdx.x;
  if (head >= heads || block >= blocks) return;
  int start = starts[head * blocks + block];
  int length = lengths[head * blocks + block];
  if (start < 0) start = 0;
  if (length < 0) length = 0;
  if (start > tokens) start = tokens;
  int end = start + length;
  if (end > tokens) end = tokens;
  float sum = 0.0f;
  for (int pos = start; pos < end; ++pos) {
    sum += __half2float(x[((size_t)pos * heads + head) * kHeadDim + d]);
  }
  if (divide != 0 && end > start) {
    sum /= static_cast<float>(end - start);
  }
  out[((size_t)head * blocks + block) * kHeadDim + d] = sum;
}

// 每头所有键块均值的等权平均 M[d]（与主机参考 key_mean 一致）。
__global__ void __launch_bounds__(kHeadDim) pool_global_key_mean_kernel(
    const float* __restrict__ block_key, float* __restrict__ key_mean,
    int heads, int blocks) {
  const int head = blockIdx.x;
  const int d = threadIdx.x;
  if (head >= heads) return;
  float sum = 0.0f;
  for (int block = 0; block < blocks; ++block) {
    sum += block_key[((size_t)head * blocks + block) * kHeadDim + d];
  }
  key_mean[head * kHeadDim + d] =
      blocks > 0 ? sum / static_cast<float>(blocks) : 0.0f;
}

// 池化打分：pooled_scores[head, query_block, key_block]
//   = (C[qb] · (B[kb] − M)) * scale，f32 求和 + warp/CTA 归约。
__global__ void __launch_bounds__(kHeadDim) pool_scores_kernel(
    const float* __restrict__ centroid,
    const float* __restrict__ block_key,
    const float* __restrict__ key_mean, float* __restrict__ pooled_scores,
    int heads, int blocks, float scale) {
  __shared__ float reduce[kHeadDim];
  const int qb = blockIdx.x;
  const int kb = blockIdx.y;
  const int head = blockIdx.z;
  const int d = threadIdx.x;
  if (head >= heads || qb >= blocks || kb >= blocks) return;
  const float c = centroid[((size_t)head * blocks + qb) * kHeadDim + d];
  const float b = block_key[((size_t)head * blocks + kb) * kHeadDim + d];
  const float mean = key_mean[head * kHeadDim + d];
  reduce[d] = c * (b - mean);
  __syncthreads();
  for (int offset = kHeadDim / 2; offset > 0; offset >>= 1) {
    if (d < offset) reduce[d] += reduce[d + offset];
    __syncthreads();
  }
  if (d == 0) {
    pooled_scores[((size_t)head * blocks + qb) * blocks + kb] =
        reduce[0] * scale;
  }
}

// 主稀疏注意力内核。
__global__ void __launch_bounds__(kThreads) sparse_attention_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ output,
    const int* __restrict__ tile_starts,
    const int* __restrict__ tile_lengths,
    const int* __restrict__ head_key_blocks,
    const int* __restrict__ selection_ptr,
    const int* __restrict__ selection_blocks,
    const int* __restrict__ pooled_ptr,
    const int* __restrict__ pooled_blocks, const unsigned char* valid_mask,
    const int* __restrict__ query_tiles, const int* __restrict__ token_order,
    const float* __restrict__ key_mean, const float* __restrict__ pooled_scores,
    const float* __restrict__ value_sum, int tokens, int heads,
    int max_key_blocks, int pooled, float scale) {
  const int pos = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  if (pos >= tokens || head >= heads) return;

  const int order_index = head * tokens + pos;
  const int token = token_order != nullptr ? token_order[order_index] : pos;
  const bool valid = valid_mask[pos] != 0;
  const size_t out_base =
      ((size_t)token * heads + head) * kHeadDim + lane;
  if (!valid || token < 0 || token >= tokens) {
    output[out_base] = __float2half_rn(0.0f);
    output[out_base + 32] = __float2half_rn(0.0f);
    output[out_base + 64] = __float2half_rn(0.0f);
    output[out_base + 96] = __float2half_rn(0.0f);
    return;
  }

  const int blocks = head_key_blocks[head];
  const int tile_offset = head * max_key_blocks;

  float qreg[kDimGroups];
#pragma unroll
  for (int c = 0; c < kDimGroups; ++c) {
    qreg[c] = __half2float(
        q[((size_t)token * heads + head) * kHeadDim + lane + 32 * c]);
  }

  float m = -INFINITY;
  float lsum = 0.0f;
  float oreg[kDimGroups] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int pair = head * tokens + pos;
  const int sel_begin = selection_ptr[pair];
  const int sel_end = selection_ptr[pair + 1];
  for (int index = sel_begin; index < sel_end; ++index) {
    const int block = selection_blocks[index];
    if (block < 0 || block >= blocks) continue;
    // 条件前缀块与对角块由路由器写入 selection CSR，主内核不丢弃任何已选块。
    int start = tile_starts[tile_offset + block];
    int length = tile_lengths[tile_offset + block];
    if (length <= 0) continue;  // 空块保护（Veda 边缘空盒）。
    if (start < 0) start = 0;
    if (start > tokens) start = tokens;
    int end = start + length;
    if (end > tokens) end = tokens;
    for (int key_pos = start; key_pos < end; ++key_pos) {
      if (valid_mask[key_pos] == 0) continue;
      const int key_token = token_order != nullptr
                                ? token_order[head * tokens + key_pos]
                                : key_pos;
      if (key_token < 0 || key_token >= tokens) continue;
      const size_t key_base =
          ((size_t)key_token * heads + head) * kHeadDim + lane;
      float dot = 0.0f;
#pragma unroll
      for (int c = 0; c < kDimGroups; ++c) {
        float kval = __half2float(k[key_base + 32 * c]);
        if (pooled != 0) {
          kval -= key_mean[head * kHeadDim + lane + 32 * c];
        }
        dot = fmaf(qreg[c], kval, dot);
      }
      dot = butterfly_reduce(dot);
      float vreg[kDimGroups];
#pragma unroll
      for (int c = 0; c < kDimGroups; ++c) {
        vreg[c] = __half2float(v[key_base + 32 * c]);
      }
      online_add(dot * scale, 1.0f, vreg[0], vreg[1], vreg[2], vreg[3], &m,
                 &lsum, oreg);
    }
  }

  if (pooled != 0) {
    const int query_tile = query_tiles[pair];
    const int pool_begin = pooled_ptr[pair];
    const int pool_end = pooled_ptr[pair + 1];
    const int qb = max(0, min(query_tile, blocks - 1));
    for (int index = pool_begin; index < pool_end; ++index) {
      const int block = pooled_blocks[index];
      if (block < 0 || block >= blocks) continue;
      const int length = tile_lengths[tile_offset + block];
      if (length <= 0) continue;  // 空块不贡献池化项。
      const float score =
          pooled_scores[((size_t)head * blocks + qb) * blocks + block];
      const size_t vbase = ((size_t)head * blocks + block) * kHeadDim + lane;
      const float v0 = value_sum[vbase];
      const float v1 = value_sum[vbase + 32];
      const float v2 = value_sum[vbase + 64];
      const float v3 = value_sum[vbase + 96];
      online_add(score, static_cast<float>(length), v0, v1, v2, v3, &m, &lsum,
                 oreg);
    }
  }

  const float inverse = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  output[out_base] = __float2half_rn(oreg[0] * inverse);
  output[out_base + 32] = __float2half_rn(oreg[1] * inverse);
  output[out_base + 64] = __float2half_rn(oreg[2] * inverse);
  output[out_base + 96] = __float2half_rn(oreg[3] * inverse);
}

bool valid_dense_args(const h3rt_sparse_attention_desc* desc,
                      bool pooled) {
  return desc != nullptr && desc->q != nullptr && desc->k != nullptr &&
         desc->v != nullptr && desc->output != nullptr &&
         desc->tile_starts != nullptr && desc->tile_lengths != nullptr &&
         desc->head_key_blocks != nullptr && desc->selection_ptr != nullptr &&
         desc->selection_blocks != nullptr && desc->valid_mask != nullptr &&
         desc->stream != nullptr && desc->tokens > 0 && desc->heads > 0 &&
         desc->max_key_blocks > 0 && desc->prefix_tiles >= 0 &&
         desc->prefix_tiles <= desc->max_key_blocks &&
         (desc->compensation_pooled == 0 || desc->compensation_pooled == 1) &&
         aligned16(desc->q) && aligned16(desc->k) && aligned16(desc->v) &&
         aligned16(desc->output) &&
         (!pooled || (desc->pooled_ptr != nullptr &&
                      desc->pooled_blocks != nullptr &&
                      desc->query_tiles != nullptr &&
                      desc->workspace != nullptr &&
                      aligned16(desc->workspace))) &&
         (pooled == (desc->compensation_pooled != 0));
}

}  // namespace

extern "C" h3rt_status_t h3rt_sparse_attention_fp16(
    const h3rt_sparse_attention_desc* desc) {
  if (desc == nullptr) return H3RT_ERR_INVALID_ARG;
  const bool pooled = desc->compensation_pooled != 0;
  if (!valid_dense_args(desc, pooled)) return H3RT_ERR_INVALID_ARG;
  if (pooled && desc->token_order != nullptr) {
    // Pooled 统计只覆盖恒等 token 序；Veda 每头重排与 Pooled 不混用。
    return H3RT_ERR_UNSUPPORTED;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const int heads = desc->heads;
  const int blocks = desc->max_key_blocks;
  float* block_key = nullptr;
  float* centroid = nullptr;
  float* value_sum = nullptr;
  float* key_mean = nullptr;
  float* pooled_scores = nullptr;
  if (pooled) {
    // 工作区布局（f32）：block_key[heads,blocks,128]、
    // centroid[heads,blocks,128]、value_sum[heads,blocks,128]、
    // key_mean[heads,128]、pooled_scores[heads,blocks,blocks]。
    const size_t stat_elems = static_cast<size_t>(heads) * blocks * kHeadDim;
    float* work = reinterpret_cast<float*>(desc->workspace);
    block_key = work;
    centroid = block_key + stat_elems;
    value_sum = centroid + stat_elems;
    key_mean = value_sum + stat_elems;
    pooled_scores = key_mean + static_cast<size_t>(heads) * kHeadDim;
    const dim3 pool_grid(static_cast<unsigned>(blocks),
                         static_cast<unsigned>(heads), 1);
    pool_tiles_kernel<<<pool_grid, kHeadDim, 0, stream>>>(
        reinterpret_cast<const half*>(desc->q), centroid, desc->tokens, heads,
        blocks, desc->tile_starts, desc->tile_lengths, 1);
    pool_tiles_kernel<<<pool_grid, kHeadDim, 0, stream>>>(
        reinterpret_cast<const half*>(desc->k), block_key, desc->tokens, heads,
        blocks, desc->tile_starts, desc->tile_lengths, 1);
    pool_tiles_kernel<<<pool_grid, kHeadDim, 0, stream>>>(
        reinterpret_cast<const half*>(desc->v), value_sum, desc->tokens, heads,
        blocks, desc->tile_starts, desc->tile_lengths, 0);
    pool_global_key_mean_kernel<<<static_cast<unsigned>(heads), kHeadDim, 0,
                                  stream>>>(block_key, key_mean, heads, blocks);
    const dim3 score_grid(static_cast<unsigned>(blocks),
                          static_cast<unsigned>(blocks),
                          static_cast<unsigned>(heads));
    pool_scores_kernel<<<score_grid, kHeadDim, 0, stream>>>(
        centroid, block_key, key_mean, pooled_scores, heads, blocks,
        desc->softmax_scale);
  }
  const dim3 grid(static_cast<unsigned>(desc->tokens),
                  static_cast<unsigned>(heads), 1);
  sparse_attention_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const half*>(desc->q),
      reinterpret_cast<const half*>(desc->k),
      reinterpret_cast<const half*>(desc->v),
      reinterpret_cast<half*>(desc->output), desc->tile_starts,
      desc->tile_lengths, desc->head_key_blocks, desc->selection_ptr,
      desc->selection_blocks, desc->pooled_ptr, desc->pooled_blocks,
      desc->valid_mask, desc->query_tiles, desc->token_order, key_mean,
      pooled_scores, value_sum, desc->tokens, heads, blocks,
      desc->compensation_pooled, desc->softmax_scale);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
