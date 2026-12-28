// 补充内核（sm_70）：Volta 分块 Flash Attention 与 split-KV。
//
// 在 V100 上用于整段稠密注意力； 仅为候选。
//
// 功能：
//   - h3rt_flash_attention_fp16：T≥64 且 Q/K/V 对齐 32 字节时用 WMMA，
//     每 warp 16 行，沿完整 K/V 每次读 64 行，概率转为 FP16 参与 PV，
//     行最大值、归一化和、QK 与 PV 累加为 FP32。其他形状使用以下路径：
//   - 通用实现：每 block = Q_BLOCK 行 × 1 head
//     （Q_BLOCK=8，一行一 warp，256 线程/8 warp）；K/V 瓦片共享内存复用
//     （KV_BLOCK=32：K tile 8KB + V tile 8KB，分数保存在寄存器，
//     共 16KB < 48KB 默认上限）；在线 softmax，FP32 行最大值及归一化和；
//     不依赖 cp.async（仅 sm_70 指令：ld/st、shfl、syncthreads）。
//   - h3rt_split_kv_attention_fp16：两内核。
//     partial grid (ceil(tokens/8), heads, segments)：复用逐行在线
//     softmax，只覆盖本段 [start, end)，把 o[128]+m+l（130 f32）写
//     workspace；merge grid (tokens, heads)（128 线程，每线程一个输出
//     维）：
//       out = Σ e^{m_j−M}·o_j / Σ e^{m_j−M}·l_j,  M = max_j m_j
//       （o_j 为未归一化加权和，分子不再乘 l_j）
//     分段切分与 Rust 侧 `flash::kv_segments` 确定性一致：
//     base = tokens/segments、rem = tokens%segments，前 rem 段各 base+1 行
//     （允许 segments > tokens 产生空段，merge 按 l = 0 自然忽略）。
//
// 块大小常量必须与 src/ops/flash.rs 一致（FLASH_Q_BLOCK=8、
// FLASH_KV_BLOCK=32、SPLIT_KV_PARTIAL_STRIDE=130 f32）。
//
// 约束：
//   - 仅 sm_70（V100）；仅 FP16 数据路径，FP32 只用于内部统计与累加；
//     无 CPU 回退、无精度选择器；不使用 cp.async 及任何后代架构指令。
//   - 形状/布局/单位/所有权：q/k/v/output 为 [tokens, heads, 128] FP16
//     行主序；workspace 为 [tokens, heads, segments, 130] FP32（调用方
//     分配并校验字节数 = tokens·heads·segments·520）；tokens/heads 为
//     元素数，scale 为显式 softmax 缩放（1/√128）；缓冲由调用方持有，
//     本文件只在传入 stream 上入队。
//   - 调用方保证：数据指针 16 字节对齐、stream 非空且非默认流、
//     tokens/heads/segments 为正；本文件做防御性校验（含对齐），失败
//     返回 H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
//   - 不检查、不终止、不驱逐其他用户 GPU 进程；调用方显式传
//     CUDA_VISIBLE_DEVICES。
//
// 通用内核结构（与主机参考 src/ops/flash.rs 的更新顺序逐条对应）：
//   - Q 行 128 维：lane l ∈ {l, l+32, l+64, l+96} 存 4 个 f32 寄存器；
//     每 j 的 QK 点积 = 4 次 fma + `__shfl_xor_sync` 蝶形归约（全 lane
//     得完整点积，无需额外广播）；scale 在点积后乘。
//   - 在线 softmax 更新顺序：先 o *= exp(m_old−m_new); l *=
//     exp(m_old−m_new)，再逐 j p=exp(s_j−m_new)、l += p、o += p·v_j，
//     最后 m = m_new（m 初值 −inf，rescale 显式写
//     (m == -inf) ? 0 : expf(m−m_new) 防 inf 传播）。
//   - 瓦片间 `__syncthreads()`（载瓦片后、覆写前各一次）；尾瓦片只
//     迭代 j < 瓦片内有效长。
//   - Q 尾块（tokens 非 8 倍数）：无效行不做 early return（会卡死
//     __syncthreads），改在寄存器加载与输出写入处加 active 守卫
//     （循环体外的收尾写入无同步依赖，可安全 return）。

#include "h3rt.h"
#include <mma.h>

#include <climits>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kHeadDim = 128;   // 固定头维（D128 快路径）
constexpr int kQBlock = 8;      // 与 src/ops/flash.rs FLASH_Q_BLOCK 一致
constexpr int kKvBlock = 32;    // 与 src/ops/flash.rs FLASH_KV_BLOCK 一致
constexpr int kThreads = 256;   // 一行一 warp，8 warp
constexpr int kVec8 = kHeadDim / 8;  // 每行 uint4（8×FP16）个数
constexpr int kPartialElems = 130;   // 与 SPLIT_KV_PARTIAL_STRIDE 一致

/// warp 内全 lane 求和（__shfl_xor_sync 蝶形，结果全 lane 相同）。
__device__ __forceinline__ float butterfly_reduce(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

/// 确定性分段（与 Rust 侧 kv_segments 一致）：
/// base = tokens/segments，前 rem 段各 base+1 行。
__device__ __forceinline__ void segment_range(int tokens, int segments,
                                              int seg, int* start,
                                              int* length) {
  const int base = tokens / segments;
  const int rem = tokens % segments;
  *start = seg * base + (seg < rem ? seg : rem);
  *length = base + (seg < rem ? 1 : 0);
}

/// 一个 block 处理 Q_BLOCK 行 × 1 head。
/// `WritePartial` 为假：KV 区间为整段 [0, tokens)。
/// `WritePartial` 为真：KV 区间为本段 [start, start+len)按
/// gridDim.z 段数与 blockIdx.z 段号确定性切分，与 Rust 侧 kv_segments
/// 一致）。
/// `WritePartial` 为真时把 o[128]+m+l（130 f32）写 `partial`（gridDim.z
/// 个段之 blockIdx.z 段）；否则把归一化注意力输出（FP16）写 `out`。
template <bool WritePartial>
__global__ void __launch_bounds__(kThreads) flash_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out,
    float* __restrict__ partial, int tokens, int heads, float scale) {
  __shared__ __align__(16) half k_tile[kKvBlock][kHeadDim];
  __shared__ __align__(16) half v_tile[kKvBlock][kHeadDim];

  const int head = blockIdx.y;
  const int q_base = blockIdx.x * kQBlock;
  const int row = q_base + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const bool active = row < tokens;

  int seg_start = 0;
  int seg_end = tokens;
  if (WritePartial) {
    int start = 0;
    int length = 0;
    segment_range(tokens, gridDim.z, blockIdx.z, &start, &length);
    seg_start = start;
    seg_end = start + length;
  }

  // Q 行寄存器：lane l 存维 {l, l+32, l+64, l+96}（f32）；无效行置 0。
  float qreg[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int dim = lane + 32 * c;
    qreg[c] = active
                  ? __half2float(
                        q[(size_t)row * heads * kHeadDim + head * kHeadDim + dim])
                  : 0.0f;
  }

  float m = -INFINITY;
  float lsum = 0.0f;
  float oreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int j0 = seg_start; j0 < seg_end; j0 += kKvBlock) {
    const int tile_len = min(kKvBlock, seg_end - j0);
    // 载 K/V 瓦片（uint4 = 8×FP16）。
    for (int i = threadIdx.x; i < tile_len * kVec8; i += kThreads) {
      const int tr = i / kVec8;
      const int tc = i % kVec8;
      const size_t src =
          (size_t)(j0 + tr) * heads * kHeadDim + head * kHeadDim + tc * 8;
      reinterpret_cast<uint4*>(&k_tile[0][0])[i] =
          reinterpret_cast<const uint4*>(k + src)[0];
      reinterpret_cast<uint4*>(&v_tile[0][0])[i] =
          reinterpret_cast<const uint4*>(v + src)[0];
    }
    __syncthreads();
    // 逐 j 的 QK 点积（4 fma + 蝶形归约）；scale 在点积后乘。
    // 每个 lane 保存一列分数，避免同址写和跨线程共享内存依赖。
    float score = -INFINITY;
    float m_tile = -INFINITY;
    for (int j = 0; j < tile_len; ++j) {
      float s = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s = fmaf(qreg[c], __half2float(k_tile[j][lane + 32 * c]), s);
      }
      s = butterfly_reduce(s) * scale;
      if (lane == j) score = s;
      m_tile = fmaxf(m_tile, s);
    }
    const float m_new = fmaxf(m, m_tile);
    const float rescale = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    lsum *= rescale;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      oreg[c] *= rescale;
    }
    const float prob = expf(score - m_new);
    for (int j = 0; j < tile_len; ++j) {
      const float p = __shfl_sync(0xffffffffu, prob, j);
      lsum += p;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        oreg[c] = fmaf(p, __half2float(v_tile[j][lane + 32 * c]), oreg[c]);
      }
    }
    m = m_new;
    __syncthreads();  // 保护瓦片不被下一轮覆写
  }

  // 收尾写入（无同步依赖；无效行在此 return，不影响已完成的 __syncthreads）。
  if (!active) return;
  if (WritePartial) {
    float* dst =
        partial + (((size_t)row * heads + head) * gridDim.z + blockIdx.z) *
                      kPartialElems;
    dst[lane] = oreg[0];
    dst[lane + 32] = oreg[1];
    dst[lane + 64] = oreg[2];
    dst[lane + 96] = oreg[3];
    if (lane == 0) {
      dst[128] = m;
      dst[129] = lsum;
    }
  } else {
    const float inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    half* od = out + (size_t)row * heads * kHeadDim + head * kHeadDim;
    od[lane] = __float2half_rn(oreg[0] * inv);
    od[lane + 32] = __float2half_rn(oreg[1] * inv);
    od[lane + 64] = __float2half_rn(oreg[2] * inv);
    od[lane + 96] = __float2half_rn(oreg[3] * inv);
  }
}

/// merge：一个 (token, head) 一 block，128 线程各算一个输出维。
/// 公式（o_j 为未归一化加权和，分子不再乘 l_j）：
///   out = Σ e^{m_j−M}·o_j / Σ e^{m_j−M}·l_j,  M = max_j m_j
__global__ void __launch_bounds__(128) split_kv_merge_kernel(
    const float* __restrict__ partial, half* __restrict__ out, int heads,
    int segments) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  const float* base =
      partial + ((size_t)tok * heads + head) * segments * kPartialElems;
  float m_all = -INFINITY;
  for (int s = 0; s < segments; ++s) {
    m_all = fmaxf(m_all, base[static_cast<size_t>(s) * kPartialElems + 128]);
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < segments; ++s) {
    const float* p = base + static_cast<size_t>(s) * kPartialElems;
    const float w = expf(p[128] - m_all);
    total = fmaf(w, p[129], total);  // Σ e^{m_j−M}·l_j
    acc = fmaf(w, p[d], acc);
  }
  out[(size_t)tok * heads * kHeadDim + head * kHeadDim + d] =
      __float2half_rn(total > 0.0f ? acc / total : 0.0f);
}

// 长序列整段注意力：一 warp 负责 16 条查询，沿全序列流式读取 64 条 K/V。
// QK、PV 用 Volta Tensor Core，FP32 累加；不依赖 fragment 的设备内部布局。
// 最后一块向前对齐，屏蔽重读列；重叠查询只写各自负责的行。T >= 64。
template <int D, bool Window>
__global__ void tc_attention(const half* q, const half* k, const half* v,
                             half* out, int t, int heads, float scale,
                             int prefix, int frame, int radius) {
  using namespace nvcuda::wmma;
  constexpr int LD = 72;
  struct __align__(32) Workspace {
    float score[16][LD];
    half prob[16][LD];
    float factor[16][16];
  };
  __shared__ Workspace shared[4];
  auto& s = shared[threadIdx.x / 32];
  int lane = threadIdx.x % 32;
  int start = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
  if (start >= t) return;
  int qr = min(start, t - 16);
  constexpr int pitch = D == 64 ? 3 * D : D;  // VAE [T,H,3,64]；DiT 分离 Q/K/V
  int stride = heads * pitch;
  int head = blockIdx.y * pitch;
  using Acc = fragment<accumulator, 16, 16, 16, float>;
  using A = fragment<matrix_a, 16, 16, 16, half, row_major>;
  using B = fragment<matrix_b, 16, 16, 16, half, row_major>;
  using BT = fragment<matrix_b, 16, 16, 16, half, col_major>;
  Acc result[D / 16];
  A query[D / 16];
#pragma unroll
  for (int d = 0; d < D / 16; ++d) {
    fill_fragment(result[d], 0.f);
    load_matrix_sync(query[d], q + size_t(qr) * stride + head + 16 * d, stride);
  }
  float mx[4], sum[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    mx[r] = -INFINITY;
    sum[r] = 0;
  }
  // 仅视频 query 局部化；前缀始终全可见。warp 跨帧时取并集，再逐行裁边。
  int lo[4], hi[4];
  int first = 0, last = t;
  if (Window) {
    if (qr >= prefix) {
      first = prefix + max(0, (qr - prefix) / frame - radius) * frame;
      last = prefix + min((t - prefix) / frame,
                          (qr + 15 - prefix) / frame + radius + 1) *
                          frame;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int pos = qr + 4 * r + lane / 8 - prefix;
      lo[r] = pos < 0 ? 0 : prefix + max(0, pos / frame - radius) * frame;
      hi[r] = pos < 0 ? t
                      : prefix + min((t - prefix) / frame,
                                     pos / frame + radius + 1) *
                                     frame;
    }
  }
  for (int j = 0; j < last; j += 64) {
    if (Window && j >= prefix && j + 64 <= first) continue;
    int base = min(j, t - 64);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      Acc dot;
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        BT key;
        load_matrix_sync(
            key, k + size_t(base + 16 * b) * stride + head + 16 * d, stride);
        mma_sync(dot, query[d], key, dot);
      }
      store_matrix_sync(&s.score[0][16 * b], dot, LD, mem_row_major);
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int row = 4 * r + lane / 8;
      float z[8], m = mx[r];
#pragma unroll
      for (int a = 0; a < 8; ++a) {
        int col = 8 * a + lane % 8;
        int key = base + col;
        bool masked = key < j || (Window && key >= prefix &&
                                  (key < lo[r] || key >= hi[r]));
        z[a] = masked ? -INFINITY : s.score[row][col] * scale;
        m = fmaxf(m, z[a]);
      }
#pragma unroll
      for (int delta = 4; delta; delta >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, delta));
      float f = __expf(mx[r] - m);
      s.factor[row][lane % 8] = f;
      s.factor[row][8 + lane % 8] = f;
      float total = 0;
#pragma unroll
      for (int a = 0; a < 8; ++a) {
        float p = __expf(z[a] - m);
        total += p;
        s.prob[row][8 * a + lane % 8] = __float2half_rn(p);
      }
#pragma unroll
      for (int delta = 4; delta; delta >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, delta);
      sum[r] = sum[r] * f + total;
      mx[r] = m;
    }
    __syncwarp();
    Acc factor;
    load_matrix_sync(factor, &s.factor[0][0], 16, mem_row_major);
#pragma unroll
    for (int d = 0; d < D / 16; ++d) {
#pragma unroll
      for (int a = 0; a < factor.num_elements; ++a)
        result[d].x[a] *= factor.x[a];
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      A p;
      load_matrix_sync(p, &s.prob[0][16 * b], LD);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B value;
        load_matrix_sync(
            value, v + size_t(base + 16 * b) * stride + head + d * 16, stride);
        mma_sync(result[d], p, value, result[d]);
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int b = 0; b < D / 64; ++b) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      store_matrix_sync(&s.score[0][i * 16], result[b * 4 + i], LD,
                        mem_row_major);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int row = 4 * r + lane / 8;
      if (qr + row >= start) {
#pragma unroll
        for (int a = 0; a < 8; ++a) {
          int col = a * 8 + lane % 8;
          out[(size_t(qr + row) * heads + blockIdx.y) * D + b * 64 + col] =
              __float2half_rn(s.score[row][col] / sum[r]);
        }
      }
    }
    __syncwarp();
  }
}

__device__ __forceinline__ float dense_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

#include "sol.cuh"

// D128 快路径：一个 block 的 4 个 warp 处理同一 head 的相邻
// 4×16 条查询，并协作把同一段 K/V 读入 shared 一次，4 个 warp 复用。
// 每 64 个 key 更新一次在线 softmax。QK、行统计量和 PV 累加器都留在
// 寄存器中，仅将概率转成 FP16 经 shared 重排为 WMMA 的 matrix_a。
// 每 block 共享内存为概率 10,240 B 和 K/V 双缓冲 18,432 B，共 28,672 B。
template <int D, bool Sparse = false>
__global__ void __launch_bounds__(128) tc_attention_dense_smem(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, int t, int heads,
    float scale, Sol sol) {
  static_assert(D == 128, "dense shared-KV 快路径固定 D=128");
  using namespace nvcuda::wmma;
  constexpr int LD = 80;
  constexpr int kStageRows = 32;
  constexpr int kStageLd = D + 16;  // 144 half：避开 WMMA shared bank 冲突
  __shared__ __align__(32) half probs[4][16][LD];
  __shared__ __align__(32) half kv_stage[2][kStageRows][kStageLd];
  half* prob = &probs[threadIdx.x / 32][0][0];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int start = (blockIdx.x * 4 + warp) * 16;
  const bool active_warp = start < t;
  // 尾 block 中无效 warp 仍参与 __syncthreads；读取合法尾 16 行但不写回。
  const int qr = active_warp ? min(start, t - 16) : t - 16;
  const int stride = heads * D;
  const int head_off = blockIdx.y * D;
  using Acc = fragment<accumulator, 16, 16, 16, float>;
  using A = fragment<matrix_a, 16, 16, 16, half, row_major>;
  using B = fragment<matrix_b, 16, 16, 16, half, row_major>;
  using BT = fragment<matrix_b, 16, 16, 16, half, col_major>;
  // 依赖 SM70 的 WMMA FP32 accumulator 布局，不能直接迁移到其他架构。
  // 每 lane 持有两行（间隔 2），每行四列（偏移 0、1、4、5）。
  // 同行四个 lane 只在 bit 1、3 不同，按 XOR 2、8 归约。
#if defined(__CUDA_ARCH__)
  static_assert(__CUDA_ARCH__ == 700, "requires Volta accumulator layout");
#endif
  static_assert(Acc::num_elements == 8, "unexpected accumulator size");
  const int row0 = (lane & 1) + (lane & 4) * 2 + (lane & 16) / 4;
  const int col0 = lane & 10;
  auto slot = [](int r, int a) { return 2 * r + (a & 2) * 2 + (a & 1); };
  auto column = [=](int a) {
    return col0 + 16 * (a / 4) + (a & 2) * 2 + (a & 1);
  };
  Acc result[D / 16];
  A query[D / 16];
#pragma unroll
  for (int d = 0; d < D / 16; ++d) {
    fill_fragment(result[d], 0.f);
    load_matrix_sync(query[d], q + size_t(qr) * stride + head_off + 16 * d,
                     stride);
  }
  float mx[2], sum[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    mx[r] = -INFINITY;
    sum[r] = 0;
  }

  // 128 线程协作搬运 32×D 的 half 瓦片：每线程 4 个 uint4，按行连续
  // 向量化；src 为 src[(row)*stride + col]。fetch 只进寄存器，可在 WMMA
  // 计算当前半块时提前发出下一半的全局加载，随后再写入 shared。
  auto fetch_tile = [&](const half* src, uint4 (&dst)[4]) {
    constexpr int kVec = D / 8;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int i = tid + n * 128;
      const int r = i / kVec;
      const int c = i % kVec;
      dst[n] = reinterpret_cast<const uint4*>(src + size_t(r) * stride + c * 8)[0];
    }
  };
  auto store_tile = [&](int buf, const uint4 (&src)[4]) {
    constexpr int kVec = D / 8;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int i = tid + n * 128;
      const int r = i / kVec;
      const int c = i % kVec;
      reinterpret_cast<uint4*>(&kv_stage[buf][0][0])[r * (kStageLd / 8) + c] =
          src[n];
    }
  };
  auto stage_tile = [&](int buf, const half* src) {
    uint4 tmp[4];
    fetch_tile(src, tmp);
    store_tile(buf, tmp);
  };

  int count = (t + 63) / 64;
  const int* list = nullptr;
  if (Sparse) {
    const int index = blockIdx.y * sol.blocks + blockIdx.x;
    list = sol.list + size_t(index) * (sol.blocks + 1);
    count = list[0];
    // 精确块直接使用未中心化的 K，因此给池化的 log2 权重补回 q·M。
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const half* x = q + size_t(qr + row0 + 2 * r) * stride + head_off;
      float shift = 0;
#pragma unroll
      for (int i = 0; i < D; i += 4) {
        int d = i + (col0 >> 1 & 1) + (col0 >> 2);
        shift += __half2float(x[d]) * sol.mean[head_off + d];
      }
      shift += __shfl_xor_sync(0xffffffff, shift, 2);
      shift += __shfl_xor_sync(0xffffffff, shift, 8);
      mx[r] = sol.peak[index] + shift * (scale * 1.4426950408889634f);
      sum[r] = sol.mass[index];
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a)
          result[d].x[slot(r, a)] = sol.num[index * D + 16 * d + column(a)];
      }
    }
  }
  for (int tile = 0; tile < count; ++tile) {
    const int j = (Sparse ? list[1 + tile] : tile) * 64;
    const int base = min(j, t - 64);
    Acc scores[4];
    // QK：双缓冲分别存前/后32行 K；后半写入buf1不需要等待其他warp读完buf0。
    stage_tile(0, k + size_t(base) * stride + head_off);
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      Acc& dot = scores[bb];
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        BT key;
        load_matrix_sync(key, &kv_stage[0][16 * bb][16 * d], kStageLd);
        mma_sync(dot, query[d], key, dot);
      }
    }
    // 双缓冲：后32行直接写入另一缓冲，无需等待所有 warp 读完前一块。
    {
      uint4 tmp[4];
      fetch_tile(k + size_t(base + kStageRows) * stride + head_off, tmp);
      store_tile(1, tmp);
    }
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      const int b = 2 + bb;
      Acc& dot = scores[b];
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        BT key;
        load_matrix_sync(key, &kv_stage[1][16 * bb][16 * d], kStageLd);
        mma_sync(dot, query[d], key, dot);
      }
    }
    const float scale2 = scale * 1.4426950408889634f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = row0 + 2 * r;
      float z[16], m = mx[r];
#pragma unroll
      for (int a = 0; a < 16; ++a)
        z[a] = scores[a / 4].x[slot(r, a)] * scale2;
      // 最后不足 64 个 key 时，屏蔽前移后重复的列。
      if (base != j) {
#pragma unroll
        for (int a = 0; a < 16; ++a) {
          const int col = column(a);
          if (base + col < j) z[a] = -INFINITY;
        }
      }
#pragma unroll
      for (int a = 0; a < 16; ++a) m = fmaxf(m, z[a]);
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 8));
      const float f = dense_exp2(mx[r] - m);
      float total = 0, other = 0;
#pragma unroll
      for (int a = 0; a < 16; a += 2) {
        const int col = column(a);
        float p = dense_exp2(z[a] - m);
        float p1 = dense_exp2(z[a + 1] - m);
        total += p;
        other += p1;
        *reinterpret_cast<half2*>(prob + row * LD + col) = __floats2half2_rn(p, p1);
      }
      total += other;
      total += __shfl_xor_sync(0xffffffff, total, 2);
      total += __shfl_xor_sync(0xffffffff, total, 8);
      sum[r] = sum[r] * f + total;
      mx[r] = m;
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a) result[d].x[slot(r, a)] *= f;
      }
    }
    __syncwarp();

    // PV：V 的前/后32行同样使用双缓冲，省去前后半之间的块级栅栏。
    stage_tile(0, v + size_t(base) * stride + head_off);
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      A p;
      load_matrix_sync(p, &prob[16 * b], LD);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B value;
        load_matrix_sync(value, &kv_stage[0][16 * b][d * 16], kStageLd);
        mma_sync(result[d], p, value, result[d]);
      }
    }
    {
      uint4 tmp[4];
      fetch_tile(v + size_t(base + kStageRows) * stride + head_off, tmp);
      store_tile(1, tmp);
    }
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      const int b = 2 + bb;
      A p;
      load_matrix_sync(p, &prob[16 * b], LD);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B value;
        load_matrix_sync(value, &kv_stage[1][16 * bb][d * 16], kStageLd);
        mma_sync(result[d], p, value, result[d]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int row = row0 + 2 * r;
    if (active_warp && qr + row >= start) {
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          int col = 16 * d + column(a);
          out[(size_t(qr + row) * heads + blockIdx.y) * D + col] =
              __float2half_rn(result[d].x[slot(r, a)] / sum[r]);
        }
      }
    }
  }
}

/// 数据指针 16 字节对齐检查（调用方契约，防御性复核）。
inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool valid_flash_args(const void* q, const void* k, const void* v,
                             const void* o, const void* extra, int tokens,
                             int heads, int segments, const void* stream) {
  return q != nullptr && k != nullptr && v != nullptr && o != nullptr &&
         (segments <= 1 || extra != nullptr) && stream != nullptr &&
         tokens > 0 && heads > 0 && segments > 0 && aligned16(q) &&
         aligned16(k) && aligned16(v) && aligned16(o) &&
         (segments <= 1 || aligned16(extra));
}

}  // namespace

// VAE D64 稠密注意力：qkv 为交错布局 [T,H,3,64]。一个block的4 warp
// 覆盖64条查询，协作把K/V的32行瓦片载入shared一次；双缓冲去掉前后半之间
// 的独占等待，probability复用score低地址。LD=72/行跨距+16在保持3块/SM
// 共享内存预算的同时避开主要bank冲突。
__global__ void __launch_bounds__(128) tc_attention_vit64_smem(
    const half* __restrict__ qkv, half* __restrict__ out, int t, int heads,
    float scale) {
  using namespace nvcuda::wmma;
  constexpr int D = 64;
  constexpr int LD = 72;
  constexpr int kStageRows = 32;
  constexpr int kStageLd = D + 16;
  constexpr int kVec = D / 8;
  struct __align__(32) Workspace {
    float score[16][LD];
    float factor[16][16];
  };
  __shared__ Workspace shared[4];
  __shared__ __align__(32) half kv_stage[2][kStageRows][kStageLd];
  auto& s = shared[threadIdx.x / 32];
  half* prob = reinterpret_cast<half*>(&s.score[0][0]);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int start = (blockIdx.x * 4 + warp) * 16;
  const bool active_warp = start < t;
  const int qr = active_warp ? min(start, t - 16) : t - 16;
  const int stride = heads * 3 * D;
  const int head_off = blockIdx.y * 3 * D;
  using Acc = fragment<accumulator, 16, 16, 16, float>;
  using A = fragment<matrix_a, 16, 16, 16, half, row_major>;
  using B = fragment<matrix_b, 16, 16, 16, half, row_major>;
  using BT = fragment<matrix_b, 16, 16, 16, half, col_major>;
  Acc result[D / 16];
  A query[D / 16];
#pragma unroll
  for (int d = 0; d < D / 16; ++d) {
    fill_fragment(result[d], 0.f);
    load_matrix_sync(query[d], qkv + size_t(qr) * stride + head_off + 16 * d,
                     stride);
  }
  float mx[4], sum[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    mx[r] = -INFINITY;
    sum[r] = 0;
  }
  auto fetch_tile = [&](const half* src, uint4 (&dst)[2]) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int i = tid + n * 128;
      const int r = i / kVec;
      const int c = i % kVec;
      dst[n] = reinterpret_cast<const uint4*>(src + size_t(r) * stride + c * 8)[0];
    }
  };
  auto store_tile = [&](int buf, const uint4 (&src)[2]) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int i = tid + n * 128;
      const int r = i / kVec;
      const int c = i % kVec;
      reinterpret_cast<uint4*>(&kv_stage[buf][0][0])[r * (kStageLd / 8) + c] =
          src[n];
    }
  };
  auto stage_tile = [&](int buf, const half* src) {
    uint4 tmp[2];
    fetch_tile(src, tmp);
    store_tile(buf, tmp);
  };
  const half* kbase = qkv + D;
  const half* vbase = qkv + 2 * D;
  const float scale2 = scale * 1.4426950408889634f;
  for (int j = 0; j < t; j += 64) {
    const int base = min(j, t - 64);
    stage_tile(0, kbase + size_t(base) * stride + head_off);
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      Acc dot;
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        BT key;
        load_matrix_sync(key, &kv_stage[0][16 * bb][16 * d], kStageLd);
        mma_sync(dot, query[d], key, dot);
      }
      store_matrix_sync(&s.score[0][16 * bb], dot, LD, mem_row_major);
    }
    {
      uint4 tmp[2];
      fetch_tile(kbase + size_t(base + kStageRows) * stride + head_off, tmp);
      store_tile(1, tmp);
    }
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      const int b = 2 + bb;
      Acc dot;
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        BT key;
        load_matrix_sync(key, &kv_stage[1][16 * bb][16 * d], kStageLd);
        mma_sync(dot, query[d], key, dot);
      }
      store_matrix_sync(&s.score[0][16 * b], dot, LD, mem_row_major);
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = 4 * r + lane / 8;
      float z[8], m = mx[r];
      if (base == j) {
#pragma unroll
        for (int a = 0; a < 8; ++a) {
          const int col = 8 * a + lane % 8;
          z[a] = s.score[row][col] * scale2;
          m = fmaxf(m, z[a]);
        }
      } else {
#pragma unroll
        for (int a = 0; a < 8; ++a) {
          const int col = 8 * a + lane % 8;
          z[a] = (base + col < j) ? -INFINITY : s.score[row][col] * scale2;
          m = fmaxf(m, z[a]);
        }
      }
#pragma unroll
      for (int delta = 4; delta; delta >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, delta));
      const float f = dense_exp2(mx[r] - m);
      s.factor[row][lane % 8] = f;
      s.factor[row][8 + lane % 8] = f;
      float total = 0;
#pragma unroll
      for (int a = 0; a < 8; ++a) {
        const float p = dense_exp2(z[a] - m);
        total += p;
        prob[row * LD + 8 * a + lane % 8] = __float2half_rn(p);
      }
#pragma unroll
      for (int delta = 4; delta; delta >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, delta);
      sum[r] = sum[r] * f + total;
      mx[r] = m;
    }
    __syncwarp();
    Acc factor;
    load_matrix_sync(factor, &s.factor[0][0], 16, mem_row_major);
#pragma unroll
    for (int d = 0; d < D / 16; ++d) {
#pragma unroll
      for (int a = 0; a < factor.num_elements; ++a)
        result[d].x[a] *= factor.x[a];
    }
    stage_tile(0, vbase + size_t(base) * stride + head_off);
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      A p;
      load_matrix_sync(p, &prob[16 * b], LD);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B value;
        load_matrix_sync(value, &kv_stage[0][16 * b][d * 16], kStageLd);
        mma_sync(result[d], p, value, result[d]);
      }
    }
    {
      uint4 tmp[2];
      fetch_tile(vbase + size_t(base + kStageRows) * stride + head_off, tmp);
      store_tile(1, tmp);
    }
    __syncthreads();
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      const int b = 2 + bb;
      A p;
      load_matrix_sync(p, &prob[16 * b], LD);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B value;
        load_matrix_sync(value, &kv_stage[1][16 * bb][d * 16], kStageLd);
        mma_sync(result[d], p, value, result[d]);
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int b = 0; b < D / 64; ++b) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      store_matrix_sync(&s.score[0][i * 16], result[b * 4 + i], LD,
                        mem_row_major);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = 4 * r + lane / 8;
      if (active_warp && qr + row >= start) {
#pragma unroll
        for (int a = 0; a < 8; ++a) {
          const int col = a * 8 + lane % 8;
          out[(size_t(qr + row) * heads + blockIdx.y) * D + b * 64 + col] =
              __float2half_rn(s.score[row][col] / sum[r]);
        }
      }
    }
    __syncwarp();
  }
}

// 内部 VAE 快路径，调用方保证 D=64、32B 对齐、T>=64。
h3rt_status_t h3rt_vit64(const half* qkv, half* out, int t, int h, float scale,
                         cudaStream_t stream) {
  tc_attention_vit64_smem<<<dim3((t + 63) / 64, h), 128, 0, stream>>>(
      qkv, out, t, h, scale);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_flash_attention_fp16(
    const h3rt_flash_attention_desc* desc) {
  if (desc == nullptr ||
      !valid_flash_args(desc->q, desc->k, desc->v, desc->output, nullptr,
                        desc->tokens, desc->heads, 1, desc->stream)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  if (desc->tokens >= 64 && ((reinterpret_cast<uintptr_t>(desc->q) |
                              reinterpret_cast<uintptr_t>(desc->k) |
                              reinterpret_cast<uintptr_t>(desc->v)) &
                             31u) == 0) {
    if (desc->frame > 0) {
      if (desc->prefix <= 0 || desc->prefix >= desc->tokens ||
          desc->radius < 0 || (desc->tokens - desc->prefix) % desc->frame ||
          desc->radius >= (desc->tokens - desc->prefix) / desc->frame)
        return H3RT_ERR_INVALID_ARG;
      tc_attention<128, true>
          <<<dim3((desc->tokens + 63) / 64, desc->heads), 128, 0, stream>>>(
              (const half*)desc->q, (const half*)desc->k, (const half*)desc->v,
              (half*)desc->output, desc->tokens, desc->heads,
              desc->softmax_scale, desc->prefix, desc->frame, desc->radius);
    } else {
      tc_attention_dense_smem<128>
          <<<dim3((desc->tokens + 63) / 64, desc->heads), 128, 0, stream>>>(
              (const half*)desc->q, (const half*)desc->k, (const half*)desc->v,
              (half*)desc->output, desc->tokens, desc->heads,
              desc->softmax_scale, Sol{});
    }
    return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
  }
  if (desc->frame) return H3RT_ERR_INVALID_ARG;
  const dim3 grid((desc->tokens + kQBlock - 1) / kQBlock, desc->heads, 1);
  flash_kernel<false><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const half*>(desc->q),
      reinterpret_cast<const half*>(desc->k),
      reinterpret_cast<const half*>(desc->v),
      reinterpret_cast<half*>(desc->output), nullptr, desc->tokens, desc->heads,
      desc->softmax_scale);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_split_kv_attention_fp16(
    const h3rt_split_kv_attention_desc* desc) {
  if (desc == nullptr ||
      !valid_flash_args(desc->q, desc->k, desc->v, desc->output,
                        desc->workspace, desc->tokens, desc->heads,
                        desc->segments, desc->stream)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(desc->stream);
  const dim3 grid((desc->tokens + kQBlock - 1) / kQBlock, desc->heads,
                  desc->segments);
  flash_kernel<true><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const half*>(desc->q),
      reinterpret_cast<const half*>(desc->k),
      reinterpret_cast<const half*>(desc->v), nullptr,
      reinterpret_cast<float*>(desc->workspace), desc->tokens, desc->heads,
      desc->softmax_scale);
  const dim3 mgrid(desc->tokens, desc->heads, 1);
  split_kv_merge_kernel<<<mgrid, 128, 0, stream>>>(
      reinterpret_cast<const float*>(desc->workspace),
      reinterpret_cast<half*>(desc->output), desc->heads, desc->segments);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}

extern "C" h3rt_status_t h3rt_sol_attention_fp16(
    const h3rt_flash_attention_desc* d, float tau, void* scratch, size_t bytes) {
  if (!d || !valid_flash_args(d->q, d->k, d->v, d->output, nullptr,
                              d->tokens, d->heads, 1, d->stream) ||
      d->frame || d->prefix < 0 || d->prefix > d->tokens ||
      !isfinite(tau) || tau < 0) return H3RT_ERR_INVALID_ARG;
  if (!tau || d->tokens < 64) return h3rt_flash_attention_fp16(d);
  if (!scratch || !aligned16(scratch) || d->tokens > 8192 * 64 ||
      d->heads > 65535 || (uintptr_t(d->q) & 31)) return H3RT_ERR_INVALID_ARG;
  int n = (d->tokens + 63) / 64, h = d->heads;
  size_t rows = size_t(n) * h, elements = rows * 128;
  if (elements > INT_MAX || bytes < 4 * (rows * (515 + n) + h * 256))
    return H3RT_ERR_INVALID_ARG;
  Sol s{};
  s.blocks = n;
  s.q = static_cast<float*>(scratch);
  s.k = s.q + elements;
  s.v = s.k + elements;
  s.num = s.v + elements;
  s.mean = s.num + elements;
  s.var = s.mean + h * 128;
  s.mass = s.var + h * 128;
  s.peak = s.mass + rows;
  s.list = reinterpret_cast<int*>(s.peak + rows);
  auto stream = static_cast<cudaStream_t>(d->stream);
  dim3 grid(n, h);
  auto q = static_cast<const half*>(d->q);
  auto k = static_cast<const half*>(d->k);
  auto v = static_cast<const half*>(d->v);
  sol_pool<<<grid, 128, 0, stream>>>(s, q, k, v, d->tokens);
  sol_stats<<<dim3(128, h), 32, 0, stream>>>(s);
  sol_route<<<grid, 256, n * sizeof(float), stream>>>(
      s, d->tokens, (d->prefix + 63) / 64, d->softmax_scale, tau);
  tc_attention_dense_smem<128, true><<<grid, 128, 0, stream>>>(
      q, k, v, static_cast<half*>(d->output), d->tokens, h, d->softmax_scale, s);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
