// 设备端 AdaLN 批量投影内核（sm_70）。
//
// 功能：针对少量实际用到的时间行，把该层 AdaLN 投影
//   out[r, n] = Σ_k table[rows[r], k] · weight[n, k] + bias[n]
// 直接写入紧凑表 [nrows, 18·hidden]（即 [nrows, 3, 6, hidden]）。
// 只计算 rows 指定的行，避免把投影扩展到整条序列或整个 adaln 网格；
// 每层权重不同，因此一次调用对应一个主干层（层组批处理在主机侧按层
// 提交，见 src/ops/algotable.rs plan_adaln_batches）。
//
// 形状/布局（全部行主序、设备端）：
//   table   [grid, rank]        FP16（adaln_t_table）
//   rows    [nrows]             i32（设备端时间行索引，0 ≤ rows[r] < grid）
//   weight  [18·hidden, rank]   FP16（该层 adaln 投影权重）
//   bias    [18·hidden]         FP16
//   out     [nrows, 18·hidden]  FP16（紧凑表 [nrows, 3, 6, hidden]）
//
// 约束：
// - 仅 sm_70（V100）；仅 FP16 数据路径，点积与 bias 加法在 FP32 中累加，
//   最终一次舍入到 FP16；无 CPU 回退、无精度选择器。
// - 调用方保证数据指针 16 字节对齐、stream 非空且非默认流、
//   rows 中每个值在 [0, grid) 内；本文件做指针/维度/对齐防御性校验，
//   失败返回 H3RT_ERR_INVALID_ARG；CUDA 错误返回 H3RT_ERR_CUDA。
// - 内核侧对越界 rows[r] 不再解引用（防御性跳过该行），但输出内容不作
//   保证——越界属于调用方契约违反。
// - 不检查、不终止、不驱逐其他用户 GPU 进程；调用方显式传
//   CUDA_VISIBLE_DEVICES。

#include "h3rt.h"

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

/// 一 block 一行输出；线程按列跨步，每列做 rank 维 FP32 点积后加 bias。
__global__ void __launch_bounds__(kThreads) adaln_project_kernel(
    const half* __restrict__ table, const int* __restrict__ rows,
    const half* __restrict__ weight, const half* __restrict__ bias,
    half* __restrict__ out, int grid, int rank, int out_cols) {
  const int r = blockIdx.x;
  const int row_idx = rows[r];
  if (row_idx < 0 || row_idx >= grid) {
    return;
  }
  const half* trow = table + static_cast<std::size_t>(row_idx) * rank;
  half* orow = out + static_cast<std::size_t>(r) * out_cols;
  for (int n = threadIdx.x; n < out_cols; n += blockDim.x) {
    const half* wrow = weight + static_cast<std::size_t>(n) * rank;
    float acc = 0.0f;
    for (int k = 0; k < rank; ++k) {
      acc = fmaf(__half2float(trow[k]), __half2float(wrow[k]), acc);
    }
    acc += __half2float(__ldg(bias + n));
    orow[n] = __float2half_rn(acc);
  }
}

}  // namespace

extern "C" h3rt_status_t h3rt_adaln_project_fp16(
    const h3rt_adaln_project_desc* desc) {
  if (desc == nullptr || desc->table == nullptr || desc->rows == nullptr ||
      desc->weight == nullptr || desc->bias == nullptr ||
      desc->out == nullptr || desc->stream == nullptr || desc->grid <= 0 ||
      desc->rank <= 0 || desc->hidden <= 0 || desc->nrows <= 0 ||
      !aligned16(desc->table) || !aligned16(desc->rows) ||
      !aligned16(desc->weight) || !aligned16(desc->bias) ||
      !aligned16(desc->out)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const long long out_cols_ll = static_cast<long long>(desc->hidden) * 18;
  if (out_cols_ll > static_cast<long long>(0x7fffffff)) {
    return H3RT_ERR_INVALID_ARG;
  }
  const int out_cols = static_cast<int>(out_cols_ll);
  const cudaStream_t cs = reinterpret_cast<cudaStream_t>(desc->stream);
  adaln_project_kernel<<<desc->nrows, kThreads, 0, cs>>>(
      reinterpret_cast<const half*>(desc->table),
      reinterpret_cast<const int*>(desc->rows),
      reinterpret_cast<const half*>(desc->weight),
      reinterpret_cast<const half*>(desc->bias),
      reinterpret_cast<half*>(desc->out), desc->grid, desc->rank, out_cols);
  return cudaGetLastError() == cudaSuccess ? H3RT_OK : H3RT_ERR_CUDA;
}
