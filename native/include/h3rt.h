// H3 补充内核 C ABI（sm_70）。
//
// 仅声明，实现见 native/sm70/*.cu。
// 描述符字段顺序与 src/runtime/ffi.rs 的 H3rt*Desc 一一对应（repr(C)），
// 修改任一侧必须同步另一侧并核对大小/偏移。
//
// 约定：
// - 所有张量行主序、FP16（除注释标明 FP32/i32）；stream 为 cudaStream_t
//   （非空，不得为默认流）；返回 h3rt_status_t（数值同 1CatRT 状态码）。
// - 调用方负责 16 字节对齐与指针生命周期；本 ABI 不做越界检查。
// - 描述符（flash / split_kv / fused_gated_norm） 新增
//   内核未编译、未与实物核对；字段序与 src/ops/flash.rs
//   src/ops/residual.rs 的本地 ABI 一一对应。

#ifndef H3RT_H
#define H3RT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int h3rt_status_t;

#define H3RT_OK 0
#define H3RT_ERR_INVALID_ARG 1
#define H3RT_ERR_CUDA 2
#define H3RT_ERR_OOM 3
#define H3RT_ERR_UNSUPPORTED 4
#define H3RT_ERR_INTERNAL 10

// Qwen 文本 prefill；描述符与 src/text/gpu.rs 对齐。只借用设备缓冲至流完成。
// x [T,H,D] 原地旋转，angles [T,half] FP32 弧度；2*half <= D。
typedef struct {
  void *x;
  const void *angles;
  int tokens, heads, head_dim, half;
  void *stream;
} h3rt_mrope_rotate_desc;
h3rt_status_t h3rt_mrope_rotate_fp16(const h3rt_mrope_rotate_desc *desc);

// q/output [T,Hq,D]，k/v [T,Hkv,D]，Hq 是 Hkv 的倍数；输出不得覆盖输入。
typedef struct {
  const void *q, *k, *v;
  void *output;
  int tokens, q_heads, kv_heads, head_dim;
  float softmax_scale;
  void *stream;
} h3rt_causal_gqa_sdpa_desc;
h3rt_status_t h3rt_causal_gqa_sdpa_fp16(const h3rt_causal_gqa_sdpa_desc *desc);

// 调制 RMSNorm：
//   y[t,d] = x[t,d] * rsqrt(sum_d x[t,d]^2 / H + eps) * weight[d]
//            * (1 + mod_table[rows[t], scale_chunk, d])
//            + mod_table[rows[t], shift_chunk, d]
// 统计量 FP32；x/weight/mod_table/output 为 FP16，rows 为设备端 i32。
typedef struct {
  const void *x;        // [tokens, hidden] FP16
  const void *weight;   // [hidden] FP16
  const void *mod_table; // [rows, 6, hidden] FP16
  const int *rows;      // [tokens] i32
  int scale_chunk;      // 0..5
  int shift_chunk;      // 0..5
  void *output;         // [tokens, hidden] FP16
  int tokens;
  int hidden;
  float eps;
  void *stream; // cudaStream_t
} h3rt_adaln_modulated_rms_desc;

// 门控残差（必须在组内 SUM 之后调用）：
//   hidden[t,d] += delta[t,d] * mod_table[rows[t], gate_chunk, d]
// 乘加 FP32；hidden/delta/mod_table 为 FP16，rows 为设备端 i32。
typedef struct {
  void *hidden_inout;  // [tokens, hidden] FP16
  const void *delta;   // [tokens, hidden] FP16
  const void *mod_table; // [rows, 6, hidden] FP16
  const int *rows;     // [tokens] i32
  int gate_chunk;      // 0..5
  int tokens;
  int hidden;
  void *stream; // cudaStream_t
} h3rt_adaln_gated_add_desc;

// QKV 拆分 + Q/K 按头 RMSNorm + 旋转：
//   qkv [tokens, 3*heads*head_dim] 按 token 切 Q/K/V 三段（行跨度不同）；
//   Q/K 每头 rmsnorm（FP32 统计、eps）后对前缀 2*rope_half 维按对
//   (i, i+rope_half)（i < rope_half）旋转，角度 angles[t,i]（FP32，
//   轴主序：3 坐标 × 频率数）；尾维与 V 原样。
typedef struct {
  const void *qkv;   // [tokens, 3*heads*head_dim] FP16
  const void *q_norm; // [head_dim] FP16
  const void *k_norm; // [head_dim] FP16
  const float *angles; // [tokens, rope_half] FP32
  void *q;           // [tokens, heads, head_dim] FP16
  void *k;           // [tokens, heads, head_dim] FP16
  void *v;           // [tokens, heads, head_dim] FP16
  int tokens;
  int heads;
  int head_dim;
  int rope_half;  // = 3 * 频率数，且 2*rope_half <= head_dim
  float eps;
  void *stream; // cudaStream_t
} h3rt_qkv_split_qk_rope_desc;

// Volta 分块 Flash Attention
//   每 block = Q_BLOCK(8) 行 × 1 head，K/V 瓦片共享内存复用（KV_BLOCK=32），
//   在线 softmax，FP32 行最大值及归一化和，不依赖 cp.async；
//   q/k/v/output 为 [tokens, heads, 128] FP16，scale 为显式缩放。
typedef struct {
  const void *q;        // [tokens, heads, 128] FP16
  const void *k;        // [tokens, heads, 128] FP16
  const void *v;        // [tokens, heads, 128] FP16
  void *output;         // [tokens, heads, 128] FP16
  int tokens;
  int heads;
  float softmax_scale;
  void *stream; // cudaStream_t
  int prefix, frame, radius; // 非视频 token 数、每帧 token 数（0=全局）、latent 半径
} h3rt_flash_attention_desc;

// split-KV Flash Attention
//   partial grid (ceil(tokens/8), heads, segments) 复用逐行在线
//   softmax、只覆盖本段，写 o[128]+m+l 到 workspace；merge grid
//   (tokens, heads) 按分段最大值重新缩放合并：
//     out = Σ e^{m_j−M}·o_j / Σ e^{m_j−M}·l_j
//     （o_j 为未归一化加权和，分子不再乘 l_j）
//   workspace 为 [tokens, heads, segments, 130] FP32（调用方校验字节数 =
//   tokens·heads·segments·520）。
typedef struct {
  const void *q;        // [tokens, heads, 128] FP16
  const void *k;        // [tokens, heads, 128] FP16
  const void *v;        // [tokens, heads, 128] FP16
  void *workspace;      // [tokens, heads, segments, 130] FP32
  void *output;         // [tokens, heads, 128] FP16
  int tokens;
  int heads;
  int segments;         // >= 1
  float softmax_scale;
  void *stream; // cudaStream_t
} h3rt_split_kv_attention_desc;

// 融合门控残差 + 调制 RMSNorm
//   单内核 3 遍（每 token 一 block）：
//   ① FP32 乘加写 x'（FP16）到 hidden_inout：
//        x'[t,d] = hidden[t,d] + delta[t,d]·gate[row(t),d]
//   ② 重读 x'（FP16）做 RMS 平方和（FP32）；
//   ③ 写 norm_output：
//        norm_output[t,d] = x'[t,d]·rsqrt(Σ_d x'[t,d]²/H + eps)·weight[d]
//                            ·(1 + mod_table[rows[t], scale_chunk, d])
//                           + mod_table[rows[t], shift_chunk, d]
//   与“先 h3rt_adaln_gated_add_fp16 再 h3rt_adaln_modulated_rms_fp16”
//   两步流水共用同一 FP16 舍入边界。
typedef struct {
  void *hidden_inout;  // [tokens, hidden] FP16 → x'（原地）
  const void *delta;   // [tokens, hidden] FP16
  const void *mod_table; // [rows, 6, hidden] FP16
  // 非 NULL 时 Gated residual 的 gate 从此表读取，mod_table 只提供
  // scale/shift；NULL 时两者共用 mod_table。用于把 FFN 残差门控与
  // 下一层 AdaLN（不同层的调制表）融合。
  const void *gate_mod_table; // [rows, 6, hidden] FP16 或 NULL
  const int *rows;     // [tokens] i32
  int gate_chunk;      // 0..5
  const void *weight;  // [hidden] FP16
  int scale_chunk;     // 0..5
  int shift_chunk;     // 0..5
  void *norm_output;   // [tokens, hidden] FP16
  int tokens;
  int hidden;
  float eps;
  void *stream; // cudaStream_t
} h3rt_adaln_fused_gated_norm_desc;

// 块稀疏注意力
//   每 CTA = (序列位置, head)，一个 warp 处理一行查询；只沿
//   selection CSR 遍历已选键块（真实跳块，不建完整分数矩阵）。
//   tile_starts/tile_lengths/head_key_blocks 布局 [heads, max_key_blocks]
//   i32（Veda 每头 tiling 各头块数 ≤ max_key_blocks）；
//   selection_ptr [heads, tokens+1]（CSR 行 = head*tokens+pos）、
//   selection_blocks 已选块号升序；零长块与 valid_mask=0 的 token 跳过，
//   空选块列表写零行（空块保护）。条件前缀块与对角块由路由器写入
//   selection CSR，内核原样执行。
//   token_order 为 NULL 时恒等序；否则 [heads, tokens] i32，
//   token_order[head*tokens+pos] = tile 序位置 pos 的 packed 行号
//   （Veda 每头重排），输出按同一映射写回 packed 行。
//   compensation_pooled = 1 时（仅恒等 token 序，Veda 不混用）：
//   workspace（FP32，16 字节对齐）布局
//   block_key[heads, blocks, 128]、centroid[heads, blocks, 128]、
//   value_sum[heads, blocks, 128]、key_mean[heads, 128]、
//   pooled_scores[heads, blocks, blocks]；已选 token 打分减 key_mean
//   （行内常数平移），未选非空块按 pooled_ptr/pooled_blocks 逐项
//   （权重 = 块长、值 = 块值和、分数 = 池化打分）进入在线 softmax。
//   query_tiles [heads, tokens] 为池化统计查询块号（仅 Pooled 使用）。
//   q/k/v/output 为 [tokens, heads, 128] FP16，16 字节对齐。
typedef struct {
  const void *q;                 // [tokens, heads, 128] FP16
  const void *k;                 // [tokens, heads, 128] FP16
  const void *v;                 // [tokens, heads, 128] FP16
  void *output;                  // [tokens, heads, 128] FP16
  const int *tile_starts;        // [heads, max_key_blocks] i32
  const int *tile_lengths;       // [heads, max_key_blocks] i32
  const int *head_key_blocks;    // [heads] i32
  const int *selection_ptr;      // [heads, tokens+1] i32
  const int *selection_blocks;   // 已选块号 CSR（行内升序）
  const int *pooled_ptr;         // [heads, tokens+1] i32（仅 Pooled）
  const int *pooled_blocks;      // 未选非空块 CSR（仅 Pooled）
  const unsigned char *valid_mask; // [tokens] 0/1
  const int *query_tiles;        // [heads, tokens] i32（仅 Pooled）
  const int *token_order;        // [heads, tokens] i32 或 NULL
  void *workspace;               // FP32 池化工作区（仅 Pooled，16B 对齐）
  int tokens;
  int heads;
  int max_key_blocks;
  int prefix_tiles;              // 条件前缀块数（信息性，内核不重选）
  int compensation_pooled;       // 0 = Excluded，1 = Pooled
  float softmax_scale;
  void *stream; // cudaStream_t
} h3rt_sparse_attention_desc;
// （GPU 常驻 latent）补充内核
// - h3rt_euler_update_fp16：平铺签名，与 src/runtime/ffi.rs 的 H3rtStatus
//   声明逐字段一致（latent[i] += (sigma_next − sigma)·velocity[i]，
//   FP32 累加、FP16 存取，tokens 为 i64）；
// - h3rt_patchify_video_fp16 / h3rt_unpatchify_video_fp16：视频 2×2
//   patch 的互逆变换（latent [C,F,H,W] ↔ token 行 [F,H/2,W/2,C·4]，
//   行序 帧 → patch_y → patch_x → 通道 → 块内 (oy,ox)）；
// - h3rt_vel_sign_euler_video_fp16：融合「unpatchify + 速度取负 + Euler」
//   单内核（velocity 为 patch-packed 原始投影行，未取负）。
// 描述符字段序与 src/ops/latent.rs 的本地 ABI 一一对应。

// 视频 patchify 描述符。height/width 必须为偶数（2×2 patch）；输出
// 元素数 = C·F·H·W（与 latent 相同）。FP16 数据路径；stream 为
// cudaStream_t（非空、非默认流）。
typedef struct {
  const void *latent; // [channels, frames, height, width] FP16
  void *rows;         // [frames, height/2, width/2, channels*4] FP16
  int channels;
  int frames;
  int height;  // 偶数
  int width;   // 偶数
  void *stream; // cudaStream_t
} h3rt_patchify_video_desc;

// 视频 unpatchify 描述符（patchify 的逆）。约束同 patchify。
typedef struct {
  const void *rows;   // [frames, height/2, width/2, channels*4] FP16
  void *latent;       // [channels, frames, height, width] FP16
  int channels;
  int frames;
  int height;  // 偶数
  int width;   // 偶数
  void *stream; // cudaStream_t
} h3rt_unpatchify_video_desc;

// 融合「速度符号 + unpatchify + Euler」描述符（视频）
//   latent[i] += (sigma_next − sigma) · ( − unpatchify(velocity)[i] )
// velocity 为 [frames, height/2, width/2, channels*4] FP16（未取负的原始
// 投影行），latent 为 [channels, frames, height, width] FP16（原地更新）。
// 与「unpatchify + 逐元素取负 + h3rt_euler_update_fp16」三步共用同一 FP16
// 舍入边界（unpatchify 后只舍入一次）。
typedef struct {
  void *latent_inout;   // [channels, frames, height, width] FP16（原地）
  const void *velocity; // [frames, height/2, width/2, channels*4] FP16
  int channels;
  int frames;
  int height;  // 偶数
  int width;   // 偶数
  float sigma;
  float sigma_next;
  void *stream; // cudaStream_t
} h3rt_vel_sign_euler_video_desc;

// AdaLN 批量投影描述符：只计算 rows 指定的时间行，写入紧凑表
//   out[r, n] = Σ_k table[rows[r], k] · weight[n, k] + bias[n]
// out 形状 [nrows, 18·hidden]（即 [nrows, 3, 6, hidden]）。FP32 累加、
// FP16 存取；rows 为设备端 i32，调用方保证每个值在 [0, grid) 内。
typedef struct {
  const void *table;   // [grid, rank] FP16
  const int *rows;     // [nrows] i32 设备端
  const void *weight;  // [18*hidden, rank] FP16
  const void *bias;    // [18*hidden] FP16
  void *out;           // [nrows, 18*hidden] FP16
  int grid;
  int rank;
  int hidden;
  int nrows;
  void *stream; // cudaStream_t
} h3rt_adaln_project_desc;

h3rt_status_t h3rt_adaln_modulated_rms_fp16(
    const h3rt_adaln_modulated_rms_desc *desc);
h3rt_status_t h3rt_adaln_gated_add_fp16(const h3rt_adaln_gated_add_desc *desc);
h3rt_status_t h3rt_qkv_split_qk_rope_fp16(
    const h3rt_qkv_split_qk_rope_desc *desc);
// Sol-Attn，工作区与输入输出独立，字节数由入口校验。
h3rt_status_t h3rt_sol_attention_fp16(const h3rt_flash_attention_desc *desc,
                                      float tau, void *scratch, size_t bytes);
h3rt_status_t h3rt_flash_attention_fp16(const h3rt_flash_attention_desc *desc);
h3rt_status_t h3rt_split_kv_attention_fp16(
    const h3rt_split_kv_attention_desc *desc);
h3rt_status_t h3rt_adaln_fused_gated_norm_fp16(
    const h3rt_adaln_fused_gated_norm_desc *desc);
h3rt_status_t h3rt_sparse_attention_fp16(
    const h3rt_sparse_attention_desc *desc);

// Euler 更新（平铺签名）。tokens 为元素数（i64）。
h3rt_status_t h3rt_euler_update_fp16(void *latent, const void *velocity,
                                     float sigma, float sigma_next,
                                     long long tokens, void *stream);
h3rt_status_t h3rt_patchify_video_fp16(const h3rt_patchify_video_desc *desc);
h3rt_status_t h3rt_unpatchify_video_fp16(
    const h3rt_unpatchify_video_desc *desc);
h3rt_status_t h3rt_vel_sign_euler_video_fp16(
    const h3rt_vel_sign_euler_video_desc *desc);
h3rt_status_t h3rt_adaln_project_fp16(const h3rt_adaln_project_desc *desc);

// Qwen 视觉塔。FP16 行主序，设备指针和流由调用方持有，统计量 FP32。
typedef struct {
  const void *input, *weight, *bias;
  void *output;
  int rows, width;
  float eps;
  void *stream;
} h3rt_layernorm_bias_desc;
typedef struct {
  const void *input;
  void *output;
  int numel;
  unsigned char tanh_approx;
  void *stream;
} h3rt_gelu_desc;
typedef struct {
  const void *q, *k, *v;
  const int *cu_seqlens;
  void *output;
  int total_tokens, num_images, num_heads, head_dim;
  float softmax_scale;
  void *stream;
} h3rt_vit_sdpa_desc;
h3rt_status_t h3rt_layernorm_bias_fp16(const h3rt_layernorm_bias_desc *);
h3rt_status_t h3rt_gelu_fp16(const h3rt_gelu_desc *);
h3rt_status_t h3rt_vit_sdpa_fp16(const h3rt_vit_sdpa_desc *);

#ifdef __cplusplus
}
#endif

#endif // H3RT_H
