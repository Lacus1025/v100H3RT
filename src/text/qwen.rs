//! 50 层 Qwen 语言模型主机参考。
//!
//! 结构按 catalog/v100.json 11 号 schema（逻辑 FP16/BF16 空间）：
//! - 词嵌入 `model.embed_tokens.weight` `[151936, 5120]`：**不得整份复制
//!   进设备**，接口上按行段取用（[EmbedStore::rows]）；
//! - 50 层 prefill-only 因果 Transformer：RMSNorm(`input_layernorm`) →
//!   GQA 注意力（q_proj `[8192, 5120]`、k/v_proj `[1024, 5120]`、
//!   o_proj `[5120, 8192]`；q/k 逐头 RMSNorm（q_norm/k_norm `[128]`，
//!   Qwen3 语义）→ 交错 MRoPE（[crate::text::mrope] 角度表）→ 因果
//!   GQA（64 Q 头、8 KV 头、头维 128，缩放 1/√128）→ o_proj → 残差；
//!   RMSNorm(`post_attention_layernorm`) → 门控 FFN（gate/up
//!   `[25600, 5120]`、down `[5120, 25600]`，SiLU(gate)·up）→ 残差；
//! - 输出：未经最终 Norm 的 `[L, 5120]` 隐藏态（不跑 final norm、
//!   不跑 LM head、不做 decode、KV 只在单次前向内存在），逐 token
//!   模态标签由调用方透传（[crate::text::Tag]）。
//!
//! TP4 结构（与 src/weights/shard.rs 同构：段行/列分片 + 逐层归约）：
//! - q_proj 按 Q 头行段：每卡 64/4 = 16 头 `[2048, 5120]`；
//! - k/v_proj 按 KV 头行段：每卡 8/4 = 2 头 `[256, 2560→5120]`；
//! - o_proj 按列段：每卡 `[5120, 2048]`（行并行，计算后四卡 SUM）；
//! - gate/up 按行段（输出列分片）、down 按列段（输入分片），各卡
//!   `[25600/4, 5120]` / `[5120, 25600/4]`，阶段内 SUM；
//! - Norm 与 q/k_norm 复制。每卡本地注意力自洽：第 r 卡的 Q 头
//!   `[16r, 16r+16)` 恰好映射到 KV 头 `[2r, 2r+2)`；
//! - 每层两次归约：注意力列段部分增量四卡 SUM → 残差更新 → FFN 行段
//!   部分增量四卡 SUM → 残差更新（FFN 输入必须含注意力增量，
//!   与真实 TP4 通信顺序一致）。
//! 主机参考整卡计算（[Qwen::forward]）；分片执行走
//! [Qwen::forward_tp4]（与整卡数值等价，单卡阶段见
//! [Qwen::attention_delta] / [Qwen::ffn_delta]）。
//!
//! 数值：f32 存储，内积与 softmax 统计 f64。频率数、旋转基底等
//! 「待对照模型 config 与服务器源码」，见 [QwenConfig]。
//! 错误条件：配置不自洽；权重形状不符；角度表与 token 数不符；
//! TP4 头数/FFN 不能被 4 整除。

use crate::error::{Error, Result};
use crate::text::Tag;
use crate::text::bpe::IMAGE_PAD;
use crate::text::mrope;
use crate::text::vision;

/// TP4 逻辑 rank 数（固定四卡）。
pub const RANKS: usize = 4;

/// Qwen 结构参数（catalog 11 号推导；旋转参数可配，待对照）。
#[derive(Clone, Copy, Debug)]
pub struct QwenConfig {
    /// 词表行数（真实 151936；BPE + 附加标记到 151675，其余为未使用行）。
    pub vocab: usize,
    /// 层数（真实 50）。
    pub layers: usize,
    /// 隐藏宽（真实 5120）。
    pub hidden: usize,
    /// Q 头数（真实 64）。
    pub q_heads: usize,
    /// KV 头数（真实 8）。
    pub kv_heads: usize,
    /// 头维（真实 128）。
    pub head_dim: usize,
    /// 门控 FFN 宽（真实 25600）。
    pub ffn: usize,
    /// 每轴 RoPE 频率数：角度表 `[L, 3n]`，旋转前缀 6n 维，
    /// 尾部 `head_dim − 6n` 维与 V 原样。真实 128 维头维的频率切分
    /// 「待对照模型 config」；默认 16 与 DiT 轴约定一致。
    pub rope_freqs: usize,
    /// RoPE 旋转基底（待对照模型 config）。
    pub rope_base: f64,
    /// RMSNorm ε（Qwen 惯例 1e-6，待对照）。
    pub rms_eps: f32,
}

impl QwenConfig {
    /// catalog 11 号推导的真实结构。
    pub fn catalog() -> Self {
        Self {
            vocab: 151_936,
            layers: 50,
            hidden: 5120,
            q_heads: 64,
            kv_heads: 8,
            head_dim: 128,
            ffn: 25_600,
            rope_freqs: 20,
            rope_base: 5_000_000.0,
            rms_eps: 1e-6,
        }
    }

    /// Q 头内宽（q_inner = q_heads × head_dim，真实 8192，≠ hidden）。
    pub fn q_inner(&self) -> usize {
        self.q_heads * self.head_dim
    }

    /// KV 头内宽（kv_inner = kv_heads × head_dim，真实 1024）。
    pub fn kv_inner(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// 每个 KV 头服务的 Q 头数。
    pub fn group(&self) -> usize {
        self.q_heads / self.kv_heads
    }

    /// 结构一致性校验。
    /// 错误条件：层数/宽度为 0；q_heads 不能被 kv_heads 整除；
    /// 旋转前缀 6n 超过头维。
    pub fn check(&self) -> Result<()> {
        if self.layers == 0
            || self.hidden == 0
            || self.q_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.ffn == 0
            || self.vocab == 0
        {
            return Err(Error::spec("Qwen 结构参数为 0"));
        }
        if self.q_heads % self.kv_heads != 0 {
            return Err(Error::spec(format!(
                "Q 头 {} 不能被 KV 头 {} 整除（GQA）",
                self.q_heads, self.kv_heads
            )));
        }
        if 6 * self.rope_freqs > self.head_dim {
            return Err(Error::spec(format!(
                "旋转前缀 {} 超过头维 {}",
                6 * self.rope_freqs,
                self.head_dim
            )));
        }
        Ok(())
    }

    /// TP4 可分片校验：Q/KV 头数与 FFN 宽须能被 4 整除。
    /// 错误条件：同上（报 Spec，不拦截主机整卡计算）。
    pub fn check_tp4(&self) -> Result<()> {
        for (name, value) in [
            ("Q 头", self.q_heads),
            ("KV 头", self.kv_heads),
            ("FFN 宽", self.ffn),
        ] {
            if value % RANKS != 0 {
                return Err(Error::spec(format!(
                    "Qwen TP4：{name} {value} 不能被 {RANKS} 整除"
                )));
            }
        }
        Ok(())
    }
}

/// 一层权重（f32 行主序，逻辑形状）。
#[derive(Clone, Debug)]
pub struct QwenLayerWeights {
    /// RMSNorm `[hidden]`。
    pub input_ln: Vec<f32>,
    /// q_proj `[q_inner, hidden]`。
    pub q_proj: Vec<f32>,
    /// k_proj `[kv_inner, hidden]`。
    pub k_proj: Vec<f32>,
    /// v_proj `[kv_inner, hidden]`。
    pub v_proj: Vec<f32>,
    /// 逐头 RMSNorm `[head_dim]`。
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// o_proj `[hidden, q_inner]`。
    pub o_proj: Vec<f32>,
    /// RMSNorm `[hidden]`。
    pub post_ln: Vec<f32>,
    /// gate/up `[ffn, hidden]`。
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    /// down `[hidden, ffn]`。
    pub down: Vec<f32>,
}

/// 语言模型权重（不含词嵌入，词嵌入走 [EmbedStore]）。
#[derive(Clone, Debug)]
pub struct QwenWeights {
    pub layers: Vec<QwenLayerWeights>,
}

/// 词嵌入存储：行段取用（不得整份复制进设备）。
///
/// 主机参考持有 f32 全表；设备后端换为映射文件 + 行段拷贝，
/// 接口不变。id 越界报 Shape 错误。
#[derive(Clone, Debug)]
pub struct EmbedStore {
    data: Vec<f32>,
    vocab: usize,
    hidden: usize,
}

impl EmbedStore {
    /// 由全表构造（行主序 `[vocab, hidden]`）。
    pub fn new(data: Vec<f32>, vocab: usize, hidden: usize) -> Result<Self> {
        if data.len() != vocab * hidden {
            return Err(Error::shape(format!(
                "词嵌入 {} 不是 {vocab}×{hidden}",
                data.len()
            )));
        }
        Ok(Self {
            data,
            vocab,
            hidden,
        })
    }

    /// 词表行数。
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// 隐藏宽。
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// 按行段取用：id 序列 → `[ids.len(), hidden]`。
    /// 错误条件：id ≥ vocab。
    pub fn rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len() * self.hidden);
        for &id in ids {
            if id as usize >= self.vocab {
                return Err(Error::shape(format!(
                    "词嵌入行 {id} 越界（词表 {}）",
                    self.vocab
                )));
            }
            let start = id as usize * self.hidden;
            out.extend_from_slice(&self.data[start..start + self.hidden]);
        }
        Ok(out)
    }
}

/// 组装输入隐藏 `[L, hidden]`：
/// - 文本 token（含视觉起止标记）按 [EmbedStore::rows] 行段取行；
/// - 图片占位（[IMAGE_PAD]）按顺序取视觉特征对应行（[Vision::encode]
///   的 `base`，token 序与提示词占位段一致）；
/// - 其余 token 一律走词嵌入。
///
/// `vision` 为 `[占位数, hidden]`，占位数须等于 ids 中 IMAGE_PAD 个数。
/// 错误条件：占位个数不符；id 越界。
pub fn assemble_inputs(
    store: &EmbedStore,
    ids: &[u32],
    tags: &[Tag],
    vision: &[f32],
) -> Result<Vec<f32>> {
    if tags.len() != ids.len() {
        return Err(Error::shape("标签数与 token 数不符"));
    }
    let hidden = store.hidden();
    let pads = ids.iter().filter(|&&id| id == IMAGE_PAD).count();
    if vision.len() != pads * hidden {
        return Err(Error::shape(format!(
            "视觉特征 {} 不是占位数 {pads} × 宽 {hidden}",
            vision.len()
        )));
    }
    let mut out = Vec::with_capacity(ids.len() * hidden);
    let mut vision_row = 0usize;
    for (id, tag) in ids.iter().zip(tags.iter()) {
        match tag {
            Tag::Vision if *id == IMAGE_PAD => {
                let start = vision_row * hidden;
                out.extend_from_slice(&vision[start..start + hidden]);
                vision_row += 1;
            }
            _ => {
                if *id as usize >= store.vocab() {
                    return Err(Error::shape(format!(
                        "词嵌入行 {id} 越界（词表 {}）",
                        store.vocab()
                    )));
                }
                let start = *id as usize * hidden;
                out.extend_from_slice(&store.data[start..start + hidden]);
            }
        }
    }
    Ok(out)
}

/// 50 层语言模型。权重与配置所有权在构造时移入。
#[derive(Clone, Debug)]
pub struct Qwen {
    config: QwenConfig,
    weights: QwenWeights,
}

impl Qwen {
    /// 校验配置与全部权重形状。
    /// 错误条件：配置不自洽；层数不符；任一张量形状不符（报 key 与形状）。
    pub fn new(config: QwenConfig, weights: QwenWeights) -> Result<Self> {
        config.check()?;
        let hidden = config.hidden;
        let q_inner = config.q_inner();
        let kv_inner = config.kv_inner();
        let ffn = config.ffn;
        let expect = |name: &str, shape: &[usize], data: &[f32]| -> Result<()> {
            let want: usize = shape.iter().product();
            if data.len() != want {
                return Err(Error::shape(format!(
                    "Qwen 权重 {name} 长度 {} 不是 {:?}",
                    data.len(),
                    shape
                ))
                .with_key(name.to_owned())
                .with_shape(shape.to_vec()));
            }
            Ok(())
        };
        if weights.layers.len() != config.layers {
            return Err(Error::spec(format!(
                "Qwen 层数 {} 与权重层数 {} 不符",
                config.layers,
                weights.layers.len()
            )));
        }
        for (layer, w) in weights.layers.iter().enumerate() {
            let p = format!("model.layers.{layer}");
            expect(
                &format!("{p}.input_layernorm.weight"),
                &[hidden],
                &w.input_ln,
            )?;
            expect(
                &format!("{p}.self_attn.q_proj.weight"),
                &[q_inner, hidden],
                &w.q_proj,
            )?;
            expect(
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_inner, hidden],
                &w.k_proj,
            )?;
            expect(
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_inner, hidden],
                &w.v_proj,
            )?;
            expect(
                &format!("{p}.self_attn.q_norm.weight"),
                &[config.head_dim],
                &w.q_norm,
            )?;
            expect(
                &format!("{p}.self_attn.k_norm.weight"),
                &[config.head_dim],
                &w.k_norm,
            )?;
            expect(
                &format!("{p}.self_attn.o_proj.weight"),
                &[hidden, q_inner],
                &w.o_proj,
            )?;
            expect(
                &format!("{p}.post_attention_layernorm.weight"),
                &[hidden],
                &w.post_ln,
            )?;
            expect(
                &format!("{p}.mlp.gate_proj.weight"),
                &[ffn, hidden],
                &w.gate,
            )?;
            expect(&format!("{p}.mlp.up_proj.weight"), &[ffn, hidden], &w.up)?;
            expect(
                &format!("{p}.mlp.down_proj.weight"),
                &[hidden, ffn],
                &w.down,
            )?;
        }
        Ok(Self { config, weights })
    }

    /// 配置。
    pub fn config(&self) -> &QwenConfig {
        &self.config
    }

    /// 整卡因果 prefill。
    ///
    /// - `embeds`：已组装的 `[L, hidden]` 输入（[assemble_inputs]）；
    /// - `angles`：MRoPE 角度表 `[L, 3 × rope_freqs]`（[mrope::angles]）；
    ///
    /// 输出未经最终 Norm 的 `[L, hidden]`（无 LM head、无 decode）。
    /// 错误条件：angles 长度不是 L × 3n。
    pub fn forward(&self, embeds: &[f32], angles: &[f32]) -> Result<Vec<f32>> {
        let hidden = self.config.hidden;
        if embeds.len() % hidden != 0 {
            return Err(Error::shape(format!(
                "输入 {} 不是隐藏宽 {hidden} 的整数倍",
                embeds.len()
            )));
        }
        check_angles(embeds.len() / hidden, angles, self.config.rope_freqs)?;
        let mut h = embeds.to_vec();
        for w in &self.weights.layers {
            h = forward_layer_full(&h, w, &self.config, angles)?;
        }
        Ok(h)
    }

    /// TP4 单卡注意力阶段部分增量（o_proj 列段部分）。
    ///
    /// `h`：当前层完整残差 `[L, hidden]`（四卡相同）；
    /// 输出 `[L, hidden]` 为本卡本地注意力经 o_proj 列段的残差部分
    /// 增量，四卡 SUM 后加回残差，才可进 FFN 阶段（[Qwen::ffn_delta]）。
    /// 错误条件：rank ≥ 4；层越界；TP4 不可整除；`h` 不是 hidden 整数倍；
    /// 角度表长度不是 L × 3n。
    pub fn attention_delta(
        &self,
        rank: usize,
        layer: usize,
        h: &[f32],
        angles: &[f32],
    ) -> Result<Vec<f32>> {
        let shard = self.shard_of(rank, layer)?;
        check_residual(h, self.config.hidden)?;
        check_angles(h.len() / self.config.hidden, angles, self.config.rope_freqs)?;
        attention_layer_rank(h, &shard, &self.config, angles)
    }

    /// TP4 单卡 FFN 阶段部分增量（gate/up 行段 + down 列段部分）。
    ///
    /// `h`：当前层完整残差 `[L, hidden]`——必须已含四卡注意力部分增量
    /// 的 SUM（四卡相同）；输出 `[L, hidden]` 为本卡部分 FFN 增量，
    /// 四卡 SUM 后加回残差，才可进下一层。
    /// 错误条件：rank ≥ 4；层越界；TP4 不可整除；`h` 不是 hidden 整数倍。
    pub fn ffn_delta(&self, rank: usize, layer: usize, h: &[f32]) -> Result<Vec<f32>> {
        let shard = self.shard_of(rank, layer)?;
        check_residual(h, self.config.hidden)?;
        Ok(ffn_layer_rank(h, &shard, &self.config))
    }

    /// 主机侧四卡模拟（TP4，真实归约顺序）。
    ///
    /// 每层两次四卡归约：① 注意力列段部分增量 SUM 后更新残差，
    /// ② FFN 行段部分增量 SUM 后更新残差；数值等价于 [Qwen::forward]
    /// （差异仅 f32 部分增量舍入与 f64 归约次序，实测 rel-L2 ~1e-7
    /// 量级，测试固定 1e-6）。
    /// 错误条件：同 [Qwen::forward]；TP4 不可整除。
    pub fn forward_tp4(&self, embeds: &[f32], angles: &[f32]) -> Result<Vec<f32>> {
        self.config.check_tp4()?;
        let hidden = self.config.hidden;
        if embeds.len() % hidden != 0 {
            return Err(Error::shape(format!(
                "输入 {} 不是隐藏宽 {hidden} 的整数倍",
                embeds.len()
            )));
        }
        check_angles(embeds.len() / hidden, angles, self.config.rope_freqs)?;
        let mut h = embeds.to_vec();
        for layer in 0..self.config.layers {
            let mut attns = Vec::with_capacity(RANKS);
            for rank in 0..RANKS {
                attns.push(self.attention_delta(rank, layer, &h, angles)?);
            }
            for (value, add) in h.iter_mut().zip(all_reduce(&attns)) {
                *value += add;
            }
            let mut ffnss = Vec::with_capacity(RANKS);
            for rank in 0..RANKS {
                ffnss.push(self.ffn_delta(rank, layer, &h)?);
            }
            for (value, add) in h.iter_mut().zip(all_reduce(&ffnss)) {
                *value += add;
            }
        }
        Ok(h)
    }

    /// 第 rank 卡（及指定层）的权重切片。行段张量给连续切片，列段张量
    /// 给整张引用 + 本卡列区间。
    ///
    /// 错误条件：rank ≥ 4；TP4 不可整除。
    pub fn shard_of(&self, rank: usize, layer: usize) -> Result<QwenShard<'_>> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（{RANKS} 卡）")));
        }
        if layer >= self.config.layers {
            return Err(Error::spec(format!(
                "层 {layer} 越界（层数 {}）",
                self.config.layers
            )));
        }
        self.config.check_tp4()?;
        let w = &self.weights.layers[layer];
        let c = &self.config;
        let head_dim = c.head_dim;
        let q_heads_rank = c.q_heads / RANKS;
        let kv_heads_rank = c.kv_heads / RANKS;
        let q_seg = q_heads_rank * head_dim;
        let kv_seg = kv_heads_rank * head_dim;
        let ffn_seg = c.ffn / RANKS;
        let o_cols = rank * q_seg..(rank + 1) * q_seg;
        let down_cols = rank * ffn_seg..(rank + 1) * ffn_seg;
        Ok(QwenShard {
            rank,
            q_heads: q_heads_rank,
            kv_heads: kv_heads_rank,
            input_ln: &w.input_ln,
            post_ln: &w.post_ln,
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            q_proj: &w.q_proj[rank * q_seg * c.hidden..(rank + 1) * q_seg * c.hidden],
            k_proj: &w.k_proj[rank * kv_seg * c.hidden..(rank + 1) * kv_seg * c.hidden],
            v_proj: &w.v_proj[rank * kv_seg * c.hidden..(rank + 1) * kv_seg * c.hidden],
            o_proj: &w.o_proj,
            o_proj_cols: o_cols,
            gate: &w.gate[rank * ffn_seg * c.hidden..(rank + 1) * ffn_seg * c.hidden],
            up: &w.up[rank * ffn_seg * c.hidden..(rank + 1) * ffn_seg * c.hidden],
            down: &w.down,
            down_cols: down_cols,
        })
    }
}

/// 单卡权重切片（TP4，借用自 [Qwen::weights]；与 src/weights/shard.rs
/// 同构：段行/列分片，逐层归约）。
///
/// 行段张量（q/k/v_proj、gate/up）给出连续切片；列段张量（o_proj、down）
/// 行主序下不连续，给出整张引用 + 本卡列区间，消费方按行取段。
#[derive(Clone, Debug)]
pub struct QwenShard<'a> {
    pub rank: usize,
    /// 本卡 Q 头数（q_heads / 4）。
    pub q_heads: usize,
    /// 本卡 KV 头数（kv_heads / 4）。
    pub kv_heads: usize,
    /// RMSNorm（复制）。
    pub input_ln: &'a [f32],
    pub post_ln: &'a [f32],
    /// 逐头 RMSNorm（复制）。
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    /// 本卡 Q 头行段 `[q_heads/4 × head_dim, hidden]`。
    pub q_proj: &'a [f32],
    /// 本卡 KV 头行段 `[kv_heads/4 × head_dim, hidden]`。
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    /// 整张 `[hidden, q_inner]` + 本卡列区间 `[rank·每卡列, (rank+1)·每卡列)`。
    pub o_proj: &'a [f32],
    pub o_proj_cols: std::ops::Range<usize>,
    /// 本卡输出列段 `[ffn/4, hidden]`（gate/up 行段）。
    pub gate: &'a [f32],
    pub up: &'a [f32],
    /// 整张 `[hidden, ffn]` + 本卡列（输入）区间。
    pub down: &'a [f32],
    pub down_cols: std::ops::Range<usize>,
}

fn check_angles(tokens: usize, angles: &[f32], freqs: usize) -> Result<()> {
    if angles.len() != tokens * 3 * freqs {
        return Err(Error::shape(format!(
            "旋转角度 {} 不是 token 数 {tokens} × {freqs}×3",
            angles.len()
        )));
    }
    Ok(())
}

/// 残差形状校验（`h` 长度 = token 数 × hidden）。
fn check_residual(h: &[f32], hidden: usize) -> Result<()> {
    if h.len() % hidden != 0 {
        return Err(Error::shape(format!(
            "残差 {} 不是隐藏宽 {hidden} 的整数倍",
            h.len()
        )));
    }
    Ok(())
}

/// 主机参考 all-reduce：等长向量逐元素求和（f32 累加，模拟四卡 SUM）。
fn all_reduce(parts: &[Vec<f32>]) -> Vec<f32> {
    let mut out = vec![0.0f32; parts[0].len()];
    for part in parts {
        for (value, add) in out.iter_mut().zip(part) {
            *value += add;
        }
    }
    out
}

/// 逐行 RMSNorm（Qwen3 语义）：x ← x · rsqrt(mean(x²) + ε) · w，
/// 平方和统计 f64。
fn rms_norm(x: &mut [f32], width: usize, weight: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(width) {
        let mean_square = row
            .iter()
            .map(|&value| value as f64 * value as f64)
            .sum::<f64>()
            / width as f64;
        let inverse = 1.0 / (mean_square + eps as f64).sqrt();
        for (value, &scale) in row.iter_mut().zip(weight) {
            *value = (*value as f64 * inverse) as f32 * scale;
        }
    }
}

/// f32 SiLU：x / (1 + e^(−x))。
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// 因果 GQA 注意力（整卡）：q `[T, q_inner]`、k/v `[T, kv_inner]`。
/// 缩放 1/√head_dim，softmax 先减行 max，统计 f64。token t 只可见 ≤ t。
fn causal_gqa(q: &[f32], k: &[f32], v: &[f32], config: &QwenConfig) -> Vec<f32> {
    let head_dim = config.head_dim;
    let group = config.group();
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let tokens = q.len() / q_inner;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let mut scores = vec![0.0f64; tokens];
    for kv_head in 0..config.kv_heads {
        for local in 0..group {
            let q_head = kv_head * group + local;
            for query_token in 0..tokens {
                let query_row = &q[query_token * q_inner + q_head * head_dim
                    ..query_token * q_inner + (q_head + 1) * head_dim];
                for (key_token, score) in scores.iter_mut().enumerate() {
                    if key_token > query_token {
                        *score = f64::MIN;
                        continue;
                    }
                    let key_row = &k[key_token * kv_inner + kv_head * head_dim
                        ..key_token * kv_inner + (kv_head + 1) * head_dim];
                    *score = query_row
                        .iter()
                        .zip(key_row)
                        .map(|(left, right)| *left as f64 * *right as f64)
                        .sum::<f64>()
                        * scale;
                }
                let maximum = scores.iter().cloned().fold(f64::MIN, f64::max);
                let mut total = 0.0f64;
                for (key_token, score) in scores.iter_mut().enumerate() {
                    if key_token > query_token {
                        *score = 0.0;
                        continue;
                    }
                    *score = (*score - maximum).exp();
                    total += *score;
                }
                for dimension in 0..head_dim {
                    let sum: f64 = (0..=query_token)
                        .map(|key_token| {
                            scores[key_token]
                                * v[key_token * kv_inner + kv_head * head_dim + dimension] as f64
                        })
                        .sum();
                    out[query_token * q_inner + q_head * head_dim + dimension] =
                        (sum / total) as f32;
                }
            }
        }
    }
    out
}

/// 整卡一层：RMSNorm → 注意力 → 残差 → RMSNorm → FFN → 残差。
fn forward_layer_full(
    h: &[f32],
    w: &QwenLayerWeights,
    config: &QwenConfig,
    angles: &[f32],
) -> Result<Vec<f32>> {
    let hidden = config.hidden;

    // 注意力支路。
    let mut normed = h.to_vec();
    rms_norm(&mut normed, hidden, &w.input_ln, config.rms_eps);
    let q = vision::linear_rows(&normed, hidden, &w.q_proj, None, config.q_inner());
    let k = vision::linear_rows(&normed, hidden, &w.k_proj, None, config.kv_inner());
    let v = vision::linear_rows(&normed, hidden, &w.v_proj, None, config.kv_inner());
    let mut q = q;
    let mut k = k;
    // 逐头 RMSNorm（Q/K，Qwen3）。
    rms_norm(&mut q, config.head_dim, &w.q_norm, config.rms_eps);
    rms_norm(&mut k, config.head_dim, &w.k_norm, config.rms_eps);
    mrope::apply(&mut q, config.q_heads, config.head_dim, angles)?;
    mrope::apply(&mut k, config.kv_heads, config.head_dim, angles)?;
    let attended = causal_gqa(&q, &k, &v, config);
    let projected = vision::linear_rows(&attended, config.q_inner(), &w.o_proj, None, hidden);
    let mut h = h.to_vec();
    for (value, delta) in h.iter_mut().zip(projected.iter()) {
        *value += delta;
    }

    // FFN 支路。
    let mut normed = h.to_vec();
    rms_norm(&mut normed, hidden, &w.post_ln, config.rms_eps);
    let gate = vision::linear_rows(&normed, hidden, &w.gate, None, config.ffn);
    let up = vision::linear_rows(&normed, hidden, &w.up, None, config.ffn);
    let activated: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    let delta = vision::linear_rows(&activated, config.ffn, &w.down, None, hidden);
    for (value, add) in h.iter_mut().zip(delta.iter()) {
        *value += add;
    }
    Ok(h)
}

/// 单卡注意力阶段：本卡投影 → 逐头 RMSNorm → MRoPE → 本地因果 GQA →
/// o_proj 列段；返回部分增量 `[L, hidden]`（须四卡 SUM）。
fn attention_layer_rank(
    h: &[f32],
    shard: &QwenShard<'_>,
    config: &QwenConfig,
    angles: &[f32],
) -> Result<Vec<f32>> {
    let hidden = config.hidden;
    let tokens = h.len() / hidden;
    let head_dim = config.head_dim;
    let q_heads_rank = shard.q_heads;
    let kv_heads_rank = shard.kv_heads;
    let group = config.group();

    // 本卡投影。
    let mut normed = h.to_vec();
    rms_norm(&mut normed, hidden, shard.input_ln, config.rms_eps);
    let q = shard_rows(&normed, hidden, shard.q_proj);
    let k = shard_rows(&normed, hidden, shard.k_proj);
    let v = shard_rows(&normed, hidden, shard.v_proj);
    let mut q = q;
    let mut k = k;
    rms_norm(&mut q, head_dim, shard.q_norm, config.rms_eps);
    rms_norm(&mut k, head_dim, shard.k_norm, config.rms_eps);
    mrope::apply(&mut q, q_heads_rank, head_dim, angles)?;
    mrope::apply(&mut k, kv_heads_rank, head_dim, angles)?;

    // 本地注意力：本卡 Q 头 [rank·q_heads_rank, …) → KV 头 [rank·kv_heads_rank, …)。
    let mut local = vec![0.0f32; tokens * q_heads_rank * head_dim];
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut scores = vec![0.0f64; tokens];
    for local_kv in 0..kv_heads_rank {
        for local_q in 0..group {
            // 本卡内 Q 头下标（与 q_proj 行段顺序一致）：全局头
            // rank·q_heads_rank + local_kv·group + local_q。
            let q_head = local_kv * group + local_q;
            for query_token in 0..tokens {
                let query_row = &q[query_token * q_heads_rank * head_dim + q_head * head_dim
                    ..query_token * q_heads_rank * head_dim + (q_head + 1) * head_dim];
                for (key_token, score) in scores.iter_mut().enumerate() {
                    if key_token > query_token {
                        *score = f64::MIN;
                        continue;
                    }
                    let key_row = &k[key_token * kv_heads_rank * head_dim + local_kv * head_dim
                        ..key_token * kv_heads_rank * head_dim + (local_kv + 1) * head_dim];
                    *score = query_row
                        .iter()
                        .zip(key_row)
                        .map(|(left, right)| *left as f64 * *right as f64)
                        .sum::<f64>()
                        * scale;
                }
                let maximum = scores.iter().cloned().fold(f64::MIN, f64::max);
                let mut total = 0.0f64;
                for (key_token, score) in scores.iter_mut().enumerate() {
                    if key_token > query_token {
                        *score = 0.0;
                        continue;
                    }
                    *score = (*score - maximum).exp();
                    total += *score;
                }
                for dimension in 0..head_dim {
                    let sum: f64 = (0..=query_token)
                        .map(|key_token| {
                            scores[key_token]
                                * v[key_token * kv_heads_rank * head_dim
                                    + local_kv * head_dim
                                    + dimension] as f64
                        })
                        .sum();
                    local[query_token * q_heads_rank * head_dim + q_head * head_dim + dimension] =
                        (sum / total) as f32;
                }
            }
        }
    }

    // o_proj 列段：o_r = local @ o_proj[:, rank 段]ᵀ。
    Ok(shard_cols(
        &local,
        config.q_inner(),
        shard.o_proj,
        &shard.o_proj_cols,
        hidden,
    ))
}

/// 单卡 FFN 阶段：输入为四卡注意力 SUM 后的完整残差 `[L, hidden]`；
/// post_ln → gate/up 行段 → SiLU(gate)·up → down 列段；返回部分增量
/// `[L, hidden]`（须四卡 SUM）。
fn ffn_layer_rank(h: &[f32], shard: &QwenShard<'_>, config: &QwenConfig) -> Vec<f32> {
    let hidden = config.hidden;
    let mut normed = h.to_vec();
    rms_norm(&mut normed, hidden, shard.post_ln, config.rms_eps);
    let gate = shard_rows(&normed, hidden, shard.gate);
    let up = shard_rows(&normed, hidden, shard.up);
    let activated: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    shard_cols(&activated, config.ffn, shard.down, &shard.down_cols, hidden)
}

/// 行段线性：`weight` 已是本卡行段 `[rows, width]`，映射 `[T, width] → [T, rows]`。
fn shard_rows(input: &[f32], width: usize, weight: &[f32]) -> Vec<f32> {
    let rows = weight.len() / width;
    let mut out = Vec::with_capacity(input.len() / width * rows);
    for row in input.chunks_exact(width) {
        for w_row in weight.chunks_exact(width) {
            let dot: f64 = row
                .iter()
                .zip(w_row)
                .map(|(left, right)| *left as f64 * *right as f64)
                .sum();
            out.push(dot as f32);
        }
    }
    out
}

/// 列段线性（行并行）：x `[T, seg]` × weight `[outputs, row_width]ᵀ`，
/// 只算 weight 列 `cols`（本卡列区间，seg = cols.len()）；
/// weight 行宽为总输入维 `row_width`，逐行取段做内积。
fn shard_cols(
    input: &[f32],
    row_width: usize,
    weight: &[f32],
    cols: &std::ops::Range<usize>,
    outputs: usize,
) -> Vec<f32> {
    let col_start = cols.start;
    let seg = cols.len();
    let mut out = vec![0.0f32; input.len() / seg * outputs];
    for (t, row) in input.chunks_exact(seg).enumerate() {
        for (o, w_row) in weight.chunks_exact(row_width).enumerate() {
            let dot: f64 = row
                .iter()
                .zip(&w_row[col_start..col_start + seg])
                .map(|(left, right)| *left as f64 * *right as f64)
                .sum();
            out[t * outputs + o] = dot as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let diff: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum();
        let norm: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        diff.sqrt() / norm.sqrt()
    }

    /// 四卡注意力部分增量之和 = 整卡注意力支路贡献（o_proj 全量投影）。
    /// 验证 GQA 头映射（rank r 的 Q 头段 → 同 rank 的 KV 头段）、投影行段
    /// 切片、逐头 norm、MRoPE 与 o_proj 列段拼装自洽；差异仅 f32 部分
    /// 增量舍入（每卡列段独立 f64 内积后转 f32，再四卡相加）。
    #[test]
    fn attention_delta_sum_matches_full_attention_branch() {
        let config = QwenConfig {
            vocab: 64,
            layers: 1,
            hidden: 64,
            q_heads: 8,
            kv_heads: 4,
            head_dim: 16,
            ffn: 32,
            rope_freqs: 2, // 前缀 12 ≤ 16
            rope_base: 100.0,
            rms_eps: 1e-6,
        };
        assert_eq!(config.group(), 2);
        let mut state = 0x2F6_E2B1_F520_6463u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) * (1.0_f32 / 16_777_216.0) - 1.0) * 0.25
        };
        let tokens = 5;
        let hidden = config.hidden;
        let q_inner = config.q_inner();
        let kv_inner = config.kv_inner();
        let h: Vec<f32> = (0..tokens * hidden).map(|_| next()).collect();
        let layer = QwenLayerWeights {
            input_ln: (0..hidden).map(|_| 1.0 + next() * 0.2).collect(),
            q_proj: (0..q_inner * hidden).map(|_| next() * 0.1).collect(),
            k_proj: (0..kv_inner * hidden).map(|_| next() * 0.1).collect(),
            v_proj: (0..kv_inner * hidden).map(|_| next() * 0.1).collect(),
            q_norm: (0..config.head_dim).map(|_| 1.0 + next() * 0.2).collect(),
            k_norm: (0..config.head_dim).map(|_| 1.0 + next() * 0.2).collect(),
            o_proj: (0..hidden * q_inner).map(|_| next() * 0.1).collect(),
            post_ln: (0..hidden).map(|_| 1.0 + next() * 0.2).collect(),
            gate: (0..config.ffn * hidden).map(|_| next() * 0.1).collect(),
            up: (0..config.ffn * hidden).map(|_| next() * 0.1).collect(),
            down: (0..hidden * config.ffn).map(|_| next() * 0.1).collect(),
        };
        let qwen = Qwen::new(
            config,
            QwenWeights {
                layers: vec![layer],
            },
        )
        .unwrap();
        let positions: Vec<[f32; 3]> = (0..tokens)
            .map(|i| [i as f32, i as f32 * 0.5, i as f32 + 1.0])
            .collect();
        let freqs = mrope::inverse_frequencies(config.rope_freqs, config.rope_base);
        let angles = mrope::angles(&positions, &freqs);

        // 整卡注意力支路（与 forward_layer_full 的注意力部分同式同序）。
        let w = &qwen.weights.layers[0];
        let mut normed = h.clone();
        rms_norm(&mut normed, hidden, &w.input_ln, config.rms_eps);
        let q0 = vision::linear_rows(&normed, hidden, &w.q_proj, None, q_inner);
        let k0 = vision::linear_rows(&normed, hidden, &w.k_proj, None, kv_inner);
        let v0 = vision::linear_rows(&normed, hidden, &w.v_proj, None, kv_inner);
        let mut q0 = q0;
        let mut k0 = k0;
        rms_norm(&mut q0, config.head_dim, &w.q_norm, config.rms_eps);
        rms_norm(&mut k0, config.head_dim, &w.k_norm, config.rms_eps);
        mrope::apply(&mut q0, config.q_heads, config.head_dim, &angles).unwrap();
        mrope::apply(&mut k0, config.kv_heads, config.head_dim, &angles).unwrap();
        let attended = causal_gqa(&q0, &k0, &v0, &config);
        let full = vision::linear_rows(&attended, q_inner, &w.o_proj, None, hidden);

        let mut sum = vec![0.0f32; tokens * hidden];
        for rank in 0..RANKS {
            let part = qwen.attention_delta(rank, 0, &h, &angles).unwrap();
            for (value, add) in sum.iter_mut().zip(part) {
                *value += add;
            }
        }
        let diff = rel_l2(&sum, &full);
        assert!(
            diff <= 1e-6,
            "四卡注意力部分之和 vs 整卡注意力支路 rel-L2 = {diff}"
        );
    }

    /// 四卡重组（真实归约顺序）与整卡 forward 数值等价：差异仅 f32
    /// 部分增量舍入（每层两次归约 × 2 层）与 f64 归约次序。
    #[test]
    fn forward_tp4_equivalent_to_whole_forward() {
        let config = QwenConfig {
            vocab: 64,
            layers: 2,
            hidden: 128,
            q_heads: 4,
            kv_heads: 4,
            head_dim: 32,
            ffn: 64,
            rope_freqs: 3, // 前缀 18 ≤ 32
            rope_base: 100.0,
            rms_eps: 1e-6,
        };
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) * (1.0_f32 / 16_777_216.0) - 1.0) * 0.5
        };
        let tokens = 6;
        let hidden = config.hidden;
        let mut layers = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            layers.push(QwenLayerWeights {
                input_ln: (0..hidden).map(|_| 1.0 + next() * 0.2).collect(),
                q_proj: (0..config.q_inner() * hidden)
                    .map(|_| next() * 0.1)
                    .collect(),
                k_proj: (0..config.kv_inner() * hidden)
                    .map(|_| next() * 0.1)
                    .collect(),
                v_proj: (0..config.kv_inner() * hidden)
                    .map(|_| next() * 0.1)
                    .collect(),
                q_norm: (0..config.head_dim).map(|_| 1.0 + next() * 0.2).collect(),
                k_norm: (0..config.head_dim).map(|_| 1.0 + next() * 0.2).collect(),
                o_proj: (0..hidden * config.q_inner())
                    .map(|_| next() * 0.1)
                    .collect(),
                post_ln: (0..hidden).map(|_| 1.0 + next() * 0.2).collect(),
                gate: (0..config.ffn * hidden).map(|_| next() * 0.1).collect(),
                up: (0..config.ffn * hidden).map(|_| next() * 0.1).collect(),
                down: (0..hidden * config.ffn).map(|_| next() * 0.1).collect(),
            });
        }
        let qwen = Qwen::new(config, QwenWeights { layers }).unwrap();
        let embeds: Vec<f32> = (0..tokens * hidden).map(|_| next()).collect();
        let positions: Vec<[f32; 3]> = (0..tokens)
            .map(|i| [i as f32, i as f32 * 0.5, i as f32 + 2.0])
            .collect();
        let freqs = mrope::inverse_frequencies(config.rope_freqs, config.rope_base);
        let angles = mrope::angles(&positions, &freqs);

        let whole = qwen.forward(&embeds, &angles).unwrap();
        let tp4 = qwen.forward_tp4(&embeds, &angles).unwrap();
        let diff = rel_l2(&tp4, &whole);
        assert!(diff <= 1e-5, "TP4 重组 vs 整卡 rel-L2 = {diff}");
    }
}
