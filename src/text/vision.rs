//! 视觉塔主机参考。
//!
//! 结构按 catalog/v100.json 11 号 schema：
//! - patch 卷积 `visual.patch_embed.proj` `[1152, 3, 2, 16, 16]` + bias：
//!   每个 2 帧 × 16×16 patch（值序 (通道, 帧, 行, 列)，[−1, 1]）线性映射为
//!   1152 维嵌入，再叠加按 (行, 列) 从 48×48 学习表双线性插值的位置嵌入
//!   （`visual.pos_embed.weight` `[2304, 1152]`，插值规则 mmh3
//!   `position_embeddings`，MIT；主机参考不做 BF16 舍入）；
//! - 27 层 Transformer：宽 1152、16 头 × 头维 72（头数按 catalog 结构
//!   1152/72 推导、可配）；LayerNorm（带 bias）→ 双向注意力（fused qkv
//!   `[3456, 1152]` + bias；二维旋转：前 head_dim/4 对按 patch 行、后
//!   head_dim/4 对按列，θ = 10⁴，mmh3 `rotary_angles`，MIT；无 QK norm，
//!   缩放 1/√72）→ proj + 残差；LayerNorm → MLP（linear_fc1
//!   `[4304, 1152]` → GELU → linear_fc2 `[1152, 4304]`）+ 残差。
//!   GELU 变体（tanh 近似，默认）与 LN ε「待对照服务器源码」；
//! - merger（`visual.merger`）：逐 patch LayerNorm(1152) → 2×2 patch 组
//!   拼接 4608 → linear_fc1 → GELU → linear_fc2 → 语言宽 5120，每 2×2
//!   组一个视觉 token（token 序 = 时间块 → 块行 → 块列，与提示词占位段
//!   的行主序一致）；
//! - 3 个 DeepStack merger（`visual.deepstack_merger_list.#`）：对 ViT
//!   指定层特征，整组 LayerNorm(4608) → linear_fc1 → GELU → linear_fc2
//!   → 5120。特征源层号 catalog 未登记：配置
//!   `deepstack_layers: Option<[usize; 3]>`，`None` 时 deepstack 未接通
//!   （缺口，不猜测层号）；特征「注入语言序列视觉占位段」的具体方式
//!   （嵌入相加还是按层注入 LM 残差）同样待对照服务器源码。
//!
//! 数值：主机参考 f32 存储，内积与 softmax/LN 统计用 f64；接口
//! `encode(patches, meta, grid) -> VisionFeatures` 的输入输出布局固定，
//! 执行体可整体替换为 GPU 后端。
//!
//! 错误条件：patch 数与网格不符；元数据行数不匹配；权重形状与配置不符；
//! 网格边长不是 merge=2 的倍数；DeepStack 源层越界或重复。

use crate::error::{Error, Result};
use crate::text::display::{PATCH_VALUES, PatchMeta, VisionGrid};

/// 真实结构（catalog 11 号）：视觉宽、语言宽、层数。
pub const REAL_HIDDEN: usize = 1152;
pub const REAL_OUT_DIM: usize = 5120;
pub const REAL_LAYERS: usize = 27;

/// 视觉塔结构参数。
#[derive(Clone, Copy, Debug)]
pub struct VisionConfig {
    /// ViT 隐藏宽（真实 1152）。
    pub hidden: usize,
    /// merger / DeepStack 输出宽，即语言隐藏宽（真实 5120）。
    pub out_dim: usize,
    /// Transformer 层数（真实 27）。
    pub layers: usize,
    /// 注意力头数（真实 16 = hidden / head_dim，按 catalog 结构推导）。
    pub heads: usize,
    /// 头维（真实 72）。
    pub head_dim: usize,
    /// MLP 宽（真实 4304 = 4 × 1152）。
    pub ffn: usize,
    /// 学习位置表边长（patch 数，真实 48）。
    pub pos_grid: usize,
    /// LayerNorm ε（默认 1e-6，待对照）。
    pub ln_eps: f32,
    /// MLP/merger 激活用 tanh 近似 GELU（默认；精确 erf 可配，待对照）。
    pub gelu_tanh: bool,
    /// 视觉注意力旋转基底（mmh3 `ROTARY_THETA` = 10⁴）。
    pub rotary_theta: f32,
    /// DeepStack 特征源层（3 个，取各层输出）；`None` = 未接通
    /// （catalog 只登记数量 3，层号是缺口）。
    pub deepstack_layers: Option<[usize; 3]>,
}

impl VisionConfig {
    /// catalog 11 号推导的真实结构；DeepStack 源层号缺口（None）。
    pub fn catalog() -> Self {
        Self {
            hidden: REAL_HIDDEN,
            out_dim: REAL_OUT_DIM,
            layers: REAL_LAYERS,
            heads: 16,
            head_dim: 72,
            ffn: 4304,
            pos_grid: 48,
            ln_eps: 1e-6,
            gelu_tanh: true,
            rotary_theta: 10_000.0,
            deepstack_layers: None,
        }
    }

    /// 结构一致性校验。
    /// 错误条件：头数×头维 ≠ hidden；头维不是 4 的倍数；边长类参数为 0；
    /// DeepStack 源层越界或重复。
    pub fn check(&self) -> Result<()> {
        if self.heads * self.head_dim != self.hidden {
            return Err(Error::spec(format!(
                "视觉塔头数 {} × 头维 {} ≠ 宽 {}",
                self.heads, self.head_dim, self.hidden
            )));
        }
        if self.head_dim % 4 != 0 {
            return Err(Error::spec(format!(
                "视觉塔头维 {} 不能被 4 整除（二维旋转各占 head_dim/4 对）",
                self.head_dim
            )));
        }
        if self.layers == 0 || self.ffn == 0 || self.pos_grid < 2 || self.out_dim == 0 {
            return Err(Error::spec("视觉塔层数/MLP 宽/位置表/输出宽不能为 0"));
        }
        if let Some(sources) = self.deepstack_layers {
            let mut seen = vec![false; self.layers];
            for source in sources {
                if source >= self.layers || seen[source] {
                    return Err(Error::spec(format!(
                        "DeepStack 源层 {source} 越界或重复（层数 {}）",
                        self.layers
                    )));
                }
                seen[source] = true;
            }
        }
        Ok(())
    }
}

/// 一层 ViT 权重（f32 行主序）。
#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub norm1: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    /// fused qkv `[3 × hidden, hidden]` + bias。
    pub qkv: Vec<f32>,
    pub qkv_bias: Vec<f32>,
    /// 注意力输出投影 `[hidden, hidden]` + bias。
    pub proj: Vec<f32>,
    pub proj_bias: Vec<f32>,
    pub norm2: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    /// MLP `[ffn, hidden]` + bias。
    pub fc1: Vec<f32>,
    pub fc1_bias: Vec<f32>,
    /// MLP `[hidden, ffn]` + bias。
    pub fc2: Vec<f32>,
    pub fc2_bias: Vec<f32>,
}

/// merger 与 DeepStack merger 的形状：
/// norm `[norm_dim]`、fc1 `[4×hidden, 4×hidden]`、fc2 `[out_dim, 4×hidden]`。
/// 主 merger 的 norm_dim = hidden（逐 patch），DeepStack 的 norm_dim = 4×hidden（整组）。
#[derive(Clone, Debug)]
pub struct MergerWeights {
    pub norm_dim: usize,
    pub norm: Vec<f32>,
    pub norm_bias: Vec<f32>,
    pub fc1: Vec<f32>,
    pub fc1_bias: Vec<f32>,
    pub fc2: Vec<f32>,
    pub fc2_bias: Vec<f32>,
}

/// 视觉塔权重（f32 行主序，形状由 [VisionConfig] 推导并校验）。
#[derive(Clone, Debug)]
pub struct VisionWeights {
    /// patch 卷积 `[hidden, PATCH_VALUES]` + bias。
    pub patch_proj: Vec<f32>,
    pub patch_bias: Vec<f32>,
    /// 位置表 `[pos_grid × pos_grid, hidden]`。
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub merger: MergerWeights,
    pub deepstack: Vec<MergerWeights>,
}

/// 编码输出。
#[derive(Clone, Debug)]
pub struct VisionFeatures {
    /// 主 merger（末层特征）`[tokens, out_dim]`，token 序 = 块 → 块行 → 块列。
    pub base: Vec<f32>,
    /// DeepStack 特征：3 × `[tokens, out_dim]`；未接通（配置为 None）时为空。
    pub deepstack: Vec<Vec<f32>>,
    /// 逐视觉 token 元数据：(时间戳秒, 块行, 块列)，与 base 同序。
    pub token_meta: Vec<(f32, usize, usize)>,
    /// 视觉 token 总数。
    pub tokens: usize,
}

/// 视觉塔。权重所有权在构造时移入；编码为纯函数。
#[derive(Clone, Debug)]
pub struct Vision {
    config: VisionConfig,
    weights: VisionWeights,
    /// 每轴的旋转频率（head_dim/4 个）。
    rotary_freqs: Vec<f32>,
}

impl Vision {
    /// 校验配置与全部权重形状。
    /// 错误条件：配置不自洽；任一张量形状不符（报 key 与形状）；
    /// DeepStack merger 数量不是 3。
    pub fn new(config: VisionConfig, weights: VisionWeights) -> Result<Self> {
        config.check()?;
        let hidden = config.hidden;
        let group = 4 * hidden;
        let expect = |name: &str, shape: &[usize], data: &[f32]| -> Result<()> {
            let want: usize = shape.iter().product();
            if data.len() != want {
                return Err(Error::shape(format!(
                    "视觉塔权重 {name} 长度 {} 不是 {:?}",
                    data.len(),
                    shape
                ))
                .with_key(name.to_owned())
                .with_shape(shape.to_vec()));
            }
            Ok(())
        };
        expect(
            "visual.patch_embed.proj.weight",
            &[hidden, PATCH_VALUES],
            &weights.patch_proj,
        )?;
        expect(
            "visual.patch_embed.proj.bias",
            &[hidden],
            &weights.patch_bias,
        )?;
        expect(
            "visual.pos_embed.weight",
            &[config.pos_grid * config.pos_grid, hidden],
            &weights.pos_embed,
        )?;
        if weights.blocks.len() != config.layers {
            return Err(Error::spec(format!(
                "视觉塔层数 {} 与权重块数 {} 不符",
                config.layers,
                weights.blocks.len()
            )));
        }
        for (layer, block) in weights.blocks.iter().enumerate() {
            let p = format!("visual.blocks.{layer}");
            expect(&format!("{p}.norm1.weight"), &[hidden], &block.norm1)?;
            expect(&format!("{p}.norm1.bias"), &[hidden], &block.norm1_bias)?;
            expect(
                &format!("{p}.attn.qkv.weight"),
                &[3 * hidden, hidden],
                &block.qkv,
            )?;
            expect(
                &format!("{p}.attn.qkv.bias"),
                &[3 * hidden],
                &block.qkv_bias,
            )?;
            expect(
                &format!("{p}.attn.proj.weight"),
                &[hidden, hidden],
                &block.proj,
            )?;
            expect(&format!("{p}.attn.proj.bias"), &[hidden], &block.proj_bias)?;
            expect(&format!("{p}.norm2.weight"), &[hidden], &block.norm2)?;
            expect(&format!("{p}.norm2.bias"), &[hidden], &block.norm2_bias)?;
            expect(
                &format!("{p}.mlp.linear_fc1.weight"),
                &[config.ffn, hidden],
                &block.fc1,
            )?;
            expect(
                &format!("{p}.mlp.linear_fc1.bias"),
                &[config.ffn],
                &block.fc1_bias,
            )?;
            expect(
                &format!("{p}.mlp.linear_fc2.weight"),
                &[hidden, config.ffn],
                &block.fc2,
            )?;
            expect(
                &format!("{p}.mlp.linear_fc2.bias"),
                &[hidden],
                &block.fc2_bias,
            )?;
        }
        if weights.deepstack.len() != 3 {
            return Err(Error::spec(format!(
                "DeepStack merger 数量 {} 不是 3",
                weights.deepstack.len()
            )));
        }
        for (prefix, merger, norm_dim) in [
            ("visual.merger", &weights.merger, hidden),
            (
                "visual.deepstack_merger_list.0",
                &weights.deepstack[0],
                group,
            ),
            (
                "visual.deepstack_merger_list.1",
                &weights.deepstack[1],
                group,
            ),
            (
                "visual.deepstack_merger_list.2",
                &weights.deepstack[2],
                group,
            ),
        ] {
            expect(&format!("{prefix}.norm.weight"), &[norm_dim], &merger.norm)?;
            expect(
                &format!("{prefix}.norm.bias"),
                &[norm_dim],
                &merger.norm_bias,
            )?;
            expect(
                &format!("{prefix}.linear_fc1.weight"),
                &[group, group],
                &merger.fc1,
            )?;
            expect(
                &format!("{prefix}.linear_fc1.bias"),
                &[group],
                &merger.fc1_bias,
            )?;
            expect(
                &format!("{prefix}.linear_fc2.weight"),
                &[config.out_dim, group],
                &merger.fc2,
            )?;
            expect(
                &format!("{prefix}.linear_fc2.bias"),
                &[config.out_dim],
                &merger.fc2_bias,
            )?;
        }
        let n = config.head_dim / 4;
        let rotary_freqs = (0..n)
            .map(|index| {
                1.0 / config
                    .rotary_theta
                    .powf(((2 * index) as f32) / (2.0 * n as f32))
            })
            .collect();
        Ok(Self {
            config,
            weights,
            rotary_freqs,
        })
    }

    /// 编码 patch 张量为语言侧视觉特征。
    ///
    /// - `patches`：`[total, PATCH_VALUES]`，行主序：先时间块、块内
    ///   `VisionGrid::patch_order`，值序 (通道, 帧, 行, 列)，[−1, 1]；
    /// - `meta`：逐 patch (时间戳秒, 行, 列)，与 patches 同序；
    /// - `grid`：每块空间网格（所有块相同，边长须为 merge=2 的倍数）。
    ///
    /// 输出 `base` `[blocks × grid.tokens(), out_dim]` 与逐 token
    /// (时间戳, 块行, 块列)；DeepStack 按配置层号输出（未接通时为空）。
    /// 错误条件：patches/meta 长度不是 `grid.patches() × PATCH_VALUES`
    /// 的整数倍；网格边长不是 2 的倍数。
    pub fn encode(
        &self,
        patches: &[f32],
        meta: &[PatchMeta],
        grid: &VisionGrid,
    ) -> Result<VisionFeatures> {
        let per_block = grid.patches();
        if per_block == 0 {
            return Err(Error::shape("视觉网格为空"));
        }
        if patches.len() != meta.len() * PATCH_VALUES {
            return Err(Error::shape(format!(
                "patch 张量 {} 与元数据 {} × {PATCH_VALUES} 不符",
                patches.len(),
                meta.len()
            )));
        }
        if meta.len() % per_block != 0 {
            return Err(Error::shape(format!(
                "patch 数 {} 不是网格 patch 数 {per_block} 的整数倍",
                meta.len()
            )));
        }
        if grid.height % 2 != 0 || grid.width % 2 != 0 {
            return Err(Error::shape(format!(
                "视觉网格 {grid:?} 边长不是 merge=2 的倍数"
            )));
        }
        let hidden = self.config.hidden;

        // patch 嵌入 + 位置嵌入。
        let row_coords = linspace((self.config.pos_grid - 1) as f32, grid.height);
        let col_coords = linspace((self.config.pos_grid - 1) as f32, grid.width);
        let mut hidden_states = Vec::with_capacity(meta.len() * hidden);
        for (patch, entry) in patches.chunks_exact(PATCH_VALUES).zip(meta) {
            let embedding = linear_row(
                patch,
                &self.weights.patch_proj,
                Some(&self.weights.patch_bias),
                hidden,
            );
            let position = position_embedding_row(
                &self.weights.pos_embed,
                &self.config,
                row_coords[entry.row],
                col_coords[entry.col],
            );
            for (value, &offset) in embedding.iter().zip(position.iter()) {
                hidden_states.push(value + offset);
            }
        }

        // Transformer 块（记录 DeepStack 源层输出）。
        let mut captured: Vec<(usize, Vec<f32>)> = Vec::new();
        for layer in 0..self.config.layers {
            let block = &self.weights.blocks[layer];
            transformer_block(
                &mut hidden_states,
                block,
                &self.config,
                meta,
                &self.rotary_freqs,
            );
            if let Some(sources) = self.config.deepstack_layers {
                if sources.iter().any(|&source| source == layer) {
                    captured.push((layer, hidden_states.clone()));
                }
            }
        }

        // 主 merger。
        let (base, token_meta) = merge_tokens(
            &hidden_states,
            &self.weights.merger,
            &self.config,
            meta,
            grid,
        )?;

        // DeepStack。
        let mut deepstack = Vec::new();
        if let Some(sources) = self.config.deepstack_layers {
            for (level, &source) in sources.iter().enumerate() {
                let features = captured
                    .iter()
                    .find(|(layer, _)| *layer == source)
                    .map(|(_, features)| features)
                    .ok_or_else(|| {
                        Error::spec(format!(
                            "DeepStack {level} 源层 {source} 特征缺失（层号重复或越界）"
                        ))
                    })?;
                deepstack.push(deepstack_tokens(
                    features,
                    &self.weights.deepstack[level],
                    &self.config,
                )?);
            }
        }

        let tokens = base.len() / self.config.out_dim;
        Ok(VisionFeatures {
            base,
            deepstack,
            token_meta,
            tokens,
        })
    }
}

/// 行主序线性映射（单行输入），内积 f64，bias f32 加一次。
pub(crate) fn linear_row(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    outputs: usize,
) -> Vec<f32> {
    let width = input.len();
    let mut out = Vec::with_capacity(outputs);
    for (o, w_row) in weight.chunks_exact(width).enumerate() {
        let dot: f64 = input
            .iter()
            .zip(w_row)
            .map(|(left, right)| *left as f64 * *right as f64)
            .sum();
        out.push(dot as f32 + bias.map_or(0.0, |b| b[o]));
    }
    out
}

/// 多行行主序线性映射 `[T, in] × [out, in]ᵀ + bias → [T, out]`。
pub(crate) fn linear_rows(
    input: &[f32],
    width: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    outputs: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(input.len() / width * outputs);
    for row in input.chunks_exact(width) {
        out.extend(linear_row(row, weight, bias, outputs));
    }
    out
}

/// 带 bias 的 LayerNorm（逐行，均值/方差统计 f64）。
pub(crate) fn layer_norm(x: &mut [f32], width: usize, weight: &[f32], bias: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(width) {
        let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
        let variance: f64 = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / width as f64;
        let inverse = 1.0 / (variance + eps as f64).sqrt();
        for (value, (&scale, &shift)) in row.iter_mut().zip(weight.iter().zip(bias.iter())) {
            *value = ((*value as f64 - mean) * inverse) as f32 * scale + shift;
        }
    }
}

/// GELU：tanh 近似或精确 erf，按配置。
pub(crate) fn gelu(value: f32, tanh_approx: bool) -> f32 {
    if tanh_approx {
        let inner = 0.7978845608 * (value + 0.044715 * value.powi(3));
        0.5 * value * (1.0 + inner.tanh())
    } else {
        0.5 * value * (1.0 + erf(value as f64) as f32)
    }
}

/// erf 的 Abramowitz–Stegun 7.1.26 近似（|误差| < 1.5e-7），f64 计算。
fn erf(x: f64) -> f64 {
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = 0.254829592 * t
        + (1.421413741 * t - 0.284496736) * t
        + ((1.786501197 * t - 1.153332364) * t + 0.354098163) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

/// 位置嵌入单行：从学习表按 (行, 列) 坐标双线性插值
/// （角点与权重同 mmh3 `position_embeddings`，MIT）。
pub(crate) fn position_embedding_row(
    table: &[f32],
    config: &VisionConfig,
    row_coord: f32,
    col_coord: f32,
) -> Vec<f32> {
    let hidden = config.hidden;
    let grid = config.pos_grid;
    let (top, down) = corner(row_coord, grid);
    let (left, across) = corner(col_coord, grid);
    // 上角点夹到表内（坐标恰为 grid-1 时下行为零权重，只是不越界）。
    let bottom = (top + 1).min(grid - 1);
    let right = (left + 1).min(grid - 1);
    let taps = [
        (top * grid + left, (1.0 - down) * (1.0 - across)),
        (top * grid + right, (1.0 - down) * across),
        (bottom * grid + left, down * (1.0 - across)),
        (bottom * grid + right, down * across),
    ];
    (0..hidden)
        .map(|index| {
            taps.iter()
                .map(|&(entry, weight)| weight * table[entry * hidden + index])
                .sum()
        })
        .collect()
}

/// `n` 点 0..end 的 linspace（PyTorch 语义：两端起步，mmh3，MIT）。
pub(crate) fn linspace(end: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![0.0];
    }
    let step = end / (n - 1) as f32;
    (0..n)
        .map(|index| {
            if index < n / 2 {
                step * index as f32
            } else {
                end - step * (n - 1 - index) as f32
            }
        })
        .collect()
}

/// 坐标的角点：下界（夹到 grid−1）与下标内偏移。
fn corner(coordinate: f32, grid: usize) -> (usize, f32) {
    let floor = coordinate as usize;
    (floor.min(grid - 1), coordinate - floor as f32)
}

/// 一层 ViT：LN → 双向注意力（二维旋转）+ 残差 → LN → MLP + 残差。
fn transformer_block(
    x: &mut [f32],
    block: &BlockWeights,
    config: &VisionConfig,
    meta: &[PatchMeta],
    rotary_freqs: &[f32],
) {
    let hidden = config.hidden;
    let inner = config.heads * config.head_dim;

    // 注意力支路。
    let mut normalized = x.to_vec();
    layer_norm(
        &mut normalized,
        hidden,
        &block.norm1,
        &block.norm1_bias,
        config.ln_eps,
    );
    let qkv = linear_rows(
        &normalized,
        hidden,
        &block.qkv,
        Some(&block.qkv_bias),
        3 * inner,
    );
    let tokens = normalized.len() / hidden;
    let mut q = vec![0.0f32; tokens * inner];
    let mut k = vec![0.0f32; tokens * inner];
    let mut v = vec![0.0f32; tokens * inner];
    for (t, row) in qkv.chunks_exact(3 * inner).enumerate() {
        q[t * inner..(t + 1) * inner].copy_from_slice(&row[..inner]);
        k[t * inner..(t + 1) * inner].copy_from_slice(&row[inner..2 * inner]);
        v[t * inner..(t + 1) * inner].copy_from_slice(&row[2 * inner..]);
    }
    apply_2d_rope(&mut q, &mut k, meta, config, rotary_freqs);
    let attended = attention(&q, &k, &v, config.heads, config.head_dim);
    let projected = linear_rows(
        &attended,
        inner,
        &block.proj,
        Some(&block.proj_bias),
        hidden,
    );
    for (value, delta) in x.iter_mut().zip(projected.iter()) {
        *value += delta;
    }

    // FFN 支路。
    let mut normalized = x.to_vec();
    layer_norm(
        &mut normalized,
        hidden,
        &block.norm2,
        &block.norm2_bias,
        config.ln_eps,
    );
    let up = linear_rows(
        &normalized,
        hidden,
        &block.fc1,
        Some(&block.fc1_bias),
        config.ffn,
    );
    let activated: Vec<f32> = up
        .iter()
        .map(|&value| gelu(value, config.gelu_tanh))
        .collect();
    let delta = linear_rows(
        &activated,
        config.ffn,
        &block.fc2,
        Some(&block.fc2_bias),
        hidden,
    );
    for (value, add) in x.iter_mut().zip(delta.iter()) {
        *value += add;
    }
}

/// 二维旋转：每头前 head_dim/4 对按 patch 行、后 head_dim/4 对按列，
/// 配对 (i, i + head_dim/2)（mmh3 `rotary_angles`，MIT）。
fn apply_2d_rope(
    q: &mut [f32],
    k: &mut [f32],
    meta: &[PatchMeta],
    config: &VisionConfig,
    rotary_freqs: &[f32],
) {
    let head_dim = config.head_dim;
    let inner = config.heads * head_dim;
    let half = head_dim / 2;
    let per_axis = head_dim / 4;
    for (index, (q_token, k_token)) in q
        .chunks_exact_mut(inner)
        .zip(k.chunks_exact_mut(inner))
        .enumerate()
    {
        let row = meta[index].row as f32;
        let col = meta[index].col as f32;
        for data in [q_token, k_token] {
            for head in data.chunks_exact_mut(head_dim) {
                for pair in 0..half {
                    let angle = if pair < per_axis {
                        row * rotary_freqs[pair]
                    } else {
                        col * rotary_freqs[pair - per_axis]
                    };
                    let (sine, cosine) = angle.sin_cos();
                    let (first, second) = (head[pair], head[pair + half]);
                    head[pair] = first * cosine - second * sine;
                    head[pair + half] = first * sine + second * cosine;
                }
            }
        }
    }
}

/// 双向稠密注意力：scale = 1/√head_dim，softmax 先减行 max，统计 f64。
fn attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, head_dim: usize) -> Vec<f32> {
    let inner = heads * head_dim;
    let tokens = q.len() / inner;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let mut scores = vec![0.0f64; tokens];
    for head in 0..heads {
        let row =
            |token: usize| token * inner + head * head_dim..token * inner + (head + 1) * head_dim;
        for query_token in 0..tokens {
            let query_row = &q[row(query_token)];
            for (key_token, score) in scores.iter_mut().enumerate() {
                let key_row = &k[row(key_token)];
                *score = query_row
                    .iter()
                    .zip(key_row)
                    .map(|(left, right)| *left as f64 * *right as f64)
                    .sum::<f64>()
                    * scale;
            }
            let maximum = scores.iter().cloned().fold(f64::MIN, f64::max);
            let mut total = 0.0f64;
            for score in scores.iter_mut() {
                *score = (*score - maximum).exp();
                total += *score;
            }
            let out_range = row(query_token);
            for dimension in 0..head_dim {
                let sum: f64 = (0..tokens)
                    .map(|key_token| {
                        scores[key_token]
                            * v[key_token * inner + head * head_dim + dimension] as f64
                    })
                    .sum();
                out[out_range.start + dimension] = (sum / total) as f32;
            }
        }
    }
    out
}

/// 主 merger：逐 patch LayerNorm(hidden) → 2×2 组拼接 → fc1 → GELU → fc2。
///
/// token 序 = 时间块 → 块行 → 块列；返回 (特征 `[tokens, out_dim]`,
/// 逐 token (时间戳, 块行, 块列))。
fn merge_tokens(
    features: &[f32],
    merger: &MergerWeights,
    config: &VisionConfig,
    meta: &[PatchMeta],
    grid: &VisionGrid,
) -> Result<(Vec<f32>, Vec<(f32, usize, usize)>)> {
    let hidden = config.hidden;
    let group = 4 * hidden;
    let per_block = grid.patches();
    if features.len() != meta.len() * hidden {
        return Err(Error::shape("merger 特征与 patch 数不符"));
    }
    let mut normalized = features.to_vec();
    layer_norm(
        &mut normalized,
        hidden,
        &merger.norm,
        &merger.norm_bias,
        config.ln_eps,
    );

    let blocks = meta.len() / per_block;
    let block_rows = grid.height / 2;
    let block_cols = grid.width / 2;
    let tokens = blocks * block_rows * block_cols;
    let mut base = Vec::with_capacity(tokens * config.out_dim);
    let mut token_meta = Vec::with_capacity(tokens);
    for block in 0..blocks {
        for block_row in 0..block_rows {
            for block_col in 0..block_cols {
                let start_patch = block * per_block + (block_row * block_cols + block_col) * 4;
                let concat = &normalized[start_patch * hidden..(start_patch + 4) * hidden];
                let up = linear_row(concat, &merger.fc1, Some(&merger.fc1_bias), group);
                let activated: Vec<f32> = up
                    .iter()
                    .map(|&value| gelu(value, config.gelu_tanh))
                    .collect();
                base.extend(linear_row(
                    &activated,
                    &merger.fc2,
                    Some(&merger.fc2_bias),
                    config.out_dim,
                ));
                token_meta.push((meta[start_patch].timestamp, block_row, block_col));
            }
        }
    }
    Ok((base, token_meta))
}

/// DeepStack：整组 LayerNorm(4×hidden) → fc1 → GELU → fc2。
fn deepstack_tokens(
    features: &[f32],
    merger: &MergerWeights,
    config: &VisionConfig,
) -> Result<Vec<f32>> {
    let hidden = config.hidden;
    let group = 4 * hidden;
    if features.len() % group != 0 {
        return Err(Error::shape("DeepStack 特征不是 4×hidden 的整数倍"));
    }
    let mut normalized = features.to_vec();
    layer_norm(
        &mut normalized,
        group,
        &merger.norm,
        &merger.norm_bias,
        config.ln_eps,
    );
    let mut out = Vec::with_capacity(features.len() / group * config.out_dim);
    for concat in normalized.chunks_exact(group) {
        let up = linear_row(concat, &merger.fc1, Some(&merger.fc1_bias), group);
        let activated: Vec<f32> = up
            .iter()
            .map(|&value| gelu(value, config.gelu_tanh))
            .collect();
        out.extend(linear_row(
            &activated,
            &merger.fc2,
            Some(&merger.fc2_bias),
            config.out_dim,
        ));
    }
    Ok(out)
}
