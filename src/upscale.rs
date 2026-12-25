//! 3D latent upscaler：6 号模型 `latent_upscale_models
//! minimax_h3_latent_upscaler_3d_fp16.safetensors` 的主机参考实现。
//!
//! EDM 风格 3D 卷积 upsampler：通道归一化 → 3D conv_in → in_blocks →
//! 三轴 ×3 上采样（trilinear 半像素约定）→ out_blocks → 组归一化 +
//! SiLU → 3D conv_out → 反归一化。残差块的第二组归一化按
//! `mmh3::latent_upscaler::modulated_norm` 的调制折入式
//! （embedding = Linear₂(SiLU(Linear₀(scale−1)))；modulation =
//! Linear(SiLU(embedding))；$w' = w(1+s)$、$b' = b(1+s) + h$）。
//!
//! 形状固定值：输入 latent $[24, F, H, W]$（通道主序），输出
//! $[24,\ 3F,\ 3H,\ 3W]$（3× 上采样，时间轴同扩——与 mmh3 2× 版
//! “时间轴保长”不同，3× 的三轴语义见缺口 -1）。
//!
//! 约束：
//! - 主机参考 f32（内部数值处理；权重源 F16 无损转 f32）；生产 FP16
//!   路径在 sm70，本文件不含 GPU 符号；
//! - 结构参数显式可配（[`UpscaleConfig`]）：块数、块类型、上采样倍率
//!   与轴、归一化槽位对应、resize 方式；默认 `catalog_3d()` 按
//!   catalog 6 号 schema 转录；
//! - 低分辨率生成后的“重建 RoPE、条件空间位置、音视频时间对齐”属于
//!   接线，本文件只给 latent 网格映射
//!   + 时间对齐表，见 [`LatentGrid`] / [`UpscaleGridMap`]）；
//! - 不猜 checkpoint 数值：mean/std 未登记进模型文件（catalog 只有
//!   权重），默认给合成小值并在报告缺口 -2 中登记待对照 LBH
//!   源码/训练统计。
//!
//! 缺口
//! - -1：catalog 6 号每个 block 同时含 Temporal
//!   $[512,1,5,1,1]$）与 Residual（`in_layers`/`out_layers`）键集，
//!   块内两种子块如何组合、`in_layers.{1,3}`（weight $[512]$）与
//!   `out_layers.{0,1}` 的确切角色未定；默认参考按 mmh3 文档化公式取
//!   Residual（`in_layers.0`=GN、`in_layers.2`=conv、`out_norm`=
//!   调制 GN、`out_layers.0`=conv），槽位对应可配（`slot_*` 字段）；
//! - -2：mean/std 训练统计、`embed` 输入维度（catalog 64）与
//!   scale−1 的约定待对照；
//! - -3：3× 上采样是否三轴同扩（本文件默认三轴 ×3）与 trilinear
//!   插值约定（mmh3 2× 版半像素 $(o+0.5)/s - 0.5$）待对照。

use std::fs::File;
use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::weights::header::{DType, Index};
use crate::weights::load::f16_to_f32_bits;

/// latent 通道数（H3 视频 latent）。
pub const CHANNELS: usize = 24;
/// 隐藏宽度。
pub const HIDDEN: usize = 512;
/// 组归一化组数。
pub const GROUPS: usize = 32;
/// 组归一化 epsilon（PyTorch 默认）。
pub const NORM_EPSILON: f32 = 1e-5;
/// catalog 6 号 in/out_blocks 的块数（各 6）。
pub const CATALOG_BLOCKS: usize = 6;
/// catalog 6 号 dwconv 的时间核长（$[512,1,5,1,1]$）。
pub const CATALOG_TEMPORAL_KERNEL: usize = 5;
/// catalog 6 号文件名登记的 upscaler（3×）。
pub const CATALOG_SCALE: usize = 3;
/// catalog 6 号张量总数。
pub const CATALOG_TENSOR_COUNT: usize = 322;
/// catalog 6 号数据区字节（322 张量 F16 合计）。
pub const CATALOG_DATA_BYTES: usize = 690_560_432;
/// catalog 6 号文件总字节（含头部）。
pub const CATALOG_FILE_BYTES: u64 = 690_592_672;

/// catalog 6 号 schema 条目（转录自 catalog/v100.json，`#` 为层号占位）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpscalerCatalogEntry {
    /// 模式键（无前缀）。
    pub pattern: &'static str,
    /// 形状（`ndim` 个维度，其余 0）。
    pub shape: [usize; 5],
    pub ndim: usize,
    /// 该模式张量个数。
    pub count: usize,
}

impl UpscalerCatalogEntry {
    /// 完整形状（`ndim` 维）。
    pub fn dims(&self) -> Vec<usize> {
        self.shape[..self.ndim].to_vec()
    }
}

/// catalog 6 号 schema 表（36 模式，322 张量，全 F16）。
///
/// 计数核对：conv_in/out 4 + embed 4 + norm_out 2 + in_blocks 156 +
/// out_blocks 156 = 322；每块家族 156 = emb_layers 24 + in_layers 48 +
/// out_layers 24 + out_norm 24 + dwconv 12 + norm 12 + pwconv 12。
pub const UPSCALER_CATALOG: &[UpscalerCatalogEntry] = &[
    UpscalerCatalogEntry {
        pattern: "conv_in.weight",
        shape: [512, 24, 3, 3, 3],
        ndim: 5,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "conv_in.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "conv_out.weight",
        shape: [24, 512, 3, 3, 3],
        ndim: 5,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "conv_out.bias",
        shape: [24, 0, 0, 0, 0],
        ndim: 1,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "norm_out.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "norm_out.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "embed.#.weight",
        shape: [64, 1, 0, 0, 0],
        ndim: 2,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "embed.#.weight",
        shape: [64, 64, 0, 0, 0],
        ndim: 2,
        count: 1,
    },
    UpscalerCatalogEntry {
        pattern: "embed.#.bias",
        shape: [64, 0, 0, 0, 0],
        ndim: 1,
        count: 2,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.dwconv.weight",
        shape: [512, 1, 5, 1, 1],
        ndim: 5,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.dwconv.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.emb_layers.#.weight",
        shape: [1024, 64, 0, 0, 0],
        ndim: 2,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.emb_layers.#.bias",
        shape: [1024, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.in_layers.#.weight",
        shape: [512, 512, 3, 3, 3],
        ndim: 5,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.in_layers.#.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.in_layers.#.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 24,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.norm.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.norm.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.out_layers.#.weight",
        shape: [512, 512, 3, 3, 3],
        ndim: 5,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.out_layers.#.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.out_norm.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.out_norm.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.pwconv.weight",
        shape: [512, 512, 1, 1, 1],
        ndim: 5,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "in_blocks.#.pwconv.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.dwconv.weight",
        shape: [512, 1, 5, 1, 1],
        ndim: 5,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.dwconv.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.emb_layers.#.weight",
        shape: [1024, 64, 0, 0, 0],
        ndim: 2,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.emb_layers.#.bias",
        shape: [1024, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.in_layers.#.weight",
        shape: [512, 512, 3, 3, 3],
        ndim: 5,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.in_layers.#.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.in_layers.#.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 24,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.norm.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.norm.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.out_layers.#.weight",
        shape: [512, 512, 3, 3, 3],
        ndim: 5,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.out_layers.#.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.out_norm.weight",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.out_norm.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 12,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.pwconv.weight",
        shape: [512, 512, 1, 1, 1],
        ndim: 5,
        count: 6,
    },
    UpscalerCatalogEntry {
        pattern: "out_blocks.#.pwconv.bias",
        shape: [512, 0, 0, 0, 0],
        ndim: 1,
        count: 6,
    },
];

/// catalog 形状校验报告（只读，不加载数值）。
#[derive(Clone, Debug, PartialEq)]
pub struct UpscalerCatalogReport {
    /// 张量总数（须为 322）。
    pub tensor_count: usize,
    /// 数据区字节合计（须为 [`CATALOG_DATA_BYTES`]）。
    pub data_bytes: usize,
    /// 逐模式匹配计数（模式 → 张量数）。
    pub matched: Vec<(&'static str, usize)>,
}

/// 按真实 6 号 schema 校验一个 safetensors 索引（只读头部与形状，
/// 不读数据区数值）。
///
/// 形状/布局：索引内每个张量键必须唯一匹配 [`UPSCALER_CATALOG`] 的
/// 一个模式（`#` 替换为非负整数层号），且 dtype 全 F16、形状逐维一致；
/// 模式计数与表一致、总数 322、数据字节合计 [`CATALOG_DATA_BYTES`]。
/// 单位：字节。所有权：`&Index` 只读。
/// 错误条件（带键）：非 F16 张量（Tensor）；未匹配任何模式（Tensor）；
/// 一个键匹配多个模式（Tensor）；某模式计数与表不符（Spec）；总数/
/// 字节合计不符（Spec）。
pub fn validate_catalog_shapes(index: &Index) -> Result<UpscalerCatalogReport> {
    // 逐索引张量匹配：键唯一对应一个 (模式, 形状)。
    let mut matched_counts: Vec<usize> = vec![0; UPSCALER_CATALOG.len()];
    let mut data_bytes = 0usize;
    for info in index.tensors() {
        if info.dtype != DType::F16 {
            return Err(Error::tensor(
                &info.name,
                format!("6 号 upscaler 张量精度 {:?} 应为 F16", info.dtype),
            ));
        }
        data_bytes += info.byte_count();
        let mut hits: Vec<usize> = Vec::new();
        for (p, entry) in UPSCALER_CATALOG.iter().enumerate() {
            if !key_matches_pattern(&info.name, entry.pattern) {
                continue;
            }
            if info.shape == entry.dims() {
                hits.push(p);
            }
        }
        if hits.len() != 1 {
            if hits.is_empty() {
                return Err(Error::tensor(
                    &info.name,
                    format!("键/形状 {:?} 未匹配 6 号 catalog 任何模式", info.shape),
                ));
            }
            return Err(Error::tensor(
                &info.name,
                format!("键匹配多个模式（{} 个），catalog 表有歧义", hits.len()),
            ));
        }
        matched_counts[hits[0]] += 1;
    }
    if index.tensors().len() != CATALOG_TENSOR_COUNT {
        return Err(Error::spec(format!(
            "6 号 upscaler 张量数 {} 应为 {}",
            index.tensors().len(),
            CATALOG_TENSOR_COUNT
        )));
    }
    if data_bytes != CATALOG_DATA_BYTES {
        return Err(Error::spec(format!(
            "6 号 upscaler 数据区 {} 字节应为 {CATALOG_DATA_BYTES}",
            data_bytes
        )));
    }
    let mut matched = Vec::with_capacity(UPSCALER_CATALOG.len());
    for (p, entry) in UPSCALER_CATALOG.iter().enumerate() {
        if matched_counts[p] != entry.count {
            return Err(Error::spec(format!(
                "模式 {} 匹配 {} 张量，catalog 登记 {}",
                entry.pattern, matched_counts[p], entry.count
            )));
        }
        matched.push((entry.pattern, matched_counts[p]));
    }
    Ok(UpscalerCatalogReport {
        tensor_count: index.tensors().len(),
        data_bytes,
        matched,
    })
}

/// 键是否匹配模式（`#` 匹配单个非负整数组）。
fn key_matches_pattern(key: &str, pattern: &str) -> bool {
    let kp: Vec<&str> = key.split('.').collect();
    let pp: Vec<&str> = pattern.split('.').collect();
    if kp.len() != pp.len() {
        return false;
    }
    for (k, p) in kp.iter().zip(pp.iter()) {
        if *p == "#" {
            if !k.bytes().all(|b| b.is_ascii_digit()) || k.is_empty() {
                return false;
            }
        } else if k != p {
            return false;
        }
    }
    true
}

/// 上采样插值方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeKind {
    /// 三轴 trilinear：源坐标 $(o+0.5)/s - 0.5$（mmh3 2× 版半像素
    /// 约定，3× 沿用，缺口 -3），8 角线性，边界钳位。
    Trilinear,
    /// 三轴最近邻：源坐标同上后四舍五入，边界钳位。
    Nearest,
}

/// 块类型（键集与公式对照 mmh3 文档化定义）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// $x + \text{conv}_2(\text{SiLU}(\text{modGN}(\text{conv}_1(\text{SiLU}
    /// (\text{GN}(x))))))$，两卷积核 3×3×3（零填充 1）；第二 GN 的仿射
    /// 折入本块调制（[`modulated_affine`]）。
    Residual,
    /// $x + \text{pwconv}(\text{dwconv}(\text{SiLU}(\text{GN}(x))))$，
    /// dwconv 只沿时间轴（核 `kernel`，零填充 $kernel/2$），pwconv
    /// 1×1×1。
    Temporal { kernel: usize },
}

/// 上采样器结构配置。
///
/// 形状/布局：纯参数。单位：行数/核长/字节无。
/// 所有权：值类型。
/// 错误条件：`forward`/`from_index` 内校验（块表为空、组数不整除通道、
/// scale 为 0、mean/std 长度不符）。
#[derive(Clone, Debug, PartialEq)]
pub struct UpscaleConfig {
    /// 上采样倍率（6 号为 3）。
    pub scale: usize,
    /// latent 通道数（24）。
    pub channels: usize,
    /// 隐藏宽度（512）。
    pub hidden: usize,
    /// 组归一化组数（32，须整除 hidden）。
    pub groups: usize,
    /// 组归一化 epsilon。
    pub epsilon: f32,
    /// 输入侧块表（6 号 6 块）。
    pub in_blocks: Vec<BlockKind>,
    /// 输出侧块表（6 号 6 块）。
    pub out_blocks: Vec<BlockKind>,
    /// 插值方式。
    pub resize: ResizeKind,
    /// 时间轴是否同倍率上采样（3× 版 true → 输出 3F 帧；mmh3 2× 版
    /// false → 帧数不变）。
    pub resize_time: bool,
    /// 输入归一化均值（通道数长度）。
    pub mean: Vec<f32>,
    /// 输入归一化标准差（通道数长度，须全 > 0）。
    pub std: Vec<f32>,
    /// conv_in/conv_out 与残差块卷积的核长（6 号 3）。
    pub conv_kernel: usize,
    /// 调制 embedding 输入维（6 号 64 = hidden/8）。
    pub embed_dim: usize,
    /// 残差块子层槽位
    /// norm1 = `in_layers.{slot_norm1}`（GN 仿射），
    /// conv1 = `in_layers.{slot_conv1}`（3D 卷积），
    /// conv2 = `out_layers.{slot_conv2}`（3D 卷积），
    /// 调制 GN 恒为 `out_norm`。
    pub slot_norm1: usize,
    pub slot_conv1: usize,
    pub slot_conv2: usize,
}

impl UpscaleConfig {
    /// catalog 6 号默认结构（3×、24/512/32、6+6 块、trilinear、三轴
    /// 同扩）。mean/std 未登记进模型文件：给合成小值（±0.25 网格），
    /// 缺口 -2 对照 LBH 训练统计后替换。
    pub fn catalog_3d() -> Self {
        let mean: Vec<f32> = (0..CHANNELS)
            .map(|c| ((c * 7 % 11) as f32 - 4.0f32) * 0.0625f32)
            .collect();
        let std: Vec<f32> = (0..CHANNELS)
            .map(|c| 1.0f32 + (((c * 3 % 7) as f32) * 0.0625))
            .collect();
        Self {
            scale: CATALOG_SCALE,
            channels: CHANNELS,
            hidden: HIDDEN,
            groups: GROUPS,
            epsilon: NORM_EPSILON,
            in_blocks: vec![BlockKind::Residual; CATALOG_BLOCKS],
            out_blocks: vec![BlockKind::Residual; CATALOG_BLOCKS],
            resize: ResizeKind::Trilinear,
            resize_time: true,
            mean,
            std,
            conv_kernel: 3,
            embed_dim: 64,
            slot_norm1: 0,
            slot_conv1: 2,
            slot_conv2: 0,
        }
    }

    /// 目标 latent 帧数/高/宽。
    pub fn target_shape(
        &self,
        frames: usize,
        height: usize,
        width: usize,
    ) -> (usize, usize, usize) {
        (
            if self.resize_time {
                frames * self.scale
            } else {
                frames
            },
            height * self.scale,
            width * self.scale,
        )
    }

    fn check(&self) -> Result<()> {
        if self.scale == 0 {
            return Err(Error::spec("上采样倍率为 0"));
        }
        if self.groups == 0 || self.hidden % self.groups != 0 {
            return Err(Error::spec(format!(
                "组数 {} 不整除隐藏宽度 {}",
                self.groups, self.hidden
            )));
        }
        if self.in_blocks.is_empty() || self.out_blocks.is_empty() {
            return Err(Error::spec("in/out_blocks 块表为空"));
        }
        if self.mean.len() != self.channels || self.std.len() != self.channels {
            return Err(Error::spec(format!(
                "mean/std 长度 {} 与通道数 {} 不符",
                self.mean.len(),
                self.channels
            )));
        }
        if self.std.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(Error::spec("std 含非正或非有限值"));
        }
        Ok(())
    }
}

/// SiLU：$x \cdot \sigma(x)$。
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// 3D 卷积（零填充 `pad`），像素主序 $[T, H, W, C]$。
///
/// 形状/布局：`input` 像素主序，每像素 `in_ch` 通道；`weight` 为
/// $[\text{out\_ch}, \text{in\_ch}, k_t, k_y, k_x]$；`bias` 长
/// `out_ch`。输出像素主序 $[T, H, W, \text{out\_ch}]$。
/// 单位：f32。所有权：值语义（不修改输入）。
/// 错误条件：无（长度由构造保证；`pad` 须 < 核长，越界读按 0 处理）。
pub fn conv3d(
    input: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    in_ch: usize,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    kernel: usize,
    pad: usize,
) -> Vec<f32> {
    let taps = kernel * kernel * kernel;
    let mut out = vec![0f32; frames * height * width * out_ch];
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for oc in 0..out_ch {
                    let mut acc = bias[oc];
                    for kt in 0..kernel {
                        let tt = t as isize + kt as isize - pad as isize;
                        if tt < 0 || tt >= frames as isize {
                            continue;
                        }
                        let tt = tt as usize;
                        for ky in 0..kernel {
                            let yy = y as isize + ky as isize - pad as isize;
                            if yy < 0 || yy >= height as isize {
                                continue;
                            }
                            let yy = yy as usize;
                            for kx in 0..kernel {
                                let xx = x as isize + kx as isize - pad as isize;
                                if xx < 0 || xx >= width as isize {
                                    continue;
                                }
                                let xx = xx as usize;
                                let tap = (kt * kernel + ky) * kernel + kx;
                                let base = ((tt * height + yy) * width + xx) * in_ch;
                                let w_base = (oc * in_ch * taps) + (tap * in_ch);
                                for ic in 0..in_ch {
                                    acc += input[base + ic] * weight[w_base + ic];
                                }
                            }
                        }
                    }
                    out[(t * height + y) * width * out_ch + x * out_ch + oc] = acc;
                }
            }
        }
    }
    out
}

/// 组归一化（整 clip 统计，对照 mmh3“group norms take the
/// statistics of the whole clip”）。
///
/// 形状/布局：像素主序 $[T, H, W, C]$；组 $g$ 覆盖通道
/// $[g \cdot C/G,\ (g+1) \cdot C/G)$，统计量在全部 $T \cdot H \cdot W$
/// 像素上取。$y = (x - \mu_g)/\sqrt{\sigma_g^2 + \epsilon} \cdot w_c
/// + b_c$。单位：f32。
/// 错误条件：`groups` 不整除 `channels`（Shape）。
pub fn group_norm(
    input: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    groups: usize,
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>> {
    if channels % groups != 0 {
        return Err(Error::shape(format!(
            "组归一化：通道 {channels} 不整除组数 {groups}"
        )));
    }
    let per = channels / groups;
    let pixels = frames * height * width;
    let mut out = vec![0f32; pixels * channels];
    for g in 0..groups {
        let mut mean = 0f32;
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                mean += input[p * channels + c];
            }
        }
        mean /= (pixels * per) as f32;
        let mut var = 0f32;
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                let d = input[p * channels + c] - mean;
                var += d * d;
            }
        }
        var /= (pixels * per) as f32;
        let inv = 1.0f32 / (var + epsilon).sqrt();
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                out[p * channels + c] =
                    (input[p * channels + c] - mean) * inv * weight[c] + bias[c];
            }
        }
    }
    Ok(out)
}

/// 调制组归一化的折入仿射（对照 mmh3 `modulated_norm`）：
/// $w' = w \cdot (1 + s)$、$b' = b \cdot (1 + s) + h$。
///
/// 形状/布局：`weight`/`bias`/`scale_mod`/`shift_mod` 均为通道长度。
/// 单位：f32。所有权：值语义。
/// 错误条件：长度不一致（Shape）。
pub fn modulated_affine(
    weight: &[f32],
    bias: &[f32],
    scale_mod: &[f32],
    shift_mod: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !(weight.len() == bias.len()
        && bias.len() == scale_mod.len()
        && scale_mod.len() == shift_mod.len())
    {
        return Err(Error::shape(format!(
            "调制仿射长度不一致（w {} b {} s {} h {}）",
            weight.len(),
            bias.len(),
            scale_mod.len(),
            shift_mod.len()
        )));
    }
    let w: Vec<f32> = (0..weight.len())
        .map(|c| weight[c] * (1.0 + scale_mod[c]))
        .collect();
    let b: Vec<f32> = (0..bias.len())
        .map(|c| bias[c] * (1.0 + scale_mod[c]) + shift_mod[c])
        .collect();
    Ok((w, b))
}

/// 三轴上采样（trilinear 半像素 / nearest）。
///
/// 形状/布局：像素主序 $[T, H, W, C]$ → $[T', H', W', C]$，
/// $T' = T \cdot s$（`resize_time` 时）否则 $T$，$H' = H \cdot s$，
/// $W' = W \cdot s$。trilinear 源坐标 $(o + 0.5)/s - 0.5$，8 角加权，
/// 坐标钳位到 $[0, n-1]$。单位：f32。
/// 错误条件：无。
pub fn resize3d(
    input: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    scale: usize,
    resize_time: bool,
    kind: ResizeKind,
) -> (Vec<f32>, (usize, usize, usize)) {
    let (tf, th, tw) = (
        if resize_time { frames * scale } else { frames },
        height * scale,
        width * scale,
    );
    let mut out = vec![0f32; tf * th * tw * channels];
    let src = |o: usize, n: usize, scale: usize| -> f32 {
        (((o as f32 + 0.5) / scale as f32 - 0.5).max(0.0)).min((n - 1) as f32)
    };
    for t in 0..tf {
        for y in 0..th {
            for x in 0..tw {
                for c in 0..channels {
                    let (t0f, y0f, x0f) = (
                        src(t, if resize_time { frames } else { tf }, scale),
                        src(y, height, scale),
                        src(x, width, scale),
                    );
                    let value = match kind {
                        ResizeKind::Nearest => {
                            let (t0, y0, x0) = (
                                t0f.round() as usize,
                                y0f.round() as usize,
                                x0f.round() as usize,
                            );
                            input[((t0 * height + y0) * width + x0) * channels + c]
                        }
                        ResizeKind::Trilinear => {
                            let t0 = t0f.floor() as usize;
                            let y0 = y0f.floor() as usize;
                            let x0 = x0f.floor() as usize;
                            let t1 = (t0 + 1).min(if resize_time { frames } else { tf } - 1);
                            let y1 = (y0 + 1).min(height - 1);
                            let x1 = (x0 + 1).min(width - 1);
                            let dt = t0f - t0f.floor();
                            let dy = y0f - y0f.floor();
                            let dx = x0f - x0f.floor();
                            let get = |t: usize, y: usize, x: usize| {
                                input[((t * height + y) * width + x) * channels + c]
                            };
                            let top = get(t0, y0, x0) * (1.0 - dx) + get(t0, y0, x1) * dx;
                            let bot = get(t1, y0, x0) * (1.0 - dx) + get(t1, y0, x1) * dx;
                            let top2 = get(t0, y1, x0) * (1.0 - dx) + get(t0, y1, x1) * dx;
                            let bot2 = get(t1, y1, x0) * (1.0 - dx) + get(t1, y1, x1) * dx;
                            (top * (1.0 - dy) + top2 * dy) * (1.0 - dt)
                                + (bot * (1.0 - dy) + bot2 * dy) * dt
                        }
                    };
                    out[((t * th + y) * tw + x) * channels + c] = value;
                }
            }
        }
    }
    (out, (tf, th, tw))
}

/// f32 卷积权重 + 偏置（`weight` 为 $[\text{out}, \text{in}, k_t, k_y,
/// k_x]$）。
#[derive(Clone, Debug)]
pub struct ConvF32 {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// 一个块的权重（类型与 [`BlockKind`] 一致）。
#[derive(Clone, Debug)]
pub enum BlockWeights {
    Residual {
        /// `in_layers.{slot_norm1}`（GN 仿射）。
        norm1: (Vec<f32>, Vec<f32>),
        /// `in_layers.{slot_conv1}`（3D 卷积）。
        conv1: ConvF32,
        /// `out_norm`（调制 GN 的原始仿射，forward 时折入）。
        norm2: (Vec<f32>, Vec<f32>),
        /// `out_layers.{slot_conv2}`（3D 卷积）。
        conv2: ConvF32,
        /// `emb_layers.0`（Linear [2h, d]）。
        emb0: (Vec<f32>, Vec<f32>),
        /// `emb_layers.1`（Linear [2h, d]，调制）。
        emb1: (Vec<f32>, Vec<f32>),
    },
    Temporal {
        /// `norm`（GN 仿射）。
        norm: (Vec<f32>, Vec<f32>),
        /// `dwconv`（$[C, 1, k, 1, 1]$ 时间深度卷积）。
        dwconv: (Vec<f32>, Vec<f32>),
        /// `pwconv`（$[C, C, 1, 1, 1]$ 逐点卷积）。
        pwconv: ConvF32,
    },
}

/// 上采样器权重（f32，自 F16 源无损转换）。
#[derive(Clone, Debug)]
pub struct UpscalerWeights {
    pub conv_in: ConvF32,
    pub conv_out: ConvF32,
    pub norm_out: (Vec<f32>, Vec<f32>),
    /// `embed.0`（Linear [h, 1]）。
    pub embed0: (Vec<f32>, Vec<f32>),
    /// `embed.2`（Linear [h, h]）。
    pub embed2: (Vec<f32>, Vec<f32>),
    pub in_blocks: Vec<BlockWeights>,
    pub out_blocks: Vec<BlockWeights>,
}

/// 读一个 F16 张量为 f32（区间读，校验精度与形状）。
fn read_f16_f32(file: &mut File, index: &Index, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let info = index.get(key).ok_or_else(|| {
        Error::missing_key(key.to_owned()).with_path(index.path().display().to_string())
    })?;
    if info.dtype != DType::F16 {
        return Err(
            Error::tensor(key, format!("upscaler 张量精度 {:?} 应为 F16", info.dtype))
                .with_path(index.path().display().to_string()),
        );
    }
    if info.shape != *shape {
        return Err(
            Error::shape(format!("{key}: 形状 {:?} 与期望 {shape:?}", info.shape))
                .with_path(index.path().display().to_string())
                .with_key(key.to_owned()),
        );
    }
    let elements = info.element_count();
    file.seek(std::io::SeekFrom::Start(index.file_offset(info) as u64))
        .map_err(|error| {
            Error::io(error.to_string()).with_path(index.path().display().to_string())
        })?;
    let mut raw = vec![0u8; elements * 2];
    file.read_exact(&mut raw).map_err(|error| {
        Error::io(format!("upscaler 张量 {key} 读取失败: {error}"))
            .with_path(index.path().display().to_string())
    })?;
    let mut out = Vec::with_capacity(elements);
    for i in 0..elements {
        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        out.push(f32::from_bits(f16_to_f32_bits(bits)));
    }
    Ok(out)
}

/// 按配置从 safetensors 索引加载权重（F16 → f32 无损）。
///
/// 形状/布局：键名约定（`prefix` = `in_blocks.{i}` / `out_blocks.{i}`）：
/// - `conv_in.weight [h, C, k, k, k]`、`conv_in.bias [h]`；
/// - `conv_out.weight [C, h, k, k, k]`、`conv_out.bias [C]`；
/// - `norm_out.weight/bias [h]`；
/// - `embed.0.weight [h, 1]`、`embed.0.bias [h]`、`embed.2.weight
///   [h, h]`、`embed.2.bias [h]`；
/// - Residual 块：`in_layers.{slot_norm1}.weight/bias [h]`、
///   `in_layers.{slot_conv1}.weight [h, h, k, k, k]`/`bias [h]`、
///   `out_norm.weight/bias [h]`、`out_layers.{slot_conv2}.weight
///   [h, h, k, k, k]`/`bias [h]`、`emb_layers.{0,1}.weight [2h, d]`/
///   `bias [2h]`；
/// - Temporal 块：`norm.weight/bias [h]`、`dwconv.weight
///   [h, 1, kernel, 1, 1]`/`bias [h]`、`pwconv.weight [h, h, 1, 1,
///   1]`/`bias [h]`。
/// 单位：f32。所有权：`index` 只读（内部开文件句柄区间读）。
/// 错误条件：键缺失（MissingKey，带路径）；精度非 F16（Tensor）；
/// 形状不符（Shape）；I/O 失败（Io）。
pub fn load_upscaler_weights(index: &Index, config: &UpscaleConfig) -> Result<UpscalerWeights> {
    let mut file = File::open(index.path()).map_err(|error| {
        Error::io(error.to_string()).with_path(index.path().display().to_string())
    })?;
    let k = config.conv_kernel;
    let h = config.hidden;
    let c = config.channels;
    let norm = |file: &mut File, index: &Index, prefix: &str| -> Result<(Vec<f32>, Vec<f32>)> {
        let weight = read_f16_f32(file, index, &format!("{prefix}.weight"), &[h])?;
        let bias = read_f16_f32(file, index, &format!("{prefix}.bias"), &[h])?;
        Ok((weight, bias))
    };
    let linear = |file: &mut File,
                  index: &Index,
                  prefix: &str,
                  in_dim: usize|
     -> Result<(Vec<f32>, Vec<f32>)> {
        let weight = read_f16_f32(file, index, &format!("{prefix}.weight"), &[h, in_dim])?;
        let bias = read_f16_f32(file, index, &format!("{prefix}.bias"), &[h])?;
        Ok((weight, bias))
    };
    // 块内 emb_layers：catalog 形状 [2h, d]/[2h]（输出折半为 scale/shift）。
    let linear2 = |file: &mut File,
                   index: &Index,
                   prefix: &str,
                   in_dim: usize|
     -> Result<(Vec<f32>, Vec<f32>)> {
        let weight = read_f16_f32(file, index, &format!("{prefix}.weight"), &[2 * h, in_dim])?;
        let bias = read_f16_f32(file, index, &format!("{prefix}.bias"), &[2 * h])?;
        Ok((weight, bias))
    };
    let blocks = |file: &mut File,
                  index: &Index,
                  prefix: &str,
                  kinds: &[BlockKind]|
     -> Result<Vec<BlockWeights>> {
        kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let name = format!("{prefix}.{i}");
                Ok(match kind {
                    BlockKind::Residual => {
                        let emb_dim = config.embed_dim;
                        let norm1 = norm(
                            file,
                            index,
                            &format!("{name}.in_layers.{}", config.slot_norm1),
                        )?;
                        let conv1w = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.in_layers.{c1}.weight", c1 = config.slot_conv1),
                            &[h, h, k, k, k],
                        )?;
                        let conv1b = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.in_layers.{c1}.bias", c1 = config.slot_conv1),
                            &[h],
                        )?;
                        let norm2 = norm(file, index, &format!("{name}.out_norm"))?;
                        let conv2w = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.out_layers.{o}.weight", o = config.slot_conv2),
                            &[h, h, k, k, k],
                        )?;
                        let conv2b = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.out_layers.{o}.bias", o = config.slot_conv2),
                            &[h],
                        )?;
                        let emb0 = linear2(file, index, &format!("{name}.emb_layers.0"), emb_dim)?;
                        let emb1 = linear2(file, index, &format!("{name}.emb_layers.1"), emb_dim)?;
                        BlockWeights::Residual {
                            norm1,
                            conv1: ConvF32 {
                                weight: conv1w,
                                bias: conv1b,
                            },
                            norm2,
                            conv2: ConvF32 {
                                weight: conv2w,
                                bias: conv2b,
                            },
                            emb0,
                            emb1,
                        }
                    }
                    BlockKind::Temporal { kernel } => {
                        let n = norm(file, index, &format!("{name}.norm"))?;
                        let dw_w = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.dwconv.weight"),
                            &[h, 1, *kernel, 1, 1],
                        )?;
                        let dw_b = read_f16_f32(file, index, &format!("{name}.dwconv.bias"), &[h])?;
                        let pw_w = read_f16_f32(
                            file,
                            index,
                            &format!("{name}.pwconv.weight"),
                            &[h, h, 1, 1, 1],
                        )?;
                        let pw_b = read_f16_f32(file, index, &format!("{name}.pwconv.bias"), &[h])?;
                        BlockWeights::Temporal {
                            norm: n,
                            dwconv: (dw_w, dw_b),
                            pwconv: ConvF32 {
                                weight: pw_w,
                                bias: pw_b,
                            },
                        }
                    }
                })
            })
            .collect()
    };

    let conv_in_w = read_f16_f32(&mut file, index, "conv_in.weight", &[h, c, k, k, k])?;
    let conv_in_b = read_f16_f32(&mut file, index, "conv_in.bias", &[h])?;
    let conv_out_w = read_f16_f32(&mut file, index, "conv_out.weight", &[c, h, k, k, k])?;
    let conv_out_b = read_f16_f32(&mut file, index, "conv_out.bias", &[c])?;
    let norm_out = norm(&mut file, index, "norm_out")?;
    let embed0 = linear(&mut file, index, "embed.0", 1)?;
    let embed2 = linear(&mut file, index, "embed.2", h)?;
    let in_blocks = blocks(&mut file, index, "in_blocks", &config.in_blocks)?;
    let out_blocks = blocks(&mut file, index, "out_blocks", &config.out_blocks)?;
    Ok(UpscalerWeights {
        conv_in: ConvF32 {
            weight: conv_in_w,
            bias: conv_in_b,
        },
        conv_out: ConvF32 {
            weight: conv_out_w,
            bias: conv_out_b,
        },
        norm_out,
        embed0,
        embed2,
        in_blocks,
        out_blocks,
    })
}

/// 上采样器（结构配置 + f32 权重）。
#[derive(Clone, Debug)]
pub struct Upscaler {
    config: UpscaleConfig,
    weights: UpscalerWeights,
}

impl Upscaler {
    pub fn new(config: UpscaleConfig, weights: UpscalerWeights) -> Self {
        Self { config, weights }
    }

    pub fn config(&self) -> &UpscaleConfig {
        &self.config
    }

    /// 前向：latent $[C, F, H, W]$（通道主序 f32）→ $[C, F', H', W']$
    /// （通道主序 f32），$(F', H', W') = \texttt{target\_shape}(F, H, W)$
    /// （3× 版 $3F \cdot 3H \cdot 3W$）。
    ///
    /// 管线：$(x - \text{mean})/\text{std}$ → 像素主序 → conv_in →
    /// in_blocks → 三轴 ×3 上采样 → out_blocks → 组归一化 + SiLU →
    /// conv_out → 反归一化 → 通道主序。
    ///
    /// 单位：f32。所有权：输入/输出均为切片/向量（不保留）。
    /// 错误条件：`latent` 长度 != $C \cdot F \cdot H \cdot W$（Shape）；
    /// 配置校验失败（Spec）；组归一化失败（Shape）。
    pub fn forward(
        &self,
        latent: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        self.config.check()?;
        let c = self.config.channels;
        let plane = frames * height * width;
        if latent.len() != c * plane {
            return Err(Error::shape(format!(
                "latent 长度 {} 与 [{}×{}×{}×{}] = {} 不符",
                latent.len(),
                c,
                frames,
                height,
                width,
                c * plane
            )));
        }
        let k = self.config.conv_kernel;
        let pad = (k - 1) / 2;
        // 归一化 → 像素主序。
        let mut rows = vec![0f32; plane * c];
        for ch in 0..c {
            let (m, s) = (self.config.mean[ch], self.config.std[ch]);
            for p in 0..plane {
                rows[p * c + ch] = (latent[ch * plane + p] - m) / s;
            }
        }
        let embedding = self.embedding();
        let mut hidden = conv3d(
            &rows,
            frames,
            height,
            width,
            c,
            &self.weights.conv_in.weight,
            &self.weights.conv_in.bias,
            self.config.hidden,
            k,
            pad,
        );
        let h = self.config.hidden;
        for (block, kind) in self.weights.in_blocks.iter().zip(&self.config.in_blocks) {
            hidden = self.apply_block(&hidden, frames, height, width, block, kind, &embedding)?;
        }
        let (enlarged, (frames2, height2, width2)) = resize3d(
            &hidden,
            frames,
            height,
            width,
            h,
            self.config.scale,
            self.config.resize_time,
            self.config.resize,
        );
        hidden = enlarged;
        for (block, kind) in self.weights.out_blocks.iter().zip(&self.config.out_blocks) {
            hidden =
                self.apply_block(&hidden, frames2, height2, width2, block, kind, &embedding)?;
        }
        let normalized = group_norm(
            &hidden,
            frames2,
            height2,
            width2,
            h,
            self.config.groups,
            &self.weights.norm_out.0,
            &self.weights.norm_out.1,
            self.config.epsilon,
        )?;
        let activated: Vec<f32> = normalized.iter().map(|&v| silu(v)).collect();
        let output = conv3d(
            &activated,
            frames2,
            height2,
            width2,
            h,
            &self.weights.conv_out.weight,
            &self.weights.conv_out.bias,
            c,
            k,
            pad,
        );
        // 反归一化 → 通道主序。
        let plane2 = frames2 * height2 * width2;
        let mut out = vec![0f32; c * plane2];
        for ch in 0..c {
            let (m, s) = (self.config.mean[ch], self.config.std[ch]);
            for p in 0..plane2 {
                out[ch * plane2 + p] = output[p * c + ch] * s + m;
            }
        }
        Ok(out)
    }

    /// 调制 embedding：$\text{Linear}_2(\text{SiLU}(\text{Linear}_0
    /// (\text{scale} - 1)))$（对照 mmh3 `embedding`）。
    pub fn embedding(&self) -> Vec<f32> {
        let x = self.config.scale as f32 - 1.0;
        let (w0, b0) = &self.weights.embed0;
        let first: Vec<f32> = (0..self.config.hidden).map(|o| b0[o] + w0[o] * x).collect();
        let activated: Vec<f32> = first.iter().map(|&v| silu(v)).collect();
        let (w2, b2) = &self.weights.embed2;
        (0..self.config.hidden)
            .map(|o| {
                b2[o]
                    + (0..self.config.hidden)
                        .map(|j| w2[o * self.config.hidden + j] * activated[j])
                        .sum::<f32>()
            })
            .collect()
    }

    /// 本块调制：$\text{Linear}(\text{SiLU}(\texttt{embedding}))$，输出
    /// 长度 $2h$（对照 mmh3 `modulated_norm` 的 modulation 步）：前 $h$ 为
    /// scale、后 $h$ 为 shift（调用方 `split_at(h)` 折入组归一化仿射）。
    fn block_modulation(&self, emb1: &(Vec<f32>, Vec<f32>), embedding: &[f32]) -> Vec<f32> {
        let (w, b) = emb1;
        let activated: Vec<f32> = embedding.iter().map(|&v| silu(v)).collect();
        (0..2 * self.config.hidden)
            .map(|o| {
                b[o] + (0..self.config.embed_dim)
                    .map(|j| w[o * self.config.embed_dim + j] * activated[j])
                    .sum::<f32>()
            })
            .collect()
    }

    fn apply_block(
        &self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        block: &BlockWeights,
        kind: &BlockKind,
        embedding: &[f32],
    ) -> Result<Vec<f32>> {
        let k = self.config.conv_kernel;
        let pad = (k - 1) / 2;
        let h = self.config.hidden;
        match (kind, block) {
            (
                BlockKind::Residual,
                BlockWeights::Residual {
                    norm1,
                    conv1,
                    norm2,
                    conv2,
                    emb0,
                    emb1,
                },
            ) => {
                // mmh3 文档化公式的 embedding 走全局 embed（见
                // `embedding`）；块内 emb_layers.0 的角色待 -1 对照。
                let _ = emb0;
                let normed = group_norm(
                    x,
                    frames,
                    height,
                    width,
                    h,
                    self.config.groups,
                    &norm1.0,
                    &norm1.1,
                    self.config.epsilon,
                )?;
                let a: Vec<f32> = normed.iter().map(|&v| silu(v)).collect();
                let c1 = conv3d(
                    &a,
                    frames,
                    height,
                    width,
                    h,
                    &conv1.weight,
                    &conv1.bias,
                    h,
                    k,
                    pad,
                );
                let modulation = self.block_modulation(emb1, embedding);
                // 折入仿射：modulation 前 h 为 scale、后 h 为 shift
                // （对照 mmh3 split_at(channels)：[h, h]）。
                let (s, sh) = modulation.split_at(h);
                let (w2, b2) = modulated_affine(&norm2.0, &norm2.1, s, sh)?;
                let normed2 = group_norm(
                    &c1,
                    frames,
                    height,
                    width,
                    h,
                    self.config.groups,
                    &w2,
                    &b2,
                    self.config.epsilon,
                )?;
                let b: Vec<f32> = normed2.iter().map(|&v| silu(v)).collect();
                let c2 = conv3d(
                    &b,
                    frames,
                    height,
                    width,
                    h,
                    &conv2.weight,
                    &conv2.bias,
                    h,
                    k,
                    pad,
                );
                let mut out = vec![0f32; x.len()];
                for (i, (u, v)) in x.iter().zip(c2.iter()).enumerate() {
                    out[i] = u + v;
                }
                Ok(out)
            }
            (
                BlockKind::Temporal { kernel },
                BlockWeights::Temporal {
                    norm,
                    dwconv,
                    pwconv,
                },
            ) => {
                let normed = group_norm(
                    x,
                    frames,
                    height,
                    width,
                    h,
                    self.config.groups,
                    &norm.0,
                    &norm.1,
                    self.config.epsilon,
                )?;
                let a: Vec<f32> = normed.iter().map(|&v| silu(v)).collect();
                // 时间深度卷积：每通道独立核（标准 depthwise，权重布局
                // [C, 1, kernel, 1, 1] → 通道 ch 的核为
                // $w_{ch \cdot k + j}$），只沿时间轴，零填充 kernel/2。
                let dpad = kernel / 2;
                let mut dw = vec![0f32; a.len()];
                let hw = height * width;
                for ch in 0..h {
                    for t in 0..frames {
                        for p in 0..hw {
                            let mut acc = dwconv.1[ch];
                            for j in 0..*kernel {
                                let tt = t as isize + j as isize - dpad as isize;
                                if tt < 0 || tt >= frames as isize {
                                    continue;
                                }
                                let idx = ((tt as usize) * hw + p) * h + ch;
                                acc += dwconv.0[ch * kernel + j] * a[idx];
                            }
                            dw[(t * hw + p) * h + ch] = acc;
                        }
                    }
                }
                let pw = conv3d(
                    &dw,
                    frames,
                    height,
                    width,
                    h,
                    &pwconv.weight,
                    &pwconv.bias,
                    h,
                    1,
                    0,
                );
                let mut out = vec![0f32; x.len()];
                for (i, (u, v)) in x.iter().zip(pw.iter()).enumerate() {
                    out[i] = u + v;
                }
                Ok(out)
            }
            _ => Err(Error::spec("块类型与权重变体不一致")),
        }
    }
}

/// 音频 latent 帧的采样数（32 kHz ÷ 40 帧/秒，生成管线）。
pub const AUDIO_SAMPLES_PER_LATENT: usize = 800;

/// 源 latent 网格（几何与时间约定对照 生成管线“几何与时间”）：
///
/// $$k=\lceil\max(F_{\text{req}}-5,0)/17\rceil,\quad F=17k+5,\quad
/// T_v=5k+2,\quad T_a=\operatorname{round}(40F/24)$$
///
/// 单位：帧/像素。`frames` 为 24 fps 视频帧数；`latent_frames` 为视频
/// latent 时间片；`audio_latent_frames` 为音频 latent 帧（40 帧/秒）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentGrid {
    pub frames: usize,
    pub latent_frames: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub audio_latent_frames: usize,
}

impl LatentGrid {
    /// 由目标帧数请求构造（向上对齐到 $F=17k+5$）。
    pub fn for_request(frames_req: usize, latent_h: usize, latent_w: usize) -> Self {
        Self::from_k(
            frames_req.saturating_sub(5).div_ceil(17),
            latent_h,
            latent_w,
        )
    }

    /// 由对齐档位 $k$ 构造。
    pub fn from_k(k: usize, latent_h: usize, latent_w: usize) -> Self {
        let frames = 17 * k + 5;
        let latent_frames = 5 * k + 2;
        // round(40F/24) 的整数形式（半进位）。
        let audio_latent_frames = (40 * frames + 12) / 24;
        Self {
            frames,
            latent_frames,
            latent_h,
            latent_w,
            audio_latent_frames,
        }
    }
}

/// 低分辨率源网格 → 3× 目标网格的坐标与时间对齐表。
///
/// 重建 RoPE / 条件空间位置 / 音视频时间对齐的接线属于；本表
/// 只给纯几何映射（主机可测）：
/// - 目标视频 latent：$T'_v = s \cdot T_v$、$H' = sH$、$W' = sW$
/// - 音频 latent **不上采样**（时长不变，$T_a$ 保持）；
/// - 公共时间原点：目标切片 $u$ 占全程 $[u/T'_v,\ (u+1)/T'_v)$，源
///   视频 latent 切片 $(u/s,\ u\bmod s)$，源音频 latent 帧区间
///   $[\lfloor u T_a/T'_v \rfloor,\ \lceil (u+1)T_a/T'_v\rceil)$。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpscaleGridMap {
    pub source: LatentGrid,
    /// 上采样倍率（3× 版为 3）。
    pub scale: usize,
}

impl UpscaleGridMap {
    pub fn new(source: LatentGrid, scale: usize) -> Self {
        Self { source, scale }
    }

    /// 目标网格（视频 latent 三轴 ×scale；音频 latent 不变；视频帧数
    /// 同 ×scale）。
    pub fn target(&self) -> LatentGrid {
        LatentGrid {
            frames: self.source.frames * self.scale,
            latent_frames: self.source.latent_frames * self.scale,
            latent_h: self.source.latent_h * self.scale,
            latent_w: self.source.latent_w * self.scale,
            audio_latent_frames: self.source.audio_latent_frames,
        }
    }

    /// 目标切片 → 源 latent 切片 $(j,\ r)$：$(u/s,\ u \bmod s)$。
    ///
    /// 错误条件：切片越界（Spec，带切片与目标切片数）。
    pub fn src_slice_of_target(&self, slice: usize) -> Result<(usize, usize)> {
        let target_slices = self.source.latent_frames * self.scale;
        if slice >= target_slices {
            return Err(Error::spec(format!(
                "目标切片 {slice} 越界（目标共 {target_slices} 片）"
            )));
        }
        Ok((slice / self.scale, slice % self.scale))
    }

    /// 目标切片的时间区间（秒）：全程 $D = F/24$ 均匀切分。
    ///
    /// 错误条件：切片越界（Spec）。
    pub fn target_time_range(&self, slice: usize) -> Result<(f64, f64)> {
        let target_slices = self.source.latent_frames * self.scale;
        if slice >= target_slices {
            return Err(Error::spec(format!(
                "目标切片 {slice} 越界（目标共 {target_slices} 片）"
            )));
        }
        let duration = self.source.frames as f64 / 24.0;
        Ok((
            slice as f64 * duration / target_slices as f64,
            (slice + 1) as f64 * duration / target_slices as f64,
        ))
    }

    /// 目标视频帧号 → 源 latent 切片：
    /// $\min(\lfloor f \cdot T_v / F \rfloor,\ T_v - 1)$（目标帧 $f \in
    /// [0,\ s \cdot F)$）。
    ///
    /// 错误条件：帧号越界（Spec）。
    pub fn frame_to_src_slice(&self, frame: usize) -> Result<usize> {
        let target_frames = self.source.frames * self.scale;
        if frame >= target_frames {
            return Err(Error::spec(format!(
                "目标帧 {frame} 越界（目标共 {target_frames} 帧）"
            )));
        }
        Ok(std::cmp::min(
            (frame * self.source.latent_frames) / self.source.frames,
            self.source.latent_frames - 1,
        ))
    }

    /// 目标切片的源音频 latent 帧区间 $[\lfloor u T_a/T'_v \rfloor,\
    /// \lceil (u+1) T_a/T'_v \rceil)$（音频不上采样，均匀切分，公共
    /// 时间原点）。
    ///
    /// 错误条件：切片越界（Spec）。
    pub fn audio_frames_for_target_slice(&self, slice: usize) -> Result<std::ops::Range<usize>> {
        let target_slices = self.source.latent_frames * self.scale;
        if slice >= target_slices {
            return Err(Error::spec(format!(
                "目标切片 {slice} 越界（目标共 {target_slices} 片）"
            )));
        }
        let t_a = self.source.audio_latent_frames;
        Ok((slice * t_a) / target_slices..((slice + 1) * t_a + target_slices - 1) / target_slices)
    }

    /// 目标切片的源音频采样区间（32 kHz；每 latent 帧
    /// [`AUDIO_SAMPLES_PER_LATENT`] = 800 采样）。
    pub fn audio_samples_for_target_slice(&self, slice: usize) -> Result<std::ops::Range<usize>> {
        let range = self.audio_frames_for_target_slice(slice)?;
        Ok(range.start * AUDIO_SAMPLES_PER_LATENT..range.end * AUDIO_SAMPLES_PER_LATENT)
    }
}
