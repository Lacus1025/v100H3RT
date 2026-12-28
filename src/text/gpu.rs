//! Qwen TP4 与视觉塔 GPU 执行入口，以及每卡权重装载（主机侧解码）。
//!
//! 结构（与主机参考同构，输入输出布局不变）：
//! - 每卡权重：q/k/v_proj 按 Q/KV 头行段、gate/up 按行段（输出列分片）、
//!   o_proj/down 按列段（装载期重排为连续 `[hidden, 每卡列]`），norm 复制；
//!   与 [crate::text::qwen::QwenShard] 逐张量同形；
//! - 每层两阶段：① RMSNorm → q/k/v GEMM → q/k 逐头 RMSNorm → MRoPE 旋转
//!   → 本地因果 GQA（本卡 Q 头 `[16r, 16r+16)` 恰好映射 KV 头
//!   `[2r, 2r+2)`，无需跨卡通信）→ o_proj 列段 GEMM → 四卡 SUM → 残差；
//!   ② RMSNorm → gate/up GEMM → SiLU(gate)·up → down 列段 GEMM → 四卡
//!   SUM → 残差。输出为未经最终 Norm 的 `[L, hidden]` FP16（不跑 final
//!   norm / LM head，KV 不跨层留存）；
//! - 视觉塔：patch 卷积（线性）+ 位置嵌入（主机预计算，插值规则与
//!   [crate::text::vision] 同一函数）→ 27 层（LayerNorm+bias → q/k/v
//!   GEMM+bias → 二维旋转 → 双向 SDPA → proj+bias → 残差 → LayerNorm+bias
//!   → fc1+bias → GELU → fc2+bias → 残差）→ merger（LayerNorm → 2×2 拼接
//!   → fc1 → GELU → fc2）。视觉塔整卡复制执行（不做 TP 分片）。
//!
//! 复用的 1CatRT 接口（`runtime::ffi::c`，2026-12 已核对符号）：
//! `onecat_gemm_fp16`（FP32 累加）、`onecat_rms_norm_fp16`（标准路径）、
//! `onecat_silu_and_mul_fp16`、`onecat_add_fp16`、`onecat_comm_all_reduce`
//! （经 `runtime::comm::Group::sum`，NCCL SUM）、`onecat_vram_alloc` /
//! `onecat_memcpy_h2d_async` / `onecat_memcpy_d2h_async`（经
//! `runtime::memory`）。
//!
//! H3 补充内核（本地 ABI 见本模块 `abi`）：
//! - `h3rt_mrope_rotate_fp16`：交错 MRoPE（角度表 `[tokens, 3n]` FP32，
//!   配对 `(i, i+3n)`，i < 3n；尾部 `head_dim−6n` 不变）；
//! - `h3rt_causal_gqa_sdpa_fp16`：因果 GQA（1CatRT 变长 SDPA 为双向，
//!   不能复用；FP32 统计、scale 传入）；
//! - `h3rt_layernorm_bias_fp16`：视觉 LayerNorm（仿射 + bias，FP32 统计）；
//! - `h3rt_gelu_fp16`：GELU（tanh 近似可选，与 vision 参考同式）；
//! - `h3rt_vit_sdpa_fp16`：双向变长 SDPA（ViT 头维 72；1CatRT 快路径
//!   D128，不适用）；
//! - `h3rt_vision_rope2d_fp16`：视觉二维旋转（前 head_dim/4 对按行、
//!   后 head_dim/4 对按列，角 = 坐标×频率，FP32 sin/cos）；
//! - `h3rt_merger_concat2x2_fp16`：2×2 patch 组行拼接（索引表驱动）。
//!
//! 数值约定（与主机参考一致）：数据面 FP16；矩阵乘 FP32 累加；RMS/LN/
//! softmax 统计 FP32。主机侧只做解码、分段与受检 FP16 转换（非有限/
//! 超范围拒绝，禁止静默饱和）。默认构建：权重装载与内核参数校验可用，
//! 设备执行入口仅在 `sm70` 特性下存在（无 GPU 后端时禁止 CPU 回退）。
//!
//! 错误条件：维度为 0 / 不能被 4 整除；字节数与形状不符；不同设备；
//! INT4 布局未核验（拒绝猜测）；字节未 16 对齐（SDPA 族）；默认构建
//! 调设备内核。

use std::path::Path;

use crate::error::{Error, Result};
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::{check_dims, expect_aligned16};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;
use crate::text::qwen::{QwenConfig, RANKS};
use crate::text::vision::VisionConfig;
use crate::text::weights::{WeightSource, read_range, take};
use crate::weights::convrot::Int4Layout;
use crate::weights::header::{DType, Index};
use crate::weights::load::f32_to_f16_bits;
use crate::weights::quant;

/// 受检 f32 → FP16 位模式：非有限或超出 `[−65504, 65504]` 拒绝。
fn f16_checked(name: &str, value: f32) -> Result<u16> {
    if !value.is_finite() {
        return Err(Error::tensor(
            name,
            format!("权重值 {value} 非有限，拒绝转换 FP16"),
        ));
    }
    if value.abs() > 65504.0 {
        return Err(Error::tensor(
            name,
            format!("权重值 {value} 超出 FP16 范围，拒绝静默饱和"),
        ));
    }
    Ok(f32_to_f16_bits(value))
}

/// 读一个期望形状的张量并受检转 FP16（全量）。
fn take_f16(index: &Index, source: &WeightSource, key: &str, shape: &[usize]) -> Result<Vec<u16>> {
    let data = take(index, source, key, shape)?;
    data.iter().map(|value| f16_checked(key, *value)).collect()
}

/// 从 f32 行主序 `[rows, cols]` 取行段 `[row0, row1)` → 受检 FP16。
fn row_segment_f16(
    data: &[f32],
    key: &str,
    cols: usize,
    row0: usize,
    row1: usize,
) -> Result<Vec<u16>> {
    if row0 > row1 || row1 > data.len() / cols {
        return Err(Error::shape(format!(
            "{key} 行段 [{row0}, {row1}) 越界（行数 {}）",
            data.len() / cols
        )));
    }
    data[row0 * cols..row1 * cols]
        .iter()
        .map(|value| f16_checked(key, *value))
        .collect()
}

/// 从 f32 行主序 `[rows, cols]` 取列段 `[col0, col1)` 每行连续段 → 受检 FP16。
fn col_segment_f16(
    data: &[f32],
    key: &str,
    cols: usize,
    col0: usize,
    col1: usize,
) -> Result<Vec<u16>> {
    if col0 > col1 || col1 > cols {
        return Err(Error::shape(format!(
            "{key} 列段 [{col0}, {col1}) 越界（列数 {cols}）"
        )));
    }
    let mut out = Vec::with_capacity(data.len() / cols * (col1 - col0));
    for row in data.chunks_exact(cols) {
        for value in &row[col0..col1] {
            out.push(f16_checked(key, *value)?);
        }
    }
    Ok(out)
}

/// 一个 INT4 ConvRot 投影的每卡 FP16 段（登记布局核验 + 真实还原 + 分段）。
///
/// `row0/row1` 与 `col0/col1` 描述逻辑形状上的行段与列段；二者可全取
/// （全量段）或只取其一（另一维取全）。
fn load_int4_rank_segment(
    index: &Index,
    source: &WeightSource,
    key: &str,
    rows: usize,
    cols: usize,
    row0: usize,
    row1: usize,
    col0: usize,
    col1: usize,
) -> Result<Vec<u16>> {
    if !matches!(source, WeightSource::Int4ConvRot(_)) {
        return Err(Error::tensor(
            key,
            "INT4 ConvRot 段装载仅接受 Int4ConvRot 源",
        ));
    }
    let layout = Int4Layout::registered_layout().ok_or_else(|| {
        Error::other(format!(
            "INT4 ConvRot（{key}）缺少已核验的布局登记（须对照源实现与目标机输出，\
             核验 nibble 排列与符号编码后登记），\
             拒绝猜测 bit 排列产出数值"
        ))
        .with_key(key.to_owned())
        .with_path(index.path().display().to_string())
    })?;
    let stem = key
        .strip_suffix(".weight")
        .ok_or_else(|| Error::tensor(key, "投影键缺 .weight 后缀"))?;
    let desc_key = format!("{stem}.comfy_quant");
    let desc_info = index.get(&desc_key).ok_or_else(|| {
        Error::missing_key(desc_key.clone()).with_path(index.path().display().to_string())
    })?;
    if desc_info.dtype != DType::U8 {
        return Err(Error::tensor(
            &desc_key,
            format!("量化描述 dtype {:?} 不是 U8", desc_info.dtype),
        ));
    }
    let desc = quant::parse_description(&desc_key, &read_range(index, desc_info)?)?;
    let scale_key = format!("{stem}.weight_scale");
    let scale_info = index.get(&scale_key).ok_or_else(|| {
        Error::missing_key(scale_key.clone()).with_path(index.path().display().to_string())
    })?;
    if scale_info.dtype != DType::F32 || scale_info.shape != [rows] {
        return Err(Error::tensor(
            &scale_key,
            format!(
                "期望逐行 F32[{rows}]，实际 {:?}{:?}",
                scale_info.dtype, scale_info.shape
            ),
        ));
    }
    let scale_bytes = read_range(index, scale_info)?;
    if scale_bytes.len() % 4 != 0 {
        return Err(Error::tensor(
            &scale_key,
            format!("scale {} 字节不是 4 的整数倍", scale_bytes.len()),
        ));
    }
    let scale: Vec<f32> = scale_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let weight_info = index
        .get(key)
        .ok_or_else(|| Error::missing_key(key).with_path(index.path().display().to_string()))?;
    if weight_info.dtype != DType::I8 || cols % 2 != 0 || weight_info.shape != [rows, cols / 2] {
        return Err(Error::tensor(
            key,
            format!(
                "INT4 容器应为 I8[{rows},{}]，实际 {:?}{:?}",
                cols / 2,
                weight_info.dtype,
                weight_info.shape
            ),
        ));
    }
    // 行切分只读取本卡对应行；列切分先截取整组，避免解码另外三卡的数据。
    if col0 % 256 != 0 || col1 % 256 != 0 {
        return Err(Error::shape(format!("{key}: INT4 分片未按 256 列对齐")));
    }
    let mut slice = weight_info.clone();
    let start = slice.data_range.start;
    slice.data_range = start + row0 * (cols / 2)..start + row1 * (cols / 2);
    let mut container = read_range(index, &slice)?;
    let width = col1 - col0;
    if width != cols {
        for row in 0..row1 - row0 {
            let offset = (row * cols + col0) / 2;
            container.copy_within(offset..offset + width / 2, row * width / 2);
        }
        container.truncate((row1 - row0) * width / 2);
    }
    let decode = |bytes: &[u8], scales: &[f32]| -> Result<Vec<u16>> {
        let decoded =
            quant::decode_int4_convrot(key, &desc, bytes, scales, scales.len(), width, layout)?;
        if !decoded.is_ok() {
            return Err(Error::tensor(key, "INT4 还原出现非有限值或 FP16 上溢"));
        }
        Ok(decoded.data)
    };
    let scales = &scale[row0..row1];
    if container.len() < 1024 * 1024 {
        return decode(&container, scales);
    }
    std::thread::scope(|scope| {
        let block = scales.len().div_ceil(4);
        let jobs: Vec<_> = container
            .chunks(block * (width / 2))
            .zip(scales.chunks(block))
            .map(|(bytes, sc)| scope.spawn(move || decode(bytes, sc)))
            .collect();
        let mut out = Vec::with_capacity(scales.len() * width);
        for job in jobs {
            out.extend(
                job.join()
                    .map_err(|_| Error::other("INT4 行块转换线程异常"))??,
            );
        }
        Ok(out)
    })
}

/// 每卡每层形状（TP4 对称分片；与 `QwenShard` 同形）。
#[derive(Clone, Copy, Debug)]
pub struct QwenRankShapes {
    pub hidden: usize,
    /// 每卡 Q 内宽（q_heads/4 × head_dim）。
    pub q_seg: usize,
    /// 每卡 KV 内宽（kv_heads/4 × head_dim）。
    pub kv_seg: usize,
    /// 每卡 FFN 宽（ffn/4）。
    pub ffn_seg: usize,
}

impl QwenRankShapes {
    /// 错误条件：配置不自洽；TP4 不可整除。
    pub fn from_config(config: &QwenConfig) -> Result<Self> {
        config.check()?;
        config.check_tp4()?;
        Ok(Self {
            hidden: config.hidden,
            q_seg: config.q_heads / RANKS * config.head_dim,
            kv_seg: config.kv_heads / RANKS * config.head_dim,
            ffn_seg: config.ffn / RANKS,
        })
    }
}

/// 每卡一层权重（FP16 位模式，行主序；形状见 [QwenRankShapes]）。
#[derive(Clone, Debug)]
pub struct QwenRankLayer {
    pub rank: usize,
    pub layer: usize,
    /// `[hidden]`。
    pub input_ln: Vec<u16>,
    pub post_ln: Vec<u16>,
    /// `[head_dim]`。
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    /// `[q_seg, hidden]`。
    pub q_proj: Vec<u16>,
    /// `[kv_seg, hidden]`。
    pub k_proj: Vec<u16>,
    pub v_proj: Vec<u16>,
    /// `[hidden, q_seg]`（列段重排为连续）。
    pub o_proj: Vec<u16>,
    /// `[ffn_seg, hidden]`。
    pub gate: Vec<u16>,
    pub up: Vec<u16>,
    /// `[hidden, ffn_seg]`（列段重排为连续）。
    pub down: Vec<u16>,
}

/// 每卡若干层权重。
#[derive(Clone, Debug)]
pub struct QwenRankWeights {
    pub rank: usize,
    pub layers: Vec<QwenRankLayer>,
}

/// 装载一个 rank 一层的全部权重（主机侧，受检转 FP16）。
///
/// 源格式：
/// - Bf16/Fp16：逻辑形状张量直接解码后分段；
/// - Int4ConvRot（7 号）：I8 容器 + F32 逐行 scale + U8 描述，经
///   [crate::weights::quant::decode_int4_convrot] 真实还原（Hadamard +
///   scale + FP16）；登记布局未核验时明确拒绝。
///
/// 错误条件：rank ≥ 4；层越界；TP4 不可整除；键缺失；形状不符；
/// INT4 布局未核验；权重非有限/超 FP16 范围。
pub fn load_qwen_rank_layer(
    path: &Path,
    source: WeightSource,
    config: &QwenConfig,
    layer: usize,
    rank: usize,
) -> Result<QwenRankLayer> {
    if rank >= RANKS {
        return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
    }
    if layer >= config.layers {
        return Err(
            Error::spec(format!("层 {layer} 越界（层数 {}）", config.layers)).with_layer(layer),
        );
    }
    // INT4 ConvRot（7 号）：若缺少已核验的登记布局，在读任何张量
    // 之前统一拒绝，禁止猜测 bit 排列。
    if matches!(source, WeightSource::Int4ConvRot(_)) && Int4Layout::registered_layout().is_none() {
        return Err(Error::other(
            "INT4 ConvRot 缺少已核验的布局登记（须对照源实现与目标机输出，\
             核验 nibble 排列与符号编码后登记），拒绝猜测 bit 排列产出数值",
        )
        .with_path(path.display().to_string()));
    }
    let shapes = QwenRankShapes::from_config(config)?;
    let index = Index::open(path)?;
    let p = format!("model.layers.{layer}");
    let key = |relative: &str| format!("{p}.{relative}");

    // 清单 7 号的四个归一化权重仍为 BF16；只有线性投影是 INT4。
    let norm_source = match &source {
        WeightSource::Int4ConvRot(path) => WeightSource::Bf16(path.clone()),
        other => other.clone(),
    };
    let norm = |relative: &str| -> Result<Vec<u16>> {
        take_f16(&index, &norm_source, &key(relative), &[shapes.hidden])
    };
    let proj_rows = |relative: &str, seg: usize| -> Result<Vec<u16>> {
        let k = key(relative);
        let logical_rows = match relative {
            "self_attn.q_proj.weight" => config.q_inner(),
            "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => config.kv_inner(),
            "mlp.gate_proj.weight" | "mlp.up_proj.weight" => config.ffn,
            _ => unreachable!("proj_rows 仅接受 q/k/v/gate/up 投影键"),
        };
        match &source {
            WeightSource::Bf16(_) | WeightSource::Fp16(_) => {
                let data = take(&index, &source, &k, &[logical_rows, config.hidden])?;
                row_segment_f16(&data, &k, config.hidden, rank * seg, (rank + 1) * seg)
            }
            WeightSource::Int4ConvRot(_) => load_int4_rank_segment(
                &index,
                &source,
                &k,
                logical_rows,
                config.hidden,
                rank * seg,
                (rank + 1) * seg,
                0,
                config.hidden,
            ),
        }
    };
    let proj_cols = |relative: &str, rows: usize, cols: usize, seg: usize| -> Result<Vec<u16>> {
        let k = key(relative);
        match &source {
            WeightSource::Bf16(_) | WeightSource::Fp16(_) => {
                let data = take(&index, &source, &k, &[rows, cols])?;
                col_segment_f16(&data, &k, cols, rank * seg, (rank + 1) * seg)
            }
            WeightSource::Int4ConvRot(_) => load_int4_rank_segment(
                &index,
                &source,
                &k,
                rows,
                cols,
                0,
                rows,
                rank * seg,
                (rank + 1) * seg,
            ),
        }
    };

    Ok(QwenRankLayer {
        rank,
        layer,
        input_ln: norm("input_layernorm.weight")?,
        post_ln: norm("post_attention_layernorm.weight")?,
        q_norm: take_f16(
            &index,
            &norm_source,
            &key("self_attn.q_norm.weight"),
            &[config.head_dim],
        )?,
        k_norm: take_f16(
            &index,
            &norm_source,
            &key("self_attn.k_norm.weight"),
            &[config.head_dim],
        )?,
        q_proj: proj_rows("self_attn.q_proj.weight", shapes.q_seg)?,
        k_proj: proj_rows("self_attn.k_proj.weight", shapes.kv_seg)?,
        v_proj: proj_rows("self_attn.v_proj.weight", shapes.kv_seg)?,
        o_proj: proj_cols(
            "self_attn.o_proj.weight",
            config.hidden,
            config.q_inner(),
            shapes.q_seg,
        )?,
        gate: proj_rows("mlp.gate_proj.weight", shapes.ffn_seg)?,
        up: proj_rows("mlp.up_proj.weight", shapes.ffn_seg)?,
        down: proj_cols(
            "mlp.down_proj.weight",
            config.hidden,
            config.ffn,
            shapes.ffn_seg,
        )?,
    })
}

/// 装载一个 rank 的连续层区间（`layers`）权重。
pub fn load_qwen_rank_weights(
    path: &Path,
    source: WeightSource,
    config: &QwenConfig,
    rank: usize,
    layers: std::ops::Range<usize>,
) -> Result<QwenRankWeights> {
    let mut out = Vec::with_capacity(layers.end.saturating_sub(layers.start));
    for layer in layers {
        out.push(load_qwen_rank_layer(
            path,
            source.clone(),
            config,
            layer,
            rank,
        )?);
    }
    Ok(QwenRankWeights { rank, layers: out })
}

/// 视觉塔每层权重（FP16 位模式；视觉塔整卡复制，不分片）。
#[derive(Clone, Debug)]
pub struct VisionBlockF16 {
    pub norm1: Vec<u16>,
    pub norm1_bias: Vec<u16>,
    /// q/k/v 段（行段，各 `[inner, hidden]`，inner = heads × head_dim）。
    pub q: Vec<u16>,
    pub q_bias: Vec<u16>,
    pub k: Vec<u16>,
    pub k_bias: Vec<u16>,
    pub v: Vec<u16>,
    pub v_bias: Vec<u16>,
    /// `[hidden, inner]`。
    pub proj: Vec<u16>,
    pub proj_bias: Vec<u16>,
    pub norm2: Vec<u16>,
    pub norm2_bias: Vec<u16>,
    /// `[ffn, hidden]` / `[hidden, ffn]`。
    pub fc1: Vec<u16>,
    pub fc1_bias: Vec<u16>,
    pub fc2: Vec<u16>,
    pub fc2_bias: Vec<u16>,
}

/// merger / DeepStack 权重（FP16）。
#[derive(Clone, Debug)]
pub struct VisionMergerF16 {
    /// norm 宽度（主 merger = hidden，DeepStack = 4×hidden）。
    pub norm_dim: usize,
    pub norm: Vec<u16>,
    pub norm_bias: Vec<u16>,
    /// `[4×hidden, 4×hidden]`。
    pub fc1: Vec<u16>,
    pub fc1_bias: Vec<u16>,
    /// `[out_dim, 4×hidden]`。
    pub fc2: Vec<u16>,
    pub fc2_bias: Vec<u16>,
}

/// 视觉塔全部权重（FP16 位模式）。
#[derive(Clone, Debug)]
pub struct VisionWeightsF16 {
    /// patch 卷积 `[hidden, 3×2×16×16]`（值序 通道×帧×行×列）。
    pub patch_proj: Vec<u16>,
    pub patch_bias: Vec<u16>,
    /// 位置嵌入表 `[pos_grid², hidden]`。
    pub pos_embed: Vec<u16>,
    pub blocks: Vec<VisionBlockF16>,
    pub merger: VisionMergerF16,
    /// 3 个 DeepStack（源层号未登记时仍装载权重，执行缺口见 vision 模块）。
    pub deepstack: Vec<VisionMergerF16>,
}

/// 装载视觉塔权重（FP16）。
///
/// catalog 7 号视觉塔全部登记为 BF16：`Int4ConvRot` 源不适用（明确拒绝，
/// 不猜测哪些张量走量化）。
///
/// 错误条件：键缺失；形状不符；权重非有限/超 FP16 范围。
pub fn load_vision_weights_f16(
    path: &Path,
    source: WeightSource,
    config: &VisionConfig,
) -> Result<VisionWeightsF16> {
    if matches!(source, WeightSource::Int4ConvRot(_)) {
        return Err(Error::other(
            "视觉塔权重在 catalog 7 号全部登记为 BF16，INT4 ConvRot 源不适用",
        )
        .with_path(path.display().to_string()));
    }
    config.check()?;
    let index = Index::open(path)?;
    let hidden = config.hidden;
    let inner = config.heads * config.head_dim;
    let group = 4 * hidden;

    let merger = |prefix: &str, norm_dim: usize| -> Result<VisionMergerF16> {
        let g = group;
        Ok(VisionMergerF16 {
            norm_dim,
            norm: take_f16(
                &index,
                &source,
                &format!("{prefix}.norm.weight"),
                &[norm_dim],
            )?,
            norm_bias: take_f16(&index, &source, &format!("{prefix}.norm.bias"), &[norm_dim])?,
            fc1: take_f16(
                &index,
                &source,
                &format!("{prefix}.linear_fc1.weight"),
                &[g, g],
            )?,
            fc1_bias: take_f16(&index, &source, &format!("{prefix}.linear_fc1.bias"), &[g])?,
            fc2: take_f16(
                &index,
                &source,
                &format!("{prefix}.linear_fc2.weight"),
                &[config.out_dim, g],
            )?,
            fc2_bias: take_f16(
                &index,
                &source,
                &format!("{prefix}.linear_fc2.bias"),
                &[config.out_dim],
            )?,
        })
    };

    let mut blocks = Vec::with_capacity(config.layers);
    for layer in 0..config.layers {
        let p = format!("visual.blocks.{layer}");
        let qkv = take(
            &index,
            &source,
            &format!("{p}.attn.qkv.weight"),
            &[3 * inner, hidden],
        )?;
        let qkv_bias = take(&index, &source, &format!("{p}.attn.qkv.bias"), &[3 * inner])?;
        let qkv_name = format!("{p}.attn.qkv.weight");
        let seg = |row: usize| -> Result<Vec<u16>> {
            qkv[row * hidden..row * hidden + inner * hidden]
                .iter()
                .map(|v| f16_checked(&qkv_name, *v))
                .collect()
        };
        let bias_seg = |row: usize| -> Result<Vec<u16>> {
            qkv_bias[row * inner..(row + 1) * inner]
                .iter()
                .map(|v| f16_checked(&format!("{p}.attn.qkv.bias"), *v))
                .collect()
        };
        blocks.push(VisionBlockF16 {
            norm1: take_f16(&index, &source, &format!("{p}.norm1.weight"), &[hidden])?,
            norm1_bias: take_f16(&index, &source, &format!("{p}.norm1.bias"), &[hidden])?,
            q: seg(0)?,
            q_bias: bias_seg(0)?,
            k: seg(inner)?,
            k_bias: bias_seg(1)?,
            v: seg(2 * inner)?,
            v_bias: bias_seg(2)?,
            proj: take_f16(
                &index,
                &source,
                &format!("{p}.attn.proj.weight"),
                &[hidden, inner],
            )?,
            proj_bias: take_f16(&index, &source, &format!("{p}.attn.proj.bias"), &[hidden])?,
            norm2: take_f16(&index, &source, &format!("{p}.norm2.weight"), &[hidden])?,
            norm2_bias: take_f16(&index, &source, &format!("{p}.norm2.bias"), &[hidden])?,
            fc1: take_f16(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc1.weight"),
                &[config.ffn, hidden],
            )?,
            fc1_bias: take_f16(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc1.bias"),
                &[config.ffn],
            )?,
            fc2: take_f16(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc2.weight"),
                &[hidden, config.ffn],
            )?,
            fc2_bias: take_f16(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc2.bias"),
                &[hidden],
            )?,
        });
    }
    Ok(VisionWeightsF16 {
        patch_proj: take_f16(
            &index,
            &source,
            "visual.patch_embed.proj.weight",
            &[hidden, crate::text::display::PATCH_VALUES],
        )?,
        patch_bias: take_f16(&index, &source, "visual.patch_embed.proj.bias", &[hidden])?,
        pos_embed: take_f16(
            &index,
            &source,
            "visual.pos_embed.weight",
            &[config.pos_grid * config.pos_grid, hidden],
        )?,
        blocks,
        merger: merger("visual.merger", hidden)?,
        deepstack: (0..3)
            .map(|level| merger(&format!("visual.deepstack_merger_list.{level}"), group))
            .collect::<Result<_>>()?,
    })
}

/// 1CatRT 标准 RMSNorm（无调制）：`y = x·rsqrt(Σx²/W + eps)·weight`。
///
/// 形状/布局（行主序、设备端、FP16）：`input`/`output` `[rows, width]`；
/// `weight` `[width]`。统计 FP32（内核语义）。
/// 错误条件：维度为零；字节数不符；不同设备；默认构建。
pub fn rms_norm(
    input: &DeviceSlice,
    weight: &DeviceSlice,
    output: &DeviceSlice,
    rows: usize,
    width: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if rows == 0 || width == 0 {
        return Err(Error::shape("rms_norm: 维度必须为正"));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize]| {
        let expected = check_dims(name, dims, crate::runtime::ffi::FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("input", input, &[rows, width])?;
    expect("weight", weight, &[width])?;
    expect("output", output, &[rows, width])?;
    same_device(&[*input, *weight, *output])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::OnecatRmsNormDesc;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::status_error;

        let desc = OnecatRmsNormDesc {
            input: input.as_ptr(),
            hidden_inout: std::ptr::null_mut(),
            residual_inout: std::ptr::null_mut(),
            gate_z: std::ptr::null(),
            weight: weight.as_ptr(),
            output: output.as_mut_ptr(),
            num_tokens: rows as i32,
            num_heads: 0,
            hidden_size: width as i32,
            eps,
            gemma_style: false,
        };
        let status = unsafe { c::onecat_rms_norm_fp16(&desc, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "rms_norm"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (input, weight, output, rows, width, eps, stream);
        Err(backend_missing("rms_norm"))
    }
}

/// 本地 ABI（设计决策 D7）：`src/runtime/ffi.rs` 不在本任务可写范围，
/// 本文件新增 H3 补充内核的 repr(C) 描述符与 extern 声明本地化于此；
/// 字段序待 `native/include/h3rt.h` 合并批次同步。
#[cfg(feature = "sm70")]
mod abi {
    use std::ffi::c_void;

    /// H3 状态码（数值与 1CatRT 约定一致，见 native/include/h3rt.h）。
    pub const H3RT_OK: i32 = 0;
    #[allow(dead_code)]
    pub const H3RT_ERR_INVALID_ARG: i32 = 1;
    #[allow(dead_code)]
    pub const H3RT_ERR_CUDA: i32 = 2;
    #[allow(dead_code)]
    pub const H3RT_ERR_OOM: i32 = 3;
    #[allow(dead_code)]
    pub const H3RT_ERR_UNSUPPORTED: i32 = 4;
    #[allow(dead_code)]
    pub const H3RT_ERR_INTERNAL: i32 = 10;

    /// 交错 MRoPE（Q/K 原地）：`x [tokens, heads, head_dim]` FP16；
    /// 角度表 `angles [tokens, half]` FP32（half = 3×频率数）；每 (token,
    /// 头) 对 (i, i+half)（i < half）按 `angles[t·half+i]` 旋转，
    /// 尾部 `head_dim − 2·half` 不变；FP32 sin/cos 后写回 FP16。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtMropeRotateDesc {
        pub x: *mut c_void,
        pub angles: *const c_void,
        pub tokens: i32,
        pub heads: i32,
        pub head_dim: i32,
        pub half: i32,
        pub stream: *mut c_void,
    }

    /// 因果 GQA（prefill）：q/v/output `[tokens, q_heads, head_dim]`、
    /// k/v `[tokens, kv_heads, head_dim]`（q/k/v/output 均 FP16）；
    /// group = q_heads/kv_heads；token t 只可见 ≤ t；FP32 统计；
    /// `softmax_scale` 调用方传入（真实 1/√128）。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtCausalGqaSdpaDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub output: *mut c_void,
        pub tokens: i32,
        pub q_heads: i32,
        pub kv_heads: i32,
        pub head_dim: i32,
        pub softmax_scale: f32,
        pub stream: *mut c_void,
    }

    /// 视觉 LayerNorm（仿射 + bias）：`input/output [rows, width]` FP16，
    /// `weight/bias [width]` FP16；FP32 统计，
    /// `y = (x − μ)/√(σ²+eps)·w + b`。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtLayerNormBiasDesc {
        pub input: *const c_void,
        pub weight: *const c_void,
        pub bias: *const c_void,
        pub output: *mut c_void,
        pub rows: i32,
        pub width: i32,
        pub eps: f32,
        pub stream: *mut c_void,
    }

    /// GELU：`input/output [numel]` FP16；`tanh_approx` 选 tanh 近似
    /// （与 vision 参考默认同式）或精确 erf。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtGeluDesc {
        pub input: *const c_void,
        pub output: *mut c_void,
        pub numel: i32,
        pub tanh_approx: bool,
        pub stream: *mut c_void,
    }

    /// 双向变长 SDPA（ViT，头维 72）：q/k/v/output
    /// `[total_tokens, num_heads, head_dim]` FP16；`cu_seqlens`
    /// 设备端 i32（num_images+1 边界）；FP32 统计。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtVitSdpaDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub cu_seqlens: *const i32,
        pub output: *mut c_void,
        pub total_tokens: i32,
        pub num_images: i32,
        pub num_heads: i32,
        pub head_dim: i32,
        pub softmax_scale: f32,
        pub stream: *mut c_void,
    }

    /// 视觉二维旋转（q/k 原地）：`q/k [tokens, heads, head_dim]` FP16；
    /// `rows/cols [tokens]` i32（patch 行/列坐标）；`freqs [head_dim/4]`
    /// FP32；每头前 head_dim/4 对（i, i+head_dim/2）按
    /// `row·freqs[i]`、后 head_dim/4 对按 `col·freqs[i−head_dim/4]`
    /// 旋转；FP32 角度/sin/cos。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtVisionRope2dDesc {
        pub q: *mut c_void,
        pub k: *mut c_void,
        pub rows: *const i32,
        pub cols: *const i32,
        pub freqs: *const c_void,
        pub tokens: i32,
        pub heads: i32,
        pub head_dim: i32,
        pub stream: *mut c_void,
    }

    /// 2×2 patch 组行拼接：`x [patches, width]` FP16，
    /// `start [groups]` i32（每组的起始 patch 行，组内 4 行连续），
    /// `output [groups, 4×width]` FP16：`out[g] = concat(x[start[g]..+4])`。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtConcat2x2Desc {
        pub x: *const c_void,
        pub start: *const i32,
        pub output: *mut c_void,
        pub groups: i32,
        pub width: i32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_mrope_rotate_fp16(desc: *const H3rtMropeRotateDesc) -> i32;
        pub fn h3rt_causal_gqa_sdpa_fp16(desc: *const H3rtCausalGqaSdpaDesc) -> i32;
        pub fn h3rt_layernorm_bias_fp16(desc: *const H3rtLayerNormBiasDesc) -> i32;
        pub fn h3rt_gelu_fp16(desc: *const H3rtGeluDesc) -> i32;
        pub fn h3rt_vit_sdpa_fp16(desc: *const H3rtVitSdpaDesc) -> i32;
        pub fn h3rt_vision_rope2d_fp16(desc: *const H3rtVisionRope2dDesc) -> i32;
        pub fn h3rt_merger_concat2x2_fp16(desc: *const H3rtConcat2x2Desc) -> i32;
    }

    /// 错误映射（风格对齐 `ffi::h3rt_status_error`）。
    pub(super) fn status_error(status: i32, op: &str) -> crate::error::Error {
        if status == H3RT_OK {
            crate::error::Error::other(format!("{op}: 内核状态异常（成功但被当作失败）"))
        } else {
            crate::error::Error::device(format!("{op}: h3rt 内核失败（状态 {status}）"))
        }
    }
}

/// 交错 MRoPE 旋转（Q/K 原地；V 不旋转）。
///
/// 形状/布局（设备端）：`x` `[tokens·heads, head_dim]` FP16 原地；
/// `angles` `[tokens·half]` FP32（half = 3×频率数，与
/// [crate::text::mrope::apply] 同式：配对 (i, i+half)，i < half，
/// 角度 `angles[t·half+i]`）。
/// 错误条件：维度为零；2·half > head_dim；字节数不符；不同设备；默认构建。
pub fn mrope_rotate(
    x: &DeviceSlice,
    angles: &DeviceSlice,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Err(Error::shape("mrope_rotate: 维度必须为正"));
    }
    if half > head_dim / 2
        || [tokens, heads, head_dim]
            .iter()
            .any(|&n| n > i32::MAX as usize)
    {
        return Err(Error::shape(format!(
            "mrope_rotate: 旋转前缀 {half}×2 超过头维 {head_dim}"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize], bpe: usize| {
        let expected = check_dims(name, dims, bpe)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect(
        "x",
        x,
        &[tokens, heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "angles",
        angles,
        &[tokens, half],
        crate::runtime::ffi::FP32_BYTES,
    )?;
    same_device(&[*x, *angles])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtMropeRotateDesc {
            x: x.as_mut_ptr(),
            angles: angles.as_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            half: half as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_mrope_rotate_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "mrope_rotate"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (x, angles, tokens, heads, head_dim, half, stream);
        Err(backend_missing("mrope_rotate"))
    }
}

/// 因果 GQA SDPA（prefill，本地头）：token t 只可见 ≤ t。
///
/// 形状/布局（设备端、FP16）：`q`/`output` `[tokens·q_heads, head_dim]`、
/// `k`/`v` `[tokens·kv_heads, head_dim]`。group = q_heads/kv_heads（调用方
/// 传本卡头数）。FP32 统计；`softmax_scale` 传入（真实 1/√head_dim）。
/// 错误条件：维度为零；q_heads 不能被 kv_heads 整除；scale 非正非有限；
/// 字节数不符；不同设备；默认构建。
pub fn causal_gqa_sdpa(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    output: &DeviceSlice,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    softmax_scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(Error::shape("causal_gqa_sdpa: 维度必须为正"));
    }
    if [tokens, q_heads, kv_heads, head_dim]
        .iter()
        .any(|&n| n > i32::MAX as usize)
    {
        return Err(Error::shape("causal_gqa_sdpa: 维度超出 C ABI i32 范围"));
    }
    if q_heads % kv_heads != 0 {
        return Err(Error::shape(format!(
            "causal_gqa_sdpa: Q 头 {q_heads} 不能被 KV 头 {kv_heads} 整除（GQA）"
        )));
    }
    if !softmax_scale.is_finite() || softmax_scale <= 0.0 {
        return Err(Error::shape(format!(
            "causal_gqa_sdpa: softmax_scale {softmax_scale} 非正或非有限"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize]| {
        let expected = check_dims(name, dims, crate::runtime::ffi::FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("q", q, &[tokens, q_heads, head_dim])?;
    expect("k", k, &[tokens, kv_heads, head_dim])?;
    expect("v", v, &[tokens, kv_heads, head_dim])?;
    expect("output", output, &[tokens, q_heads, head_dim])?;
    same_device(&[*q, *k, *v, *output])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtCausalGqaSdpaDesc {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            output: output.as_mut_ptr(),
            tokens: tokens as i32,
            q_heads: q_heads as i32,
            kv_heads: kv_heads as i32,
            head_dim: head_dim as i32,
            softmax_scale,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_causal_gqa_sdpa_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "causal_gqa_sdpa"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            q,
            k,
            v,
            output,
            tokens,
            q_heads,
            kv_heads,
            head_dim,
            softmax_scale,
            stream,
        );
        Err(backend_missing("causal_gqa_sdpa"))
    }
}

/// 视觉 LayerNorm（仿射 + bias，FP32 统计）。
pub fn layernorm_bias(
    input: &DeviceSlice,
    weight: &DeviceSlice,
    bias: &DeviceSlice,
    output: &DeviceSlice,
    rows: usize,
    width: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if rows == 0 || width == 0 {
        return Err(Error::shape("layernorm_bias: 维度必须为正"));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize]| {
        let expected = check_dims(name, dims, crate::runtime::ffi::FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("input", input, &[rows, width])?;
    expect("weight", weight, &[width])?;
    expect("bias", bias, &[width])?;
    expect("output", output, &[rows, width])?;
    same_device(&[*input, *weight, *bias, *output])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtLayerNormBiasDesc {
            input: input.as_ptr(),
            weight: weight.as_ptr(),
            bias: bias.as_ptr(),
            output: output.as_mut_ptr(),
            rows: rows as i32,
            width: width as i32,
            eps,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_layernorm_bias_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "layernorm_bias"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (input, weight, bias, output, rows, width, eps, stream);
        Err(backend_missing("layernorm_bias"))
    }
}

/// GELU（tanh 近似或精确 erf，与 vision 参考同式）。
pub fn gelu(
    input: &DeviceSlice,
    output: &DeviceSlice,
    numel: usize,
    tanh_approx: bool,
    stream: OnecatStream,
) -> Result<()> {
    if numel == 0 {
        return Err(Error::shape("gelu: 元素数必须为正"));
    }
    let expect = |name: &str, view: &DeviceSlice| {
        let expected = check_dims(name, &[numel], crate::runtime::ffi::FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("input", input)?;
    expect("output", output)?;
    same_device(&[*input, *output])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtGeluDesc {
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            numel: numel as i32,
            tanh_approx,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_gelu_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "gelu"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (input, output, numel, tanh_approx, stream);
        Err(backend_missing("gelu"))
    }
}

/// 双向变长 SDPA（ViT，头维 72）。
///
/// `cu_seqlens`：设备端 i32（num_images+1 边界，含首尾 0/total）。
/// 四数据指针须 16 字节对齐（快路径约定）。
pub fn vit_sdpa(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    cu_seqlens: &DeviceSlice,
    output: &DeviceSlice,
    total_tokens: usize,
    num_images: usize,
    num_heads: usize,
    head_dim: usize,
    softmax_scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    if total_tokens == 0 || num_images == 0 || num_heads == 0 || head_dim == 0 {
        return Err(Error::shape("vit_sdpa: 维度必须为正"));
    }
    if !softmax_scale.is_finite() || softmax_scale <= 0.0 {
        return Err(Error::shape(format!(
            "vit_sdpa: softmax_scale {softmax_scale} 非正或非有限"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize], bpe: usize| {
        let expected = check_dims(name, dims, bpe)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect(
        "q",
        q,
        &[total_tokens * num_heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "k",
        k,
        &[total_tokens * num_heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "v",
        v,
        &[total_tokens * num_heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "output",
        output,
        &[total_tokens * num_heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "cu_seqlens",
        cu_seqlens,
        &[num_images + 1],
        crate::runtime::ffi::I32_BYTES,
    )?;
    for (name, view) in [("q", q), ("k", k), ("v", v), ("output", output)] {
        expect_aligned16(name, view.as_ptr())?;
    }
    same_device(&[*q, *k, *v, *cu_seqlens, *output])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtVitSdpaDesc {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            cu_seqlens: cu_seqlens.as_ptr() as *const i32,
            output: output.as_mut_ptr(),
            total_tokens: total_tokens as i32,
            num_images: num_images as i32,
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            softmax_scale,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_vit_sdpa_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "vit_sdpa"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            q,
            k,
            v,
            cu_seqlens,
            output,
            total_tokens,
            num_images,
            num_heads,
            head_dim,
            softmax_scale,
            stream,
        );
        Err(backend_missing("vit_sdpa"))
    }
}

/// 视觉二维旋转（q/k 原地；前 head_dim/4 对按 patch 行、后 head_dim/4
/// 对按列，与 vision 参考同式）。
pub fn vision_rope2d(
    q: &DeviceSlice,
    k: &DeviceSlice,
    rows: &DeviceSlice,
    cols: &DeviceSlice,
    freqs: &DeviceSlice,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Err(Error::shape("vision_rope2d: 维度必须为正"));
    }
    if head_dim % 4 != 0 {
        return Err(Error::shape(format!(
            "vision_rope2d: 头维 {head_dim} 不是 4 的倍数"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize], bpe: usize| {
        let expected = check_dims(name, dims, bpe)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect(
        "q",
        q,
        &[tokens * heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect(
        "k",
        k,
        &[tokens * heads, head_dim],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect("rows", rows, &[tokens], crate::runtime::ffi::I32_BYTES)?;
    expect("cols", cols, &[tokens], crate::runtime::ffi::I32_BYTES)?;
    expect(
        "freqs",
        freqs,
        &[head_dim / 4],
        crate::runtime::ffi::FP32_BYTES,
    )?;
    same_device(&[*q, *k, *rows, *cols, *freqs])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtVisionRope2dDesc {
            q: q.as_mut_ptr(),
            k: k.as_mut_ptr(),
            rows: rows.as_ptr() as *const i32,
            cols: cols.as_ptr() as *const i32,
            freqs: freqs.as_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_vision_rope2d_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "vision_rope2d"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (q, k, rows, cols, freqs, tokens, heads, head_dim, stream);
        Err(backend_missing("vision_rope2d"))
    }
}

/// 2×2 patch 组行拼接（merger）：`out[g] = concat(x[start[g]..start[g]+4])`。
pub fn merger_concat2x2(
    x: &DeviceSlice,
    start: &DeviceSlice,
    output: &DeviceSlice,
    groups: usize,
    width: usize,
    stream: OnecatStream,
) -> Result<()> {
    if groups == 0 || width == 0 {
        return Err(Error::shape("merger_concat2x2: 维度必须为正"));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize], bpe: usize| {
        let expected = check_dims(name, dims, bpe)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect(
        "x",
        x,
        &[groups * 4, width],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    expect("start", start, &[groups], crate::runtime::ffi::I32_BYTES)?;
    expect(
        "output",
        output,
        &[groups, 4 * width],
        crate::runtime::ffi::FP16_BYTES,
    )?;
    same_device(&[*x, *start, *output])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtConcat2x2Desc {
            x: x.as_ptr(),
            start: start.as_ptr() as *const i32,
            output: output.as_mut_ptr(),
            groups: groups as i32,
            width: width as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_merger_concat2x2_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "merger_concat2x2"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (x, start, output, groups, width, stream);
        Err(backend_missing("merger_concat2x2"))
    }
}

// ---------------------------------------------------------------------------
// sm70 设备执行入口（driver 线程视角：四卡缓冲由本线程提交）。
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
mod tp4 {
    use crate::error::{Error, Result};
    use crate::ops::ffn::swiglu;
    use crate::ops::linear::linear;
    use crate::runtime::comm::Group;
    use crate::runtime::device::RankContext;
    use crate::runtime::events::Fence;
    use crate::runtime::ffi::bindings::OnecatDtype;
    use crate::runtime::ffi::c;
    use crate::runtime::ffi::status_error;
    use crate::runtime::memory::{DeviceBuf, DeviceSlice, copy_d2d, copy_d2h, copy_h2d};
    use crate::text::gpu::{causal_gqa_sdpa, f16_checked, mrope_rotate, rms_norm};
    use crate::text::mrope;
    use crate::text::qwen::{QwenConfig, RANKS};
    use crate::weights::load::PinnedBuf;

    // 同一 driver 线程轮流提交四卡工作；CUDA launch 的当前设备必须与流一致。
    fn bind(ctx: &RankContext) -> Result<()> {
        let status = unsafe { c::onecat_session_bind_thread(ctx.session()) };
        if !status.is_ok() {
            return Err(status_error(status, "Qwen 绑定当前设备").with_rank(ctx.rank()));
        }
        Ok(())
    }

    /// 每卡一层设备权重。
    pub struct DeviceLayer {
        pub input_ln: DeviceBuf,
        pub post_ln: DeviceBuf,
        pub q_norm: DeviceBuf,
        pub k_norm: DeviceBuf,
        pub q_proj: DeviceBuf,
        pub k_proj: DeviceBuf,
        pub v_proj: DeviceBuf,
        pub o_proj: DeviceBuf,
        /// gate 行段 + up 行段（swiglu 约定：前 ffn_seg 维 gate、后 ffn_seg 维 up）。
        pub gate_up: DeviceBuf,
        pub down: DeviceBuf,
    }

    /// 每卡全部层设备权重。
    pub struct RankWeights {
        pub layers: Vec<DeviceLayer>,
    }

    pub(super) fn layer_bytes(layer: &super::QwenRankLayer) -> Result<usize> {
        let elems = layer.input_ln.len()
            + layer.post_ln.len()
            + layer.q_norm.len()
            + layer.k_norm.len()
            + layer.q_proj.len()
            + layer.k_proj.len()
            + layer.v_proj.len()
            + layer.o_proj.len()
            + layer.gate.len()
            + layer.up.len()
            + layer.down.len();
        elems
            .checked_mul(2)
            .ok_or_else(|| Error::shape("Qwen 层字节溢出"))
    }

    /// 只做主机侧锁页暂存，不触碰 CUDA；可由四个 rank 的线程并行执行。
    pub(super) fn stage_layer_into(
        layer: &super::QwenRankLayer,
        pinned: &mut PinnedBuf,
    ) -> Result<()> {
        let needed = layer_bytes(layer)?;
        if pinned.len() < needed {
            return Err(Error::shape(format!(
                "Qwen 层锁页缓冲 {} 字节小于需求 {needed}",
                pinned.len()
            )));
        }
        let slots = pinned.as_mut();
        let mut off = 0usize;
        let start = off;
        let gate_len = layer.gate.len() * 2;
        let up_len = layer.up.len() * 2;
        slots[start..start + gate_len].copy_from_slice(by16(&layer.gate));
        if !layer.up.is_empty() {
            slots[start + gate_len..start + gate_len + up_len].copy_from_slice(by16(&layer.up));
        }
        off = start + gate_len + up_len;
        for data in [
            &layer.input_ln,
            &layer.post_ln,
            &layer.q_norm,
            &layer.k_norm,
            &layer.q_proj,
            &layer.k_proj,
            &layer.v_proj,
            &layer.o_proj,
            &layer.down,
        ] {
            let raw = by16(data);
            let end = off + raw.len();
            slots[off..end].copy_from_slice(raw);
            off = end;
        }
        Ok(())
    }

    /// 将已暂存在锁页缓冲中的单层权重入队 H2D；不等待拷贝完成。
    pub(super) fn enqueue_staged_layer(
        layer: &super::QwenRankLayer,
        ctx: &RankContext,
        pinned: &PinnedBuf,
    ) -> Result<DeviceLayer> {
        let session = ctx.session();
        let stream = ctx.copy_stream();
        let slots = pinned.as_ref();
        let mut off = 0usize;
        let gate_len = layer.gate.len() * 2;
        let up_len = layer.up.len() * 2;
        let start = off;
        off += gate_len + up_len;
        let gate_up_buf = DeviceBuf::alloc(session, gate_len + up_len)?;
        copy_h2d(&gate_up_buf.view(), &slots[start..off], stream)?;
        let mut up = |data: &[u16]| -> Result<DeviceBuf> {
            let len = data.len() * 2;
            let end = off + len;
            let buf = DeviceBuf::alloc(session, len)?;
            copy_h2d(&buf.view(), &slots[off..end], stream)?;
            off = end;
            Ok(buf)
        };
        let layer = DeviceLayer {
            input_ln: up(&layer.input_ln)?,
            post_ln: up(&layer.post_ln)?,
            q_norm: up(&layer.q_norm)?,
            k_norm: up(&layer.k_norm)?,
            q_proj: up(&layer.q_proj)?,
            k_proj: up(&layer.k_proj)?,
            v_proj: up(&layer.v_proj)?,
            o_proj: up(&layer.o_proj)?,
            gate_up: gate_up_buf,
            down: up(&layer.down)?,
        };
        drop(up);
        Ok(layer)
    }

    fn upload_layer_into(
        layer: &super::QwenRankLayer,
        ctx: &RankContext,
        pinned: &mut PinnedBuf,
    ) -> Result<DeviceLayer> {
        stage_layer_into(layer, pinned)?;
        enqueue_staged_layer(layer, ctx, pinned)
    }

    /// 把主机侧每卡权重写入调用方复用的锁页缓冲并入队 H2D；不等待拷贝完成。
    /// 调用方在对应拷贝流同步前不得改写或释放 `pinned`。
    pub(super) fn upload_rank_weights_into(
        weights: &super::QwenRankWeights,
        ctx: &RankContext,
        pinned: &mut PinnedBuf,
    ) -> Result<RankWeights> {
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(upload_layer_into(layer, ctx, pinned)?);
        }
        Ok(RankWeights { layers })
    }

    /// 把主机侧每卡权重上传到本卡显存（同步完成版，供单测与独立调用）。
    pub fn upload_rank_weights(
        weights: &super::QwenRankWeights,
        ctx: &RankContext,
    ) -> Result<RankWeights> {
        let max_bytes = weights
            .layers
            .iter()
            .map(layer_bytes)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let mut pinned = PinnedBuf::alloc(max_bytes, max_bytes)?;
        let uploaded = upload_rank_weights_into(weights, ctx, &mut pinned)?;
        ctx.sync()?;
        drop(pinned);
        Ok(uploaded)
    }

    pub(crate) fn by16(data: &[u16]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) }
    }

    /// 四卡纯文本贪心解码。调用者持有已上传的 Transformer、会话、通信组，以及
    /// 独立的末层 RMS 权重 `[H]` 和无偏置词表投影 `[V,H]`（行主序 FP16 位模式）。
    /// 每步重算前缀，不假设 H3 的条件编码器有 LM head 或共享嵌入。输出仅含新增 ID，
    /// 不含停止符。空前缀、权重缺失/非有限、越界 ID、卡间不一致或 GPU 失败均报错。
    pub fn decode_greedy_tp4(
        config: &QwenConfig,
        weights: &[RankWeights; RANKS],
        ctxs: &[&RankContext; RANKS],
        comm: &Group,
        table: &crate::text::qwen::EmbedStore,
        final_norm: &[u16],
        lm_head: &[u16],
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>> {
        config.check()?;
        config.check_tp4()?;
        let (h, v) = (config.hidden, config.vocab);
        if v < RANKS
            || v > i32::MAX as usize
            || h > i32::MAX as usize
            || table.vocab() != v
            || table.hidden() != h
            || final_norm.len() != h
            || lm_head.len() != v * h
        {
            return Err(Error::shape(
                "文字解码需要匹配的 embedding、末层 RMSNorm [H] 和 LM head [V,H]",
            ));
        }
        if prompt.is_empty()
            || prompt.iter().chain(stop).any(|&i| i as usize >= v)
            || prompt
                .len()
                .checked_add(max_new)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(Error::spec("文字解码前缀、停止符或长度非法"));
        }
        if final_norm
            .iter()
            .chain(lm_head)
            .any(|x| x & 0x7c00 == 0x7c00)
        {
            return Err(Error::spec("文字解码权重非有限"));
        }
        struct Head {
            norm: DeviceBuf,
            proj: DeviceBuf,
            last: DeviceBuf,
            normalized: DeviceBuf,
            logits: DeviceBuf,
            first: usize,
        }
        let mut heads = Vec::new();
        for (r, ctx) in ctxs.iter().enumerate() {
            bind(ctx)?;
            let (first, end) = (r * v / RANKS, (r + 1) * v / RANKS);
            let alloc = |len| DeviceBuf::alloc(ctx.session(), len * 2);
            let head = Head {
                norm: alloc(h)?,
                proj: alloc((end - first) * h)?,
                last: alloc(h)?,
                normalized: alloc(h)?,
                logits: alloc(end - first)?,
                first,
            };
            copy_h2d(&head.norm.view(), by16(final_norm), ctx.compute_stream())?;
            copy_h2d(
                &head.proj.view(),
                by16(&lm_head[first * h..end * h]),
                ctx.compute_stream(),
            )?;
            heads.push(head);
        }
        let mut ids = prompt.to_vec();
        for _ in 0..max_new {
            let positions: Vec<_> = (0..ids.len()).map(|i| [i as f32; 3]).collect();
            let states = prefill(config, weights, ctxs, comm, &table.rows(&ids)?, &positions)?;
            let last = &states[0][states[0].len() - h..];
            for (r, head) in heads.iter().enumerate() {
                let ctx = ctxs[r];
                bind(ctx)?;
                if &states[r][states[r].len() - h..] != last {
                    return Err(Error::device("解码末行四卡不一致"));
                }
                let stream = ctx.compute_stream();
                copy_h2d(&head.last.view(), by16(last), stream)?;
                rms_norm(
                    &head.last.view(),
                    &head.norm.view(),
                    &head.normalized.view(),
                    1,
                    h,
                    config.rms_eps,
                    stream,
                )?;
                linear(
                    &head.normalized.view(),
                    &head.proj.view(),
                    &head.logits.view(),
                    1,
                    head.logits.len() / 2,
                    h,
                    stream,
                )?;
            }
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (r, head) in heads.iter().enumerate() {
                let ctx = ctxs[r];
                bind(ctx)?;
                let mut data = vec![0u8; head.logits.len()];
                copy_d2h(&mut data, &head.logits.view(), ctx.compute_stream())?;
                ctx.sync()?;
                for (j, p) in data.chunks_exact(2).enumerate() {
                    let value = f32::from_bits(crate::weights::load::f16_to_f32_bits(
                        u16::from_le_bytes([p[0], p[1]]),
                    ));
                    if !value.is_finite() {
                        return Err(Error::tensor("lm_head", "logit 非有限"));
                    }
                    if value > best.0 {
                        best = (value, (head.first + j) as u32);
                    }
                }
            }
            if stop.contains(&best.1) {
                break;
            }
            ids.push(best.1);
        }
        Ok(ids.split_off(prompt.len()))
    }

    /// TP4 prefill 执行入口（driver 线程）。
    ///
    /// 每层两阶段、每阶段一次四卡 SUM（NCCL，通信流）；计算流/通信流用
    /// event 排序（计算 → SUM → 残差加回计算流）。输出为四卡相同的
    /// 未归一化 `[L, hidden]` FP16 位模式（D2H）。
    ///
    /// 错误条件：配置不自洽/TP4 不可整除；token 数或角度表不符；四卡
    /// 权重层数不符；显存分配失败（错误带申请量）；库返回非 OK。
    pub fn prefill(
        config: &QwenConfig,
        weights: &[RankWeights; RANKS],
        ctxs: &[&RankContext; RANKS],
        comm: &Group,
        embeds: &[f32],
        positions: &[[f32; 3]],
    ) -> Result<[Vec<u16>; RANKS]> {
        prefill_visual(config, weights, ctxs, comm, embeds, positions, &[])
    }

    pub(super) fn prefill_visual(
        config: &QwenConfig,
        weights: &[RankWeights; RANKS],
        ctxs: &[&RankContext; RANKS],
        comm: &Group,
        embeds: &[f32],
        positions: &[[f32; 3]],
        deep: &[Vec<u16>],
    ) -> Result<[Vec<u16>; RANKS]> {
        config.check()?;
        config.check_tp4()?;
        let hidden = config.hidden;
        let q_heads = config.q_heads / RANKS;
        let kv_heads = config.kv_heads / RANKS;
        let head_dim = config.head_dim;
        let q_seg = q_heads * head_dim;
        let kv_seg = kv_heads * head_dim;
        let ffn_seg = config.ffn / RANKS;
        let half = config.head_dim / 2;

        let tokens = embeds
            .len()
            .checked_div(hidden)
            .filter(|t| *t > 0 && embeds.len() % hidden == 0)
            .ok_or_else(|| {
                Error::shape(format!(
                    "输入 {} 不是隐藏宽 {hidden} 的整数倍（或为 0）",
                    embeds.len()
                ))
            })?;
        if positions.len() != tokens {
            return Err(Error::shape(format!(
                "位置坐标 {} 与 token 数 {tokens} 不符",
                positions.len()
            )));
        }

        for (r, rank) in weights.iter().enumerate() {
            if rank.layers.len() != config.layers || ctxs[r].rank() != r {
                return Err(Error::spec("Qwen TP4 层数或 rank 顺序不符").with_rank(r));
            }
        }

        // 角度表（主机 f32 → 每卡 H2D）。
        // Qwen3VL 的 H/W 各占前 3n 维的每第三列，其余取 T。纯文本三轴同位。
        let freqs = mrope::inverse_frequencies(half, config.rope_base);
        let mut angles = Vec::with_capacity(tokens * half);
        for pos in positions {
            for (i, freq) in freqs.iter().enumerate() {
                let axis = if i < 3 * config.rope_freqs { i % 3 } else { 0 };
                angles.push(pos[axis] * freq);
            }
        }
        if angles.len() != tokens * half {
            return Err(Error::shape(format!(
                "角度表 {} 不是 token 数 {tokens} × 频率数×3 = {half}",
                angles.len()
            )));
        }

        // 每卡一对 event（跨设备上下文，event 不得跨会话复用）：
        // compute→comm（SUM 前）与 comm→compute（SUM 后）。
        let fence_c2m: Vec<Fence> = (0..RANKS)
            .map(|r| Fence::new(ctxs[r].session()))
            .collect::<Result<_>>()?;
        let fence_m2c: Vec<Fence> = (0..RANKS)
            .map(|r| Fence::new(ctxs[r].session()))
            .collect::<Result<_>>()?;

        // 每卡工作区（层间复用；形状与层无关）。
        struct Work {
            h: DeviceBuf,
            normed: DeviceBuf,
            q: DeviceBuf,
            k: DeviceBuf,
            v: DeviceBuf,
            local: DeviceBuf,
            delta: DeviceBuf,
            gate_up: DeviceBuf,
            act: DeviceBuf,
            next: DeviceBuf,
            angles: DeviceBuf,
        }
        let alloc = |ctx: &RankContext, elements: usize, name: &str| -> Result<DeviceBuf> {
            DeviceBuf::alloc(ctx.session(), elements * 2)
                .map_err(|e| Error::device(format!("{name} 显存分配失败：{e}")))
        };
        let mut works: Vec<Work> = Vec::new();
        for ctx in ctxs {
            let s = ctx.session();
            let angles_buf = DeviceBuf::alloc(s, angles.len() * 4)?;
            let angles_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(angles.as_ptr() as *const u8, angles.len() * 4)
            };
            copy_h2d(&angles_buf.view(), angles_bytes, ctx.copy_stream())?;
            works.push(Work {
                h: alloc(ctx, tokens * hidden, "hidden")?,
                normed: alloc(ctx, tokens * hidden, "normed")?,
                q: alloc(ctx, tokens * q_seg, "q")?,
                k: alloc(ctx, tokens * kv_seg, "k")?,
                v: alloc(ctx, tokens * kv_seg, "v")?,
                local: alloc(ctx, tokens * q_seg, "local")?,
                delta: alloc(ctx, tokens * hidden, "delta")?,
                gate_up: alloc(ctx, tokens * 2 * ffn_seg, "gate_up")?,
                act: alloc(ctx, tokens * ffn_seg, "act")?,
                next: alloc(ctx, tokens * hidden, "next")?,
                angles: angles_buf,
            });
        }

        // 词嵌入/视觉特征（主机 f32 → 受检 FP16 → 每卡 H2D）。
        let embeds_f16: Vec<u16> = embeds
            .iter()
            .map(|v| f16_checked("embeds", *v))
            .collect::<Result<_>>()?;
        for (r, work) in works.iter_mut().enumerate() {
            bind(ctxs[r])?;
            copy_h2d(&work.h.view(), by16(&embeds_f16), ctxs[r].copy_stream())?;
            fence_m2c[r].record(ctxs[r].copy_stream())?;
            fence_m2c[r].wait(ctxs[r].compute_stream())?;
        }

        // 排序栅栏：计算流 → 通信流（SUM 前）。
        let compute_before_comm = |r: usize| -> Result<()> {
            fence_c2m[r].record(ctxs[r].compute_stream())?;
            fence_c2m[r].wait(ctxs[r].comm_stream())
        };
        // 排序栅栏：通信流 → 计算流（SUM 后加回残差前）。
        let comm_before_compute = |r: usize| -> Result<()> {
            fence_m2c[r].record(ctxs[r].comm_stream())?;
            fence_m2c[r].wait(ctxs[r].compute_stream())
        };

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bufs: Vec<DeviceSlice> = works.iter().map(|w| w.delta.view()).collect();
        let sl = |buf: &DeviceBuf| buf.view();
        for layer in 0..config.layers {
            for (r, work) in works.iter().enumerate() {
                bind(ctxs[r])?;
                let stream = ctxs[r].compute_stream();
                let w = &weights[r].layers[layer];
                // 阶段 1：注意力部分增量。
                rms_norm(
                    &sl(&work.h),
                    &sl(&w.input_ln),
                    &sl(&work.normed),
                    tokens,
                    hidden,
                    config.rms_eps,
                    stream,
                )?;
                linear(
                    &sl(&work.normed),
                    &sl(&w.q_proj),
                    &sl(&work.q),
                    tokens,
                    q_seg,
                    hidden,
                    stream,
                )?;
                linear(
                    &sl(&work.normed),
                    &sl(&w.k_proj),
                    &sl(&work.k),
                    tokens,
                    kv_seg,
                    hidden,
                    stream,
                )?;
                linear(
                    &sl(&work.normed),
                    &sl(&w.v_proj),
                    &sl(&work.v),
                    tokens,
                    kv_seg,
                    hidden,
                    stream,
                )?;
                rms_norm(
                    &sl(&work.q),
                    &sl(&w.q_norm),
                    &sl(&work.q),
                    tokens * q_heads,
                    head_dim,
                    config.rms_eps,
                    stream,
                )?;
                rms_norm(
                    &sl(&work.k),
                    &sl(&w.k_norm),
                    &sl(&work.k),
                    tokens * kv_heads,
                    head_dim,
                    config.rms_eps,
                    stream,
                )?;
                mrope_rotate(
                    &sl(&work.q),
                    &sl(&work.angles),
                    tokens,
                    q_heads,
                    head_dim,
                    half,
                    stream,
                )?;
                mrope_rotate(
                    &sl(&work.k),
                    &sl(&work.angles),
                    tokens,
                    kv_heads,
                    head_dim,
                    half,
                    stream,
                )?;
                causal_gqa_sdpa(
                    &sl(&work.q),
                    &sl(&work.k),
                    &sl(&work.v),
                    &sl(&work.local),
                    tokens,
                    q_heads,
                    kv_heads,
                    head_dim,
                    scale,
                    stream,
                )?;
                linear(
                    &sl(&work.local),
                    &sl(&w.o_proj),
                    &sl(&work.delta),
                    tokens,
                    hidden,
                    q_seg,
                    stream,
                )?;
                compute_before_comm(r)?;
            }
            // 所有 rank 的增量已提交，整组只发起一次 SUM。
            comm.sum(ctxs, &bufs, tokens * hidden, OnecatDtype::ONECAT_DTYPE_FP16)?;
            for (r, work) in works.iter().enumerate() {
                bind(ctxs[r])?;
                let stream = ctxs[r].compute_stream();
                comm_before_compute(r)?;
                // 残差加回（add 输出到独立缓冲，避免别名未核对的别名写）。
                let status = unsafe {
                    c::onecat_add_fp16(
                        work.h.as_ptr(),
                        work.delta.as_ptr(),
                        work.next.as_mut_ptr(),
                        (tokens * hidden) as i64,
                        stream,
                    )
                };
                if !status.is_ok() {
                    return Err(status_error(status, "残差加回（注意力阶段）"));
                }
                copy_d2d(&work.h.view(), &work.next.view(), stream)?;

                // 阶段 2：FFN 部分增量。
                let w = &weights[r].layers[layer];
                rms_norm(
                    &sl(&work.h),
                    &sl(&w.post_ln),
                    &sl(&work.normed),
                    tokens,
                    hidden,
                    config.rms_eps,
                    stream,
                )?;
                linear(
                    &sl(&work.normed),
                    &sl(&w.gate_up),
                    &sl(&work.gate_up),
                    tokens,
                    2 * ffn_seg,
                    hidden,
                    stream,
                )?;
                swiglu(&sl(&work.gate_up), &sl(&work.act), tokens, ffn_seg, stream)?;
                linear(
                    &sl(&work.act),
                    &sl(&w.down),
                    &sl(&work.delta),
                    tokens,
                    hidden,
                    ffn_seg,
                    stream,
                )?;
                compute_before_comm(r)?;
            }
            // 所有 rank 的增量已提交，整组只发起一次 SUM。
            comm.sum(ctxs, &bufs, tokens * hidden, OnecatDtype::ONECAT_DTYPE_FP16)?;
            for (r, work) in works.iter().enumerate() {
                bind(ctxs[r])?;
                let stream = ctxs[r].compute_stream();
                comm_before_compute(r)?;
                let status = unsafe {
                    c::onecat_add_fp16(
                        work.h.as_ptr(),
                        work.delta.as_ptr(),
                        work.next.as_mut_ptr(),
                        (tokens * hidden) as i64,
                        stream,
                    )
                };
                if !status.is_ok() {
                    return Err(status_error(status, "残差加回（FFN 阶段）"));
                }
                if let Some(features) = deep.get(layer) {
                    copy_h2d(&work.delta.view(), by16(features), stream)?;
                    let status = unsafe {
                        c::onecat_add_fp16(
                            work.next.as_ptr(),
                            work.delta.as_ptr(),
                            work.h.as_mut_ptr(),
                            (tokens * hidden) as i64,
                            stream,
                        )
                    };
                    if !status.is_ok() {
                        return Err(status_error(status, "DeepStack 残差"));
                    }
                } else {
                    copy_d2d(&work.h.view(), &work.next.view(), stream)?;
                }
            }
        }

        // 未归一化 context（四卡相同）：逐卡 D2H。
        let mut out: [Vec<u16>; RANKS] = std::array::from_fn(|_| Vec::new());
        for (r, work) in works.iter().enumerate() {
            bind(ctxs[r])?;
            fence_c2m[r].record(ctxs[r].compute_stream())?;
            fence_c2m[r].wait(ctxs[r].copy_stream())?;
            let mut bytes = vec![0u8; tokens * hidden * 2];
            copy_d2h(&mut bytes, &work.h.view(), ctxs[r].copy_stream())?;
            ctxs[r].sync()?;
            out[r] = bytes
                .chunks_exact(2)
                .map(|p| u16::from_le_bytes([p[0], p[1]]))
                .collect();
        }
        Ok(out)
    }
}

#[cfg(feature = "sm70")]
pub(crate) use tp4::by16;
#[cfg(feature = "sm70")]
pub use tp4::{DeviceLayer, RankWeights, decode_greedy_tp4, prefill, upload_rank_weights};

/// 单层单 rank 的十个连续 FP16 张量；gate/up 沿输出行合并，命中后不再拼接。
#[cfg(feature = "sm70")]
fn packed_layer(
    path: &Path,
    source: &WeightSource,
    c: &crate::text::qwen::QwenConfig,
    rank: usize,
    layer: usize,
    pack: &mut Option<crate::weights::stream_pack::Pack>,
) -> Result<QwenRankWeights> {
    let load = || load_qwen_rank_weights(path, source.clone(), c, rank, layer..layer + 1);
    let Some(p) = pack else { return load() };
    if !p.reading() {
        let mut host = load()?;
        let l = &mut host.layers[0];
        l.gate.append(&mut l.up);
        for v in [
            &l.input_ln,
            &l.post_ln,
            &l.q_norm,
            &l.k_norm,
            &l.q_proj,
            &l.k_proj,
            &l.v_proj,
            &l.o_proj,
            &l.gate,
            &l.down,
        ] {
            p.write(tp4::by16(v))?;
        }
        return Ok(host);
    }
    let h = c.hidden;
    let d = c.head_dim;
    let QwenRankShapes {
        q_seg: q,
        kv_seg: kv,
        ffn_seg: f,
        ..
    } = QwenRankShapes::from_config(c)?;
    let mut take = |n: usize| -> Result<Vec<u16>> {
        let mut v = vec![0u16; n];
        // u16 所有位模式都合法；独占切片只在 read_exact 内借用。
        p.read(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), n * 2) })?;
        Ok(v)
    };
    Ok(QwenRankWeights {
        rank,
        layers: vec![QwenRankLayer {
            rank,
            layer,
            input_ln: take(h)?,
            post_ln: take(h)?,
            q_norm: take(d)?,
            k_norm: take(d)?,
            q_proj: take(h * q)?,
            k_proj: take(h * kv)?,
            v_proj: take(h * kv)?,
            o_proj: take(h * q)?,
            gate: take(2 * f * h)?,
            up: Vec::new(),
            down: take(f * h)?,
        }],
    })
}

/// 文本阶段独占四个逻辑设备。输入 [T,H] 和 [T,3]，输出 [T,H] 主机交接态；
/// 任何权重、设备或 rank 对账错误均返回失败，退出时释放整组与所有设备权重。
#[cfg(feature = "sm70")]
pub(crate) struct QwenTp4Session {
    config: QwenConfig,
    // 字段析构顺序：先释放设备权重，再拆通信组，最后销毁四卡会话。
    weights: [tp4::RankWeights; RANKS],
    group: crate::runtime::comm::Group,
    devices: Vec<crate::runtime::device::RankContext>,
}

#[cfg(feature = "sm70")]
impl QwenTp4Session {
    /// 一次性装载四卡会话、通信组与全部 Qwen 权重；后续每条提示词只复用
    /// 这份会话做 prefill，不再打开权重、建组或上传。
    pub(crate) fn load(config: &QwenConfig, source: &WeightSource) -> Result<Self> {
        use crate::runtime::{comm::Group, device::RankContext};
        let path = match source {
            WeightSource::Bf16(p) | WeightSource::Fp16(p) | WeightSource::Int4ConvRot(p) => p,
        };
        let start = std::time::Instant::now();
        let qprof = std::env::var_os("H3RT_QWEN_PROFILE").is_some();
        let key = crate::weights::stream_pack::Key::new(
            "qwen",
            &format!("tp{RANKS}:{config:?}:{:?}", std::mem::discriminant(source)),
            path,
            None,
        )?;
        if qprof {
            eprintln!(
                "QWEN_PROFILE key_ms {:.3}",
                start.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut packs = (0..RANKS)
            .map(|r| key.as_ref().map(|k| k.open(r)).transpose())
            .collect::<Result<Vec<_>>>()?;
        let devices = (0..RANKS)
            .map(|r| RankContext::new(r, r as i32))
            .collect::<Result<Vec<_>>>()?;
        let ctxs: [&RankContext; RANKS] = std::array::from_fn(|r| &devices[r]);
        let group = Group::create(&ctxs)?;
        let mut weights: [tp4::RankWeights; RANKS] = std::array::from_fn(|_| tp4::RankWeights {
            layers: Vec::with_capacity(config.layers),
        });
        // 四个常驻读线程；零容量通道将预取上限约束为每 rank 一层。
        let read_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut recv_ns = 0u64;
        let mut upload_ns = 0u64;
        let mut wait_ns = 0u64;
        let loop_start = std::time::Instant::now();
        if qprof {
            crate::weights::stream_pack::pack_profile_reset();
        }
        std::thread::scope(|scope| -> Result<()> {
            let readers: Vec<_> = packs
                .iter_mut()
                .enumerate()
                .map(|(rank, pack)| {
                    let (tx, rx) = std::sync::mpsc::sync_channel(0);
                    let read_ns = std::sync::Arc::clone(&read_ns);
                    scope.spawn(move || {
                        for layer in 0..config.layers {
                            let t0 = std::time::Instant::now();
                            let item = packed_layer(path, source, config, rank, layer, pack);
                            read_ns.fetch_add(
                                t0.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let failed = item.is_err();
                            if tx.send(item).is_err() || failed {
                                break;
                            }
                        }
                    });
                    rx
                })
                .collect();
            let mut pinned_pool: [Option<crate::weights::load::PinnedBuf>; RANKS] =
                std::array::from_fn(|_| None);
            for layer in 0..config.layers {
                if layer % 5 == 0 {
                    eprintln!("Qwen TP4 权重：{layer}/{}", config.layers);
                }
                let mut hosts = Vec::with_capacity(RANKS);
                for rx in readers.iter() {
                    let t0 = std::time::Instant::now();
                    let host = rx
                        .recv()
                        .map_err(|_| Error::other("Qwen 分片转换线程异常"))??;
                    recv_ns += t0.elapsed().as_nanos() as u64;
                    hosts.push(host);
                }
                let t1 = std::time::Instant::now();
                for (rank, host) in hosts.iter().enumerate() {
                    if pinned_pool[rank].is_none() {
                        let bytes = tp4::layer_bytes(&host.layers[0])?;
                        pinned_pool[rank] =
                            Some(crate::weights::load::PinnedBuf::alloc(bytes, bytes)?);
                    }
                }
                std::thread::scope(|stage_scope| -> Result<()> {
                    let mut jobs = Vec::with_capacity(RANKS);
                    for (host, slot) in hosts.iter().zip(pinned_pool.iter_mut()) {
                        let pinned = slot.as_mut().expect("锁页缓冲已分配");
                        let layer = &host.layers[0];
                        jobs.push(stage_scope.spawn(move || tp4::stage_layer_into(layer, pinned)));
                    }
                    for job in jobs {
                        job.join()
                            .map_err(|_| Error::other("Qwen 锁页暂存线程异常"))??;
                    }
                    Ok(())
                })?;
                let mut pending = Vec::with_capacity(RANKS);
                for (rank, host) in hosts.iter().enumerate() {
                    let pinned = pinned_pool[rank].as_ref().expect("锁页缓冲已分配");
                    pending.push(tp4::enqueue_staged_layer(
                        &host.layers[0],
                        ctxs[rank],
                        pinned,
                    )?);
                }
                upload_ns += t1.elapsed().as_nanos() as u64;
                drop(hosts);
                for (rank, uploaded) in pending.into_iter().enumerate() {
                    let t2 = std::time::Instant::now();
                    ctxs[rank].sync()?;
                    wait_ns += t2.elapsed().as_nanos() as u64;
                    weights[rank].layers.push(uploaded);
                }
            }
            Ok(())
        })?;
        if qprof {
            let (pack_io_ns, pack_hash_ns) = crate::weights::stream_pack::pack_profile_ns();
            eprintln!(
                "QWEN_PROFILE loop_ms {:.3} sum_read_ms {:.3} main_recv_ms {:.3} upload_stage_ms {:.3} upload_wait_ms {:.3}",
                loop_start.elapsed().as_secs_f64() * 1e3,
                read_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                recv_ns as f64 / 1e6,
                upload_ns as f64 / 1e6,
                wait_ns as f64 / 1e6
            );
            eprintln!(
                "QWEN_PROFILE pack_io_sum_ms {:.3} pack_hash_sum_ms {:.3}",
                pack_io_ns as f64 / 1e6,
                pack_hash_ns as f64 / 1e6
            );
        }
        for p in packs.into_iter().flatten() {
            p.finish()?;
        }
        eprintln!("子项计时 Qwen加载 {:.3} s", start.elapsed().as_secs_f64());
        Ok(Self {
            config: config.clone(),
            weights,
            group,
            devices,
        })
    }

    fn forward(
        &self,
        embeds: &[f32],
        positions: &[[f32; 3]],
        deep: &[Vec<u16>],
    ) -> Result<Vec<f32>> {
        use crate::weights::load::f16_to_f32_bits;
        let ctxs: [&crate::runtime::device::RankContext; RANKS] =
            std::array::from_fn(|rank| &self.devices[rank]);
        let start = std::time::Instant::now();
        eprintln!("Qwen TP4 prefill：{} token", positions.len());
        let result = tp4::prefill_visual(
            &self.config,
            &self.weights,
            &ctxs,
            &self.group,
            embeds,
            positions,
            deep,
        )?;
        eprintln!("子项计时 Qwen前向 {:.3} s", start.elapsed().as_secs_f64());
        if result[1..].iter().any(|v| v != &result[0]) {
            return Err(Error::device("Qwen TP4 文本态四卡结果不一致"));
        }
        if result[0].iter().any(|bits| bits & 0x7c00 == 0x7c00) {
            return Err(Error::tensor("context", "Qwen 输出非有限"));
        }
        Ok(result[0]
            .iter()
            .map(|&bits| f32::from_bits(f16_to_f32_bits(bits)))
            .collect())
    }
}

/// 批量编码期间持有的 Qwen 运行时状态：四卡会话首次按需装载并复用；若
/// 启用 `H3RT_TEXT_CACHE_DIR`，权重文件的指纹也只计算一次。
#[cfg(feature = "sm70")]
pub(crate) struct QwenTp4Runtime {
    session: Option<QwenTp4Session>,
    weight_fingerprint: Option<(std::path::PathBuf, [u8; 16])>,
}

#[cfg(feature = "sm70")]
impl Default for QwenTp4Runtime {
    fn default() -> Self {
        Self {
            session: None,
            weight_fingerprint: None,
        }
    }
}

#[cfg(feature = "sm70")]
impl QwenTp4Runtime {
    fn weight_fingerprint(&mut self, path: &Path) -> Result<[u8; 16]> {
        if self
            .weight_fingerprint
            .as_ref()
            .map(|(cached, _)| cached == path)
            .unwrap_or(false)
        {
            return Ok(self.weight_fingerprint.as_ref().unwrap().1.clone());
        }
        let digest = crate::lora::fingerprint::fingerprint_file(path)?;
        self.weight_fingerprint = Some((path.to_path_buf(), digest.clone()));
        Ok(digest)
    }

    /// 编码一次 Qwen：首次按需装载，之后复用同一份四卡权重；显式
    /// `H3RT_TEXT_CACHE_DIR` 命中时直接返回校验过的 context。
    pub(crate) fn encode(
        &mut self,
        config: &QwenConfig,
        source: &WeightSource,
        embeds: &[f32],
        positions: &[[f32; 3]],
        deep: &[Vec<u16>],
    ) -> Result<Vec<f32>> {
        use crate::weights::load::f16_to_f32_bits;
        let path = match source {
            WeightSource::Bf16(p) | WeightSource::Fp16(p) | WeightSource::Int4ConvRot(p) => p,
        };
        // 显式启用的本机调试缓存。绑定完整权重、配置、输入嵌入与位置；仅保存真实四卡结果。
        use crate::lora::fingerprint::{Fnv128, fingerprint_bytes};
        let cache = if let Some(dir) = std::env::var_os("H3RT_TEXT_CACHE_DIR") {
            let mut hash = Fnv128::new();
            hash.update(format!("h3-text-v1:{config:?}:{source:?}").as_bytes());
            hash.update(&self.weight_fingerprint(path)?);
            for level in deep {
                hash.update(by16(level));
            }
            for v in embeds.iter().chain(positions.iter().flatten()) {
                hash.update(&v.to_le_bytes());
            }
            let file =
                Path::new(&dir).join(format!("{:032x}.ctx", u128::from_le_bytes(hash.finish())));
            if file.is_file() {
                let data = std::fs::read(&file).map_err(|e| Error::io(e.to_string()))?;
                if data.len() != 16 + embeds.len() * 2
                    || fingerprint_bytes(&data[16..]) != data[..16]
                {
                    return Err(Error::spec("Qwen context 缓存长度或校验不符"));
                }
                eprintln!("复用已校验的 Qwen TP4 context");
                return Ok(data[16..]
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(f16_to_f32_bits(u16::from_le_bytes([b[0], b[1]]))))
                    .collect());
            }
            Some(file)
        } else {
            None
        };
        if self.session.is_none() {
            self.session = Some(QwenTp4Session::load(config, source)?);
        }
        let values = self
            .session
            .as_ref()
            .expect("上方已按需装载 Qwen TP4 会话")
            .forward(embeds, positions, deep)?;
        if let Some(path) = cache {
            let mut raw = Vec::with_capacity(16 + values.len() * 2);
            raw.extend_from_slice(&[0u8; 16]);
            for value in &values {
                let bits = crate::weights::load::f32_to_f16_bits(*value);
                raw.extend_from_slice(&bits.to_le_bytes());
            }
            let check = fingerprint_bytes(&raw[16..]);
            raw[..16].copy_from_slice(&check);
            let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
            use std::io::Write;
            let mut file = std::fs::File::create_new(&tmp).map_err(|e| Error::io(e.to_string()))?;
            if let Err(e) = file
                .write_all(&raw)
                .and_then(|_| std::fs::rename(&tmp, &path))
            {
                let _ = std::fs::remove_file(&tmp);
                return Err(Error::io(e.to_string()));
            }
        }
        Ok(values)
    }
}
