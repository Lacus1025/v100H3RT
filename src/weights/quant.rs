//! 量化权重描述解析、解包与 FP16 分块转换（主机侧，无 GPU）。
//!
//! v100 目标机权重三种格式
//! - 2 号 Ref2VA：BF16/FP16/FP32 混合，`load::decode_region` 直接装载；
//! - 1/4 号 INT8 ConvRot：I8 权重 [N,K]（行主序）+ F32 scale [N,1]
//!   + U8 `comfy_quant` 描述（`int8_tensorwise`、convrot=true、组宽 256）：
//!   描述校验后经 [crate::weights::convrot] 做 Hadamard 旋转还原 →
//!   scale → FP16（真实算法，见该模块）；
//! - 11 号文本编码器 INT4 ConvRot：I8 容器（每字节打包两个 4-bit 值）
//!   + F32 `weight_scale` + U8 描述（`convrot_w4a4`、组宽 256）：nibble
//!   排列与符号编码在登记文件上未对照源实现，`Int4Layout`
//!   显式参数化四种候选，登记文件装载须经核验布局（未核验拒绝）。
//!
//! 约束（未知格式必须拒绝，不得静默产出错误数值）：
//! - 描述必须是合法 JSON 对象，format/convrot/convrot_groupsize(=256)
//!   逐项校验；缺失、非 JSON、字段不符一律明确报错（Tensor，带张量名），
//!   不得继续；
//! - 未登记的 format 名直接拒绝；
//! - convrot=true 的 int8_tensorwise：按 [crate::weights::convrot]
//!   还原 $W[\text{row},k]=s[\text{row}]\cdot(H\,Q[\text{row}])[k]$
//!   （$H$ 为 256 组归一化规则 Hadamard，源数学移植自 mmh3，MIT，
//!   见 convrot 模块注释），分块转 FP16 并校验范围；
//! - convrot=false 的 int8_tensorwise：scale 反量化
//!   $w[\text{row},\text{col}]=q[\text{row},\text{col}]\cdot s$，f32 计算后
//!   转 FP16；
//! - INT4（convrot_w4a4）：算法与 INT8 同链（scale → Hadamard 还原 →
//!   FP16），仅 nibble 排列与符号编码须显式布局；登记文件（11 号）
//!   布局未核验，`decode_int4_convrot` 拒绝未核验布局
//!   禁止猜测 bit 排列；
//! - FP16 分块转换 `decode_chunk`：源区间按元素块（默认 $2^{20}$ 元素）
//!   解码→范围/非有限检查→FP16 位模式（复用 `load::f32_to_f16_bits`）；
//!   `decode_rank_segment` 只读当前 rank 的 `CopyOp` 源区间
//!   禁止先展开完整张量再切片。
//!
//! 描述校验规则移植自 mmh3 crate（MIT）`crates/mmh3-core/src/safetensors.rs`
//! 的 `check_int8_convrot`：format == "int8_tensorwise"、convrot == true、
//! convrot_groupsize == 256；本模块在此基础上扩展接受 convrot=false
//! （scale 型），并登记 convrot_w4a4（11 号）与 w6a8_int8（5 号，仅登记）。

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

use crate::error::{Error, Result};
use crate::json;
use crate::weights::header::DType;
use crate::weights::load::f32_to_f16_bits;
use crate::weights::shard::CopyOp;

/// 默认块大小（元素数）：$2^{20}$。
pub const DEFAULT_CHUNK_ELEMENTS: usize = 1 << 20;

/// 登记的量化格式（catalog/v100.json）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    /// 1/4 号：I8 + F32 scale，组宽 256。
    Int8Tensorwise,
    /// 11 号：INT4，每字节两个 4-bit 值，组宽 256。
    ConvrotW4A4,
    /// 5 号：W6A8 混合精度；仅登记
    /// 本项目暂不支持解包管线。
    W6A8Int8,
}

impl QuantFormat {
    pub fn name(self) -> &'static str {
        match self {
            QuantFormat::Int8Tensorwise => "int8_tensorwise",
            QuantFormat::ConvrotW4A4 => "convrot_w4a4",
            QuantFormat::W6A8Int8 => "w6a8_int8",
        }
    }

    /// 本项目是否已有解包管线（w6a8_int8 仅登记，为 false）。
    pub fn supported(self) -> bool {
        !matches!(self, QuantFormat::W6A8Int8)
    }
}

/// 解析后的 comfy_quant 描述（U8 张量 = JSON 文本字节）。
#[derive(Clone, Debug, PartialEq)]
pub struct ComfyQuant {
    pub format: QuantFormat,
    /// 描述中的 convrot 标志（true 表示需要旋转还原）。
    pub convrot: bool,
    /// 描述中的组宽（校验后必为 256）。
    pub group_size: usize,
    /// 原始文本，供日志与排错。
    pub text: String,
}

impl ComfyQuant {
    /// 本项目是否已有该描述的解包管线（委托给 [`QuantFormat::supported`]：
    /// w6a8_int8 仅登记，为 false；convrot 未对照与否由调用方另行判定）。
    pub fn supported(&self) -> bool {
        self.format.supported()
    }
}

/// 解析并校验 U8 描述张量的 JSON 文本。
///
/// 形状/布局：`bytes` 为 U8 张量原始字节（JSON 文本）。单位：字节。
/// 所有权：`text` 复制调用方字节。
/// 错误条件（Tensor，带张量名）：非 UTF-8；非 JSON 对象；缺
/// format/convrot/convrot_groupsize 或类型不符；convrot_groupsize ≠ 256；
/// 未登记的 format 名。
pub fn parse_description(name: &str, bytes: &[u8]) -> Result<ComfyQuant> {
    let text = std::str::from_utf8(bytes).map_err(|_| {
        Error::tensor(
            name,
            format!("描述不是 UTF-8 JSON 文本（{} 字节）", bytes.len()),
        )
    })?;
    let value = json::parse(text)
        .map_err(|error| Error::tensor(name, format!("描述 JSON 解析失败：{error}")))?;
    if value.as_object().is_none() {
        return Err(Error::tensor(name, "描述不是 JSON 对象".to_owned()));
    }
    let format_name = value
        .get("format")
        .and_then(json::Value::as_str)
        .ok_or_else(|| Error::tensor(name, "描述缺少 format 字段（或不是字符串）".to_owned()))?;
    let format = match format_name {
        "int8_tensorwise" => QuantFormat::Int8Tensorwise,
        "convrot_w4a4" => QuantFormat::ConvrotW4A4,
        "w6a8_int8" => QuantFormat::W6A8Int8,
        other => {
            return Err(Error::tensor(
                name,
                format!(
                    "未登记的量化格式 {other}（已登记：int8_tensorwise/convrot_w4a4/w6a8_int8），拒绝处理"
                ),
            ));
        }
    };
    // 11 号实际描述只包含格式和组宽，W4A4 格式本身已声明旋转。
    let convrot = match (format, value.get("convrot")) {
        (QuantFormat::ConvrotW4A4, None) => true,
        (QuantFormat::ConvrotW4A4, Some(v)) if v.as_bool() != Some(true) => {
            return Err(Error::tensor(name, "convrot_w4a4 与 convrot 标志冲突"));
        }
        (_, flag) => flag
            .and_then(json::Value::as_bool)
            .ok_or_else(|| Error::tensor(name, "描述缺少 convrot 字段（或不是布尔）"))?,
    };
    let group = value
        .get("convrot_groupsize")
        .and_then(json::Value::as_u64)
        .ok_or_else(|| {
            Error::tensor(
                name,
                "描述缺少 convrot_groupsize 字段（或不是非负整数）".to_owned(),
            )
        })?;
    if group != 256 {
        return Err(Error::tensor(
            name,
            format!("convrot_groupsize {group} ≠ 256（catalog 登记组宽 256）"),
        ));
    }
    Ok(ComfyQuant {
        format,
        convrot,
        group_size: 256,
        text: text.to_owned(),
    })
}

/// FP16 解码结果与统计。
///
/// `data` 为行主序 FP16 位模式，长度 = 元素数；`non_finite` 为源中非有限
/// （NaN/±Inf）个数；`overflow` 为有限源经 FP16 舍入后成 Inf 的个数。
/// 调用方须检查 [`is_ok`](DecodedF16::is_ok)，禁止静默饱和。
#[derive(Clone, Debug, Default)]
pub struct DecodedF16 {
    pub data: Vec<u16>,
    pub non_finite: usize,
    pub overflow: usize,
}

impl DecodedF16 {
    pub fn is_ok(&self) -> bool {
        self.non_finite == 0 && self.overflow == 0
    }
}

/// INT8 tensorwise scale 反量化：$w=q\cdot s$（逐组，f32 计算）→ FP16。
///
/// 形状/布局：`weight` 为 I8 [rows, cols] 行主序；`scale` 为 F32，
/// 每行一个（catalog 目标机 [rows, 1]）或每 $256$ 元素组一个（[rows,
/// cols/组宽]）；组宽 `group_size`（描述登记 256）。每个组内独立做
/// $w[\text{row},\text{col}]=q[\text{row},\text{col}]\cdot s$（f32 乘法，
/// 舍入到最近偶数），再 `load::f32_to_f16_bits`。
/// 单位：元素数。
/// 错误条件（Tensor，带张量名）：weight 长度 ≠ rows×cols；cols 不能被
/// group_size 整除；scale 长度既不等于 rows 也不等于 rows×(cols/组宽)；
/// scale 非有限（报出行/组位置）。非有限/上溢不在此报错，计数返回给
/// 调用方判定。
pub fn dequant_int8_scale(
    name: &str,
    weight: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<DecodedF16> {
    if weight.len() != rows * cols {
        return Err(Error::tensor(
            name,
            format!(
                "I8 权重（{} 字节）与形状 [{}×{}] 不符",
                weight.len(),
                rows,
                cols
            ),
        ));
    }
    if group_size == 0 || cols % group_size != 0 {
        return Err(Error::tensor(
            name,
            format!("列数 {cols} 不能被组宽 {group_size} 整除"),
        ));
    }
    let groups = cols / group_size;
    let scale_per = scale.len().checked_div(rows).ok_or_else(|| {
        Error::tensor(
            name,
            format!("scale（{} 个）不是行数 {rows} 的整数倍", scale.len()),
        )
    })?;
    if scale_per != 1 && scale_per != groups {
        return Err(Error::tensor(
            name,
            format!(
                "scale 每行 {scale_per} 个，应为 1（整行）或 {groups}（每 {group_size} 元素组）"
            ),
        ));
    }
    let mut out = Vec::with_capacity(rows * cols);
    let mut non_finite = 0usize;
    let mut overflow = 0usize;
    for row in 0..rows {
        for group in 0..groups {
            let s = scale[row * scale_per + if scale_per == 1 { 0 } else { group }];
            if !s.is_finite() {
                return Err(Error::tensor(
                    name,
                    format!("scale 第 {row} 行第 {group} 组非有限（{s}），拒绝产出数值"),
                ));
            }
            let start = row * cols + group * group_size;
            for q in &weight[start..start + group_size] {
                let x = (*q as f32) * s;
                let bits = f32_to_f16_bits(x);
                if x.is_finite() {
                    if bits & 0x7C00 == 0x7C00 {
                        overflow += 1;
                    }
                } else {
                    non_finite += 1;
                }
                out.push(bits);
            }
        }
    }
    Ok(DecodedF16 {
        data: out,
        non_finite,
        overflow,
    })
}

/// INT8 装载入口：描述校验 → convrot 真实还原 / scale 反量化。
///
/// 错误条件（Tensor，带张量名）：
/// - 描述为 convrot_w4a4 但张量按 I8 [rows, cols] 给出：描述与容器不匹配；
/// - 描述为 w6a8_int8：仅登记，解包管线未建；
/// - convrot=true：按 [crate::weights::convrot::restore_int8] 做
///   Hadamard 旋转还原 + scale + FP16；
/// - 其余情况走 scale 反量化（错误条件同 [`dequant_int8_scale`]）。
pub fn decode_int8(
    name: &str,
    description: &ComfyQuant,
    weight: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
) -> Result<DecodedF16> {
    match description.format {
        QuantFormat::Int8Tensorwise => {
            if description.convrot {
                // 真实还原：Hadamard 旋转还原 + scale + FP16。
                return crate::weights::convrot::restore_int8(
                    name, weight, scale, rows, cols, 0,
                );
            }
            dequant_int8_scale(name, weight, scale, rows, cols, description.group_size)
        }
        QuantFormat::ConvrotW4A4 => Err(Error::tensor(
            name,
            "描述 format 为 convrot_w4a4（INT4，每字节两个 4-bit 值）但张量按 I8 [rows, cols] 给出，描述与容器不匹配，拒绝处理".to_owned(),
        )),
        QuantFormat::W6A8Int8 => Err(Error::tensor(
            name,
            "w6a8_int8 仅登记（catalog/v100.json），解包管线未建，拒绝产出数值".to_owned(),
        )),
    }
}

/// INT4 容器原始 unpack：每字节高 4 位在前、低 4 位在后，输出 0..=15 序列。
///
/// 形状/布局：`container` 为 I8 容器字节（行主序），返回 $2\times$ 长度的
/// nibble 序列（无符号）。注意：这只是容器布局 unpack，不是数值还原——
/// 符号表示（补码或偏置）、nibble 排列与旋转方向都取决于源实现
/// （comfy/quant_ops.py），对照前结果不得用于任何计算。
/// 无错误路径（任意字节长度合法）。
pub fn unpack_nibbles(container: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(container.len() * 2);
    for byte in container {
        out.push((byte >> 4) & 0x0F);
        out.push(byte & 0x0F);
    }
    out
}

/// INT4 convrot 装载入口：校验描述、容器与 scale，按显式布局还原。
///
/// 校验：描述 format 必须为 convrot_w4a4 且 convrot=true（组宽 256）；
/// 容器字节数 = rows×cols/2；scale 全部有限。
/// 布局：`layout` 显式给出（nibble 顺序 × 符号解释，见
/// [crate::weights::convrot::Int4Layout]）。登记文件（11 号）的布局
/// 未对照源实现：`layout.registered_verified()` 为假
/// 时拒绝产出数值并带明确缺口说明——禁止猜测 bit 排列。
/// 错误条件（Tensor，带张量名）：描述不符；容器字节数不符；scale 非
/// 有限或长度不符；cols 不是 256 倍数；布局未核验。非有限/上溢计数
/// 返回（调用方判定）。
pub fn decode_int4_convrot(
    name: &str,
    description: &ComfyQuant,
    container: &[u8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    layout: crate::weights::convrot::Int4Layout,
) -> Result<DecodedF16> {
    if description.format != QuantFormat::ConvrotW4A4 {
        return Err(Error::tensor(
            name,
            format!(
                "INT4 权重的描述 format 为 {}（应为 convrot_w4a4），拒绝处理",
                description.format.name()
            ),
        ));
    }
    if !layout.registered_verified() {
        return Err(Error::tensor(
            name,
            format!(
                "ConvRot INT4 布局未核验（nibble 排列 {:?} / 符号编码 {:?}，组宽 {}，容器 {} 字节 = {} 个 4-bit 值）：登记文件（11 号）须对照服务器 comfy 源实现与实测输出核验后重新登记；拒绝猜测 bit 排列产出数值",
                layout.order,
                layout.code,
                description.group_size,
                container.len(),
                container.len() * 2
            ),
        ));
    }
    // 布局已核验：真实算法管线。
    crate::weights::convrot::restore_int4(name, container, scale, rows, cols, layout, 0)
}

/// 单元素解码结果。
enum DecodedElem {
    /// 有限源，FP16 位模式。
    Ok(u16),
    /// 有限源，FP16 舍入后上溢成 Inf。
    Overflow,
    /// 源本身非有限（NaN/±Inf）。
    NonFinite,
}

/// 解一个元素；`None` 表示源精度未登记（调用方带字节位置报错）。
fn decode_element(dtype: DType, data: &[u8], element: usize) -> Option<DecodedElem> {
    Some(match dtype {
        DType::F32 => {
            let x = f32::from_le_bytes(data[4 * element..4 * element + 4].try_into().unwrap());
            let bits = f32_to_f16_bits(x);
            if x.is_finite() {
                if bits & 0x7C00 == 0x7C00 {
                    DecodedElem::Overflow
                } else {
                    DecodedElem::Ok(bits)
                }
            } else {
                DecodedElem::NonFinite
            }
        }
        DType::BF16 => {
            let half = u16::from_le_bytes([data[2 * element], data[2 * element + 1]]);
            let x = f32::from_bits(u32::from(half) << 16);
            let bits = f32_to_f16_bits(x);
            if x.is_finite() {
                if bits & 0x7C00 == 0x7C00 {
                    DecodedElem::Overflow
                } else {
                    DecodedElem::Ok(bits)
                }
            } else {
                DecodedElem::NonFinite
            }
        }
        DType::F16 => {
            let bits = u16::from_le_bytes([data[2 * element], data[2 * element + 1]]);
            if bits & 0x7C00 == 0x7C00 {
                DecodedElem::NonFinite
            } else {
                DecodedElem::Ok(bits)
            }
        }
        _ => return None,
    })
}

/// 分块转换：解码源元素区间为 FP16 位模式（未知 dtype 的公开拒绝入口）。
///
/// 形状/布局：`data` 为源字节（行主序）；`src` 为元素区间
/// [start, start+len)；`chunk` 为块大小（元素，0 取默认 $2^{20}$）。
/// 逐块解码→非有限/上溢统计→`load::f32_to_f16_bits`；F16 源位模式透传
/// （仍扫描非有限）。量化张量不得走本入口（I8 走量化管线，见模块注释）。
/// 单位：元素（字节 = 元素数 × 源精度单元素字节数）。
/// 错误条件（Tensor，带张量名）：源精度未登记（错误含精度名、源区间
/// 字节位置）；src 超出数据长度。非有限/上溢计数返回在结果中，由调用
/// 方判定（禁止静默饱和）。
pub fn decode_chunk(
    name: &str,
    dtype: DType,
    data: &[u8],
    src: Range<usize>,
    chunk: usize,
) -> Result<DecodedF16> {
    let size = dtype.size_in_bytes();
    let elements = data.len() / size;
    if src.end > elements {
        return Err(Error::tensor(
            name,
            format!(
                "源区间 [{}, {}）超出数据（{elements} 元素，字节位置 {}..{}）",
                src.start,
                src.end,
                src.start * size,
                src.end.saturating_mul(size)
            ),
        ));
    }
    if decode_element(dtype, data, src.start.min(elements.saturating_sub(1))).is_none() {
        return Err(Error::tensor(
            name,
            format!(
                "未登记的源精度 {:?}（字节位置 {}，源区间字节 {}..{}），仅 F32/F16/BF16；量化张量必须走量化管线",
                dtype,
                src.start * size,
                src.start * size,
                src.end * size
            ),
        ));
    }
    let chunk = if chunk == 0 {
        DEFAULT_CHUNK_ELEMENTS
    } else {
        chunk
    };
    let mut out = Vec::with_capacity(src.len());
    let mut non_finite = 0usize;
    let mut overflow = 0usize;
    for block_start in (src.start..src.end).step_by(chunk) {
        let block_end = std::cmp::min(block_start + chunk, src.end);
        for element in block_start..block_end {
            match decode_element(dtype, data, element) {
                Some(DecodedElem::Ok(bits)) => out.push(bits),
                Some(DecodedElem::Overflow) => {
                    overflow += 1;
                    out.push(0x7C00);
                }
                Some(DecodedElem::NonFinite) => {
                    non_finite += 1;
                    out.push(0x7C00);
                }
                None => unreachable!("入口已校验源精度"),
            }
        }
    }
    Ok(DecodedF16 {
        data: out,
        non_finite,
        overflow,
    })
}

/// rank 段解码结果：FP16 位模式 + 实际读取账目。
#[derive(Clone, Debug)]
pub struct SegmentF16 {
    /// FP16 位模式，按 `ops` 顺序、每 op 内部按源区间顺序排列。
    pub data: Vec<u16>,
    /// 实际从文件读出的字节数（各 op 之和）。
    pub bytes_read: usize,
    /// 区间读次数（每 op 一次 seek+read）。
    pub reads: usize,
    pub non_finite: usize,
    pub overflow: usize,
}

impl SegmentF16 {
    pub fn is_ok(&self) -> bool {
        self.non_finite == 0 && self.overflow == 0
    }
}

/// 从文件只读当前 rank 的目标段并分块转换为 FP16（不展开完整张量）。
///
/// 形状/布局：`reader` 为任意 Read+Seek（如 std::fs::File）；
/// `file_offset` 为张量首字节的文件绝对偏移；`element_count` 为张量总
/// 元素数（用于范围核对）；`ops` 为本 rank 的 CopyOp 列表（源元素区间，
/// 见 shard.rs）。每个 op 一次 seek+read，`bytes_read`/`reads` 记录实际
/// 读取量，供“只读目标段”验证。`chunk` 为块大小
/// 默认 $2^{20}$），块在 op 内部生效。
/// 单位：元素/字节。
/// 错误条件：op 源区间超出张量元素数（Tensor）；源精度未登记（Tensor，
/// 带精度名与字节位置）；seek/read 失败（Io，带张量名）。非有限/上溢
/// 计数返回在结果中，由调用方判定。
pub fn decode_rank_segment<R: Read + Seek>(
    name: &str,
    dtype: DType,
    reader: &mut R,
    file_offset: usize,
    element_count: usize,
    ops: &[CopyOp],
    chunk: usize,
) -> Result<SegmentF16> {
    let size = dtype.size_in_bytes();
    let chunk = if chunk == 0 {
        DEFAULT_CHUNK_ELEMENTS
    } else {
        chunk
    };
    let mut result = SegmentF16 {
        data: Vec::new(),
        bytes_read: 0,
        reads: 0,
        non_finite: 0,
        overflow: 0,
    };
    for op in ops {
        if op.src.end > element_count {
            return Err(Error::tensor(
                name,
                format!(
                    "op 源区间终点 {} 超出张量元素数 {element_count}",
                    op.src.end
                ),
            ));
        }
        let count = op.len();
        if count == 0 {
            continue;
        }
        let bytes = count * size;
        let at = file_offset
            .checked_add(op.src.start * size)
            .ok_or_else(|| Error::io(format!("{name}: 文件偏移溢出")))?;
        reader
            .seek(SeekFrom::Start(at as u64))
            .map_err(|error| Error::io(format!("{name}: seek 失败: {error}")))?;
        let mut buf = vec![0u8; bytes];
        reader
            .read_exact(&mut buf)
            .map_err(|error| Error::io(format!("{name}: 数据区读取失败: {error}")))?;
        result.reads += 1;
        result.bytes_read += bytes;
        for block_start in (0..count).step_by(chunk) {
            let block_end = std::cmp::min(block_start + chunk, count);
            for element in block_start..block_end {
                match decode_element(dtype, &buf, element) {
                    Some(DecodedElem::Ok(bits)) => result.data.push(bits),
                    Some(DecodedElem::Overflow) => {
                        result.overflow += 1;
                        result.data.push(0x7C00);
                    }
                    Some(DecodedElem::NonFinite) => {
                        result.non_finite += 1;
                        result.data.push(0x7C00);
                    }
                    None => {
                        return Err(Error::tensor(
                            name,
                            format!(
                                "未登记的源精度 {:?}（字节位置 {}），仅 F32/F16/BF16；量化张量必须走量化管线",
                                dtype,
                                at + element * size
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(result)
}
