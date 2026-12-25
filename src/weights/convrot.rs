//! ConvRot 源格式分块解包、旋转还原与 FP16 转换。
//!
//! 对应 v100 目标机 1/4 号（INT8 `int8_tensorwise`，convrot=true，
//! catalog/v100.json）与 11 号（INT4 `convrot_w4a4`）权重（catalog/v100.json）
//! I8 权重容器（INT4 每字节两个 4-bit 值）+ F32 `weight_scale`（逐行或
//! 逐 256 组）+ U8 `comfy_quant` 描述。
//!
//! 算法来源（项目内重实现，保留署名，不依赖外部源码路径）：
//! - 旋转数学移植自 mmh3（MIT，许可见 tests/fixtures/LICENSE-mmh3、
//!   tests/fixtures/NOTICE-mmh3）：`crates/mmh3-cuda/kernels/convrot.cuh`
//!   的 `rotate_group`（256 组归一化规则 Hadamard，radix-4 四阶段，
//!   加法语序固定）与 `crates/mmh3-cuda/tests/nvfp4.rs`、
//!   `crates/mmh3-metal/src/model.rs` 的显式矩阵对照（符号
//!   $(−1)^{\mathrm{c}_3(i\oplus j)}$、归一化 $1/16$）；
//! - 量化/推理语义：权重以旋转坐标存储，推理时激活行按 256 组做同一
//!   旋转后量化进 GEMM（mmh3 `rotate_quantize`：$s=\max|x|/127$、
//!   round-half-to-even、钳位 $[-128,127]$）。
//!
//! 装载期还原
//!
//! $$
//! W[\text{row}, k] = s[\text{row}, k/256] \cdot (H\,Q[\text{row}])[k],
//! \qquad H = \tfrac{1}{16}\,H_{\text{radix-4 DIT}} \ (256\times 256)
//! $$
//!
//! 每 256 组独立：量化整数先按固定语序做精确 f32 加法，乘 $1/16$
//! （精确，2 的幂），再乘 scale（每元素唯一一次 f32 舍入）；随后
//! 范围/非有限检查与 `load::f32_to_f16_bits` 转 FP16。$H$ 对称正交
//! （自逆），故还原与推理侧旋转方向无关。
//!
//! 清单 11 号已对照 comfy_kitchen 解包和反量化实现：低 nibble 在先，
//! 四位二补码，逐行缩放。仅显式登记的布局用于实文件，见 依赖约定。
//!
//! 分块语义：组宽 256 不可跨读，CopyOp 源区间按整组对齐读入（起点下
//! 取整组、终点上取整组），实际读取区间逐 op 记录在
//! [`ConvRotSegment::reads`]，供“只读目标段”账目核对。文件路径
//! 逐 op 合并连续行段后一次 seek+read，解码按 `chunk_rows` 行分批驻留
//! （每批 ≤ chunk_rows × 组跨度 × 256 个 f32），不展开完整张量。

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

use crate::error::{Error, Result};
use crate::weights::load::f32_to_f16_bits;
use crate::weights::quant::{DEFAULT_CHUNK_ELEMENTS, DecodedF16};
use crate::weights::shard::CopyOp;

/// ConvRot 组宽（catalog 登记 256，`convrot_groupsize`）。
pub const CONVROT_GROUP: usize = 256;

/// 归一化因子 $1/16$（$\sqrt{256}$，2 的幂，f32 乘法精确）。
const HADAMARD_SCALE: f32 = 0.0625;

/// INT4 nibble 在字节内的元素顺序。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NibbleOrder {
    /// 高 4 位为该行先出现的元素，低 4 位随后。
    HighFirst,
    /// 低 4 位为先，高 4 位随后。
    LowFirst,
}

/// INT4 4-bit 码到 $[-8, 7]$ 的符号解释。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int4Code {
    /// 二补：码 8 表示 −8，0 表示 0。
    Twos,
    /// 偏置 8：码 0 表示 −8，8 表示 0。
    Bias8,
}

/// INT4 容器布局（nibble 顺序 × 符号解释，共四种候选）。
///
/// 登记文件（11 号，catalog/v100.json）的实际排列未对照源实现：
/// [`Int4Layout::registered_verified`] 当前恒为 false。
/// 显式携带布局调用 [`restore_int4`] / 装载入口即表示调用方已核验该
/// 布局（对照源实现或实测输出）；测试用合成文件 + 已知布局。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int4Layout {
    pub order: NibbleOrder,
    pub code: Int4Code,
}

impl Int4Layout {
    pub const HIGH_FIRST_TWOS: Self = Self {
        order: NibbleOrder::HighFirst,
        code: Int4Code::Twos,
    };
    pub const HIGH_FIRST_BIAS8: Self = Self {
        order: NibbleOrder::HighFirst,
        code: Int4Code::Bias8,
    };
    pub const LOW_FIRST_TWOS: Self = Self {
        order: NibbleOrder::LowFirst,
        code: Int4Code::Twos,
    };
    pub const LOW_FIRST_BIAS8: Self = Self {
        order: NibbleOrder::LowFirst,
        code: Int4Code::Bias8,
    };

    /// 四种候选（确定性顺序，对照测试用）。
    pub const fn candidates() -> [Self; 4] {
        [
            Self::HIGH_FIRST_TWOS,
            Self::HIGH_FIRST_BIAS8,
            Self::LOW_FIRST_TWOS,
            Self::LOW_FIRST_BIAS8,
        ]
    }

    /// 登记文件（11 号）是否已核验本布局：当前恒为 false
    /// 需对照服务器 comfy 源实现与实测输出后改登记）。
    pub fn registered_verified(self) -> bool {
        Self::registered_layout() == Some(self)
    }
}

impl Int4Layout {
    /// 清单 11 号：对照 comfy_kitchen 的 _unpack_int4_row_major 全 256 字节码，
    /// 元素顺序低半字节优先，各自二补码；旋转为逐行归一化 H256。
    pub fn registered_layout() -> Option<Self> {
        Some(Self::LOW_FIRST_TWOS)
    }

    /// 解一个字节为**元素序**上的两个有符号 4-bit 值。
    pub fn unpack_byte(self, byte: u8) -> (i8, i8) {
        let to_value = |code: u8| -> i8 {
            match self.code {
                Int4Code::Twos => {
                    if code & 0x08 != 0 {
                        code as i8 - 16
                    } else {
                        code as i8
                    }
                }
                Int4Code::Bias8 => code as i8 - 8,
            }
        };
        let high = to_value(byte >> 4);
        let low = to_value(byte & 0x0F);
        match self.order {
            NibbleOrder::HighFirst => (high, low),
            NibbleOrder::LowFirst => (low, high),
        }
    }

    /// 把两个有符号 4-bit 值（元素序）编码回一个字节（与
    /// [`Int4Layout::unpack_byte`] 互逆）。
    pub fn pack_byte(self, first: i8, second: i8) -> u8 {
        debug_assert!(
            (-8..=7).contains(&first) && (-8..=7).contains(&second),
            "4-bit 值超出 [-8, 7]"
        );
        let to_code = |value: i8| -> u8 {
            match self.code {
                Int4Code::Twos => value as u8 & 0x0F,
                Int4Code::Bias8 => (value + 8) as u8,
            }
        };
        let first_code = to_code(first);
        let second_code = to_code(second);
        match self.order {
            NibbleOrder::HighFirst => (first_code << 4) | second_code,
            NibbleOrder::LowFirst => (second_code << 4) | first_code,
        }
    }
}

/// 旋转一个 256 元素组：归一化规则 Hadamard（radix-4 四阶段）。
///
/// 阶段 stride ∈ {1, 4, 16, 64}，每 $4\cdot\text{stride}$ 个元素做 4×4
/// 蝶形（$x_0,x_1,x_2,x_3$ 取 `base + i·stride`）：
///
/// $$
/// \begin{aligned}
/// y_0 &= ((x_0 + x_1) + x_2) - x_3, \\
/// y_1 &= ((x_0 + x_1) - x_2) + x_3, \\
/// y_2 &= ((x_0 - x_1) + x_2) + x_3, \\
/// y_3 &= ((-x_0) + x_1) + x_2 + x_3.
/// \end{aligned}
/// $$
///
/// 加法语序与 mmh3 `rotate_group`（CUDA/Metal 内核）逐项一致，任何实现
/// 方按同一语序复现同一位模式；末尾统一乘 $1/16$（精确）。
///
/// 形状/布局：`values` 连续 256 个 f32，原地。
/// 无错误路径。
pub fn rotate_group_256(values: &mut [f32]) {
    debug_assert_eq!(values.len(), CONVROT_GROUP, "旋转组宽必须是 256");
    for &stride in &[1usize, 4, 16, 64] {
        // 每个 stride 阶段：蝶形组 (base, base+stride, base+2stride, base+3stride)，
        // base 的低 log2(stride) 位（该位对以下的全部低位）自由遍历 0..stride
        //（mmh3：stride 4 时 lane 对 4 个 low 各做一组、stride 16/64 时
        // 低 4/6 位自由）。漏掉非零低位会留下未变换的 3/4 蝶形。
        for offset in 0..stride {
            for block in (0..CONVROT_GROUP).step_by(4 * stride) {
                let base = block + offset;
                let x0 = values[base];
                let x1 = values[base + stride];
                let x2 = values[base + 2 * stride];
                let x3 = values[base + 3 * stride];
                values[base] = (x0 + x1) + x2 - x3;
                values[base + stride] = (x0 + x1) - x2 + x3;
                values[base + 2 * stride] = (x0 - x1) + x2 + x3;
                values[base + 3 * stride] = (-x0) + x1 + x2 + x3;
            }
        }
    }
    for value in values.iter_mut() {
        *value *= HADAMARD_SCALE;
    }
}

/// 显式矩阵参考（独立推导，测试/离线对照用）：
///
/// $$
/// (H\,x)[i] = \frac{1}{16}\sum_{j=0}^{255}
/// (−1)^{\mathrm{c}_3(i\oplus j)}\, x[j],
/// \qquad \mathrm{c}_3(n) = \#\{s \in 0..4 : \lfloor n/2^{2s} \rfloor
/// \bmod 4 = 3\}
/// $$
///
/// 与 mmh3 `int8_convrot_matches_explicit_regular_hadamard_product`
/// （MIT，见模块注释）同式。整数输入（|x| ≤ 127）下部分和 < $2^{24}$，
/// f32 精确，与 radix-4 DIT 实现逐位相等。
/// 形状/布局：`row` 连续 256 个 f32，返回 256 个 f32。
pub fn hadamard_explicit_256(row: &[f32]) -> Vec<f32> {
    debug_assert_eq!(row.len(), CONVROT_GROUP);
    (0..CONVROT_GROUP)
        .map(|out| {
            let mut sum = 0.0f32;
            for col in 0..CONVROT_GROUP {
                let bits = out ^ col;
                let negatives = (0..4)
                    .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                    .count();
                let sign = if negatives % 2 == 0 { 1.0f32 } else { -1.0f32 };
                sum += row[col] * sign;
            }
            sum * HADAMARD_SCALE
        })
        .collect()
}

/// 源侧量化模型（对照测试用，与 mmh3 `rotate_quantize_row` 同式）：
/// 每 256 组旋转 → 行内 $s = \max|x|/127$（下限 $10^{-30}$）→
/// round-half-to-even（mmh3 用 `rintf`，默认舍入 ties-to-even；Rust
/// `round()` 是 ties-away，不能直接用）钳位 $[\text{lo}, \text{hi}]$
/// （INT8：−128/127，INT4：−8/7）。
///
/// 返回 $(\text{量化值}, \text{行 scale})$；量化值与输入同长。
/// 形状/布局：`row` 长度须为 256 倍数。
pub fn quantize_row_hadamard(row: &[f32], lo: i32, hi: i32) -> (Vec<i8>, f32) {
    debug_assert_eq!(row.len() % CONVROT_GROUP, 0);
    let mut maximum = 0.0f32;
    let mut rotated = vec![0.0f32; row.len()];
    for (source, group) in row
        .chunks(CONVROT_GROUP)
        .zip(rotated.chunks_mut(CONVROT_GROUP))
    {
        group.copy_from_slice(source);
        rotate_group_256(group);
        for value in group.iter() {
            maximum = maximum.max(value.abs());
        }
    }
    let scale = (maximum / 127.0f32).max(1e-30f32);
    let mut out = Vec::with_capacity(row.len());
    for value in &rotated {
        let q = round_half_to_even(*value / scale).clamp(lo as f32, hi as f32) as i8;
        out.push(q);
    }
    (out, scale)
}

/// f32 round-half-to-even（ties-to-even，与 mmh3 `rintf` 默认行为一致）。
/// 仅源侧量化对照使用；输入为有界小值（$|\text{value}/s| \lesssim 127$）。
fn round_half_to_even(x: f32) -> f32 {
    let floor = x.floor();
    let frac = x - floor;
    if frac > 0.5 || (frac == 0.5 && (floor as i64) & 1 != 0) {
        floor + 1.0
    } else {
        floor
    }
}

/// 非有限/上溢计数（语义同 `quant::DecodedF16` 的两个计数字段）。
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub non_finite: usize,
    pub overflow: usize,
}

impl Counts {
    pub fn is_ok(&self) -> bool {
        self.non_finite == 0 && self.overflow == 0
    }
}

/// 源容器：INT8（每元素 1 字节）或 INT4（每字节 2 个 4-bit 值）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    /// INT8：元素序即字节序（补码）。
    Int8,
    /// INT4：布局（nibble 顺序 × 符号解释）显式给出。
    Int4 { layout: Int4Layout },
}

impl Container {
    /// 容器总字节数（元素数 → 字节）。INT4 要求元素数为偶数。
    pub fn container_bytes(&self, elements: usize) -> Result<usize> {
        match self {
            Container::Int8 => Ok(elements),
            Container::Int4 { .. } => {
                if elements % 2 != 0 {
                    return Err(Error::tensor(
                        "convrot",
                        format!("INT4 容器元素数 {elements} 为奇数（每字节 2 个 4-bit 值）"),
                    ));
                }
                Ok(elements / 2)
            }
        }
    }

    /// 解一段容器字节为元素序量化整数（f32 承载）。
    /// 错误条件：字节数与布局不符（奇数字节）。
    pub fn unpack(&self, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
        match self {
            Container::Int8 => Ok(bytes.iter().map(|&b| b as i8 as f32).collect()),
            Container::Int4 { layout } => {
                if bytes.len() % 2 != 0 {
                    return Err(Error::tensor(
                        name,
                        format!("INT4 容器区间 {} 字节为奇数", bytes.len()),
                    ));
                }
                let mut out = Vec::with_capacity(bytes.len() * 2);
                for &byte in bytes {
                    let (first, second) = layout.unpack_byte(byte);
                    out.push(first as f32);
                    out.push(second as f32);
                }
                Ok(out)
            }
        }
    }
}

/// 校验公共形状/scale 条件，返回每行 scale 数（1 = 整行，groups = 逐组）。
pub(crate) fn check_shape(
    name: &str,
    rows: usize,
    cols: usize,
    scale: &[f32],
    total: usize,
) -> Result<usize> {
    if rows == 0 || cols == 0 {
        return Err(Error::tensor(name, "ConvRot 权重形状为 0"));
    }
    if cols % CONVROT_GROUP != 0 {
        return Err(Error::tensor(
            name,
            format!("列数 {cols} 不能被组宽 {CONVROT_GROUP} 整除"),
        ));
    }
    if total != rows * cols {
        return Err(Error::tensor(
            name,
            format!("容器元素数 {total} 与形状 [{}×{}] 不符", rows, cols),
        ));
    }
    if scale.len() % rows != 0 {
        return Err(Error::tensor(
            name,
            format!("scale（{} 个）不是行数 {rows} 的整数倍", scale.len()),
        ));
    }
    let groups = cols / CONVROT_GROUP;
    let scale_per = scale.len() / rows;
    if scale_per != 1 && scale_per != groups {
        return Err(Error::tensor(
            name,
            format!(
                "scale 每行 {scale_per} 个，应为 1（整行）或 {groups}（每 {CONVROT_GROUP} 元素组）"
            ),
        ));
    }
    if !scale.iter().all(|s| s.is_finite()) {
        let position = scale.iter().position(|s| !s.is_finite()).unwrap_or(0);
        return Err(Error::tensor(
            name,
            format!(
                "scale 第 {position} 项非有限（{}），拒绝产出数值",
                scale[position]
            ),
        ));
    }
    Ok(scale_per)
}

/// 还原一行内已载入的整组区间到 FP16（`raw` 覆盖组 `g0..g0+raw.len()/256`
/// 的量化整数，组对齐）。
///
/// 每 256 组：旋转（固定语序）→ 逐元素 $v \cdot s$（$v$ 已含 $1/16$）→
/// 非有限/上溢检查 → FP16 位模式。只输出 `want` 列区间内的元素。
fn restore_row_groups(
    raw: &[f32],
    g0: usize,
    want: Range<usize>,
    row: usize,
    groups: usize,
    scale: &[f32],
    scale_per: usize,
    out: &mut Vec<u16>,
    counts: &mut Counts,
) {
    debug_assert_eq!(raw.len() % CONVROT_GROUP, 0, "raw 必须组对齐");
    let loaded = raw.len() / CONVROT_GROUP;
    let mut group_values = [0.0f32; CONVROT_GROUP];
    for local in 0..loaded {
        let group = g0 + local;
        let group_cols = group * CONVROT_GROUP..(group + 1) * CONVROT_GROUP;
        if group_cols.end <= want.start || group_cols.start >= want.end {
            continue;
        }
        group_values.copy_from_slice(&raw[local * CONVROT_GROUP..(local + 1) * CONVROT_GROUP]);
        rotate_group_256(&mut group_values);
        let s = if scale_per == 1 {
            scale[row]
        } else {
            scale[row * groups + group]
        };
        for col in group_cols {
            if col < want.start || col >= want.end {
                continue;
            }
            let value = group_values[col - group * CONVROT_GROUP] * s;
            let bits = f32_to_f16_bits(value);
            if !value.is_finite() {
                counts.non_finite += 1;
            } else if bits & 0x7C00 == 0x7C00 {
                counts.overflow += 1;
            }
            out.push(if value.is_finite() { bits } else { 0x7C00 });
        }
    }
}

/// CopyOp 源元素区间 → 逐行段（行号, 行内列区间，行升序、列升序）。
fn row_segments(op: &CopyOp, cols: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
    let mut row = op.src.start / cols;
    std::iter::from_fn(move || {
        if row * cols >= op.src.end {
            return None;
        }
        let row_start = row * cols;
        let from = op.src.start.max(row_start) - row_start;
        let to = op.src.end.min((row + 1) * cols) - row_start;
        row += 1;
        Some((row - 1, from..to))
    })
}

/// 一个 op 的行段按（组跨度, 连续行）合并为读取 run。
///
/// 同一 op 内行段的组跨度（组对齐列范围）相同或首尾不同；相邻行且同
/// 组跨度合并为一个 run（一次连续读）。返回 (行起点, 行数, 组起, 组止)。
fn read_runs(op: &CopyOp, cols: usize) -> Vec<(usize, usize, usize, usize)> {
    let groups = cols / CONVROT_GROUP;
    let mut runs = Vec::new();
    for (row, col_range) in row_segments(op, cols) {
        let g0 = col_range.start / CONVROT_GROUP;
        let g1 = ((col_range.end + CONVROT_GROUP - 1) / CONVROT_GROUP).min(groups);
        let span = g0..g1;
        match runs.last_mut() {
            Some((last_row, count, last_g0, last_g1))
                if *last_row + *count == row && *last_g0 == span.start && *last_g1 == span.end =>
            {
                *count += 1;
            }
            _ => runs.push((row, 1, span.start, span.end)),
        }
    }
    runs
}

/// 共享解码核心：按 run 分批解码行段。
///
/// `fetch`：(行起点, 行数, 组起 g0, 组止 g1) → 每行 $(g_1-g_0)\times256$
/// 个量化整数（f32），行主序（行数 × 组跨度元素数）。
/// 错误条件：op 源区间超出张量；取数返回长度不符。
fn decode_ops_core<F>(
    name: &str,
    mut fetch: F,
    rows: usize,
    cols: usize,
    scale: &[f32],
    scale_per: usize,
    ops: &[CopyOp],
    chunk_rows: usize,
    out: &mut Vec<u16>,
    counts: &mut Counts,
) -> Result<()>
where
    F: FnMut(usize, usize, usize, usize) -> Result<Vec<f32>>,
{
    let groups = cols / CONVROT_GROUP;
    let chunk_rows = chunk_rows.max(1);
    for op in ops {
        if op.src.end > rows * cols {
            return Err(Error::tensor(
                name,
                format!(
                    "op 源区间终点 {} 超出张量元素数 {}",
                    op.src.end,
                    rows * cols
                ),
            ));
        }
        // 行段按行升序；与 read_runs 的行序一一对应（run 覆盖连续行段）。
        let segments: Vec<(usize, Range<usize>)> = row_segments(op, cols).collect();
        for (row0, row_count, g0, g1) in read_runs(op, cols) {
            let span_len = (g1 - g0) * CONVROT_GROUP;
            for chunk_start in (0..row_count).step_by(chunk_rows) {
                let n_rows = chunk_rows.min(row_count - chunk_start);
                let values = fetch(row0 + chunk_start, n_rows, g0, g1)?;
                if values.len() != n_rows * span_len {
                    return Err(Error::tensor(
                        name,
                        format!(
                            "取数返回 {} 个值，期望 {n_rows}×{} = {}",
                            values.len(),
                            span_len,
                            n_rows * span_len
                        ),
                    ));
                }
                for (i, value_row) in values.chunks(span_len).enumerate() {
                    let row = row0 + chunk_start + i;
                    // 该行的 op 列区间（首尾行可能不满 span）。
                    let col_range = segments
                        .get(row - op.src.start / cols)
                        .filter(|(r, _)| *r == row)
                        .map(|(_, range)| range.clone())
                        .unwrap_or(g0 * CONVROT_GROUP..g1 * CONVROT_GROUP);
                    restore_row_groups(
                        value_row, g0, col_range, row, groups, scale, scale_per, out, counts,
                    );
                }
            }
        }
    }
    Ok(())
}

/// INT8 ConvRot 整张量还原（内存态，分块）。
///
/// 形状/布局：`weight` 为 I8 `[rows, cols]` 行主序（cols 为 256 倍数）；
/// `scale` 为 F32，逐行（`rows`）或逐组（`rows×cols/256`）；
/// `chunk_rows` 限制解码批次行数（0 按默认块元素数折行）。
/// 单位：元素数。
/// 所有权：输出为新建 [`DecodedF16`]（FP16 位模式，行主序，长度
/// rows×cols）；非有限/上溢不在此报错，计数返回（调用方判定，禁止
/// 静默饱和）。
/// 错误条件（Tensor，带张量名）：形状不符；cols 不是 256 倍数；scale
/// 长度不符或非有限。
pub fn restore_int8(
    name: &str,
    weight: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
) -> Result<DecodedF16> {
    let scale_per = check_shape(name, rows, cols, scale, weight.len())?;
    let chunk_rows = if chunk_rows == 0 {
        (DEFAULT_CHUNK_ELEMENTS / cols).max(1)
    } else {
        chunk_rows
    };
    let mut out = Vec::with_capacity(rows * cols);
    let mut counts = Counts::default();
    let ops = [CopyOp {
        src: 0..rows * cols,
        dst: 0..rows * cols,
    }];
    decode_ops_core(
        name,
        |row0, n_rows, g0, g1| {
            Ok((0..n_rows)
                .flat_map(|i| {
                    let base = (row0 + i) * cols + g0 * CONVROT_GROUP;
                    weight[base..base + (g1 - g0) * CONVROT_GROUP]
                        .iter()
                        .map(|&q| q as f32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<f32>>())
        },
        rows,
        cols,
        scale,
        scale_per,
        &ops,
        chunk_rows,
        &mut out,
        &mut counts,
    )?;
    Ok(DecodedF16 {
        data: out,
        non_finite: counts.non_finite,
        overflow: counts.overflow,
    })
}

/// INT4 ConvRot 整张量还原（内存态，布局显式）。
///
/// 形状/布局：`container` 为 I8 容器字节（每字节 2 个 4-bit 值，行主序，
/// 元素数 rows×cols 的容器 = rows×cols/2 字节）；`scale` 为 F32 逐行或
/// 逐组；`layout` 为显式布局（见 [`Int4Layout`]，11 号登记文件须核验）。
/// 单位：字节/元素。
/// 所有权：输出为新建 [`DecodedF16`]（行主序，长度 rows×cols）。
/// 错误条件（Tensor，带张量名）：同 [`restore_int8`]；容器长度不符；
/// 容器区间奇数字节。
pub fn restore_int4(
    name: &str,
    container: &[u8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    layout: Int4Layout,
    chunk_rows: usize,
) -> Result<DecodedF16> {
    let expected_bytes = Container::Int4 { layout }
        .container_bytes(rows * cols)
        .map_err(|_| Error::tensor(name, "INT4 容器元素数为奇数"))?;
    if container.len() != expected_bytes {
        return Err(Error::tensor(
            name,
            format!(
                "INT4 容器 {} 字节与形状 [{}×{}] 的 {} 字节不符",
                container.len(),
                rows,
                cols,
                expected_bytes
            ),
        ));
    }
    let scale_per = check_shape(name, rows, cols, scale, rows * cols)?;
    let chunk_rows = if chunk_rows == 0 {
        (DEFAULT_CHUNK_ELEMENTS / cols).max(1)
    } else {
        chunk_rows
    };
    let mut out = Vec::with_capacity(rows * cols);
    let mut counts = Counts::default();
    let ops = [CopyOp {
        src: 0..rows * cols,
        dst: 0..rows * cols,
    }];
    decode_ops_core(
        name,
        |row0, n_rows, g0, g1| {
            let mut values = Vec::new();
            for i in 0..n_rows {
                let start = ((row0 + i) * cols + g0 * CONVROT_GROUP) / 2;
                let end = ((row0 + i) * cols + g1 * CONVROT_GROUP) / 2;
                values.extend(Container::Int4 { layout }.unpack(&container[start..end], name)?);
            }
            Ok(values)
        },
        rows,
        cols,
        scale,
        scale_per,
        &ops,
        chunk_rows,
        &mut out,
        &mut counts,
    )?;
    Ok(DecodedF16 {
        data: out,
        non_finite: counts.non_finite,
        overflow: counts.overflow,
    })
}

/// rank 段文件解码结果：FP16 位模式（op 序）+ 实际读取账目。
#[derive(Clone, Debug)]
pub struct ConvRotSegment {
    /// FP16 位模式，按 `ops` 顺序、每 op 内部按源区间升序。
    pub data: Vec<u16>,
    /// 实际从文件读出的字节区间（文件绝对偏移，组对齐，升序、
    /// 不重叠）——比目标段多出的是组对齐补齐（每 op 至多首尾各
    /// 不足 256 元素）。
    pub reads: Vec<Range<usize>>,
    /// 实际读取字节数（`reads` 之和）。
    pub bytes_read: usize,
    pub non_finite: usize,
    pub overflow: usize,
}

impl ConvRotSegment {
    pub fn is_ok(&self) -> bool {
        self.non_finite == 0 && self.overflow == 0
    }
}

/// 从文件只读本 rank 的 ConvRot 目标段并分块还原为 FP16。
///
/// 形状/布局：`reader` 为任意 Read+Seek（如 `std::fs::File`）；
/// `file_offset` 为 I8 容器首字节的文件绝对偏移；`rows`/`cols` 为全局
/// 逻辑形状（cols 为 256 倍数；INT4 的 cols 是逻辑列数，容器字节数
/// rows×cols/2）；`scale` 为 F32 逐行或逐组；`container` 为源容器；
/// `ops` 为本 rank 的 CopyOp 列表（源元素区间，行主序逻辑坐标）；
/// `chunk_rows` 限制连续读批次的行数（0 取默认块元素数折行）。
/// 单位：元素/字节。
/// 读取策略：同一 op 内组跨度相同且相邻的行段合并；整行跨度
/// （组 0..全部）合并为一次连续读，其余逐行读；每次 seek+read 记录
/// 进 `reads`（组对齐实际区间）。
/// 错误条件（Tensor，带张量名）：op 源区间超出张量；cols 不是 256
/// 倍数；scale 长度不符或非有限；INT4 容器元素数为奇数。seek/read
/// 失败（Io，带张量名）。非有限/上溢计数返回（调用方判定）。
pub fn decode_rank_segment<R: Read + Seek>(
    name: &str,
    reader: &mut R,
    file_offset: usize,
    rows: usize,
    cols: usize,
    scale: &[f32],
    container: Container,
    ops: &[CopyOp],
    chunk_rows: usize,
) -> Result<ConvRotSegment> {
    let total = rows * cols;
    container.container_bytes(total)?;
    let scale_per = check_shape(name, rows, cols, scale, total)?;
    let groups = cols / CONVROT_GROUP;
    let chunk_rows = if chunk_rows == 0 {
        (DEFAULT_CHUNK_ELEMENTS / cols).max(1)
    } else {
        chunk_rows
    };

    let row_bytes = |row: usize, g0: usize, g1: usize| -> Range<usize> {
        match container {
            Container::Int8 => (row * cols + g0 * CONVROT_GROUP)..(row * cols + g1 * CONVROT_GROUP),
            Container::Int4 { .. } => {
                ((row * cols + g0 * CONVROT_GROUP) / 2)..((row * cols + g1 * CONVROT_GROUP) / 2)
            }
        }
    };

    let mut reads: Vec<Range<usize>> = Vec::new();
    // 闭包（move）持有对 reads 的可变引用；decode_ops_core 返回时闭包丢弃，
    // 借用结束，reads 可继续用于账目与返回。
    let reads_record = &mut reads;
    let mut out = Vec::new();
    let mut counts = Counts::default();
    decode_ops_core(
        name,
        move |row0, n_rows, g0, g1| {
            let span_elements = (g1 - g0) * CONVROT_GROUP;
            let mut values = Vec::with_capacity(n_rows * span_elements);
            if g0 == 0 && g1 == groups {
                // 整行跨度：一次连续读（n_rows × 行跨度字节；fetch 已按
                // chunk_rows 分批调用，单次读即一个批次）。
                let first = row_bytes(row0, g0, g1).start;
                let len = row_bytes(row0, g0, g1).len() * n_rows;
                reader
                    .seek(SeekFrom::Start((file_offset + first) as u64))
                    .map_err(|error| Error::io(format!("{name}: seek 失败: {error}")))?;
                let mut bytes = vec![0u8; len];
                reader
                    .read_exact(&mut bytes)
                    .map_err(|error| Error::io(format!("{name}: 数据区读取失败: {error}")))?;
                reads_record.push((file_offset + first)..(file_offset + first + len));
                let chunk_values = container.unpack(&bytes, name)?;
                if chunk_values.len() != n_rows * span_elements {
                    return Err(Error::tensor(
                        name,
                        format!(
                            "容器解包 {} 个值，期望 {}×{} = {}",
                            chunk_values.len(),
                            n_rows,
                            span_elements,
                            n_rows * span_elements
                        ),
                    ));
                }
                values.extend(chunk_values);
            } else {
                // 非整行跨度：逐行读（组对齐区间）。
                for i in 0..n_rows {
                    let byte_range = row_bytes(row0 + i, g0, g1);
                    reader
                        .seek(SeekFrom::Start((file_offset + byte_range.start) as u64))
                        .map_err(|error| Error::io(format!("{name}: seek 失败: {error}")))?;
                    let mut bytes = vec![0u8; byte_range.len()];
                    reader
                        .read_exact(&mut bytes)
                        .map_err(|error| Error::io(format!("{name}: 数据区读取失败: {error}")))?;
                    reads_record
                        .push((file_offset + byte_range.start)..(file_offset + byte_range.end));
                    let row_values = container.unpack(&bytes, name)?;
                    if row_values.len() != span_elements {
                        return Err(Error::tensor(
                            name,
                            format!("容器解包 {} 个值，期望 {span_elements}", row_values.len()),
                        ));
                    }
                    values.extend(row_values);
                }
            }
            Ok(values)
        },
        rows,
        cols,
        scale,
        scale_per,
        ops,
        chunk_rows,
        &mut out,
        &mut counts,
    )?;
    let expected = ops.iter().map(|op| op.len()).sum::<usize>();
    if out.len() != expected {
        return Err(Error::tensor(
            name,
            format!("解码元素 {} 与 ops 总长 {expected} 不符", out.len()),
        ));
    }
    Ok(ConvRotSegment {
        data: out,
        bytes_read: reads.iter().map(|r| r.len()).sum(),
        non_finite: counts.non_finite,
        overflow: counts.overflow,
        reads,
    })
}
