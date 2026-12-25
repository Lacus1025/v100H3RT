//! 流式装载（主机侧；无 GPU、无 CUDA、无事件）。
//!
//! `Loader::new(index, plan)` 打开权重文件数据区，并预分配固定容量暂存缓冲。
//! `load_all` 逐 rank 装载：每个张量只读该 rank 的 `CopyOp` 源区间，把
//! F32/F16/BF16 源数据解码为 FP16 后写入本卡缓冲。四卡各自读取不重叠的
//! 源区间。暂存缓冲在 rank 内张量间复用；设备侧锁页内存和事件复用由
//! `load_rank_to_device` 负责。
//!
//! 只读本 rank 源区间，不先展开完整 checkpoint：
//! - Direct 张量走 `quant::decode_rank_segment`；
//! - I8 量化：描述/scale 全读（小），权重只读本 rank 源区间；convrot=true
//!   → 真实还原（组对齐读 + Hadamard 旋转还原 + scale），convrot=false
//!   → 逐元素反量化（与 `dequant_int8_scale` 同规则）；
//! - 融合：各独立投影只读本 rank ops 覆盖的行区间再重排；
//! - 读区间统计见 `rank_read_intervals`、`rank_bytes_read`、`rank_read_count`；
//! - 全张量路径 `decode_shard` 用于 `sm70` 单 rank 设备上传。
//!
//! 量化格式：
//! - I8 量化权重：读伴随的 U8 `comfy_quant` 描述（解析校验）与 F32
//!   `weight_scale`；convrot=true INT8 → 真实分块解包/旋转还原/scale/FP16
//!   （`convrot` 模块）；convrot=false → scale 反量化（f32）→ FP16；
//! - INT4（convrot_w4a4）：bit 排列须按源实现核验（catalog/v100.json），仅在
//!   `convrot::registered_layout` 登记已核验布局后解码；未登记 → 拒绝「未核验」；
//! - w6a8_int8：仅登记（catalog/v100.json），解包管线未建 → 拒绝。
//! - 量化辅助张量（描述/scale）不分配每卡 FP16 缓冲（`RankWeights` 中为
//!   空缓冲，字节账目与 `per_rank_weight_bytes` 一致）；
//! - 融合：`TensorShard::fuse_from` 非空时，读独立投影键并按行主序段序
//!   Q|K|V、gate|up 重排成融合矩阵（重排只发生在装载阶段）。
//!
//! 约束：
//! - 目标精度固定 FP16：行主序、16 字节对齐、尾部补零，字节数与 `shard.rs`
//!   固定值一致；
//! - 非有限值（NaN/±Inf）与有限源上溢（舍入到最近偶数后成 Inf）逐张量统计，
//!   任一计数 > 0 返回错误（带张量名与计数），禁止静默截断或静默饱和；
//! - 读数据区时核对文件实际字节数与张量登记值，不符报 Io 错误（带张量名），
//!   禁止静默截断；
//! - 只做 FP16 路径；FP32 解码属于内部数值处理，不做精度选择。
//! - 读策略见 [`ReadPolicy`]：并发读上限 1..=4，顺序读取、单文件句柄；
//!   `rank_read_intervals` 记录本 rank 的读区间。
//!
//! `decode_tensor` 是不依赖分片计划的单张量解码路径：返回统计而不拒绝
//! 非有限/上溢（由调用方判定），fixture 验证走此路径。
//!
//! 设备侧上传（sm70 门控，默认构建无 GPU 符号）：`load_rank_to_device`
//! 用锁页双缓冲 + 逐张量 h2d + 事件排序把本 rank 切片上传显存，产出
//! `DeviceRankWeights`；NCCL 归约不在本模块。

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::PathBuf;

#[cfg(feature = "sm70")]
use std::ffi::c_void;

use crate::error::{Error, Result};
#[cfg(feature = "sm70")]
use crate::runtime::events::Fence;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::bindings::{OnecatSession, OnecatStream};
#[cfg(feature = "sm70")]
use crate::runtime::ffi::c;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::status_error;
#[cfg(feature = "sm70")]
use crate::runtime::memory::{DeviceBuf, copy_h2d};
use crate::weights::header::{DType, Index, TensorInfo};
use crate::weights::quant;
use crate::weights::shard::{CopyOp, ShardPlan, TensorRole, TensorShard};

/// f32 → FP16 位模式（舍入到最近偶数，纯位运算，无外部 crate）。
///
/// - 有限上溢 → ±Inf（`0x7C00`/`0xFC00`）；下溢与 f32 次正规 → ±0；
/// - NaN → 固定 quiet NaN（保留符号，尾数 `0x0200`）。
///
/// 单位：位模式（u16）；无分配、无错误路径。
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;

    if exp == 0xFF {
        // ±Inf / NaN：原样传递（NaN 取固定 quiet 尾数）。
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7C00 | 0x0200
        };
    }
    if exp == 0 {
        // f32 次正规：|x| < 2⁻¹²⁵，小于 FP16 最小次正规（2⁻²⁴）的一半 → ±0。
        return sign;
    }

    let full = mant | 0x80_0000; // 24 位有效数（含隐含 1）
    let f16_exp = exp as i32 - 112; // FP16 偏置指数目标（127 − 15）
    if f16_exp >= 31 {
        return sign | 0x7C00; // 有限上溢 → ±Inf
    }
    if f16_exp <= 0 {
        // 目标次正规：m = round(full × 2^(f16_exp − 14))，m 为 10 位。
        if f16_exp < -10 {
            return sign;
        } // 小于最小次正规数的一半
        let shift = 14 - f16_exp; // 14..=24
        let low = full & ((1u32 << shift) - 1);
        let mut m = (full >> shift) as u16;
        let half = 1u32 << (shift - 1);
        if low > half || (low == half && (m & 1) == 1) {
            m += 1;
        }
        if m > 0x3FF {
            return sign | 0x0400; // 舍入进位到最小正规数 2⁻¹⁴
        }
        return sign | m;
    }

    // 目标正规：11 位有效数（含隐含 1），低 13 位参与舍入。
    let low = full & 0x1FFF;
    let mut sig = (full >> 13) as u16; // [1024, 2048)
    if low > 0x1000 || (low == 0x1000 && (sig & 1) == 1) {
        sig += 1;
    }
    // sig = 2048 表示舍入把指数进了一档（可能进到 ±Inf）。
    sign + ((f16_exp as u16) << 10) + (sig - 1024)
}

/// FP16 位模式 → f32 位模式（无损；次正规重新规范化）。
pub fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0x1F {
        return (sign << 31) | 0x7F80_0000 | (mant << 13); // ±Inf / NaN
    }
    if exp == 0 {
        if mant == 0 {
            return sign << 31; // ±0
        }
        let mut m = mant;
        let mut shifts = 0u32;
        while m & 0x400 == 0 {
            m <<= 1;
            shifts += 1;
        }
        // 值 = 1.(m−1024)×2^(−14−shifts)；f32 偏置指数 = 113 − shifts。
        return (sign << 31) | (((113 - shifts) as u32) << 23) | ((m - 0x400) << 13);
    }
    // exp ∈ [1, 30]：f32 偏置指数 = exp − 15 + 127 = exp + 112。
    (sign << 31) | (((exp + 112) as u32) << 23) | (mant << 13)
}

fn is_f16_non_finite(bits: u16) -> bool {
    bits & 0x7C00 == 0x7C00
}

/// 页驻留提示。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageCacheHint {
    /// 常规读（由操作系统决定页驻留）。
    Normal,
    /// 顺序读。
    Sequential,
}

/// 读策略。
///
/// 形状/布局：`max_parallel` 为并发读上限
/// 执行，批组是并行执行器的顺序契约）；`page_cache_hint` 为页驻留提示。
/// 单位：无。所有权：值类型。
/// 约束：单文件句柄；读区间不重叠、顺序读；mmap 由“文件句柄 + 读区间
/// 列表”表达（`Loader::rank_read_intervals`），实际 mmap 落设备。
/// 错误条件（[`ReadPolicy::new`]）：`max_parallel` 不在 1..=4（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadPolicy {
    /// 并发读上限（1..=4）。
    pub max_parallel: usize,
    /// 页驻留提示。
    pub page_cache_hint: PageCacheHint,
}

impl ReadPolicy {
    /// 默认策略：顺序单流读。
    pub const fn default_policy() -> Self {
        Self {
            max_parallel: 1,
            page_cache_hint: PageCacheHint::Sequential,
        }
    }

    pub fn new(max_parallel: usize, page_cache_hint: PageCacheHint) -> Result<Self> {
        if max_parallel < 1 || max_parallel > 4 {
            return Err(Error::spec(format!(
                "并发读上限 {max_parallel} 必须在 1..=4（本策略只限并发度，不限读量）"
            )));
        }
        Ok(Self {
            max_parallel,
            page_cache_hint,
        })
    }
}

impl Default for ReadPolicy {
    fn default() -> Self {
        Self::default_policy()
    }
}

/// 单张量解码统计。
#[derive(Default, Debug)]
struct Counts {
    /// 源中非有限值（NaN/±Inf）个数。
    non_finite: usize,
    /// 有限源经 FP16 舍入后成 Inf 的个数。
    overflow: usize,
}

impl Counts {
    fn is_ok(&self) -> bool {
        self.non_finite == 0 && self.overflow == 0
    }
}

/// 单张量解码结果。
#[derive(Clone, Debug)]
pub struct TensorF16 {
    /// 全局键。
    pub key: String,
    /// 行主序形状。
    pub shape: Vec<usize>,
    /// FP16 位模式，行主序，长度为元素数。
    pub data: Vec<u16>,
    /// 源中非有限值（NaN/±Inf）个数。
    pub non_finite: usize,
    /// 有限源经 FP16 舍入后成 Inf 的个数。
    pub overflow: usize,
}

/// 单卡 FP16 权重（主机侧，未上传设备）。
///
/// `buffers` 与 `ShardPlan::shards` 同序；每个缓冲是 u16 位模式
/// （行主序，形状 `TensorShard::per_rank_shape`），字节长度
/// `buffer.len() × 2` 等于 `TensorShard::per_rank_bytes`（16 字节对齐，
/// 尾部补零）。
#[derive(Clone, Debug)]
pub struct RankWeights {
    pub buffers: Vec<(String, Vec<u16>)>,
}

impl RankWeights {
    /// 给定 key 的 FP16 数据（行主序位模式）。
    pub fn buffer(&self, key: &str) -> Option<&[u16]> {
        self.buffers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, buffer)| buffer.as_slice())
    }

    /// 给定 key 的缓冲字节长度（即 `TensorShard::per_rank_bytes`）。
    pub fn buffer_bytes(&self, key: &str) -> Option<usize> {
        self.buffer(key).map(|buffer| buffer.len() * 2)
    }

    /// 全部缓冲字节之和；对正确的分片方案等于
    /// `ShardPlan::per_rank_weight_bytes`。
    pub fn total_bytes(&self) -> usize {
        self.buffers
            .iter()
            .map(|(_, buffer)| buffer.len() * 2)
            .sum()
    }
}

/// 按 plan 给出每 rank 设备字节账目（对称分片，四卡相同）：
/// 顺序与 plan.shards 一致，(key, bytes)；bytes == per_rank_bytes 且 16B 对齐；
/// 总和 == plan.per_rank_weight_bytes。
pub fn rank_device_bytes(plan: &ShardPlan) -> Vec<(String, usize)> {
    plan.shards
        .iter()
        .map(|shard| (shard.key.clone(), shard.per_rank_bytes))
        .collect()
}

/// 流式装载引擎（主机侧）。
///
/// 构造时接收已校验的 `Index` 与 `ShardPlan`；内部暂存缓冲容量固定、
/// 在张量间复用。`load_rank` 只装载一个 rank（只读本 rank 源区间），
/// `load_all` 逐 rank 产出四卡 FP16 缓冲。构造时为每个分片解析
/// 数据来源（[`ShardSource`]）：直读、I8 量化（含伴随描述/scale）、
/// 独立键融合或量化辅助（不装载）。
///
/// 所有权：`Loader` 持有文件句柄与暂存缓冲；`RankWeights` 持有输出缓冲。
/// 错误条件：文件打开失败；plan 的键不在索引中（MissingKey）；登记字节
/// 超出文件实际剩余（Io，带张量名）；非有限/上溢（Tensor，带张量名与
/// 计数）；量化描述缺失/非法或格式未接入（Tensor，带张量与格式）；
/// `load_rank`/`load_all` 收到与构造时不同的 plan（Other）；rank 越界
/// （Spec）；读策略并发上限越界（Spec）。

/// 分片数据来源（构造时解析，与 `ShardPlan::shards` 同序）。
enum ShardSource {
    /// F32/F16/BF16 直接解码。
    Direct(TensorInfo),
    /// I8 量化权重 + 伴随描述/scale（装载时解包：convrot INT8 真实还原或 scale 反量化）。
    Quant {
        weight: TensorInfo,
        desc: TensorInfo,
        scale: TensorInfo,
    },
    /// 独立投影键，装载时按段序重排成融合矩阵。
    Fused {
        logical: TensorInfo,
        parts: Vec<TensorInfo>,
    },
    /// 量化辅助张量（描述/scale）：随对应权重读取校验，不分配每卡缓冲。
    Aux,
}

pub struct Loader {
    file: File,
    path: PathBuf,
    /// 数据区起点（绝对文件偏移）。
    data_offset: usize,
    /// plan 各分片的来源解析，与 `ShardPlan::shards` 同序。
    sources: Vec<ShardSource>,
    /// 暂存缓冲：固定容量，张量间复用。
    staging: Vec<u8>,
    /// 暂存缓冲容量（字节）= plan 内最大单张量源字节数。
    capacity: usize,
    /// 暂存缓冲超出容量被扩容的次数（应为 0）。
    expansions: usize,
    /// 融合/解包输出缓冲（Fused/Quant 分片用），固定容量，张量间复用。
    fused: Vec<u8>,
    /// 读策略。
    policy: ReadPolicy,
    /// 每 rank 读区间记录：rank → (张量键, 文件字节区间)，按读顺序
    /// （同一张量内按源偏移升序、不重叠；不同张量区间天然不相交）。
    rank_shard_reads: Vec<Vec<(String, Range<usize>)>>,
    /// 每 rank 实际读出字节（各区间之和）。
    rank_bytes_read: Vec<usize>,
    /// 每 rank 区间读次数。
    rank_read_count: Vec<usize>,
}

impl Loader {
    /// 打开数据区并预分配暂存缓冲。
    ///
    /// 容量取 plan 内最大单张量源字节数（F32 为 4 字节/元素，
    /// F16/BF16 为 2 字节/元素，I8 量化权重为 1 字节/元素）；融合/解包
    /// 输出缓冲容量取最大融合张量 FP16 字节数。
    pub fn new(index: &Index, plan: &ShardPlan) -> Result<Self> {
        Self::open(index, plan, ReadPolicy::default_policy())
    }

    /// 打开数据区并预分配暂存缓冲。
    ///
    /// 容量与默认构造相同：plan 内最大单张量源字节数（sm70 设备路径
    /// `load_rank_to_device` 需要整张量一段驻留暂存； 主机主路径只用
    /// Quant 单 op i8 段与 Fused 行段，恒不超过容量）。
    ///
    /// 错误条件：策略非法（Spec，见 [`ReadPolicy::new`]）；文件打开
    /// 失败；plan 解析失败（同 [`Loader::new`]）。
    pub fn with_policy(index: &Index, plan: &ShardPlan, policy: ReadPolicy) -> Result<Self> {
        Self::open(index, plan, policy)
    }

    fn open(index: &Index, plan: &ShardPlan, policy: ReadPolicy) -> Result<Self> {
        let path = index.path().to_owned();
        let path_text = path.display().to_string();
        let file = File::open(&path)
            .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?;
        let mut sources = Vec::with_capacity(plan.shards.len());
        let mut capacity = 0usize;
        let mut fused_capacity = 0usize;
        for shard in &plan.shards {
            let source = Self::resolve_source(index, shard)?;
            match &source {
                ShardSource::Direct(info) => {
                    capacity = capacity.max(info.byte_count());
                }
                ShardSource::Quant { weight, .. } => {
                    capacity = capacity.max(weight.byte_count());
                    fused_capacity = fused_capacity.max(weight.element_count() * 2);
                }
                ShardSource::Fused { logical, parts } => {
                    capacity =
                        capacity.max(parts.iter().map(|p| p.byte_count()).max().unwrap_or(0));
                    fused_capacity = fused_capacity.max(logical.element_count() * 2);
                }
                ShardSource::Aux => {}
            }
            sources.push(source);
        }
        Ok(Self {
            file,
            path,
            data_offset: index.data_offset(),
            sources,
            staging: vec![0u8; capacity],
            capacity,
            expansions: 0,
            fused: vec![0u8; fused_capacity],
            policy,
            rank_shard_reads: vec![Vec::new(); plan.ranks],
            rank_bytes_read: vec![0usize; plan.ranks],
            rank_read_count: vec![0usize; plan.ranks],
        })
    }

    /// 解析分片数据来源：直读 / I8 量化（含伴随描述与 scale）/
    /// 独立键融合 / 量化辅助。
    ///
    /// 错误条件（带路径）：融合键与独立键都不在索引中（MissingKey）；
    /// 独立键精度/形状不符（Tensor/Shape）；I8 权重的伴随描述或 scale
    /// 缺失、精度不符（MissingKey/Tensor）。
    fn resolve_source(index: &Index, shard: &TensorShard) -> Result<ShardSource> {
        let path = index.path().display().to_string();
        match shard.role {
            TensorRole::QuantDescription | TensorRole::QuantScale => Ok(ShardSource::Aux),
            TensorRole::Weight if shard.fuse_from.is_empty() => {
                let info = index
                    .get(&shard.key)
                    .ok_or_else(|| Error::missing_key(shard.key.clone()).with_path(path))?;
                if info.dtype == DType::I8 {
                    let (desc, scale) = Self::quant_companions(index, info)?;
                    Ok(ShardSource::Quant {
                        weight: info.clone(),
                        desc,
                        scale,
                    })
                } else {
                    Ok(ShardSource::Direct(info.clone()))
                }
            }
            TensorRole::Weight => {
                let mut parts = Vec::with_capacity(shard.fuse_from.len());
                let mut dtype = None;
                let mut cols = None;
                for key in &shard.fuse_from {
                    let info = index
                        .get(key)
                        .ok_or_else(|| Error::missing_key(key.clone()).with_path(path.clone()))?;
                    match info.shape.as_slice() {
                        [rows, cols_] => {
                            if *rows == 0 || *cols_ == 0 {
                                return Err(Error::shape(format!(
                                    "{key} 独立投影形状 [{rows}, {cols_}] 含零维"
                                ))
                                .with_key(key.clone())
                                .with_path(path.clone()));
                            }
                            if !matches!(info.dtype, DType::F32 | DType::F16 | DType::BF16) {
                                return Err(Error::tensor(
                                    key,
                                    format!(
                                        "独立投影精度 {:?} 不支持（仅 F32/F16/BF16）",
                                        info.dtype
                                    ),
                                )
                                .with_path(path.clone()));
                            }
                            match (dtype, cols) {
                                (Some(d), Some(c)) if d == info.dtype && c == *cols_ => {}
                                _ => {
                                    if dtype.is_some() || cols.is_some() {
                                        return Err(Error::shape(format!(
                                            "{key} 与其他独立投影的精度/列数不一致"
                                        ))
                                        .with_key(key.clone())
                                        .with_path(path.clone()));
                                    }
                                    dtype = Some(info.dtype);
                                    cols = Some(*cols_);
                                }
                            }
                        }
                        shape => {
                            return Err(Error::shape(format!(
                                "{key} 应为 2 维 [rows, cols]，实际 {shape:?}"
                            ))
                            .with_key(key.clone())
                            .with_path(path.clone()));
                        }
                    }
                    parts.push(info.clone());
                }
                let (Some(dtype), Some(cols)) = (dtype, cols) else {
                    return Err(Error::other("独立投影融合没有可用分段"));
                };
                let total_rows = parts.iter().map(|part| part.shape[0]).sum();
                let logical = TensorInfo {
                    name: shard.key.clone(),
                    dtype,
                    shape: vec![total_rows, cols],
                    data_range: 0..0,
                };
                Ok(ShardSource::Fused { logical, parts })
            }
        }
    }

    /// 解析 I8 权重的伴随张量：`{stem}.comfy_quant`（U8 描述）与
    /// `{stem}.weight_scale`（F32 缩放），stem = 权重键去掉尾部 `.weight`
    /// （catalog 命名约定）。
    fn quant_companions(index: &Index, weight: &TensorInfo) -> Result<(TensorInfo, TensorInfo)> {
        let path = index.path().display().to_string();
        if !weight.name.ends_with(".weight") {
            return Err(Error::tensor(
                &weight.name,
                "I8 张量键不以 .weight 结尾，无法解析伴随描述/scale（catalog 命名约定）",
            )
            .with_path(path));
        }
        let stem = &weight.name[..weight.name.len() - ".weight".len()];
        let desc_name = format!("{stem}.comfy_quant");
        let scale_name = format!("{stem}.weight_scale");
        let desc = index
            .get(&desc_name)
            .ok_or_else(|| Error::missing_key(desc_name.clone()).with_path(path.clone()))?;
        if desc.dtype != DType::U8 {
            return Err(Error::tensor(
                &desc_name,
                format!("comfy_quant 描述精度 {:?} 应为 U8", desc.dtype),
            )
            .with_path(path));
        }
        let scale = index
            .get(&scale_name)
            .ok_or_else(|| Error::missing_key(scale_name.clone()).with_path(path.clone()))?;
        if scale.dtype != DType::F32 {
            return Err(Error::tensor(
                &scale_name,
                format!("weight_scale 精度 {:?} 应为 F32", scale.dtype),
            )
            .with_path(path));
        }
        Ok((desc.clone(), scale.clone()))
    }

    /// 暂存缓冲容量（字节）。
    pub fn staging_capacity(&self) -> usize {
        self.capacity
    }

    /// 暂存缓冲超出容量被扩容的次数（应为 0，即未重新分配）。
    pub fn staging_expansions(&self) -> usize {
        self.expansions
    }

    /// 融合/解包输出缓冲容量（字节）= plan 内最大融合/量化张量 FP16 字节数。
    pub fn fused_capacity(&self) -> usize {
        self.fused.len()
    }

    /// 读策略。
    pub fn policy(&self) -> &ReadPolicy {
        &self.policy
    }

    /// 数据区区间读次数
    /// `load_all` 重置全部 rank 后装载，即本次装载总量；`load_rank`
    /// 只重置自己的 rank，其余 rank 保留最近一次统计）。
    pub fn reads(&self) -> usize {
        self.rank_read_count.iter().sum()
    }

    /// rank `rank` 的读区间（文件字节区间，按读顺序；同一张量内升序、
    /// 不重叠，不同张量区间天然不相交）。
    pub fn rank_read_intervals(&self, rank: usize) -> Vec<Range<usize>> {
        self.rank_shard_reads
            .get(rank)
            .map(|reads| reads.iter().map(|(_, range)| range.clone()).collect())
            .unwrap_or_default()
    }

    /// rank `rank` 对张量 `key` 的读区间（子集，按读顺序）。
    ///
    /// 错误条件：rank 越界（Spec）。
    pub fn rank_tensor_intervals(&self, rank: usize, key: &str) -> Result<Vec<Range<usize>>> {
        let Some(reads) = self.rank_shard_reads.get(rank) else {
            return Err(Error::spec(format!("rank {rank} 越界")));
        };
        Ok(reads
            .iter()
            .filter(|(name, _)| name == key)
            .map(|(_, range)| range.clone())
            .collect())
    }

    /// rank `rank` 实际读出的字节数（各区间之和）。
    pub fn rank_bytes_read(&self, rank: usize) -> usize {
        self.rank_bytes_read.get(rank).copied().unwrap_or(0)
    }

    /// rank `rank` 的区间读次数。
    pub fn rank_read_count(&self, rank: usize) -> usize {
        self.rank_read_count.get(rank).copied().unwrap_or(0)
    }

    /// rank `rank` 的并发读批组（计划层表达：按读顺序把区间下标切成
    /// 长度 ≤ `policy.max_parallel` 的组； 顺序执行，组内并行是
    /// 执行器的契约——组间仍顺序、单文件句柄、页驻留按
    /// `policy.page_cache_hint`）。
    pub fn rank_read_batches(&self, rank: usize) -> Vec<Range<usize>> {
        let count = self.rank_read_count(rank);
        let max = self.policy.max_parallel.max(1);
        (0..count)
            .step_by(max)
            .map(|start| start..(start + max).min(count))
            .collect()
    }

    /// 装载全部四卡：逐 rank 只读该 rank 的 `CopyOp` 源
    /// 区间（禁止先在主机/显卡上展开完整 checkpoint），按 `CopyOp`
    /// 写入本卡 FP16 缓冲。四卡互相独立：各 rank 各读各的源区间
    /// （区间不重叠、顺序读、单文件句柄）。
    ///
    /// `plan` 必须与传给 `new` 的同一 plan。返回四份 `RankWeights`
    /// （对称分片），每份全部缓冲字节之和等于 `plan.per_rank_weight_bytes`。
    /// 量化辅助张量（描述/scale）的缓冲为空（不参与常驻字节账目；其
    /// 源区间随对应量化权重逐 rank 读取，见 [`Self::rank_read_count`]）。
    /// 读区间统计：`load_all` 重置全部 rank 后逐 rank 装载，统计即本次
    /// 装载（`load_rank` 只重置自己的 rank）。
    pub fn load_all(&mut self, plan: &ShardPlan) -> Result<Vec<RankWeights>> {
        if plan.shards.len() != self.sources.len() {
            return Err(Error::other("load_all 收到的 plan 与构造时不一致"));
        }
        (0..plan.ranks)
            .map(|rank| self.load_rank(plan, rank))
            .collect()
    }

    /// 只装载一个 rank：每个张量只读该 rank 的源区间。
    ///
    /// 形状/布局：缓冲顺序与 `plan.shards` 一致，FP16 位模式行主序，
    /// 形状 `TensorShard::per_rank_shape`，字节 `per_rank_bytes`
    /// （16 字节对齐，尾部补零）。
    /// 单位：字节。
    /// 所有权：`RankWeights` 独占输出缓冲；本方法不保留文件位置
    /// （每次区间读自行 seek）。
    /// 错误条件：plan 与构造时不一致（Other）；rank 越界（Spec，带本次
    /// 申请 rank 与 ranks）；数据区读取/截断（Io，带张量名）；非有限/
    /// 上溢（Tensor，带张量名与计数）；量化描述缺失/非法或格式未接入
    ///（Tensor，带张量与格式）；融合 op 未落在行边界（Spec）。
    pub fn load_rank(&mut self, plan: &ShardPlan, rank: usize) -> Result<RankWeights> {
        if plan.shards.len() != self.sources.len() {
            return Err(Error::other("load_rank 收到的 plan 与构造时不一致"));
        }
        if rank >= plan.ranks {
            return Err(
                Error::spec(format!("rank {rank} 越界（plan ranks = {}）", plan.ranks))
                    .with_rank(rank),
            );
        }
        // 统计语义 = 最近一次 load_rank/load_all：清本 rank 的读账目。
        self.rank_shard_reads[rank].clear();
        self.rank_bytes_read[rank] = 0;
        self.rank_read_count[rank] = 0;
        let mut buffers = Vec::with_capacity(plan.shards.len());
        for (position, shard) in plan.shards.iter().enumerate() {
            if matches!(self.sources[position], ShardSource::Aux) {
                // 量化辅助张量：不分配每卡 FP16 缓冲（随对应权重复用读）。
                buffers.push((shard.key.clone(), Vec::new()));
                continue;
            }
            buffers.push((shard.key.clone(), self.rank_buffer(position, shard, rank)?));
        }
        Ok(RankWeights { buffers })
    }

    // 设备和主机共用同一个按 rank 的解码路径，不为每张卡重复展开整个矩阵。
    fn rank_buffer(
        &mut self,
        position: usize,
        shard: &TensorShard,
        rank: usize,
    ) -> Result<Vec<u16>> {
        let mut buffer = vec![0u16; shard.per_rank_bytes / 2];
        let (counts, decoded) = match self.work_at(position, shard)? {
            Work::Direct(info) => self.decode_direct_rank(shard, &info, rank)?,
            Work::Quant(weight, desc, scale) => {
                self.decode_quant_rank(shard, &weight, &desc, &scale, rank)?
            }
            Work::Fused(logical, parts) => {
                let counts = self.load_fused_rank(shard, &logical, &parts, rank, &mut buffer)?;
                Self::check_counts(shard, &counts)?;
                return Ok(buffer);
            }
        };
        Self::check_counts(shard, &counts)?;
        Self::scatter_ops(&decoded, &shard.ops[rank], &mut buffer);
        Ok(buffer)
    }

    /// 从 `ShardSource` 克隆出拥有型解码描述（并校验 plan 键一致，
    /// 同 `decode_shard` 的 mismatch 纪律）。
    fn work_at(&self, position: usize, shard: &TensorShard) -> Result<Work> {
        let mismatch = || Error::other("load_rank 收到的 plan 与构造时不一致");
        match &self.sources[position] {
            ShardSource::Direct(info) if shard.key == info.name => Ok(Work::Direct(info.clone())),
            ShardSource::Direct(_) => Err(mismatch()),
            ShardSource::Quant {
                weight,
                desc,
                scale,
            } if shard.key == weight.name => {
                Ok(Work::Quant(weight.clone(), desc.clone(), scale.clone()))
            }
            ShardSource::Quant { .. } => Err(mismatch()),
            ShardSource::Fused { logical, parts } if shard.key == logical.name => {
                Ok(Work::Fused(logical.clone(), parts.clone()))
            }
            ShardSource::Fused { .. } => Err(mismatch()),
            ShardSource::Aux => Err(Error::other("量化辅助张量不应单独解码（随对应权重处理）")),
        }
    }

    /// 非有限/上溢统一拒绝（禁止静默饱和）。
    fn check_counts(shard: &TensorShard, counts: &Counts) -> Result<()> {
        if !counts.is_ok() {
            return Err(Error::tensor(
                &shard.key,
                format!(
                    "非有限值（NaN/Inf）{} 个，有限源上溢（FP16 后成 Inf）{} 个；权重必须有限，禁止静默饱和",
                    counts.non_finite, counts.overflow
                ),
            ));
        }
        Ok(())
    }

    /// 按 rank ops 把“op 序”解码流散布进本卡缓冲（每 op 内部按源区间
    /// 顺序，跨 op 按 ops 表顺序）。
    fn scatter_ops(decoded: &[u16], ops: &[CopyOp], buffer: &mut [u16]) {
        let mut data_pos = 0usize;
        for op in ops {
            for i in 0..op.len() {
                buffer[op.dst.start + i] = decoded[data_pos + i];
            }
            data_pos += op.len();
        }
    }

    /// 记录一次 rank 区间读（文件字节区间，升序、不重叠）。
    fn record_read(&mut self, rank: usize, key: &str, range: Range<usize>) {
        self.rank_bytes_read[rank] += range.len();
        self.rank_read_count[rank] += 1;
        self.rank_shard_reads[rank].push((key.to_owned(), range));
    }

    /// Direct 张量只读本 rank ops 源区间并转 FP16
    /// `quant::decode_rank_segment` 逐 op seek+read，不展开完整张量）。
    ///
    /// 返回 op 序 FP16 位模式（跨 op 按 ops 表顺序，供
    /// [`Self::scatter_ops`]）。读区间按 op 记录（非空 op 才记录，
    /// 与 `decode_rank_segment` 的跳过规则一致）。
    fn decode_direct_rank(
        &mut self,
        shard: &TensorShard,
        info: &TensorInfo,
        rank: usize,
    ) -> Result<(Counts, Vec<u16>)> {
        // 先核对文件实际字节数（登记区间不得越界，禁止静默截断），
        // 再交给 decode_rank_segment 逐 op 区间读。
        let path_text = self.path.display().to_string();
        let file_offset = self.data_offset + info.data_range.start;
        let file_size = self
            .file
            .metadata()
            .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?
            .len()
            .try_into()
            .map_err(|_| Error::io("文件大小超出地址空间").with_path(path_text.clone()))?;
        let size = info.dtype.size_in_bytes();
        for op in &shard.ops[rank] {
            let start = file_offset + op.src.start * size;
            let end = file_offset + op.src.end * size;
            if end > file_size {
                return Err(Error::io(format!(
                    "登记 {} 字节数据（文件偏移 {start}..{end}），文件实际只有 {file_size} 字节，禁止截断",
                    op.len() * size
                ))
                .with_key(shard.key.clone())
                .with_path(path_text));
            }
        }
        let segment = quant::decode_rank_segment(
            &shard.key,
            info.dtype,
            &mut self.file,
            file_offset,
            info.element_count(),
            &shard.ops[rank],
            0,
        )?;
        for op in &shard.ops[rank] {
            if !op.src.is_empty() {
                let at = file_offset + op.src.start * size;
                self.record_read(rank, &shard.key, at..at + op.len() * size);
            }
        }
        Ok((
            Counts {
                non_finite: segment.non_finite,
                overflow: segment.overflow,
            },
            segment.data,
        ))
    }

    /// I8 量化权重只读本 rank ops 源区间并反量化
    /// 描述/scale 全读（小，逐 rank 复用读），权重按源格式解码：
    /// - convrot=true：走 `convrot::decode_rank_segment`——组对齐
    ///   实际读（每 op 至多首尾补齐不足 256 元素）、Hadamard 旋转还原、
    ///   scale、FP16；读取账目按组对齐实际区间记录；
    /// - convrot=false：逐 op 读 i8 段进暂存缓冲，逐元素
    ///   $w = q \cdot s$（与 `quant::dequant_int8_scale` 同规则：
    ///   per-row scale 或 per-256-group scale）→ FP16。
    ///
    /// 拒绝规则与 `quant::decode_int8` 一致（错误带张量与格式）：
    /// convrot_w4a4 与 I8 容器不匹配、w6a8_int8 未建管线。scale 非有限
    /// 在反量化前报出。
    fn decode_quant_rank(
        &mut self,
        shard: &TensorShard,
        weight: &TensorInfo,
        desc: &TensorInfo,
        scale: &TensorInfo,
        rank: usize,
    ) -> Result<(Counts, Vec<u16>)> {
        let desc_bytes = self.read_and_record_raw(desc, rank)?;
        let quant_desc = quant::parse_description(&shard.key, &desc_bytes)?;
        match quant_desc.format {
            quant::QuantFormat::ConvrotW4A4 => {
                return Err(Error::tensor(
                    &shard.key,
                    "描述 format 为 convrot_w4a4（INT4，每字节两个 4-bit 值）但张量按 I8 [rows, cols] 给出，描述与容器不匹配，拒绝处理".to_owned(),
                )
                .with_key(shard.key.clone()));
            }
            quant::QuantFormat::W6A8Int8 => {
                return Err(Error::tensor(
                    &shard.key,
                    "w6a8_int8 仅登记（catalog/v100.json），解包管线未建，拒绝产出数值".to_owned(),
                )
                .with_key(shard.key.clone()));
            }
            quant::QuantFormat::Int8Tensorwise => {}
        }
        let scale_bytes = self.read_and_record_raw(scale, rank)?;
        let scale_f32: Vec<f32> = scale_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let (rows, cols) = match weight.shape.as_slice() {
            [rows, cols] => (*rows, *cols),
            shape => {
                return Err(Error::shape(format!(
                    "{} 量化权重形状应为 2 维 [rows, cols]，实际 {shape:?}",
                    shard.key
                ))
                .with_key(shard.key.clone()));
            }
        };
        if quant_desc.convrot {
            // ConvRot 真实还原（组对齐读 + Hadamard + scale + FP16）。
            let weight_file_offset = self.data_offset + weight.data_range.start;
            let segment = crate::weights::convrot::decode_rank_segment(
                &shard.key,
                &mut self.file,
                weight_file_offset,
                rows,
                cols,
                &scale_f32,
                crate::weights::convrot::Container::Int8,
                &shard.ops[rank],
                0,
            )?;
            for read_range in &segment.reads {
                self.record_read(rank, &shard.key, read_range.clone());
            }
            return Ok((
                Counts {
                    non_finite: segment.non_finite,
                    overflow: segment.overflow,
                },
                segment.data,
            ));
        }
        let group_size = quant_desc.group_size;
        if group_size == 0 || cols % group_size != 0 {
            return Err(Error::tensor(
                &shard.key,
                format!("列数 {cols} 不能被组宽 {group_size} 整除"),
            )
            .with_key(shard.key.clone()));
        }
        let groups = cols / group_size;
        let scale_per = scale_f32.len().checked_div(rows).ok_or_else(|| {
            Error::tensor(
                &shard.key,
                format!("scale（{} 个）不是行数 {rows} 的整数倍", scale_f32.len()),
            )
            .with_key(shard.key.clone())
        })?;
        if scale_per != 1 && scale_per != groups {
            return Err(Error::tensor(
                &shard.key,
                format!(
                    "scale 每行 {scale_per} 个，应为 1（整行）或 {groups}（每 {group_size} 元素组）"
                ),
            )
            .with_key(shard.key.clone()));
        }
        // 逐 op 读 i8 段（进暂存缓冲，容量 ≥ 整张量 i8 字节），逐元素反量化。
        let weight_file_offset = self.data_offset + weight.data_range.start;
        let mut out = Vec::with_capacity(shard.per_rank_elements);
        let mut counts = Counts::default();
        for op in &shard.ops[rank] {
            if op.src.is_empty() {
                continue;
            }
            let bytes = op.len();
            let at = weight_file_offset + op.src.start;
            self.read_into_staging_bytes(&shard.key, rank, at, bytes)?;
            let weight_i8: &[i8] =
                unsafe { std::slice::from_raw_parts(self.staging.as_ptr() as *const i8, bytes) };
            for (i, &q) in weight_i8.iter().enumerate() {
                let element = op.src.start + i;
                let (row, col) = (element / cols, element % cols);
                let s =
                    scale_f32[row * scale_per + if scale_per == 1 { 0 } else { col / group_size }];
                if !s.is_finite() {
                    return Err(Error::tensor(
                        &shard.key,
                        format!(
                            "scale 第 {row} 行第 {} 组非有限（{s}），拒绝产出数值",
                            if scale_per == 1 { 0 } else { col / group_size }
                        ),
                    )
                    .with_key(shard.key.clone()));
                }
                let x = q as f32 * s;
                let bits = f32_to_f16_bits(x);
                if x.is_finite() {
                    if is_f16_non_finite(bits) {
                        counts.overflow += 1;
                    }
                } else {
                    counts.non_finite += 1;
                }
                out.push(bits);
            }
        }
        Ok((counts, out))
    }

    /// 融合只读本 rank ops 覆盖的行段：op 必须落在行边界；
    /// 每个独立投影 part 只读本 rank 需要的连续行 run（seek+read 进暂存
    /// 缓冲，就地解码为 FP16），再按逻辑行 → 本卡 dst 行散布。
    ///
    /// 读区间按 part 行 run 记录（每 run 一段，不重叠、升序）。
    fn load_fused_rank(
        &mut self,
        shard: &TensorShard,
        logical: &TensorInfo,
        parts: &[TensorInfo],
        rank: usize,
        buffer: &mut [u16],
    ) -> Result<Counts> {
        let Some(cols) = parts.first().map(|p| p.shape[1]) else {
            return Err(Error::spec(format!("{}: 融合分段为空", shard.key)));
        };
        for op in &shard.ops[rank] {
            if op.src.start % cols != 0 || op.src.end % cols != 0 {
                return Err(Error::spec(format!(
                    "{}: 融合分片 op [{}..{}] 未落在行边界（行宽 {cols}），禁止跨行散布",
                    shard.key, op.src.start, op.src.end
                )));
            }
        }
        let total_rows = logical.shape[0];
        let mut dst_row = vec![0usize; total_rows];
        let mut needed = vec![false; total_rows];
        for op in &shard.ops[rank] {
            // 行对齐 op：逻辑行 L → 本卡 dst 行 = dst 段首 + 段内偏移。
            let src_first = op.src.start / cols;
            let dst_first = op.dst.start / cols;
            for (i, logical_row) in (src_first..op.src.end / cols).enumerate() {
                dst_row[logical_row] = dst_first + i;
                needed[logical_row] = true;
            }
        }
        let mut counts = Counts::default();
        let mut part_base = 0usize;
        let path_text = self.path.display().to_string();
        for part in parts {
            let part_rows = part.shape[0];
            let part_row_bytes = cols * part.dtype.size_in_bytes();
            let mut run_start = 0usize;
            let mut in_run = false;
            for row in 0..=part_rows {
                let active = row < part_rows && needed[part_base + row];
                if active && !in_run {
                    run_start = row;
                    in_run = true;
                    continue;
                }
                if !active && in_run {
                    // 读 run [run_start, row) 进暂存并就地解码为 FP16。
                    let run_rows = row - run_start;
                    let bytes = run_rows * part_row_bytes;
                    let at = self.data_offset + part.data_range.start + run_start * part_row_bytes;
                    self.read_into_staging_bytes(&shard.key, rank, at, bytes)?;
                    let decoded = decode_region(
                        &mut self.staging[..bytes],
                        part.dtype,
                        run_rows * cols,
                        &part.name,
                        &path_text,
                    )?;
                    counts.non_finite += decoded.non_finite;
                    counts.overflow += decoded.overflow;
                    for rr in 0..run_rows {
                        let logical_row = part_base + run_start + rr;
                        let dst = dst_row[logical_row];
                        let row_bits = &self.staging[rr * cols * 2..(rr + 1) * cols * 2];
                        for c in 0..cols {
                            buffer[dst * cols + c] =
                                u16::from_le_bytes([row_bits[2 * c], row_bits[2 * c + 1]]);
                        }
                    }
                    in_run = false;
                }
            }
            part_base += part_rows;
        }
        Ok(counts)
    }

    /// 读一段（绝对文件偏移 `at`、`bytes` 字节）进暂存缓冲：先核对文件
    /// 实际字节数（禁止截断），再 seek+read，最后记录 rank 读区间。
    fn read_into_staging_bytes(
        &mut self,
        key: &str,
        rank: usize,
        at: usize,
        bytes: usize,
    ) -> Result<()> {
        let path_text = self.path.display().to_string();
        let file_size = self
            .file
            .metadata()
            .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?
            .len()
            .try_into()
            .map_err(|_| Error::io("文件大小超出地址空间").with_path(path_text.clone()))?;
        if at.checked_add(bytes) > Some(file_size) {
            return Err(Error::io(format!(
                "登记 {bytes} 字节数据（文件偏移 {at}..{}），文件实际只有 {file_size} 字节，禁止截断",
                at + bytes
            ))
            .with_key(key.to_owned())
            .with_path(path_text));
        }
        if bytes > self.staging.len() {
            self.staging.resize(bytes, 0);
            self.expansions += 1;
        }
        self.file
            .seek(SeekFrom::Start(at as u64))
            .map_err(|error| {
                Error::io(error.to_string())
                    .with_key(key.to_owned())
                    .with_path(path_text.clone())
            })?;
        self.file
            .read_exact(&mut self.staging[..bytes])
            .map_err(|error| {
                Error::io(format!("数据区读取失败: {error}"))
                    .with_key(key.to_owned())
                    .with_path(path_text)
            })?;
        self.record_read(rank, key, at..at + bytes);
        Ok(())
    }

    /// 读一个完整张量数据区（量化描述/scale 用，先核对字节数），并
    /// 记录 rank 读区间（每 rank 各读一次）。
    fn read_and_record_raw(&mut self, info: &TensorInfo, rank: usize) -> Result<Vec<u8>> {
        let bytes = self.read_tensor_raw(info)?;
        let at = self.data_offset + info.data_range.start;
        self.record_read(rank, &info.name, at..at + info.byte_count());
        Ok(bytes)
    }

    /// 读一个张量数据区（先核对字节数），返回独立缓冲（量化描述/scale 用）。
    fn read_tensor_raw(&mut self, info: &TensorInfo) -> Result<Vec<u8>> {
        let path_text = self.path.display().to_string();
        let bytes = info.byte_count();
        let start = self.data_offset + info.data_range.start;
        let end = start + bytes;
        let file_size = self.file.metadata().map_err(|error| {
            Error::io(error.to_string())
                .with_path(path_text.clone())
                .with_key(info.name.clone())
        })?;
        let file_size = file_size
            .len()
            .try_into()
            .map_err(|_| Error::io("文件大小超出地址空间").with_path(path_text.clone()))?;
        if end > file_size {
            return Err(Error::io(format!(
                "登记 {bytes} 字节数据（文件偏移 {start}..{end}），文件实际只有 {file_size} 字节，禁止截断"
            ))
            .with_key(&info.name)
            .with_path(path_text));
        }
        let mut buf = vec![0u8; bytes];
        self.file
            .seek(SeekFrom::Start(start as u64))
            .map_err(|error| {
                Error::io(error.to_string())
                    .with_key(&info.name)
                    .with_path(path_text.clone())
            })?;
        self.file.read_exact(&mut buf).map_err(|error| {
            Error::io(format!("数据区读取失败: {error}"))
                .with_key(&info.name)
                .with_path(path_text)
        })?;
        Ok(buf)
    }
}

/// 单张量解码（不依赖分片计划）。
///
/// 区间读数据区、与登记字节数核对，解码为 FP16 位模式（行主序，形状
/// `tensor.shape`）。返回解码统计：本函数不拒绝非有限/上溢（由调用方
/// 判定），只在 I/O 失败、截断或源精度不是 F32/F16/BF16 时报错。
///
/// 单位：`data` 为元素数；每元素 2 字节。每次调用打开一次文件。
pub fn decode_tensor(index: &Index, tensor: &TensorInfo) -> Result<TensorF16> {
    let path = index.path();
    let path_text = path.display().to_string();
    let mut file = File::open(path)
        .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?;
    let elements = tensor.element_count();
    let bytes = tensor.byte_count();
    let start = index.data_offset() + tensor.data_range.start;
    let end = start + bytes;
    let file_size = file
        .metadata()
        .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?
        .len()
        .try_into()
        .map_err(|_| Error::io("文件大小超出地址空间").with_path(path_text.clone()))?;
    if end > file_size {
        return Err(Error::io(format!(
            "登记 {bytes} 字节数据（文件偏移 {start}..{end}），文件实际只有 {file_size} 字节，禁止截断"
        ))
        .with_key(&tensor.name)
        .with_path(path_text));
    }
    let mut staging = vec![0u8; bytes];
    file.seek(SeekFrom::Start(start as u64)).map_err(|error| {
        Error::io(error.to_string())
            .with_key(&tensor.name)
            .with_path(path_text.clone())
    })?;
    file.read_exact(&mut staging).map_err(|error| {
        Error::io(format!("数据区读取失败: {error}"))
            .with_key(&tensor.name)
            .with_path(path_text.clone())
    })?;
    let counts = decode_region(
        &mut staging,
        tensor.dtype,
        elements,
        &tensor.name,
        &path_text,
    )?;
    let mut data = Vec::with_capacity(elements);
    for i in 0..elements {
        data.push(u16::from_le_bytes([staging[2 * i], staging[2 * i + 1]]));
    }
    Ok(TensorF16 {
        key: tensor.name.clone(),
        shape: tensor.shape.clone(),
        data,
        non_finite: counts.non_finite,
        overflow: counts.overflow,
    })
}

/// 把暂存缓冲里的源精度就地解码为 FP16，结果写入前 `elements × 2` 字节。
/// F16 源原样保留（只扫非有限）。
///
/// 错误条件：源精度不是 F32/F16/BF16（Tensor，带张量名）。
fn decode_region(
    staging: &mut [u8],
    dtype: DType,
    elements: usize,
    key: &str,
    path: &str,
) -> Result<Counts> {
    let mut counts = Counts::default();
    match dtype {
        DType::F32 => {
            for i in 0..elements {
                let source = u32::from_le_bytes([
                    staging[4 * i],
                    staging[4 * i + 1],
                    staging[4 * i + 2],
                    staging[4 * i + 3],
                ]);
                let x = f32::from_bits(source);
                let bits = f32_to_f16_bits(x);
                if x.is_finite() {
                    if is_f16_non_finite(bits) {
                        counts.overflow += 1;
                    }
                } else {
                    counts.non_finite += 1;
                }
                staging[2 * i] = (bits & 0xFF) as u8;
                staging[2 * i + 1] = (bits >> 8) as u8;
            }
        }
        DType::BF16 => {
            for i in 0..elements {
                let half = u16::from_le_bytes([staging[2 * i], staging[2 * i + 1]]);
                let x = f32::from_bits(u32::from(half) << 16);
                let bits = f32_to_f16_bits(x);
                if x.is_finite() {
                    if is_f16_non_finite(bits) {
                        counts.overflow += 1;
                    }
                } else {
                    counts.non_finite += 1;
                }
                staging[2 * i] = (bits & 0xFF) as u8;
                staging[2 * i + 1] = (bits >> 8) as u8;
            }
        }
        DType::F16 => {
            // 已是目标精度：只扫非有限，不改数据。
            for i in 0..elements {
                let bits = u16::from_le_bytes([staging[2 * i], staging[2 * i + 1]]);
                if is_f16_non_finite(bits) {
                    counts.non_finite += 1;
                }
            }
        }
        other => {
            return Err(
                Error::tensor(key, format!("源精度 {:?} 不支持，仅 F32/F16/BF16", other))
                    .with_path(path.to_owned()),
            );
        }
    }
    Ok(counts)
}

/// 解码任务（decode_shard 从 ShardSource 克隆出的拥有型描述，
/// 避免跨可变解码调用持有 `self.sources` 的不可变借用）。
enum Work {
    Direct(TensorInfo),
    Quant(TensorInfo, TensorInfo, TensorInfo),
    Fused(TensorInfo, Vec<TensorInfo>),
}

/// 单 rank 设备侧权重缓冲，顺序与 ShardPlan::shards 一致。
///
/// 形状/布局：每个 `DeviceBuf` 为连续 FP16 位模式，行主序，形状
/// `TensorShard::per_rank_shape`；16 字节对齐（`vram_alloc` 走 cudaMalloc，
/// 任务核对 ≥256B 对齐；对齐保证本身留实物核对，shard 字节数本身
/// 16B 对齐）。单位：字节。
/// 所有权：独占设备分配（每个 `DeviceBuf` 于 Drop 释放，先于会话销毁）；
/// `buffer`/`buffer_bytes` 为非拥有视图。
#[cfg(feature = "sm70")]
pub struct DeviceRankWeights {
    pub buffers: Vec<(String, DeviceBuf)>,
}

#[cfg(feature = "sm70")]
impl DeviceRankWeights {
    /// 按 key 取设备缓冲（16 字节对齐；字节数 == TensorShard::per_rank_bytes）。
    pub fn buffer(&self, key: &str) -> Option<&DeviceBuf> {
        self.buffers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, buffer)| buffer)
    }

    /// 按 key 的字节长度（== per_rank_bytes）。
    pub fn buffer_bytes(&self, key: &str) -> Option<usize> {
        self.buffer(key).map(|buffer| buffer.len())
    }

    /// 全部缓冲字节之和（== plan.per_rank_weight_bytes）。
    pub fn total_bytes(&self) -> usize {
        self.buffers.iter().map(|(_, buffer)| buffer.len()).sum()
    }
}

/// 一块锁页（pinned）主机缓冲（sm70 内部）。
///
/// 形状/布局：连续 `len` 字节。单位：字节。
/// 所有权：独占一次 `onecat_pinned_alloc` 分配，Drop 时 `onecat_pinned_free`
/// （调用方在流同步后才释放，保证无在途 h2d 引用）。
/// 错误条件：库返回非 OK。
#[cfg(feature = "sm70")]
pub(crate) struct PinnedBuf {
    ptr: *mut c_void,
    len: usize,
}

// 唯一所有权随线程移动；CPU 可写锁页内存不绑定 CUDA 设备上下文。
#[cfg(feature = "sm70")]
unsafe impl Send for PinnedBuf {}

#[cfg(feature = "sm70")]
impl PinnedBuf {
    /// 分配 `bytes` 字节锁页缓冲。
    ///
    /// `planned` 是 plan 的每卡总字节，失败时一并写入错误
    /// 分配失败报告本次申请量与规划值）。
    pub(crate) fn alloc(bytes: usize, planned: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { c::onecat_pinned_alloc(&mut ptr, bytes) };
        if !status.is_ok() {
            return Err(status_error(
                status,
                &format!("锁页缓冲分配失败（本次申请 {bytes} 字节，规划每卡合计 {planned} 字节）"),
            ));
        }
        Ok(Self { ptr, len: bytes })
    }

    pub(crate) fn as_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }

    pub(crate) fn as_ref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

#[cfg(feature = "sm70")]
impl Drop for PinnedBuf {
    /// 释放锁页缓冲；零长分配不释放。
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { c::onecat_pinned_free(self.ptr) };
        }
    }
}

#[cfg(feature = "sm70")]
impl Loader {
    // 仅接受组对齐的 I8 ConvRot。按 dst 顺序打包本卡源区间，每组附一个已校验的 scale。
    fn pack_convrot(
        &mut self,
        position: usize,
        shard: &TensorShard,
        rank: usize,
        dst: &mut [u8],
    ) -> Result<bool> {
        if !matches!(self.sources[position], ShardSource::Quant { .. })
            || shard.ops[rank]
                .iter()
                .any(|op| op.src.start % 256 != 0 || op.dst.start % 256 != 0 || op.len() % 256 != 0)
        {
            return Ok(false);
        }
        let Work::Quant(weight, desc, scale) = self.work_at(position, shard)? else {
            return Ok(false);
        };
        let format = quant::parse_description(&shard.key, &self.read_and_record_raw(&desc, rank)?)?;
        if format.format != quant::QuantFormat::Int8Tensorwise || !format.convrot {
            return Ok(false);
        }
        let [rows, cols] = weight.shape[..] else {
            return Err(Error::shape("ConvRot 需要二维权重"));
        };
        let scales: Vec<f32> = self
            .read_and_record_raw(&scale, rank)?
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let per =
            super::convrot::check_shape(&shard.key, rows, cols, &scales, weight.element_count())?;
        let len = shard.per_rank_elements;
        if len % 256 != 0 || len / 256 > i32::MAX as usize || dst.len() < len / 256 * 260 {
            return Err(Error::shape("ConvRot 分片容量非法"));
        }
        let (data, packed) = dst.split_at_mut(len);
        for op in &shard.ops[rank] {
            let at = self.data_offset + weight.data_range.start + op.src.start;
            self.file
                .seek(SeekFrom::Start(at as u64))
                .and_then(|_| self.file.read_exact(&mut data[op.dst.clone()]))
                .map_err(|e| Error::io(e.to_string()).with_key(shard.key.clone()))?;
            self.record_read(rank, &shard.key, at..at + op.len());
            for i in (0..op.len()).step_by(256) {
                let src = op.src.start + i;
                let j = (op.dst.start + i) / 256 * 4;
                let s = scales[if per == 1 { src / cols } else { src / 256 }];
                packed[j..j + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
        Ok(true)
    }

    /// 设备上传（仅本 rank）：锁页双缓冲（容量 = staging_capacity()，
    /// 事件完成后才复用同一块）+ 按 ShardPlan 逐张量 h2d 上传本卡切片，
    /// 产出每 key 的 DeviceBuf（16B 对齐、字节数 == per_rank_bytes、账目可核对）。
    ///
    /// 形状/布局：每 key 连续 FP16 位模式，行主序，形状 = TensorShard::per_rank_shape。
    /// 单位：字节。
    /// 所有权：返回的 DeviceRankWeights 独占设备分配；pinned 缓冲由本方法持有并释放。
    /// 错误条件：分配失败（错误带本次申请量与规划值 plan.per_rank_weight_bytes、
    /// 本张量 per_rank_bytes，并释放本次已分配资源）；plan 与构造时不一致；I/O 失败。
    ///
    /// rank：取会话的可见设备序号（进程内可见顺序映射逻辑 rank 0..3，见
    /// TP4 规则；CUDA_VISIBLE_DEVICES 由调用方设置，本方法不检查/不
    /// 调度显卡）。
    /// 锁页复用协议：每块配一个 Fence，在该块每次 h2d 后于 copy 流上
    /// 重新 record；再次写入某块前等待其 Fence 完成——CPU 等待事件
    /// （纯 stream wait 不保护主机侧写入）。
    /// 成功路径：返回前同步 copy 流（全部 h2d 完成）再释放锁页缓冲；
    /// 此后调用方可在任意流读取设备缓冲。
    /// 失败路径：局部量按声明逆序释放（先本张量前的设备缓冲，再锁页
    /// 缓冲），不泄漏。
    pub fn load_rank_to_device(
        &mut self,
        plan: &ShardPlan,
        session: OnecatSession,
        stream: OnecatStream,
    ) -> Result<DeviceRankWeights> {
        self.load_configured(plan, session, stream, None, None)
    }

    pub(crate) fn load_configured(
        &mut self,
        plan: &ShardPlan,
        session: OnecatSession,
        stream: OnecatStream,
        mount: Option<&crate::lora::gpu::Mount>,
        mut pack: Option<super::stream_pack::Pack>,
    ) -> Result<DeviceRankWeights> {
        if plan.shards.len() != self.sources.len() {
            return Err(Error::other(
                "load_rank_to_device 收到的 plan 与构造时不一致",
            ));
        }
        let rank = unsafe { c::onecat_session_device_id(session) };
        if rank < 0 || (rank as usize) >= plan.ranks {
            return Err(Error::spec(format!(
                "会话可见设备序号 {rank} 不在逻辑 rank 范围 0..{} 内",
                plan.ranks
            ))
            .with_rank(rank as usize));
        }
        let rank = rank as usize;

        let capacity = self.staging_capacity();
        let planned = plan.per_rank_weight_bytes;
        // 锁页双缓冲：两块 staging_capacity，逐张量交替使用。
        let mut pinned = [
            PinnedBuf::alloc(capacity, planned)?,
            PinnedBuf::alloc(capacity, planned)?,
        ];
        // 每块一个 Fence：该块每次 h2d 完成后在 copy 流重新打点。
        let fences = [Fence::new(session)?, Fence::new(session)?];
        let mut recorded = [false; 2];
        let mut buffers: Vec<(String, DeviceBuf)> = Vec::with_capacity(plan.shards.len());
        let hit = pack.as_ref().is_some_and(|p| p.reading());
        let mut fusion = mount.filter(|_| !hit).map(|m| m.open()).transpose()?;
        let mut seen = std::collections::HashSet::new();

        for (position, shard) in plan.shards.iter().enumerate() {
            if matches!(self.sources[position], ShardSource::Aux) {
                // 量化辅助张量随对应权重在主机侧读取校验，不上传设备。
                continue;
            }
            if shard.per_rank_bytes > capacity {
                return Err(Error::shape(format!(
                    "每卡字节数 {} 字节超出锁页容量 {} 字节（16B 对齐，plan 与构造时容量不一致）",
                    shard.per_rank_bytes, capacity
                ))
                .with_key(shard.key.clone())
                .with_rank(rank));
            }
            let block = position % 2;
            // 再次写入本块前：等其上次 h2d 完成（事件完成后复用；
            // CPU 等待事件，纯 stream wait 不保护主机侧写入）。
            if recorded[block] {
                fences[block].sync()?;
            }
            let buf = match DeviceBuf::alloc(session, shard.per_rank_bytes) {
                Ok(buf) => buf,
                Err(error) => {
                    return Err(Error::device(format!(
                        "显存分配失败：本次申请 {} 字节，规划每卡合计 {} 字节；{error}",
                        shard.per_rank_bytes, planned
                    ))
                    .with_key(shard.key.clone())
                    .with_rank(rank));
                }
            };
            let dst = &mut pinned[block].as_mut()[..shard.per_rank_bytes];
            if let Some(p) = pack.as_mut().filter(|p| p.reading()) {
                p.read(dst)?;
                copy_h2d(&buf.view(), dst, stream)?;
                fences[block].record(stream)?;
                recorded[block] = true;
                buffers.push((shard.key.clone(), buf));
                continue;
            }
            if self.pack_convrot(position, shard, rank, dst)? {
                let groups = shard.per_rank_elements / 256;
                let scratch = DeviceBuf::alloc(session, groups * 260 + 4).map_err(|e| {
                    Error::device(format!(
                        "ConvRot 临时申请 {} 字节，常驻规划 {planned}：{e}",
                        groups * 260 + 4
                    ))
                })?;
                let status = unsafe {
                    c::onecat_convrot_i8(
                        session,
                        stream,
                        buf.view().as_mut_ptr(),
                        scratch.view().as_mut_ptr(),
                        dst.as_ptr(),
                        groups as i32,
                    )
                };
                if !status.is_ok() {
                    return Err(status_error(status, "ConvRot 还原失败或 FP16 溢出")
                        .with_key(shard.key.clone())
                        .with_rank(rank));
                }
            } else {
                let decoded = self.rank_buffer(position, shard, rank)?;
                for (pair, bits) in dst.chunks_exact_mut(2).zip(decoded) {
                    pair.copy_from_slice(&bits.to_le_bytes());
                }
                copy_h2d(
                    &buf.view(),
                    &pinned[block].as_ref()[..shard.per_rank_bytes],
                    stream,
                )?;
                fences[block].record(stream)?;
                recorded[block] = true;
            }
            let target = shard
                .key
                .strip_prefix(&plan.spec.prefix)
                .and_then(|k| k.strip_suffix(".weight"))
                .and_then(crate::lora::parse::Target::from_name);
            if let Some(t) = target {
                if let (Some(m), Some(reader)) = (mount, &mut fusion) {
                    if !seen.insert(t) {
                        return Err(Error::spec("重复 LoRA 投影"));
                    }
                    m.fuse(reader, rank, &t, &buf, session, stream)
                        .map_err(|e| e.with_key(shard.key.clone()))?;
                }
            }
            if let Some(p) = pack.as_mut() {
                // 同一 copy 流回读最终融合结果，不缓存中间量化表示。
                let bytes = &mut pinned[block].as_mut()[..shard.per_rank_bytes];
                crate::runtime::memory::copy_d2h(bytes, &buf.view(), stream)?;
                fences[block].record(stream)?;
                fences[block].sync()?;
                recorded[block] = false;
                p.write(bytes)?;
            }
            buffers.push((shard.key.clone(), buf));
        }

        // 成功路径：返回前同步 copy 流（全部 h2d 完成），锁页缓冲随后
        // 随局部量释放（声明逆序：先设备缓冲，再锁页缓冲）。
        let status = unsafe { c::onecat_stream_sync(stream) };
        if !status.is_ok() {
            return Err(status_error(
                status,
                &format!("copy 流同步失败（已上传 {} 个张量）", buffers.len()),
            )
            .with_rank(rank));
        }
        if mount.is_some() && !hit {
            if seen.len() != crate::lora::parse::all_targets().len() {
                return Err(Error::spec(format!(
                    "底模只匹配 {} 个 LoRA 投影",
                    seen.len()
                )));
            }
            eprintln!(
                "Turbo rank {rank} 已融合 {} 个投影（含 refiner）",
                seen.len()
            );
        }
        if let Some(p) = pack {
            p.finish()?;
        }
        Ok(DeviceRankWeights { buffers })
    }
}

#[cfg(all(test, feature = "sm70"))]
#[test]
#[ignore = "显式指定可见卡，逐位核对 ConvRot GPU 装载"]
fn convrot_gpu_exact_and_overflow() {
    assert!(!std::env::var("CUDA_VISIBLE_DEVICES").unwrap().is_empty());
    let ctx = crate::runtime::device::RankContext::new(0, 0).unwrap();
    let q: Vec<i8> = (0..1024).map(|i| ((i * 71 + i / 5) % 256) as i8).collect();
    let scale = [0.03125f32, 0.0013, 0.00000002, 1.75];
    let expected = super::convrot::restore_int8("test", &q, &scale, 2, 512, 0).unwrap();
    let mut src: Vec<_> = q.iter().map(|x| *x as u8).collect();
    src.extend(scale.iter().flat_map(|x| x.to_le_bytes()));
    let w = DeviceBuf::alloc(ctx.session(), 2048).unwrap();
    let scratch = DeviceBuf::alloc(ctx.session(), src.len() + 4).unwrap();
    let run = |src: &[u8]| unsafe {
        c::onecat_convrot_i8(
            ctx.session(),
            ctx.copy_stream(),
            w.as_mut_ptr(),
            scratch.as_mut_ptr(),
            src.as_ptr(),
            4,
        )
    };
    assert!(run(&src).is_ok());
    let mut data = vec![0; 2048];
    crate::runtime::memory::copy_d2h(&mut data, &w.view(), ctx.copy_stream()).unwrap();
    ctx.sync().unwrap();
    assert_eq!(
        data,
        expected
            .data
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    src[1024..1028].copy_from_slice(&1e12f32.to_le_bytes());
    assert!(!run(&src).is_ok());
}
