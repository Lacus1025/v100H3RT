//! GEMM 算法表与 AdaLN 批量计划。
//!
//! cuBLASLt 算法与工作区缓存。键含架构、库版本、M/N/K、对齐
//! 布局与精度；LRU 容量淘汰。无匹配（或查询端点未接入）时使用已知
//! 正确的 cuBLAS 回退路径。
//!
//! ** 缺口（如实标注）**：1CatRT 未暴露 cuBLASLt 查询接口
//! （已核对 `lib1cat_sm70.so` 符号表，无 `onecat_gemm_lt_*` 类符号），
//! 查询端点 `query_algorithm` 当前恒返回回退（`GemmSource::Fallback`），
//! 不编造算法或收益；真实查询接入后改为返回测量选出的算法。项目内自包含
//! 运行时（`native/onecat/ops.cu`）同样只实现 cuBLAS `cublasGemmEx` 路径，
//! 不新增/不臆造 cuBLASLt 查询端点。
//!
//! 少量时间行场景下，各主干层 AdaLN 投影按层批量提交
//! 不同，不可共享 GEMM；层组字段保留 `Vec` 供跨层分组扩展），只计算
//! 实际用到的时间行，产出紧凑表 `[rows, 3, 6, hidden]`（18 块 = 3 个
//! 模态组 × 6 块），避免把投影扩展到整条序列。终层 adaln（2 块、无
//! 模态维、布局不同）不纳入批量，由调用方单独计算。

use std::collections::{BTreeSet, HashMap, VecDeque};

use crate::config::ModelSpec;
use crate::error::{Error, Result};
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::{FP16_BYTES, I32_BYTES};
use crate::runtime::ffi::{check_dims, expect_aligned16, ranges_overlap};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// GEMM 操作数布局。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmLayout {
    /// 行主序（本项目默认：`Y = X·Wᵀ`，X/W 行主序）。
    RowMajor,
    /// 列主序（对照/回退路径用）。
    ColumnMajor,
}

/// GEMM 算法表键：架构、库版本、M/N/K、对齐、布局、精度。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmKey {
    /// 计算能力（本项目固定 70）。
    pub arch: u32,
    /// 1CatRT ABI/库版本（`onecat_abi_version`）。
    pub lib_version: u32,
    /// 输出行数。
    pub m: usize,
    /// 输出列数。
    pub n: usize,
    /// 归约维。
    pub k: usize,
    /// 数据指针字节对齐（本项目 SDPA/GEMM 快路径为 16）。
    pub alignment: usize,
    /// 操作数布局。
    pub layout: GemmLayout,
    /// 是否 FP32 累加（本项目恒真，键字段保留以区分未来对照）。
    pub accumulate_fp32: bool,
}

/// 算法选择来源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmSource {
    /// 回退：现有 `onecat_gemm_fp16` cuBLAS 路径（已知正确）。
    Fallback,
    /// 查询：cuBLASLt 算法查询端点选出。
    Query,
}

/// 一次 GEMM 的算法选择。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmChoice {
    /// 选择来源。
    pub source: GemmSource,
    /// cuBLASLt 算法句柄；`0` = 默认 cuBLAS 路径（回退恒 0）。
    pub algo_id: u64,
    /// 该算法要求的工作区字节数（回退为 0）。
    pub workspace_bytes: usize,
}

impl GemmChoice {
    /// 回退选择：现有 `onecat_gemm_fp16` cuBLAS 路径，无额外工作区。
    pub fn fallback() -> Self {
        Self {
            source: GemmSource::Fallback,
            algo_id: 0,
            workspace_bytes: 0,
        }
    }
}

/// cuBLASLt 算法查询端点。
///
/// ** 缺口**：1CatRT 未暴露 cuBLASLt 查询接口（符号表已核对）
/// 真实查询接入前恒返回回退选择；不编造算法或收益。`key` 当前不参与
/// 选择（保留签名，接入后按键查询/标定）。
pub fn query_algorithm(_key: &GemmKey) -> GemmChoice {
    GemmChoice::fallback()
}

/// GEMM 算法 LRU 表：插入/命中刷新/容量淘汰/手动淘汰最旧。
///
/// 语义：
/// - `insert`：键已存在则覆盖并刷新到最新；容量满时自动淘汰最旧；
/// - `lookup`：命中 `hits += 1` 并刷新到最新，未命中返回 `None`
///   （不变更 LRU 顺序）；
/// - `get`：只读查询，不刷新、不计命中；
/// - `evict_oldest`：手动淘汰最旧一项（表空时返回 `None`）。
pub struct AlgorithmTable {
    capacity: usize,
    map: HashMap<GemmKey, GemmChoice>,
    /// LRU 顺序：队首最旧、队尾最新。
    order: VecDeque<GemmKey>,
    hits: u64,
}

impl AlgorithmTable {
    /// 新建容量为 `capacity` 的表。
    /// 错误条件：容量为零。
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::shape("AlgorithmTable: 容量必须为正"));
        }
        Ok(Self {
            capacity,
            map: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
        })
    }

    /// 插入/覆盖并刷新到最新；容量满时自动淘汰最旧。
    pub fn insert(&mut self, key: GemmKey, choice: GemmChoice) {
        if self.map.contains_key(&key) {
            self.refresh(&key);
            self.map.insert(key, choice);
            return;
        }
        if self.map.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            }
        }
        self.map.insert(key, choice);
        self.order.push_back(key);
    }

    /// 命中：`hits += 1` 并刷新到最新；未命中返回 `None`（不变更顺序）。
    pub fn lookup(&mut self, key: &GemmKey) -> Option<&GemmChoice> {
        if self.map.contains_key(key) {
            self.refresh(key);
            self.hits += 1;
        }
        self.map.get(key)
    }

    /// 只读查询（不刷新、不计命中）。
    pub fn get(&self, key: &GemmKey) -> Option<&GemmChoice> {
        self.map.get(key)
    }

    /// 手动淘汰最旧一项；表空返回 `None`。
    pub fn evict_oldest(&mut self) -> Option<(GemmKey, GemmChoice)> {
        let oldest = self.order.pop_front()?;
        let choice = self.map.remove(&oldest)?;
        Some((oldest, choice))
    }

    /// 累计命中次数（`lookup` 命中才计）。
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// 当前条目数（≤ 容量）。
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// 容量。
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 刷新 LRU 位置（已存在前提）。
    fn refresh(&mut self, key: &GemmKey) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
    }
}

/// 一个主干层的 AdaLN 投影批。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdalnBatch {
    /// 层组（当前恒为单元素 `[layer]`：各层 adaln 权重不同，不可共享
    /// GEMM；字段保留 `Vec` 供跨层分组扩展）。
    pub layers: Vec<usize>,
    /// 实际用到的时间行（去重、升序）。
    pub rows: Vec<usize>,
    /// 紧凑表形状 `[rows, 3, 6, hidden]`（18 块 = 3 模态组 × 6 块）。
    pub out_shape: [usize; 4],
}

/// 各主干层 AdaLN 投影批量计划。
///
/// `time_rows` 去重升序；每主干层一个 batch，只记录实际用到的时间行
/// （总计算行数 = 去重行数 × 层数，不是 adaln 网格行数 × 层数）。
/// 终层 adaln（2 块、无模态维）排除在批量之外，调用方单独计算。
/// 空 `time_rows` 允许：各 batch 的 `rows` 为空（调用方跳过零行批，
/// GEMM 无工作量）。
///
/// 单位：`layers` 为层号，`rows` 为 adaln 网格行号。无错误条件
/// （`spec.layers = 0` 时返回空计划）。
pub fn plan_adaln_batches(spec: &ModelSpec, time_rows: &[usize]) -> Vec<AdalnBatch> {
    let rows: Vec<usize> = time_rows
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    (0..spec.layers)
        .map(|layer| AdalnBatch {
            layers: vec![layer],
            rows: rows.clone(),
            out_shape: [rows.len(), 3, 6, spec.hidden],
        })
        .collect()
}

/// 紧凑 AdaLN 投影主机 f32 GEMM 参考。
///
/// $$
/// \mathrm{out}[r, n] = \sum_{k} \mathrm{table}[\mathrm{rows}[r], k] \cdot
/// \mathrm{weight}[n, k] + \mathrm{bias}[n]
/// $$
///
/// 输入 f32、输出 f32（累加内部 f64，主机参考允许高精度）；
/// `table` 为 `[grid, rank]` 行主序（adaln_t_table），`weight` 为
/// `[18·hidden, rank]` 行主序（每层 adaln 投影权重），`bias` 为
/// `[18·hidden]`；只计算 `rows` 指定的行，输出 `[rows.len(), 18·hidden]`
/// 行主序（即紧凑表 `[rows, 18, hidden]`）。
/// 错误条件：`rows` 越界或输入长度不符（panic，参考函数误用）。
pub fn adaln_project_reference(
    table: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: &[usize],
    grid: usize,
    rank: usize,
    hidden: usize,
) -> Vec<f32> {
    let out_cols = 18 * hidden;
    debug_assert_eq!(
        table.len(),
        grid * rank,
        "adaln_project_reference: table 长度不符"
    );
    debug_assert_eq!(
        weight.len(),
        out_cols * rank,
        "adaln_project_reference: weight 长度不符"
    );
    debug_assert_eq!(
        bias.len(),
        out_cols,
        "adaln_project_reference: bias 长度不符"
    );
    let mut out = vec![0.0f32; rows.len() * out_cols];
    for (r, &row) in rows.iter().enumerate() {
        assert!(
            row < grid,
            "adaln_project_reference: 时间行 {row} 越界（grid={grid}）"
        );
        for n in 0..out_cols {
            let mut acc = 0.0f64;
            for kk in 0..rank {
                acc += table[row * rank + kk] as f64 * weight[n * rank + kk] as f64;
            }
            out[r * out_cols + n] = (acc + bias[n] as f64) as f32;
        }
    }
    out
}

/// 设备端 AdaLN 批量投影：只计算 `rows` 指定的时间行，写入紧凑表。
///
/// 语义与 [`adaln_project_reference`] 相同，设备内核为
/// `native/sm70/adaln_project.cu` 的 `h3rt_adaln_project_fp16`（FP16 数据
/// 路径、FP32 点积累加、单次舍入）：
/// $$\mathrm{out}[r, n] = \sum_{k=0}^{\mathrm{rank}-1}
///   \mathrm{table}[\mathrm{rows}[r], k]\,\mathrm{weight}[n, k] + \mathrm{bias}[n]$$
///
/// 形状/布局（全部行主序、设备端、FP16 除 rows 为 i32）：
/// - `table`：`[grid, rank]`（adaln 时间表）；
/// - `rows`：`[nrows]` i32（设备端实际用到的时间行，值域 `[0, grid)`）；
/// - `weight`：`[out_cols, rank]`，`out_cols = 18·hidden`（该层 adaln 投影）；
/// - `bias`：`[out_cols]`；
/// - `out`：`[nrows, out_cols]`（即紧凑表 `[nrows, 3, 6, hidden]`）。
/// 单位：元素数。所有权：`out` 写，其余只读；缓冲由调用方持有；只在
/// `stream` 上入队。`rows` 为空时零工作直接返回 `Ok`。
/// 错误条件：维度为零或 `18·hidden` 溢出；`rows` 字节数不是 4 的倍数；
/// 各视图字节数与形状不符；指针未 16 字节对齐；不同设备；`out` 与任一输入
/// 重叠；默认构建（无 GPU 后端）；内核返回非 OK。设备端 `rows` 具体取值
/// 无法在主机侧校验，调用方须保证 `0 ≤ rows[r] < grid`。
#[allow(clippy::too_many_arguments)]
pub fn adaln_project_device(
    table: &DeviceSlice,
    rows: &DeviceSlice,
    weight: &DeviceSlice,
    bias: &DeviceSlice,
    out: &DeviceSlice,
    grid: usize,
    rank: usize,
    hidden: usize,
    stream: OnecatStream,
) -> Result<()> {
    if grid == 0 || rank == 0 || hidden == 0 {
        return Err(Error::shape(format!(
            "adaln_project_device: grid/rank/hidden 必须为正（grid={grid}, rank={rank}, hidden={hidden}）"
        )));
    }
    if grid > i32::MAX as usize || rank > i32::MAX as usize {
        return Err(Error::shape(format!(
            "adaln_project_device: grid/rank 超过描述符 i32 上界（grid={grid}, rank={rank}）"
        )));
    }
    let out_cols = hidden
        .checked_mul(18)
        .filter(|v| *v <= i32::MAX as usize)
        .ok_or_else(|| {
            Error::shape(format!(
                "adaln_project_device: 18·hidden 溢出或超过 i32 上界（hidden={hidden}）"
            ))
        })?;
    if rows.len() % I32_BYTES != 0 {
        return Err(Error::shape(format!(
            "adaln_project_device: rows 字节数 {} 不是 i32 的整数倍",
            rows.len()
        )));
    }
    let nrows = rows.len() / I32_BYTES;
    if nrows > i32::MAX as usize {
        return Err(Error::shape(format!(
            "adaln_project_device: 行数 {nrows} 超过描述符 i32 上界"
        )));
    }
    let table_bytes = check_dims("table", &[grid, rank], FP16_BYTES)?;
    let weight_bytes = check_dims("weight", &[out_cols, rank], FP16_BYTES)?;
    let bias_bytes = check_dims("bias", &[out_cols], FP16_BYTES)?;
    let out_bytes = check_dims("out", &[nrows.max(1), out_cols], FP16_BYTES)?;
    let out_bytes = if nrows == 0 { 0 } else { out_bytes };
    for (name, view, expected) in [
        ("table", table, table_bytes),
        ("weight", weight, weight_bytes),
        ("bias", bias, bias_bytes),
        ("out", out, out_bytes),
    ] {
        if view.len() != expected {
            return Err(Error::shape(format!(
                "adaln_project_device: {name} 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )));
        }
    }
    if nrows == 0 {
        return Ok(());
    }
    for (name, view) in [
        ("table", table),
        ("rows", rows),
        ("weight", weight),
        ("bias", bias),
        ("out", out),
    ] {
        expect_aligned16(name, view.as_ptr())?;
    }
    same_device(&[*table, *rows, *weight, *bias, *out])?;
    for (name, view) in [
        ("table", table),
        ("rows", rows),
        ("weight", weight),
        ("bias", bias),
    ] {
        if ranges_overlap(out.as_ptr(), out.len(), view.as_ptr(), view.len()) {
            return Err(Error::shape(format!(
                "adaln_project_device: out 与 {name} 重叠（内核同时读输入写输出）"
            )));
        }
    }

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtStatus;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = abi::H3rtAdalnProjectDesc {
            table: table.as_ptr(),
            rows: rows.as_ptr() as *const i32,
            weight: weight.as_ptr(),
            bias: bias.as_ptr(),
            out: out.as_mut_ptr(),
            grid: grid as i32,
            rank: rank as i32,
            hidden: hidden as i32,
            nrows: nrows as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_adaln_project_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "adaln_project_device"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            table, rows, weight, bias, out, grid, rank, hidden, nrows, out_cols, stream,
        );
        Err(backend_missing("adaln_project_device"))
    }
}

#[cfg(feature = "sm70")]
mod abi {
    //! 本地 ABI（设计决策 D7）：设备端 AdaLN 投影描述符；字段序与
    //! `native/include/h3rt.h` 的 `h3rt_adaln_project_desc` 严格同步。

    use crate::runtime::ffi::bindings::H3rtStatus;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtAdalnProjectDesc {
        pub table: *const c_void,
        pub rows: *const i32,
        pub weight: *const c_void,
        pub bias: *const c_void,
        pub out: *mut c_void,
        pub grid: i32,
        pub rank: i32,
        pub hidden: i32,
        pub nrows: i32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_adaln_project_fp16(desc: *const H3rtAdalnProjectDesc) -> H3rtStatus;
    }

    #[cfg(test)]
    mod tests {
        //! 偏移固定值（clang 对 h3rt.h 求 offsetof，见 tests/abi.rs 的说明）；
        //! 只读布局、不引用 extern 符号。
        use super::*;

        #[test]
        #[cfg(target_pointer_width = "64")]
        fn adaln_project_desc_layout() {
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, table), 0);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, rows), 8);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, weight), 16);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, bias), 24);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, out), 32);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, grid), 40);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, rank), 44);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, hidden), 48);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, nrows), 52);
            assert_eq!(std::mem::offset_of!(H3rtAdalnProjectDesc, stream), 56);
            assert_eq!(std::mem::size_of::<H3rtAdalnProjectDesc>(), 64);
        }
    }
}
