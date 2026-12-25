//! Turbo LoRA 真实执行挂载：低秩双 GEMM、分片融合
//! 四卡代次切换与回滚。
//!
//! 低秩双 GEMM（$Y \mathrel{+}= g\,(X A^\top) B^\top$）挂载在真实执行函数
//! 上（`onecat_gemm_fp16`，FP16 输入、FP32 累加）：
//! - 上行：$U = X A^\top$（`ops::linear::linear`，$\alpha=1,\beta=0$）；
//! - 下行：$Y \mathrel{+}= g\,U B^\top$（同内核 $\alpha=g,\beta=1$ 的
//!   累加 epilogue，一次写回）。
//! 融合路径（加载期一次性 $W' = W + g\,BA$，见 [crate::lora::fuse]）与
//! 双 GEMM 路径数值等价（FP16 舍入误差界内，tests/lora.rs 对照）：
//! 加载期用融合（无运行时开销），运行期热切换用双 GEMM（不动基模权重，
//! 卸载 = 停挂载，禁止 FP16 反复加减漂移）。
//!
//! 每卡双 GEMM 权重切片（TP4，与 fuse 分片规则一致）：
//! - 分段行分片目标（qkv_proj/fc1）：$B$ 取本卡行段（段内 1/4 行），
//!   $A$ 整卡复制；
//! - 列分片目标（out_proj/fc2）：$A$ 取本卡列段（1/4 列），$B$ 整卡复制。
//!
//! 代次切换（[switch_generation]）编排 parse 装载 → 分片融合 →
//! [GenerationCache] 预检/登记/提交：四卡到齐提交；任一 rank 失败
//! `abort(failed_rank)` 回滚（丢弃部分结果，最后可用代次继续服务）；
//! 适配器/强度变化提交时 refiner 输出缓存代次 +1，提示词编码代次不变；
//! 切回已驻留代次走缓存命中（不重算融合）。
//!
//! 数值：FP16 数据面、FP32 累加（内部数值处理）；融合/切片转换前检查
//! 有限与 FP16 范围，禁止静默饱和。默认构建：主机侧（装载、融合、切片、
//! 代次编排）可用，设备双 GEMM 仅参数校验并返回「无 GPU 后端」。

use crate::error::{Error, Result};
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::bindings::OnecatGemmFp16Desc;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::status_error;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;
use crate::weights::load::f32_to_f16_bits;

use super::Scaling;
use super::cache::{Commit, GenerationCache};
use super::fuse::{RANKS, ShardSpec, fuse_rank};
use super::parse::{AdapterMeta, Target, all_targets};

/// 受检 f32 → FP16 位模式（LoRA 矩阵与基模切片共用）。
fn f16_checked(name: &str, value: f32) -> Result<u16> {
    if !value.is_finite() {
        return Err(Error::tensor(
            name,
            format!("LoRA 值 {value} 非有限，拒绝转换 FP16"),
        ));
    }
    if value.abs() > 65504.0 {
        return Err(Error::tensor(
            name,
            format!("LoRA 值 {value} 超出 FP16 范围，拒绝静默饱和"),
        ));
    }
    Ok(f32_to_f16_bits(value))
}

/// 从磁盘装载一个 Turbo 的全部目标矩阵（f32，行主序；顺序 = `all_targets()`）。
///
/// 复用 [crate::lora::parse::Reader]（F32/F16/BF16，非有限拒绝）。
/// 错误条件：键缺失/形状不符（meta 阶段已核对）；数据区截断；非有限。
pub fn load_turbo(
    index: &crate::weights::header::Index,
    meta: &AdapterMeta,
) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
    use crate::lora::parse::Reader;
    let mut reader = Reader::new(index)?;
    all_targets()
        .iter()
        .map(|target| reader.load_matrices(meta, target))
        .collect()
}

/// 一个目标的本卡双 GEMM 权重切片（FP16 位模式）。
///
/// 行分片目标：`b` 为本卡行段 `[局部行, r]`（qkv 三段各 1/4 行、fc1 两段
/// 各 1/4 行，段序与融合布局一致），`a` 整卡 `[r, K]`；
/// 列分片目标：`a` 为本卡列段 `[r, K/4]`，`b` 整卡 `[N, r]`。
#[derive(Clone, Debug)]
pub struct DualGemmSlice {
    pub a: Vec<u16>,
    pub b: Vec<u16>,
    /// a 的行数（LoRA rank，取当前矩阵 A 行数）。
    pub rank: usize,
}

/// 计算一个目标的本卡双 GEMM 切片。
///
/// 参数：`spec` 底模维度；`a`/`b` 完整矩阵（f32 行主序，A `[r, K]`、
/// B `[N, r]`）；`target`/`rank`（0..4）。
/// 错误条件：rank 越界；A/B 长度不符；值非有限/超 FP16 范围。
pub fn dual_gemm_slice(
    spec: &ShardSpec,
    a: &[f32],
    b: &[f32],
    target: &Target,
    rank: usize,
) -> Result<DualGemmSlice> {
    if rank >= RANKS {
        return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
    }
    let name = target.name();
    let (n, k) = spec.global(target);
    if a.is_empty() || a.len() % k != 0 {
        return Err(
            Error::shape(format!("{name} 的 A 长度 {} 不是 K={k} 的整数倍", a.len()))
                .with_key(name.clone())
                .with_rank(rank),
        );
    }
    let r = a.len() / k;
    if b.len() != n * r {
        return Err(Error::shape(format!(
            "{name} 的 B 长度 {}，期望 N×r = {n}×{r} = {}",
            b.len(),
            n * r
        ))
        .with_key(name.clone())
        .with_rank(rank));
    }
    let to_f16 = |values: &[f32]| -> Result<Vec<u16>> {
        values
            .iter()
            .map(|value| f16_checked(&name, *value))
            .collect()
    };
    match target.proj {
        // 分段行分片：B 行段（段内 1/4），A 整卡。
        super::parse::Proj::QkvProj | super::parse::Proj::Fc1 => {
            let segments = if target.proj == super::parse::Proj::QkvProj {
                3
            } else {
                2
            };
            let segment_rows = n / segments;
            let rows_per_rank = segment_rows / RANKS;
            let mut out_b = Vec::with_capacity((segments * rows_per_rank) * r);
            for segment in 0..segments {
                let first = segment * segment_rows + rank * rows_per_rank;
                for row in first..first + rows_per_rank {
                    out_b.extend_from_slice(&b[row * r..(row + 1) * r]);
                }
            }
            Ok(DualGemmSlice {
                a: to_f16(a)?,
                b: to_f16(&out_b)?,
                rank: r,
            })
        }
        // 列分片：A 列段（1/4），B 整卡。
        super::parse::Proj::OutProj | super::parse::Proj::Fc2 => {
            let cols_per_rank = k / RANKS;
            let col0 = rank * cols_per_rank;
            let mut out_a = Vec::with_capacity(r * cols_per_rank);
            for row in 0..r {
                out_a.extend_from_slice(&a[row * k + col0..row * k + col0 + cols_per_rank]);
            }
            Ok(DualGemmSlice {
                a: to_f16(&out_a)?,
                b: to_f16(b)?,
                rank: r,
            })
        }
    }
}

/// 低秩双 GEMM：$Y \mathrel{+}= g\,(X A^\top) B^\top$（挂载真实 GEMM）。
///
/// 形状/布局（设备端、FP16、行主序）：`x` `[m, k]`；`a` `[rank, k]`；
/// `b` `[n, rank]`；`y` `[m, n]`（累加，原地）；`workspace` `[m, rank]`
/// （上行中间量，调用方持有）。单位：元素数。
/// 所有权：缓冲由调用方持有；本函数只在 `stream` 上入队。
/// 错误条件：维度为零；`g` 非有限；字节数不符；不同设备；默认构建。
pub fn apply_dual_gemm(
    x: &DeviceSlice,
    a: &DeviceSlice,
    b: &DeviceSlice,
    y: &DeviceSlice,
    workspace: &DeviceSlice,
    m: usize,
    n: usize,
    rank: usize,
    k: usize,
    g: f32,
    stream: OnecatStream,
) -> Result<()> {
    if m == 0 || n == 0 || rank == 0 || k == 0 {
        return Err(Error::shape("apply_dual_gemm: 维度必须为正"));
    }
    if !g.is_finite() {
        return Err(Error::shape(format!("apply_dual_gemm: 缩放 {g} 非有限")));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize]| {
        let expected = check_dims(name, dims, FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("x", x, &[m, k])?;
    expect("a", a, &[rank, k])?;
    expect("b", b, &[n, rank])?;
    expect("y", y, &[m, n])?;
    expect("workspace", workspace, &[m, rank])?;
    same_device(&[*x, *a, *b, *y, *workspace])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::c;
        // 上行：U = X·Aᵀ（真实 1CatRT GEMM，FP32 累加）。
        crate::ops::linear::linear(x, a, workspace, m, rank, k, stream)?;
        // 下行：Y += g·U·Bᵀ（同一真实 GEMM 的 α=g、β=1 累加 epilogue）。
        let desc = OnecatGemmFp16Desc {
            a: workspace.as_ptr(),
            b: b.as_ptr(),
            bias: std::ptr::null(),
            c: y.as_mut_ptr(),
            m: m as i32,
            n: n as i32,
            k: rank as i32,
            alpha: g,
            beta: 1.0,
            out_fp32: false,
            accumulate_fp32: true,
        };
        let session = x.session();
        let status = unsafe { c::onecat_gemm_fp16(session, &desc, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "LoRA 下行 GEMM（累加）"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = stream;
        Err(backend_missing("apply_dual_gemm"))
    }
}

/// 双 GEMM 主机参考（f32 入出、f64 累加；仅测试/离线对照用）：
/// `y' = y + g·(x·Aᵀ)·Bᵀ`。
///
/// 形状/布局：`x` `[m, k]`、`a` `[rank, k]`、`b` `[n, rank]`、`y` `[m, n]`
/// f32 行主序；返回新 `[m, n]`。
pub fn dual_gemm_reference(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    y: &[f32],
    m: usize,
    n: usize,
    rank: usize,
    k: usize,
    g: f32,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(a.len(), rank * k);
    debug_assert_eq!(b.len(), n * rank);
    debug_assert_eq!(y.len(), m * n);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        // U[row, j] = Σ_t x[row, t]·a[j, t]
        let u: Vec<f64> = (0..rank)
            .map(|j| {
                (0..k)
                    .map(|t| x[row * k + t] as f64 * a[j * k + t] as f64)
                    .sum()
            })
            .collect();
        for col in 0..n {
            let delta: f64 = (0..rank).map(|j| u[j] * (b[col * rank + j] as f64)).sum();
            out[row * n + col] = y[row * n + col] + (g as f64 * delta) as f32;
        }
    }
    out
}

/// 四卡代次切换（driver 视角）：装载核对 → 分片融合 → 缓存预检/登记/提交。
///
/// - `meta`/`tensors` 为 `None`：无适配器基模路径（直接提交，引擎从源
///   分片恢复原始基模）；
/// - 缓存命中（切回已驻留代次）：各 rank 走 `load_rank_cached`，不重算；
/// - 未命中：逐 rank 融合 208 个目标（顺序 = `all_targets()`）后
///   `supply_rank`；
/// - 任一 rank 失败：`abort(failed_rank)` 回滚——丢弃部分结果，最后可用
///   代次（`current`）不变，原错误返回；
/// - 提交成功且（适配器, 强度）变化：refiner 输出缓存代次 +1
///   （`Commit::refiner_invalidated`），提示词编码代次不变。
///
/// 参数：`base[r]` 为第 r 卡 208 个目标的基模 FP16 切片（名称 + 位模式，
/// 顺序与 `all_targets()` 一致，形状 = `spec.per_rank_shape(target)`）。
///
/// 错误条件：见 [GenerationCache::begin] / [fuse_rank] / [GenerationCache::commit]；
/// 目标名未知（Spec）。
pub fn switch_generation(
    cache: &mut GenerationCache,
    meta: Option<&AdapterMeta>,
    tensors: Option<&[(Vec<f32>, Vec<f32>)]>,
    spec: &ShardSpec,
    base: [&[(String, Vec<u16>)]; RANKS],
    strength: f32,
) -> Result<Commit> {
    let key = match meta {
        Some(m) => cache.key_for(Some(m.fingerprint), strength),
        None => cache.base_key(),
    };
    let begin = cache.begin(key)?;
    let load = (0..RANKS).try_for_each(|rank| {
        if begin.hit {
            return cache.load_rank_cached(rank);
        }
        if begin.base_path {
            return Ok(());
        }
        let m = meta.expect("非基模路径必有 meta");
        let t = tensors.expect("非基模路径必有 tensors");
        if t.len() != all_targets().len() {
            return Err(Error::spec(format!(
                "LoRA 矩阵 {} 个，期望 {}",
                t.len(),
                all_targets().len()
            )));
        }
        let mut slices = Vec::with_capacity(base[rank].len());
        let targets = all_targets();
        for (position, (name, base_slice)) in base[rank].iter().enumerate() {
            let target = targets
                .get(position)
                .filter(|t| t.name() == *name)
                .ok_or_else(|| Error::spec(format!("基模切片顺序与 all_targets 不符（{name}）")))?;
            let (a, b) = &t[position];
            let scaling = m.scaling_for(target);
            let fused = fuse_rank(spec, base_slice, a, b, target, rank, strength, scaling)?;
            slices.push((name.clone(), fused));
        }
        cache.supply_rank(rank, slices)
    });
    match load {
        Ok(()) => cache.commit(),
        Err(error) => {
            let failed = error.rank().unwrap_or(0);
            // 回滚：丢弃部分结果，最后可用代次继续服务。
            cache.abort(failed)?;
            Err(error)
        }
    }
}

/// 强度校验（切换前预检，避免半程失败）。
pub fn check_strength(strength: f32, scaling: Scaling, rank: usize) -> Result<f32> {
    scaling.factor(rank, strength)
}
