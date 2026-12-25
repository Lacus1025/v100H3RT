//! 分片融合：$W' = W + g\,BA$，按 TP4 规则每 rank 只形成自己的一片。
//!
//! 分片规则与 `weights::shard::ShardKind` 一致：
//! - qkv_proj 与 fc1 是分段行分片（QKV 三段各 `inner` 行、fc1 两段各 `ffn`
//!   行）：按底模分段行索引取 B 的行段，A 整卡复制；
//! - out_proj 与 fc2 是列分片：按底模列索引取 A 的列段，B 整卡复制。
//!
//! 数值：B 行主序 `[N, r]`、A 行主序 `[r, K]`，局部和用 FP32 累加
//! （j 升序），检查有限与 FP16 范围后转 FP16（复用
//! `weights::load::f32_to_f16_bits`）。FP32 累加属内部数值处理，主路径
//! 权重为 FP16。
//!
//! 卸载语义：切换前基模须先恢复原始线性坐标；当前 2 号基线无旋转，直接
//! 恢复（引擎从源分片恢复原始 RankWeights）。若未来保留旋转坐标，需对 A
//! 施加对应基变换并验证等价。切换用“从源分片恢复”，禁止 FP16 反复加减
//! 漂移——本模块只做加载期一次融合，不做 `W' − gBA` 之类的逆运算。
//!
//! rank r 取当前矩阵 A 的行数（禁止取文件名平均 rank）；缩放由
//! `Scaling` 给出（baked 直接强度，alpha 为 $g = s\alpha/r$）。

use crate::error::{Error, Result};
use crate::lora::Scaling;
use crate::lora::parse::{Proj, Target};
use crate::weights::load::{f16_to_f32_bits, f32_to_f16_bits};

/// TP4 逻辑 rank 数（与 `weights::shard::RANKS` 一致）。
pub const RANKS: usize = 4;

/// FP16 最大有限值（65504）；融合结果必须落在有限且 ≤ 该值。
const F16_MAX: f32 = 65504.0;

/// 底模四大矩阵维度（元素数，不含精度）。
///
/// 行主序约定 $Y = XW^\top$：`global` 返回目标矩阵的 `(N, K)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardSpec {
    /// 隐藏宽度（qkv/fc1 的 K，out_proj/fc2 的 N）。
    pub hidden: usize,
    /// 注意力内维 heads × head_dim（qkv 的 N/3，out_proj 的 K）。
    pub inner: usize,
    /// FFN 中间宽度（fc1 的 N/2，fc2 的 K）。
    pub ffn: usize,
}

impl ShardSpec {
    /// 错误条件：任一维度为 0 或不能被 4 整除（TP4 分片要求）。
    pub fn new(hidden: usize, inner: usize, ffn: usize) -> Result<Self> {
        for (name, dimension) in [("hidden", hidden), ("inner", inner), ("ffn", ffn)] {
            if dimension == 0 || dimension % RANKS != 0 {
                return Err(Error::spec(format!(
                    "{name}={dimension} 必须为正且能被 {RANKS} 整除"
                )));
            }
        }
        Ok(Self { hidden, inner, ffn })
    }

    /// 目标矩阵全局形状 `(N, K)`，行主序。
    pub fn global(&self, target: &Target) -> (usize, usize) {
        match target.proj {
            Proj::QkvProj => (3 * self.inner, self.hidden),
            Proj::OutProj => (self.hidden, self.inner),
            Proj::Fc1 => (2 * self.ffn, self.hidden),
            Proj::Fc2 => (self.hidden, self.ffn),
        }
    }

    /// 每卡（rank 无关，对称分片）形状 `(rows, cols)`，行主序。
    pub fn per_rank_shape(&self, target: &Target) -> (usize, usize) {
        match target.proj {
            // 分段行分片：每段 inner（或 ffn）行，每卡每段 1/4。
            Proj::QkvProj => (3 * self.inner / RANKS, self.hidden),
            Proj::Fc1 => (2 * self.ffn / RANKS, self.hidden),
            // 列分片：全部行，列取 1/4。
            Proj::OutProj => (self.hidden, self.inner / RANKS),
            Proj::Fc2 => (self.hidden, self.ffn / RANKS),
        }
    }

    /// 每卡元素数（= `per_rank_shape` 两维之积）。
    pub fn per_rank_elements(&self, target: &Target) -> usize {
        let (rows, cols) = self.per_rank_shape(target);
        rows * cols
    }
}

/// 融合一个 rank 的一片：$W'_r = W_r + g\,(BA)_r$。
///
/// 参数：
/// - `spec`：底模四大矩阵维度；
/// - `base`：本 rank 的基模 FP16 切片（位模式，行主序，形状
///   `spec.per_rank_shape(target)`）——基模须已处于原始线性坐标；
/// - `a` / `b`：完整 LoRA 矩阵，f32 行主序，A `[r, K]`、B `[N, r]`，
///   其中 `(N, K) = spec.global(target)`，rank r 取 A 行数；
/// - `target`：目标矩阵身份；`rank`：逻辑 rank（0..4）；
/// - `strength` / `scaling`：$g$ 的取值（baked 直接强度；alpha 每目标
///   $g = s\alpha/r$）。
///
/// 返回：本 rank 融合后 FP16 切片（位模式，行主序，形状与 `base` 相同），
/// 所有权归调用方。
///
/// 错误条件：rank 越界；A/B 长度与 `(r, K)` / `(N, r)` 不符；base 长度与
/// 每卡形状不符；rank 或强度非法（见 `Scaling::factor`）；融合结果非有限
/// 或超出 FP16 范围（带目标名与 rank，禁止静默饱和）。
pub fn fuse_rank(
    spec: &ShardSpec,
    base: &[u16],
    a: &[f32],
    b: &[f32],
    target: &Target,
    rank: usize,
    strength: f32,
    scaling: Scaling,
) -> Result<Vec<u16>> {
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
    if r == 0 {
        return Err(Error::shape(format!("{name} 的 rank 为 0")).with_key(name.clone()));
    }
    if b.len() != n * r {
        return Err(Error::shape(format!(
            "{name} 的 B 长度 {}，期望 N×r = {n}×{r} = {}",
            b.len(),
            n * r
        ))
        .with_key(name.clone())
        .with_rank(rank));
    }
    let g = scaling.factor(r, strength)?;
    let (rows, cols) = spec.per_rank_shape(target);
    if base.len() != rows * cols {
        return Err(Error::shape(format!(
            "{name} 的 base 切片长度 {}，期望 {}×{} = {}",
            base.len(),
            rows,
            cols,
            rows * cols
        ))
        .with_key(name.clone())
        .with_rank(rank));
    }

    let mut out = vec![0u16; rows * cols];
    match target.proj {
        // 分段行分片：按底模分段行索引取 B 的行段，A 整卡复制。
        Proj::QkvProj | Proj::Fc1 => {
            let segments = if target.proj == Proj::QkvProj { 3 } else { 2 };
            let segment_rows = n / segments;
            let rows_per_rank = segment_rows / RANKS;
            for (row_index, row) in out.chunks_exact_mut(cols).enumerate() {
                let segment = row_index / rows_per_rank;
                let local = row_index % rows_per_rank;
                let global_row = segment * segment_rows + rank * rows_per_rank + local;
                let b_row = &b[global_row * r..(global_row + 1) * r];
                let base_row = &base[row_index * cols..(row_index + 1) * cols];
                fuse_row(&name, b_row, a, g, base_row, row, k, 0, rank)?;
            }
        }
        // 列分片：按底模列索引取 A 的列段，B 整卡复制。
        Proj::OutProj | Proj::Fc2 => {
            let cols_per_rank = k / RANKS;
            let col0 = rank * cols_per_rank;
            for row in 0..n {
                let b_row = &b[row * r..(row + 1) * r];
                let base_row = &base[row * cols..(row + 1) * cols];
                let out_row = &mut out[row * cols..(row + 1) * cols];
                fuse_row(&name, b_row, a, g, base_row, out_row, k, col0, rank)?;
            }
        }
    }
    Ok(out)
}

/// 驱动四个 rank 的分片融合（ShardPlan 对称分片：每卡形状相同）。
///
/// `base[r]` 为第 r 卡的基模 FP16 切片；其余参数同 `fuse_rank`。
/// 返回 `[r0, r1, r2, r3]` 四片（位模式，行主序）。
pub fn fuse_all_ranks(
    spec: &ShardSpec,
    base: [&[u16]; RANKS],
    a: &[f32],
    b: &[f32],
    target: &Target,
    strength: f32,
    scaling: Scaling,
) -> Result<[Vec<u16>; RANKS]> {
    let mut out: [Vec<u16>; RANKS] = std::array::from_fn(|_| Vec::new());
    for rank in 0..RANKS {
        out[rank] = fuse_rank(spec, base[rank], a, b, target, rank, strength, scaling)?;
    }
    Ok(out)
}

/// 融合一行：`out_row[c] = f16( f32(base_row[c]) + g·Σ_j b_row[j]·a[j·k+(col0+c)] )`。
///
/// 累加为 FP32、j 升序（确定性）；逐项检查有限与 FP16 范围。
fn fuse_row(
    name: &str,
    b_row: &[f32],
    a: &[f32],
    g: f32,
    base_row: &[u16],
    out_row: &mut [u16],
    k: usize,
    col0: usize,
    rank: usize,
) -> Result<()> {
    let r = b_row.len();
    for c in 0..out_row.len() {
        let col = col0 + c;
        let mut acc = 0.0f32;
        for j in 0..r {
            acc += b_row[j] * a[j * k + col];
        }
        let total = f32::from_bits(f16_to_f32_bits(base_row[c])) + g * acc;
        if !total.is_finite() || total.abs() > F16_MAX {
            return Err(Error::tensor(
                name.to_owned(),
                format!("融合结果非有限或超出 FP16 范围（{total}），禁止静默饱和"),
            )
            .with_rank(rank));
        }
        out_row[c] = f32_to_f16_bits(total);
    }
    Ok(())
}
