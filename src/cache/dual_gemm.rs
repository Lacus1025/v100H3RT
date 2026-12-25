//! 低秩双 GEMM 挂载候选。
//!
//! 不合并权重，推理时 $W'x = Wx + g\,B(Ax)$：
//! - 按目标矩阵**实际 rank** 分组：同 rank + 同目标族共享中间缓冲计划
//!   （[`RankGroupPlan`]）；
//! - 行分片矩阵下双 GEMM 的局部和再进 SUM：
//!   - 行段目标（qkv/fc1）：B 按行段 $B = \mathrm{stack}(B_0,\dots,B_3)$，
//!   A 整卡复制。每卡局部增量
//!     $\Delta_r = W_r x + g\,B_r(Ax)$，四卡 SUM：
//!     $\sum_r \Delta_r = Wx + g\,(\sum_r B_r)Ax = Wx + g\,BAx$
//!     —— 正好是融合单 GEMM 的结果，走既有 TP4 每层 SUM，无额外归约；
//!   - 列段目标（out_proj/fc2）：W 按列段、B 整卡复制、A 按列段
//!     $A = \mathrm{stack}(A_0,\dots,A_3)$（按列）。每卡**归约前叠加本卡
//!     贡献** $\Delta_r = W_r x_r + g\,B(A_r x_r)$，四卡 SUM：
//!     $\sum_r \Delta_r = Wx + g\,B(\sum_r A_r x_r) = Wx + g\,BAx$。
//!     注意 delta 必须用本卡自己的 $A_r$（不能用全量 A）：否则同一段 delta
//!     会在 SUM 前被每张卡各加一次、归约后放大 4 倍（测试验证反例）。
//!
//! 主机参考（真实矩阵乘法）：f32 双 GEMM vs 融合单 GEMM
//! 的 f32 单 GEMM）与独立 f64 参考，rel-L2 固定 $10^{-6}$ 量级。
//!
//! [`MountChoice`] 互斥：同一目标只允许挂一种方式，双挂（融合 + 双 GEMM）
//! 报错。

use std::collections::{BTreeMap, HashMap};

use crate::error::{Error, Result};
use crate::lora::fuse::{RANKS, ShardSpec};
use crate::lora::parse::{Proj, Target};

/// 挂载方式（每目标互斥）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountChoice {
    /// 加载期合并。
    Fused,
    /// 推理期低秩双 GEMM（本项）。
    DualGemm,
}

/// 挂载计划：目标 → 方式（至多一种）。
#[derive(Clone, Debug, Default)]
pub struct MountPlan {
    assignments: HashMap<Target, MountChoice>,
}

impl MountPlan {
    /// 空计划。
    pub fn new() -> Self {
        Self::default()
    }

    /// 给目标挂载一种方式。
    ///
    /// 错误条件：目标已挂载（任何方式）——双挂互斥。
    pub fn mount(&mut self, target: &Target, choice: MountChoice) -> Result<()> {
        if self.assignments.contains_key(target) {
            return Err(Error::spec(format!(
                "目标 {} 已挂载（挂载模式互斥，禁止双挂）",
                target.name()
            )));
        }
        self.assignments.insert(*target, choice);
        Ok(())
    }

    /// 目标的挂载方式。
    pub fn choice(&self, target: &Target) -> Option<MountChoice> {
        self.assignments.get(target).copied()
    }

    /// 是否已挂载。
    pub fn is_mounted(&self, target: &Target) -> bool {
        self.assignments.contains_key(target)
    }

    /// 挂载目标数。
    pub fn len(&self) -> usize {
        self.assignments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assignments.is_empty()
    }
}

/// rank 分组键：实际 rank + 目标族。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RankGroupKey {
    /// LoRA 实际 rank（A 行数，按目标当前矩阵读；禁止取文件名平均 rank）。
    pub rank: usize,
    /// 目标族（中间缓冲形状由族决定：qkv/out_proj/fc1/fc2）。
    pub family: Proj,
}

// 排序按 (族序号, rank)：族序号 = all_targets() 的矩阵序（qkv/out/fc1/fc2），
// 保证 BTreeMap 的组顺序确定性。
impl PartialOrd for RankGroupKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankGroupKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.family as usize, self.rank).cmp(&(other.family as usize, other.rank))
    }
}

/// 一个 rank 组的中间缓冲计划（同 rank + 同族的目标共享）。
///
/// 只存固定维（token 维是运行时参数）：`intermediate(tokens)` /
/// `delta(tokens)` 展开为实际形状。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupBufferPlan {
    /// 中间缓冲列数 = rank（$Ax$，FP32 累加后转 FP16 属内部数值处理）。
    intermediate_cols: usize,
    /// 输出增量列数：行段族 = N/4（每卡行段），列段族 = N（整卡、
    /// 逐卡相同）。
    delta_cols: usize,
}

impl GroupBufferPlan {
    /// 中间缓冲形状 $[\text{tokens}, rank]$。
    pub fn intermediate(&self, tokens: usize) -> (usize, usize) {
        (tokens, self.intermediate_cols)
    }

    /// 输出增量形状 $[\text{tokens}, \text{列数}]$。
    pub fn delta(&self, tokens: usize) -> (usize, usize) {
        (tokens, self.delta_cols)
    }
}

/// rank 分组计划。
#[derive(Clone, Debug, Default)]
pub struct RankGroupPlan {
    groups: BTreeMap<RankGroupKey, GroupBufferPlan>,
    members: HashMap<Target, RankGroupKey>,
}

impl RankGroupPlan {
    /// 空计划。
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一个目标及其实际 rank；同 (rank, 族) 共享缓冲计划。
    ///
    /// 错误条件：rank 为 0；同一目标以不同 rank 重复登记（实际 rank 必须
    /// 稳定，按 A 行数）。
    pub fn register(
        &mut self,
        target: &Target,
        rank: usize,
        spec: &ShardSpec,
    ) -> Result<RankGroupKey> {
        if rank == 0 {
            return Err(Error::spec(format!("目标 {} 的 rank 为 0", target.name())));
        }
        let key = RankGroupKey {
            rank,
            family: target.proj,
        };
        if let Some(existing) = self.members.get(target) {
            if *existing != key {
                return Err(Error::spec(format!(
                    "目标 {} 的 rank 从 {} 变为 {}（实际 rank 须稳定，按 A 行数）",
                    target.name(),
                    existing.rank,
                    rank
                )));
            }
        }
        self.members.insert(*target, key);
        self.groups
            .entry(key)
            .or_insert_with(|| compute_plan(spec, target, rank));
        Ok(key)
    }

    /// 目标的分组键。
    pub fn group_of(&self, target: &Target) -> Option<&RankGroupKey> {
        self.members.get(target)
    }

    /// 目标的共享缓冲计划。
    pub fn plan_of(&self, target: &Target) -> Option<&GroupBufferPlan> {
        self.members
            .get(target)
            .and_then(|key| self.groups.get(key))
    }

    /// 分组数。
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// 全部组（确定性顺序）。
    pub fn groups(&self) -> impl Iterator<Item = (&RankGroupKey, &GroupBufferPlan)> {
        self.groups.iter()
    }
}

/// 计算一组的缓冲计划。
fn compute_plan(spec: &ShardSpec, target: &Target, rank: usize) -> GroupBufferPlan {
    let n = spec.global(target).0;
    let delta_rows = match target.proj {
        // 行段目标：每卡只持 N/4 行，delta 为本地行段。
        Proj::QkvProj | Proj::Fc1 => n / RANKS,
        // 列段目标：delta 整卡（逐卡相同，来自本卡 A 段贡献）。
        Proj::OutProj | Proj::Fc2 => n,
    };
    GroupBufferPlan {
        intermediate_cols: rank,
        delta_cols: delta_rows,
    }
}

/// 行段矩阵：本卡局部增量 $\Delta_r = W_r x + g\,B_r(Ax)$（真实矩阵乘法，
/// f32，j/k 升序确定性累加）。
///
/// 布局：`w_r` 行主序 $[N_r, K]$；`b_r` 行主序 $[N_r, r]$；`a` 行主序
/// $[r, K]$（整卡复制）；`x` 行主序 $[T, K]$（T 个 token，每 token 一行）。
/// 输出行主序 $[N_r, T]$：$\text{out}[nT+t] = \sum_k w_r[n,k]x[t,k]
/// + g\,\sum_j b_r[n,j](Ax)[j,t]$，其中 $(Ax)[j,t] = \sum_k a[j,k]x[t,k]$。
///
/// 错误条件：任一长度为 0 且与形状不符（维度为 0）。
pub fn row_dual_gemm(
    w_r: &[f32],
    b_r: &[f32],
    a: &[f32],
    x: &[f32],
    g: f32,
    n_r: usize,
    rank: usize,
    k: usize,
    tokens: usize,
) -> Result<Vec<f32>> {
    if w_r.len() != n_r * k
        || b_r.len() != n_r * rank
        || a.len() != rank * k
        || x.len() != tokens * k
    {
        return Err(Error::shape(format!(
            "行段双 GEMM 维度不符：w_r {} vs {n_r}×{k}、b_r {} vs {n_r}×{rank}、a {} vs {rank}×{k}、x {} vs {tokens}×{k}",
            w_r.len(),
            b_r.len(),
            a.len(),
            x.len()
        )));
    }
    // 中间量 Ax：[rank, tokens]。
    let mut ax = vec![0.0f32; rank * tokens];
    for j in 0..rank {
        for t in 0..tokens {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[j * k + kk] * x[t * k + kk];
            }
            ax[j * tokens + t] = acc;
        }
    }
    let mut out = vec![0.0f32; n_r * tokens];
    for n in 0..n_r {
        for t in 0..tokens {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += w_r[n * k + kk] * x[t * k + kk];
            }
            let mut delta = 0.0f32;
            for j in 0..rank {
                delta += b_r[n * rank + j] * ax[j * tokens + t];
            }
            out[n * tokens + t] = acc + g * delta;
        }
    }
    Ok(out)
}

/// 列段矩阵：本卡局部增量 $\Delta_r = W_r x_r + g\,B(A_r x_r)$（归约前叠加
/// 本卡贡献；`a_r` 为**本卡自己的** A 列段，不是全量 A）。
///
/// 布局：`w_r` 行主序 $[N, K_r]$；`b` 行主序 $[N, r]$（整卡复制）；
/// `a_r` 行主序 $[r, K_r]$（本卡列段）；`x_r` 行主序 $[T, K_r]$（本卡输入
/// 列段）。输出行主序 $[N, T]$。
///
/// 四卡 SUM 后：$\sum_r \Delta_r = Wx + g\,B(\sum_r A_r x_r) = Wx + g\,BAx$。
///
/// 错误条件：维度为 0 或长度不符。
pub fn col_dual_gemm(
    w_r: &[f32],
    b: &[f32],
    a_r: &[f32],
    x_r: &[f32],
    g: f32,
    n: usize,
    rank: usize,
    k_r: usize,
    tokens: usize,
) -> Result<Vec<f32>> {
    if w_r.len() != n * k_r
        || b.len() != n * rank
        || a_r.len() != rank * k_r
        || x_r.len() != tokens * k_r
    {
        return Err(Error::shape(format!(
            "列段双 GEMM 维度不符：w_r {} vs {n}×{k_r}、b {} vs {n}×{rank}、a_r {} vs {rank}×{k_r}、x_r {} vs {tokens}×{k_r}",
            w_r.len(),
            b.len(),
            a_r.len(),
            x_r.len()
        )));
    }
    // 中间量 A_r x_r：[rank, tokens]（只用本卡 A 段）。
    let mut ax = vec![0.0f32; rank * tokens];
    for j in 0..rank {
        for t in 0..tokens {
            let mut acc = 0.0f32;
            for kk in 0..k_r {
                acc += a_r[j * k_r + kk] * x_r[t * k_r + kk];
            }
            ax[j * tokens + t] = acc;
        }
    }
    let mut out = vec![0.0f32; n * tokens];
    for n_row in 0..n {
        for t in 0..tokens {
            let mut acc = 0.0f32;
            for kk in 0..k_r {
                acc += w_r[n_row * k_r + kk] * x_r[t * k_r + kk];
            }
            let mut delta = 0.0f32;
            for j in 0..rank {
                delta += b[n_row * rank + j] * ax[j * tokens + t];
            }
            out[n_row * tokens + t] = acc + g * delta;
        }
    }
    Ok(out)
}
