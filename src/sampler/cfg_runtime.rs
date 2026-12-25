//! CFG 两路批量/分段执行钩子与分支隔离。
//!
//! `CfgBatchPlan` 决定单路 / 批量合并 / 分段执行；`CfgRuntime` 把计划接到
//! 实际前向后端 trait `CfgForwardExecutor`：
//! - `CfgMode::Batch` 只调用一次 `forward_batch`（后端按 plan.cu_seqlens 分段，
//!   正负行互不可见）；
//! - `CfgMode::Segmented` 按正、负顺序各调用一次 `forward_single`；
//! - BasicGuider 单路只调用正分支，不创建负状态、不写负缓存。
//! - 两路输出按 $v = v_- + s\,(v_+ - v_-)$ 合成；每路条件键写入独立
//!   `CfgCache` 槽位，跨分支查询恒不命中。
//!
//! 约束：本模块不伪造批量前向；`CfgForwardExecutor::forward_batch` 由真实
//! 执行器实现（主机参考可用 `SamplerCfgExecutor` 走分段模式）。无外部权重 /
//! 无 CPU 生产回退。

use crate::error::{Error, Result};
use crate::pipeline::execute::{SampleState, Sampler};
use crate::sampler::cfg::{BranchKey, CfgBatchPlan, CfgBranch, CfgCache, CfgMode};

/// 单分支速度（视频/音频，帧/样本形状由调用方持有）。
#[derive(Clone, Debug, PartialEq)]
pub struct BranchVelocity {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// 实际 CFG 前向后端接口。
pub trait CfgForwardExecutor {
    /// 单分支前向（用于 BasicGuider 单路或 `CfgMode::Segmented` 的每次调用）。
    fn forward_single(
        &mut self,
        branch: CfgBranch,
        sigma: f32,
        state: &SampleState<'_>,
    ) -> Result<BranchVelocity>;

    /// 批量合并前向：一次调用处理 `[正; 负]` 两段，分段边界由
    /// `plan.cu_seqlens()` 给出；实现必须保证正负条件与注意力/缓存行隔离。
    fn forward_batch(
        &mut self,
        sigma: f32,
        plan: &CfgBatchPlan,
        positive: &SampleState<'_>,
        negative: &SampleState<'_>,
    ) -> Result<(BranchVelocity, BranchVelocity)>;
}

/// 单次 CFG 执行结果。
#[derive(Clone, Debug, PartialEq)]
pub struct CfgStepResult {
    pub velocity: BranchVelocity,
    pub forward_count: usize,
    pub pos_cache_hit: bool,
    pub neg_cache_hit: bool,
    pub pos_cache_bytes: usize,
    pub neg_cache_bytes: usize,
}

/// CFG 执行运行时：持有隔离的 `CfgCache`。
#[derive(Default)]
pub struct CfgRuntime {
    cache: CfgCache,
}

impl CfgRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cache(&self) -> &CfgCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut CfgCache {
        &mut self.cache
    }

    /// 执行一步 CFG。
    ///
    /// `pos_key/neg_key` 是两路条件缓存键；单路时 `neg_state/neg_key` 应为
    /// `None`（即使传入也忽略，不分配负缓存）。错误条件：两路计划缺负状态/
    /// 负键；正负速度长度不一致；批量后端返回非法结果。
    pub fn execute<E: CfgForwardExecutor>(
        &mut self,
        executor: &mut E,
        plan: &CfgBatchPlan,
        sigma: f32,
        positive: &SampleState<'_>,
        negative: Option<&SampleState<'_>>,
        pos_key: BranchKey,
        neg_key: Option<BranchKey>,
    ) -> Result<CfgStepResult> {
        let pos_cache_hit = self.cache.get(CfgBranch::Pos, &pos_key).is_some();
        if !plan.is_dual() {
            let velocity = executor.forward_single(CfgBranch::Pos, sigma, positive)?;
            let bytes = velocity_bytes(&velocity)?;
            self.cache.put(CfgBranch::Pos, pos_key, bytes);
            return Ok(CfgStepResult {
                velocity,
                forward_count: 1,
                pos_cache_hit,
                neg_cache_hit: false,
                pos_cache_bytes: bytes,
                neg_cache_bytes: 0,
            });
        }

        let (negative, neg_key) = match (negative, neg_key) {
            (Some(state), Some(key)) => (state, key),
            _ => {
                return Err(Error::spec(
                    "两路 CFG 必须提供负分支 SampleState 与 BranchKey",
                ));
            }
        };
        let neg_cache_hit = self.cache.get(CfgBranch::Neg, &neg_key).is_some();
        let (pos_velocity, neg_velocity, forward_count) = match plan.mode() {
            Some(CfgMode::Batch) => {
                let (pos, neg) = executor.forward_batch(sigma, plan, positive, negative)?;
                (pos, neg, 1)
            }
            Some(CfgMode::Segmented) => {
                let pos = executor.forward_single(CfgBranch::Pos, sigma, positive)?;
                let neg = executor.forward_single(CfgBranch::Neg, sigma, negative)?;
                (pos, neg, 2)
            }
            None => unreachable!("is_dual 已保证 mode 为 Some"),
        };
        if pos_velocity.video.len() != neg_velocity.video.len()
            || pos_velocity.audio.len() != neg_velocity.audio.len()
        {
            return Err(Error::shape(format!(
                "CFG 正负速度长度不一致：video {} vs {}，audio {} vs {}",
                pos_velocity.video.len(),
                neg_velocity.video.len(),
                pos_velocity.audio.len(),
                neg_velocity.audio.len()
            )));
        }
        let scale = plan.scale() as f64;
        let guided = BranchVelocity {
            video: guide(&pos_velocity.video, &neg_velocity.video, scale),
            audio: guide(&pos_velocity.audio, &neg_velocity.audio, scale),
        };
        let pos_bytes = velocity_bytes(&pos_velocity)?;
        let neg_bytes = velocity_bytes(&neg_velocity)?;
        // 每路只写自己的槽位；CfgCache 的 get 以分支 + 键双重隔离。
        self.cache.put(CfgBranch::Pos, pos_key, pos_bytes);
        self.cache.put(CfgBranch::Neg, neg_key, neg_bytes);
        Ok(CfgStepResult {
            velocity: guided,
            forward_count,
            pos_cache_hit,
            neg_cache_hit,
            pos_cache_bytes: pos_bytes,
            neg_cache_bytes: neg_bytes,
        })
    }
}

fn velocity_bytes(velocity: &BranchVelocity) -> Result<usize> {
    velocity
        .video
        .len()
        .checked_add(velocity.audio.len())
        .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| Error::shape("CFG 速度字节数溢出"))
}

fn guide(pos: &[f32], neg: &[f32], scale: f64) -> Vec<f32> {
    pos.iter()
        .zip(neg)
        .map(|(&p, &n)| (n as f64 + scale * (p as f64 - n as f64)) as f32)
        .collect()
}

/// 用真实 `Sampler` 实现单分支/分段 CFG；批量模式需由执行引擎实现
/// `CfgForwardExecutor::forward_batch`，本适配器不会把两次前向伪装成批量。
pub struct SamplerCfgExecutor<S: Sampler> {
    sampler: S,
}

impl<S: Sampler> SamplerCfgExecutor<S> {
    pub fn new(sampler: S) -> Self {
        Self { sampler }
    }

    pub fn sampler(&self) -> &S {
        &self.sampler
    }

    pub fn sampler_mut(&mut self) -> &mut S {
        &mut self.sampler
    }

    pub fn into_inner(self) -> S {
        self.sampler
    }
}

impl<S: Sampler> CfgForwardExecutor for SamplerCfgExecutor<S> {
    fn forward_single(
        &mut self,
        _branch: CfgBranch,
        sigma: f32,
        state: &SampleState<'_>,
    ) -> Result<BranchVelocity> {
        let (video, audio) = self.sampler.step(sigma, state)?;
        Ok(BranchVelocity { video, audio })
    }

    fn forward_batch(
        &mut self,
        _sigma: f32,
        _plan: &CfgBatchPlan,
        _positive: &SampleState<'_>,
        _negative: &SampleState<'_>,
    ) -> Result<(BranchVelocity, BranchVelocity)> {
        Err(Error::other(
            "SamplerCfgExecutor 无批量前向能力；批量 CFG 需引擎实现按 cu_seqlens 分段的 CfgForwardExecutor",
        ))
    }
}
