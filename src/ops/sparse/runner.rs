//! 统一执行接线：策略门控 → 路由/跨步复用 → 注意力执行；
//! token 合并与还原在主机参考执行接口两侧应用。
//!
//! 功能：
//! -：`SparseRunner::plan` 按 `SparsePolicy` 的步/序列长度门控
//!   选择路由；`execute_host` / `execute_device` 将 Selection 交给实际执行器。
//! - Veda：保留 `VedaRoute`（每头 tiling），分别交给
//!   `VedaHostExecutor` / `VedaDeviceExecutor`；缺预测器由 `veda::select` 报
//!   `缺失资产：Veda 预测器`。
//! -：`ReuseConfig` 存在时，经 `SelectionList` 按路由键与池化分数 σ 抖动
//!   复用块索引；Q/K/V 每步仍重新计算。
//! -：`MergeConfig` 存在时，仅目标视频段构造合并计划；合并率为零逐位
//!   走原执行路径，非零时把成员平均应用到 Q/K/V、在合并序列上执行注意力，
//!   再按位置映射展开回原行；文本/音频/参考行保持单行。
//!
//! 约束：主机接口为 f32 离线/测试参考，设备接口固定 FP16 `[T,H,128]` 且无
//! CPU 回退。所有阈值均来自调用方外置配置，默认 `SparsePolicy::dense()` /
//! `reuse=None` / `merge=None` 关闭。

use crate::dit::layout::SegmentKind;
use crate::error::{Error, Result};
use crate::ops::sparse::device;
use crate::ops::sparse::merge::{self, MergeConfig, MergePlan};
use crate::ops::sparse::reuse::{ReuseConfig, RouteKey, SelectionList, score_sigma};
use crate::ops::sparse::veda::{self, VedaRoute};
use crate::ops::sparse::{
    Compensation, HostReferenceExecutor, RouteContext, Selection, Sm70SparseExecutor,
    SparseExecutor, SparseMethod, SparsePolicy, TileMap, VedaDeviceExecutor,
};
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::memory::DeviceSlice;

/// 的路由结果（Veda 保留每头 tiling，其余为公共 Selection）。
#[derive(Clone, Debug)]
pub enum PlannedSparse {
    Common(Selection),
    Veda(VedaRoute),
}

impl PlannedSparse {
    pub fn selection(&self) -> &Selection {
        match self {
            Self::Common(selection) => selection,
            Self::Veda(route) => &route.selection,
        }
    }

    pub fn ratio(&self) -> f64 {
        match self {
            Self::Common(selection) => selection.ratio(),
            Self::Veda(route) => route.ratio(),
        }
    }
}

/// 合并执行摘要：合并率、聚合质量与行数映射。
#[derive(Clone, Debug, PartialEq)]
pub struct MergeRunReport {
    pub original_tokens: usize,
    pub merged_tokens: usize,
    pub merge_rate: f64,
    pub quality: Vec<f32>,
    pub identity: bool,
}

/// 一次稀疏执行报告。
#[derive(Clone, Debug)]
pub struct SparseRunReport {
    pub planned: PlannedSparse,
    pub ratio: f64,
    pub dense_fallback: bool,
    pub reused_selection: bool,
    pub inner_products: usize,
    pub merge: Option<MergeRunReport>,
}

/// 执行协调器。
pub struct SparseRunner {
    policy: SparsePolicy,
    reuse: Option<SelectionList>,
    merge: Option<MergeConfig>,
}

impl SparseRunner {
    /// 构造：默认不启用任何改进。`reuse`/`merge` 的 `None` 保持关闭。
    pub fn new(
        policy: SparsePolicy,
        reuse: Option<ReuseConfig>,
        merge: Option<MergeConfig>,
    ) -> Self {
        Self {
            policy,
            reuse: reuse.map(SelectionList::new),
            merge,
        }
    }

    /// 当前策略（只读）。
    pub fn policy(&self) -> &SparsePolicy {
        &self.policy
    }

    /// 当前策略（可修改层覆盖记录/门控参数）。
    pub fn policy_mut(&mut self) -> &mut SparsePolicy {
        &mut self.policy
    }

    /// 路由：按策略门控、步表、条件前缀、空块保护与复用缓存产出
    /// 执行计划；同时将本层覆盖率写入 `SparsePolicy`。
    pub fn plan(
        &mut self,
        ctx: &RouteContext<'_>,
        route_key: Option<RouteKey>,
    ) -> Result<(PlannedSparse, bool, bool)> {
        let tokens = ctx.tiles.tokens;
        if tokens == 0 {
            return Err(Error::shape("SparseRunner: TileMap.tokens 必须为正"));
        }
        if !self.policy.should_be_sparse(ctx.step, ctx.steps, tokens) {
            let blocks = ctx.tiles.blocks().max(1);
            let selection = Selection::full(blocks, blocks, Compensation::Excluded);
            self.policy.record_layer(ctx.layer, selection.ratio());
            return Ok((PlannedSparse::Common(selection), true, false));
        }
        let method = self
            .policy
            .method
            .clone()
            .ok_or_else(|| Error::spec("SparseRunner: 策略未配置方法"))?;
        if let SparseMethod::Veda { .. } = method {
            if self.reuse.is_some() {
                return Err(Error::spec(
                    "SparseRunner: 跨步复用暂只支持公共 Selection 路由（Veda 每头 tiling 不复用）",
                ));
            }
            let route = match method {
                SparseMethod::Veda {
                    sparsity,
                    reference_sparsity,
                } => veda::select(ctx, sparsity, reference_sparsity)?,
                _ => unreachable!(),
            };
            let ratio = route.ratio();
            self.policy.record_layer(ctx.layer, ratio);
            return Ok((PlannedSparse::Veda(route), false, false));
        }

        if let Some(list) = self.reuse.as_mut() {
            let sigma = score_sigma(ctx.q, ctx.k, ctx.tiles, ctx.heads, ctx.dim, ctx.scale);
            let key = route_key.unwrap_or_else(|| {
                RouteKey::from_layout(ctx.layout, ctx.tiles.video_grid.unwrap_or([0, 0, 0]))
            });
            if let Some(cached) = list.try_reuse(&key, sigma) {
                let selection = cached.clone();
                let ratio = selection.ratio();
                self.policy.record_layer(ctx.layer, ratio);
                return Ok((PlannedSparse::Common(selection), false, true));
            }
            let selection = crate::ops::sparse::route(&method, ctx)?;
            let ratio = selection.ratio();
            list.store(selection.clone(), sigma, key);
            self.policy.record_layer(ctx.layer, ratio);
            return Ok((PlannedSparse::Common(selection), false, false));
        }

        let selection = crate::ops::sparse::route(&method, ctx)?;
        let ratio = selection.ratio();
        self.policy.record_layer(ctx.layer, ratio);
        Ok((PlannedSparse::Common(selection), false, false))
    }

    /// 主机参考执行。Veda 自动使用 `VedaHostExecutor`，其余使用
    /// 传入执行器。
    pub fn execute_host(
        &mut self,
        executor: &dyn SparseExecutor,
        ctx: &RouteContext<'_>,
        route_key: Option<RouteKey>,
        v: &[f32],
        out: &mut [f32],
    ) -> Result<SparseRunReport> {
        let (planned, dense_fallback, reused_selection) = self.plan(ctx, route_key)?;
        let ratio = planned.ratio();
        let inner_products = match &planned {
            PlannedSparse::Common(selection) => executor.execute_host(
                ctx.q, ctx.k, v, out, ctx.tiles, selection, ctx.heads, ctx.dim, ctx.scale,
            )?,
            PlannedSparse::Veda(route) => veda::VedaHostExecutor::new(route.clone()).execute_host(
                ctx.q,
                ctx.k,
                v,
                out,
                ctx.tiles,
                &route.selection,
                ctx.heads,
                ctx.dim,
                ctx.scale,
            )?,
        };
        Ok(SparseRunReport {
            planned,
            ratio,
            dense_fallback,
            reused_selection,
            inner_products,
            merge: None,
        })
    }

    /// 设备执行（真实 Q/K/V DeviceSlice 版本）。`ctx.q/ctx.k` 只供主机路由，
    /// `q_dev/k_dev/v_dev/out_dev` 是驻留设备的 FP16 `[T,H,128]`。
    ///
    /// 错误条件：`ctx.dim ≠ 128`；配置了合并
    /// 参考执行，设备路径显式拒绝，不静默忽略）；策略/Selection 校验失败。
    #[allow(clippy::too_many_arguments)]
    pub fn execute_device_slices(
        &mut self,
        executor: &dyn SparseExecutor,
        ctx: &RouteContext<'_>,
        route_key: Option<RouteKey>,
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        stream: OnecatStream,
    ) -> Result<SparseRunReport> {
        if ctx.dim != 128 {
            return Err(Error::shape(format!(
                "SparseRunner 设备路径固定 head_dim=128，实际 {}",
                ctx.dim
            )));
        }
        if self.merge.is_some() {
            return Err(Error::spec(
                "SparseRunner 设备路径暂不支持 token 合并（合并计划仅主机参考执行）",
            ));
        }
        let tokens = ctx.tiles.tokens;
        let (planned, dense_fallback, reused_selection) = self.plan(ctx, route_key)?;
        let ratio = planned.ratio();
        match &planned {
            PlannedSparse::Common(selection) => executor.execute_device(
                q, k, v, out, ctx.tiles, selection, tokens, ctx.heads, ctx.scale, stream,
            )?,
            PlannedSparse::Veda(route) => VedaDeviceExecutor::new(route.clone()).execute_device(
                q,
                k,
                v,
                out,
                ctx.tiles,
                &route.selection,
                tokens,
                ctx.heads,
                ctx.scale,
                stream,
            )?,
        }
        Ok(SparseRunReport {
            planned,
            ratio,
            dense_fallback,
            reused_selection,
            inner_products: 0,
            merge: None,
        })
    }

    /// 视频局部相邻行合并 Q/K/V 后在合并序列上执行稠密注意力，再广播回原行；
    /// 合并率为零逐位走普通稀疏执行路径。
    ///
    /// 合并计划必须由 `hidden`（`[tokens, hidden_dim]`）构造；Q/K/V 行宽
    /// `heads·dim` 可与 hidden_dim 不同。错误条件：缺 `hidden`、网格不符、
    /// hidden 长度不符、执行器不支持合并后输入。
    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_with_merge(
        &mut self,
        executor: &dyn SparseExecutor,
        ctx: &RouteContext<'_>,
        route_key: Option<RouteKey>,
        v: &[f32],
        out: &mut [f32],
        hidden: &[f32],
        grid: [usize; 3],
    ) -> Result<SparseRunReport> {
        let config = match self.merge {
            Some(config) => config,
            None => return self.execute_host(executor, ctx, route_key, v, out),
        };
        let qk = match config.metric {
            merge::MergeMetric::Qk => Some((ctx.q, ctx.k)),
            merge::MergeMetric::Cosine => None,
        };
        let plan = merge::build_plan(&config, ctx.layout, grid, hidden, qk)?;
        let merge_report = MergeRunReport {
            original_tokens: plan.original_tokens,
            merged_tokens: plan.merged_tokens,
            merge_rate: plan.merge_rate(),
            quality: plan.quality.clone(),
            identity: plan.is_identity(),
        };
        if plan.is_identity() {
            let mut report = self.execute_host(executor, ctx, route_key, v, out)?;
            report.merge = Some(merge_report);
            return Ok(report);
        }
        let tokens = ctx.tiles.tokens;
        let row_width = ctx
            .heads
            .checked_mul(ctx.dim)
            .ok_or_else(|| Error::shape("合并注意力 heads·dim 溢出"))?;
        if ctx.q.len() != tokens * row_width
            || ctx.k.len() != tokens * row_width
            || v.len() != tokens * row_width
            || out.len() != tokens * row_width
        {
            return Err(Error::shape(
                "token 合并执行要求 q/k/v/out 为 [tokens, heads, dim] 且长度一致",
            ));
        }
        let qm = plan.apply_with_width(ctx.q, row_width)?;
        let km = plan.apply_with_width(ctx.k, row_width)?;
        let vm = plan.apply_with_width(v, row_width)?;
        let merged_tokens = plan.merged_tokens;
        let prefix = ctx
            .layout
            .segment(SegmentKind::Video)
            .start
            .min(merged_tokens);
        let block_size = ctx.tiles.block_tokens().max(1).min(merged_tokens.max(1));
        let merged_tiles = TileMap::linear(merged_tokens, block_size, prefix)?;
        let merged_selection = merged_tiles.full_selection();
        let mut merged_out = vec![0.0f32; merged_tokens * row_width];
        let inner_products = executor.execute_host(
            &qm,
            &km,
            &vm,
            &mut merged_out,
            &merged_tiles,
            &merged_selection,
            ctx.heads,
            ctx.dim,
            ctx.scale,
        )?;
        let restored = plan.restore_broadcast_with_width(&merged_out, row_width)?;
        out.copy_from_slice(&restored);
        Ok(SparseRunReport {
            planned: PlannedSparse::Common(merged_selection),
            ratio: 1.0,
            dense_fallback: true,
            reused_selection: false,
            inner_products,
            merge: Some(merge_report),
        })
    }

    /// 计划预览（不执行注意力）：返回合并计划与摘要。
    pub fn merge_plan(
        &self,
        layout: &crate::dit::layout::PackedLayout,
        grid: [usize; 3],
        hidden: &[f32],
        qk: Option<(&[f32], &[f32])>,
    ) -> Result<Option<MergePlan>> {
        match self.merge {
            Some(config) => Ok(Some(merge::build_plan(&config, layout, grid, hidden, qk)?)),
            None => Ok(None),
        }
    }
}

/// 便捷函数：仅执行无合并时自动选 `HostReferenceExecutor` / Veda。
pub fn execute_host_auto(
    runner: &mut SparseRunner,
    ctx: &RouteContext<'_>,
    route_key: Option<RouteKey>,
    v: &[f32],
    out: &mut [f32],
) -> Result<SparseRunReport> {
    runner.execute_host(&HostReferenceExecutor, ctx, route_key, v, out)
}

/// 设备计划审计入口。
pub fn audit_device_plan(
    tiles: &TileMap,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<device::DevicePlanAudit> {
    device::audit_uniform_plan(tiles, selection, tokens, heads)
}

/// 每头 tiling 设备计划审计入口。
pub fn audit_veda_device_plan(
    route: &VedaRoute,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<device::DevicePlanAudit> {
    device::audit_veda_plan(route, selection, tokens, heads)
}

/// 设备执行便捷入口：默认执行器为 `Sm70SparseExecutor`。
#[allow(clippy::too_many_arguments)]
pub fn execute_device_sm70(
    runner: &mut SparseRunner,
    ctx: &RouteContext<'_>,
    route_key: Option<RouteKey>,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    stream: OnecatStream,
) -> Result<SparseRunReport> {
    runner.execute_device_slices(&Sm70SparseExecutor, ctx, route_key, q, k, v, out, stream)
}
