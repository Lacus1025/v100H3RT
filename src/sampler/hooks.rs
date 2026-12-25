//! 执行器缓存钩子：把主机侧门控/缓存策略接到真实 `Sampler` 与
//! `dit::block::forward` 逐层执行。
//!
//! 功能：
//! - TeaCache：`AdaptiveSampler` 在每步用调用方提供的实际调制输入
//!   （`ModulationProvider`）驱动 `ModulationGate`；命中时从 `ResidualCache`
//!   返回上一步完整速度，跳过真实 `Sampler::step`。未提供调制输入而启用
//!   报 Spec，不猜测调制表。
//! - TaylorSeer：同一 `AdaptiveSampler` 按真实 σ 序列调用
//!   `SeerPredictor`；Use 直接返回外推速度并记入速度历史，Refresh 才调用
//!   底层 `Sampler`。默认 `AdaptiveConfig::default()` 两项均关闭。
//! - First Block Cache：`LayerCacheExecutor::run` 先执行首层，按首层相对
//!   变化经 `FirstBlockPolicy::decide` 得 `BlockPlan`；跳过层回补上次真实
//!   `out - in` 残差，首块与末端层保持重算。
//! - 块组缓存：执行前后保留层，按 `BlockGroupCache::plan` 决定中段复用
//!   缓存残差或重算并 `store`；字节上限、刷新间隔与连续命中上限来自外置配置。
//! - `run_model_layers_cached` 把上述层钩子接到真实 `Weights`/`ModelSpec` 的
//!   `dit::block::forward` 循环。
//!
//! 约束：所有阈值外置且默认关闭（`AdaptiveConfig::default()` /
//! `LayerCacheExecutor::disabled()`）；缓存的是主机参考 f32 残差/速度，生产
//! FP16 设备执行器应复用同一策略对象并在设备端缓存 FP16 残差，本模块不含
//! CPU 生产回退。条件指纹变化时残差缓存与历史自动失效。

use crate::config::ModelSpec;
use crate::dit::block::forward as block_forward;
use crate::dit::model::Weights;
use crate::error::{Error, Result};
use crate::pipeline::execute::{SampleState, Sampler};
use crate::sampler::block_group::{BlockGroupCache, BlockGroupConfig, GroupReason};
use crate::sampler::first_block::{BlockPlan, DecisionHook, FirstBlockDigest, FirstBlockPolicy};
use crate::sampler::modulation::{ModulationGate, ResidualCache};
use crate::sampler::seer::{SeerDecision, SeerPredictor, SeerRefreshReason};

/// 外置参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeerSetup {
    pub order: usize,
    pub ratio_limit: f64,
    pub residual_limit: f64,
}

/// 配置；默认均关闭。
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct AdaptiveConfig {
    /// `Some(threshold)` 启用；阈值必须有限非负。`None` = 关闭。
    pub modulation_threshold: Option<f64>,
    /// `Some` 启用；`None` = 恒刷新（关闭）。
    pub seer: Option<SeerSetup>,
}

/// 实际调制输入提供者：返回本步模型使用的调制向量（f64 观察用）。
///
/// 默认执行器没有提供者时， 关闭；若启用却未提供真实调制输入
/// 返回 Spec，禁止用 σ 或猜测向量伪造 TeaCache 输入。
pub type ModulationProvider = Box<dyn for<'a> FnMut(&SampleState<'a>, f32) -> Vec<f64> + Send>;

/// 包装真实 `Sampler` 的执行器。
pub struct AdaptiveSampler {
    inner: Box<dyn Sampler>,
    gate: ModulationGate,
    residual_cache: ResidualCache,
    modulation_provider: Option<ModulationProvider>,
    seer: Option<SeerPredictor>,
    seer_setup: Option<SeerSetup>,
    sigmas: Vec<f32>,
    step_index: usize,
    condition_generation: u64,
    condition_fingerprint: Option<u64>,
    f04_skips: usize,
    f07_uses: usize,
    inner_forwards: usize,
}

impl AdaptiveSampler {
    /// 构造：底层采样器必填；配置默认关闭时行为与直接调用底层逐步一致。
    ///
    /// 错误条件：阈值非法； order/limits 非法。
    pub fn new(inner: Box<dyn Sampler>, config: AdaptiveConfig) -> Result<Self> {
        let gate = match config.modulation_threshold {
            Some(threshold) => ModulationGate::with_threshold(threshold)?,
            None => ModulationGate::disabled(),
        };
        let seer = match config.seer {
            Some(setup) => Some(SeerPredictor::new(
                setup.order,
                setup.ratio_limit,
                setup.residual_limit,
            )?),
            None => None,
        };
        Ok(Self {
            inner,
            gate,
            residual_cache: ResidualCache::new(),
            modulation_provider: None,
            seer,
            seer_setup: config.seer,
            sigmas: Vec::new(),
            step_index: 0,
            condition_generation: 1,
            condition_fingerprint: None,
            f04_skips: 0,
            f07_uses: 0,
            inner_forwards: 0,
        })
    }

    /// 注入实际调制输入提供者（例如从 `ConditionalStepTimesteps::time_embedding`
    /// 与当前条件调制行得到的向量）。 启用时必须注入。
    pub fn with_modulation_provider(mut self, provider: ModulationProvider) -> Self {
        self.modulation_provider = Some(provider);
        self
    }

    /// 当前配置是否启用了任一跨步策略。
    pub fn is_enabled(&self) -> bool {
        self.gate.is_enabled() || self.seer.is_some()
    }

    /// 实际跳过底层前向的次数。
    pub fn f04_skips(&self) -> usize {
        self.f04_skips
    }

    /// 实际采用外推的次数。
    pub fn f07_uses(&self) -> usize {
        self.f07_uses
    }

    /// 底层真实 `Sampler::step` 的调用次数。
    pub fn inner_forwards(&self) -> usize {
        self.inner_forwards
    }

    /// 显式令跨步缓存失效（条件代次变化/切换工作流时调用）。
    pub fn invalidate(&mut self) {
        self.condition_generation = self.condition_generation.saturating_add(1);
        self.residual_cache.invalidate();
        self.sigmas.clear();
        if let Some(setup) = self.seer_setup {
            if let Ok(reset) =
                SeerPredictor::new(setup.order, setup.ratio_limit, setup.residual_limit)
            {
                self.seer = Some(reset);
            }
        }
    }

    fn observe_condition(&mut self, state: &SampleState<'_>) {
        if !self.is_enabled() {
            return;
        }
        let fingerprint = condition_fingerprint(state);
        match self.condition_fingerprint {
            Some(previous) if previous == fingerprint => {}
            Some(_) => {
                self.invalidate();
                self.condition_fingerprint = Some(fingerprint);
            }
            None => self.condition_fingerprint = Some(fingerprint),
        }
    }

    fn cache_and_advance(
        &mut self,
        sigma: f32,
        video: Vec<f32>,
        audio: Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>) {
        self.residual_cache.store(
            self.step_index,
            self.condition_generation,
            &[video.clone(), audio.clone()],
        );
        self.sigmas.push(sigma);
        if self.sigmas.len() > 2 {
            self.sigmas.remove(0);
        }
        self.step_index += 1;
        if self.gate.is_enabled() {
            self.gate.note_forward();
        }
        (video, audio)
    }
}

impl Sampler for AdaptiveSampler {
    fn step(&mut self, sigma: f32, state: &SampleState<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        self.observe_condition(state);

        // 先观察实际调制输入；命中上一残差且 step 连续时直接复用。
        if self.gate.is_enabled() {
            let provider = self.modulation_provider.as_mut().ok_or_else(|| {
                Error::spec("TeaCache 已启用但未提供实际调制输入（with_modulation_provider）")
            })?;
            let modulation = provider(state, sigma);
            let decision = self.gate.observe(&modulation);
            if decision.skip {
                if let Some(cached) = self
                    .residual_cache
                    .get(self.step_index, self.condition_generation)
                {
                    if cached.len() == 2 {
                        let video = cached[0].clone();
                        let audio = cached[1].clone();
                        // 跳过步延续“上一真实前向速度”的可用窗口，使连续复用
                        // 仍满足 ResidualCache 的相邻步号约束。
                        self.residual_cache.store(
                            self.step_index,
                            self.condition_generation,
                            &[video.clone(), audio.clone()],
                        );
                        self.step_index += 1;
                        self.sigmas.push(sigma);
                        if self.sigmas.len() > 2 {
                            self.sigmas.remove(0);
                        }
                        self.f04_skips += 1;
                        return Ok((video, audio));
                    }
                }
            }
        }

        // 历史不足/步长突变/不稳定时 Refresh；默认关闭恒 Refresh。
        let seer_decision = if let Some(predictor) = self.seer.as_ref() {
            let current = sigma as f64;
            let prev = self.sigmas.last().copied().unwrap_or(sigma) as f64;
            let prev2 = self
                .sigmas
                .get(self.sigmas.len().saturating_sub(2))
                .copied()
                .unwrap_or(sigma) as f64;
            Some(predictor.predict(current, prev, prev2))
        } else {
            None
        };
        match seer_decision {
            Some(SeerDecision::Use { predicted, .. }) => {
                if let Some(predictor) = self.seer.as_mut() {
                    predictor.record(predicted.clone());
                }
                let len = predicted.len();
                // 安全拆分：视频/音频长度信息在缓存里，若首步已缓存则等长。
                let (video, audio) = self.split_cached_velocity(predicted, len)?;
                self.f07_uses += 1;
                Ok(self.cache_and_advance(sigma, video, audio))
            }
            Some(SeerDecision::Refresh(_)) | None => {
                let (video, audio) = self.inner.step(sigma, state)?;
                self.inner_forwards += 1;
                if let Some(predictor) = self.seer.as_mut() {
                    let mut velocity = Vec::with_capacity(video.len() + audio.len());
                    velocity.extend_from_slice(&video);
                    velocity.extend_from_slice(&audio);
                    predictor.record(velocity);
                }
                Ok(self.cache_and_advance(sigma, video, audio))
            }
        }
    }

    fn refiner_artifact(&mut self, context: &[f32]) -> Result<Vec<f32>> {
        self.inner.refiner_artifact(context)
    }

    fn spec(&self) -> ModelSpec {
        self.inner.spec()
    }

    fn shifts(&self) -> (f32, f32) {
        self.inner.shifts()
    }
}

impl AdaptiveSampler {
    /// 外推向量按上一步真实视频/音频长度拆分。历史不足时已 Refresh
    /// 因此 Use 时缓存里必然有上一步速度；若没有则报内部形状错误。
    fn split_cached_velocity(
        &self,
        predicted: Vec<f32>,
        total: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let previous = self
            .residual_cache
            .get(self.step_index, self.condition_generation);
        let (video_len, audio_len) = match previous {
            Some(rows) if rows.len() == 2 => (rows[0].len(), rows[1].len()),
            _ => {
                // 一阶首步不会走到 Use（历史不足）；二阶同样需要历史。
                return Err(Error::other(
                    "TaylorSeer 外推缺少上一步视频/音频长度（内部状态不一致）",
                ));
            }
        };
        if video_len + audio_len != total || predicted.len() != total {
            return Err(Error::shape(format!(
                "外推速度长度 {} ≠ 视频 {} + 音频 {}",
                predicted.len(),
                video_len,
                audio_len
            )));
        }
        let audio = predicted[video_len..].to_vec();
        let video = predicted[..video_len].to_vec();
        Ok((video, audio))
    }
}

/// 条件指纹（FNV-1a 64）：context、目标 latent 形状与条件 latent 内容、
/// refiner 内容任一变化都使跨步缓存失效。
fn condition_fingerprint(state: &SampleState<'_>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for &dim in state
        .video_shape
        .iter()
        .chain(state.audio_shape.iter())
        .chain(std::iter::once(&state.conditions.len()))
    {
        feed(&(dim as u64).to_le_bytes());
    }
    let feed_f32 = |slice: &[f32], feed: &mut dyn FnMut(&[u8])| {
        for value in slice {
            feed(&value.to_bits().to_le_bytes());
        }
    };
    feed_f32(state.context, &mut feed);
    feed_f32(state.video, &mut feed);
    feed_f32(state.audio, &mut feed);
    if let Some(refiner) = state.refiner {
        feed(&[1]);
        feed_f32(refiner, &mut feed);
    } else {
        feed(&[0]);
    }
    for condition in state.conditions {
        feed(&condition.kind.kind_bytes());
        if let Some((video, shape)) = condition.video {
            feed(&[1]);
            for &dim in &shape {
                feed(&(dim as u64).to_le_bytes());
            }
            feed_f32(video, &mut feed);
        } else {
            feed(&[0]);
        }
        if let Some((audio, shape)) = condition.audio {
            feed(&[1]);
            for &dim in &shape {
                feed(&(dim as u64).to_le_bytes());
            }
            feed_f32(audio, &mut feed);
        } else {
            feed(&[0]);
        }
    }
    hash
}

trait ConditionKindBytes {
    fn kind_bytes(&self) -> [u8; 9];
}

impl ConditionKindBytes for crate::pipeline::execute::ConditionKind {
    fn kind_bytes(&self) -> [u8; 9] {
        let mut out = [0u8; 9];
        match self {
            Self::Reference => out[0] = 1,
            Self::Keyframe { frame_index } => {
                out[0] = 2;
                out[1..].copy_from_slice(&(*frame_index as u64).to_le_bytes());
            }
        }
        out
    }
}

/// 层缓存策略配置；默认关闭，参数全部外置未标定。
#[derive(Clone, Copy, Debug)]
pub enum LayerCacheConfig {
    Disabled,
    FirstBlock(FirstBlockPolicy),
    BlockGroup(BlockGroupConfig),
}

impl Default for LayerCacheConfig {
    fn default() -> Self {
        Self::Disabled
    }
}

/// 逐层执行报告。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerRunReport {
    pub hidden: Vec<f32>,
    pub recomputed: Vec<usize>,
    pub reused: Vec<usize>,
    pub first_block_delta: Option<f64>,
    pub group_reason: Option<GroupReason>,
    pub evicted_groups: usize,
}

enum CacheStrategy {
    Disabled,
    FirstBlock {
        policy: FirstBlockPolicy,
        previous_first: Option<Vec<f32>>,
        deltas: Vec<Vec<f32>>,
    },
    BlockGroup(BlockGroupCache),
}

/// 实际层循环缓存钩子。
pub struct LayerCacheExecutor {
    strategy: CacheStrategy,
}

impl LayerCacheExecutor {
    /// 由外置配置构造；默认 Disabled 恒重算。
    pub fn from_config(config: LayerCacheConfig) -> Result<Self> {
        let strategy = match config {
            LayerCacheConfig::Disabled => CacheStrategy::Disabled,
            LayerCacheConfig::FirstBlock(policy) => CacheStrategy::FirstBlock {
                policy,
                previous_first: None,
                deltas: Vec::new(),
            },
            LayerCacheConfig::BlockGroup(config) => {
                CacheStrategy::BlockGroup(BlockGroupCache::new(config)?)
            }
        };
        Ok(Self { strategy })
    }

    /// 默认关闭（所有层重算）。
    pub fn disabled() -> Self {
        Self {
            strategy: CacheStrategy::Disabled,
        }
    }

    /// 仅策略。
    pub fn first_block(policy: FirstBlockPolicy) -> Self {
        Self {
            strategy: CacheStrategy::FirstBlock {
                policy,
                previous_first: None,
                deltas: Vec::new(),
            },
        }
    }

    /// 仅配置（校验失败在调用 `next` 前由本方法返回）。
    pub fn block_group(config: BlockGroupConfig) -> Result<Self> {
        Ok(Self {
            strategy: CacheStrategy::BlockGroup(BlockGroupCache::new(config)?),
        })
    }

    /// 运行逐层执行钩子。`run_layer(layer, input)` 必须返回与 `input` 等长的
    /// 真实层输出（通常为 `dit::block::forward`）。`step` 单调步号。
    ///
    /// 错误条件：层输出长度不符； 缓存残差与当前隐藏宽度不符；策略内部
    /// 状态缺失（不会静默跳层）。
    pub fn run<F>(
        &mut self,
        step: usize,
        layers: usize,
        initial: &[f32],
        mut run_layer: F,
    ) -> Result<LayerRunReport>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>>,
    {
        match &mut self.strategy {
            CacheStrategy::Disabled => run_plain(layers, initial, &mut run_layer, None, None, 0),
            CacheStrategy::FirstBlock {
                policy,
                previous_first,
                deltas,
            } => {
                if !policy.is_enabled() || layers == 0 {
                    return run_plain(layers, initial, &mut run_layer, None, None, 0);
                }
                let width = initial.len();
                let cache_ready =
                    deltas.len() == layers && deltas.iter().all(|delta| delta.len() == width);
                let mut hidden = initial.to_vec();
                let first_out = checked_layer(&mut run_layer, 0, &hidden)?;
                let digest = FirstBlockDigest {
                    step,
                    delta: previous_first.as_deref().map_or(0.0, |prev| {
                        FirstBlockDigest::relative_delta(prev, &first_out)
                    }),
                };
                *previous_first = Some(first_out.clone());
                if cache_ready {
                    let plan = policy.decide(&digest, layers);
                    if plan.recompute.len() != layers {
                        return Err(Error::other(format!(
                            "BlockPlan 长度 {} ≠ 层数 {layers}",
                            plan.recompute.len()
                        )));
                    }
                    if deltas.len() != layers {
                        deltas.resize_with(layers, Vec::new);
                    }
                    deltas[0] = difference(&first_out, &hidden);
                    let mut recomputed = vec![0usize];
                    let mut reused = Vec::new();
                    let mut current = first_out;
                    for layer in 1..layers {
                        if plan.recompute[layer] {
                            let output = checked_layer(&mut run_layer, layer, &current)?;
                            deltas[layer] = difference(&output, &current);
                            current = output;
                            recomputed.push(layer);
                        } else {
                            let delta = &deltas[layer];
                            if delta.len() != current.len() {
                                return Err(Error::shape(format!(
                                    "缓存层 {layer} 残差长度 {} ≠ 隐藏长度 {}",
                                    delta.len(),
                                    current.len()
                                )));
                            }
                            for (value, residual) in current.iter_mut().zip(delta) {
                                *value += *residual;
                            }
                            reused.push(layer);
                        }
                    }
                    return Ok(LayerRunReport {
                        hidden: current,
                        recomputed,
                        reused,
                        first_block_delta: Some(digest.delta),
                        group_reason: None,
                        evicted_groups: 0,
                    });
                }
                // 首步无层残差缓存：强制全重算并填充残差，绝不跳过。
                let mut recomputed = Vec::with_capacity(layers);
                let mut current = first_out;
                deltas.clear();
                deltas.resize_with(layers, Vec::new);
                for layer in 0..layers {
                    if layer == 0 {
                        recomputed.push(0);
                        deltas[0] = difference(&current, initial);
                        continue;
                    }
                    let output = checked_layer(&mut run_layer, layer, &current)?;
                    deltas[layer] = difference(&output, &current);
                    current = output;
                    recomputed.push(layer);
                }
                let _ = &mut hidden;
                Ok(LayerRunReport {
                    hidden: current,
                    recomputed,
                    reused: Vec::new(),
                    first_block_delta: Some(digest.delta),
                    group_reason: None,
                    evicted_groups: 0,
                })
            }
            CacheStrategy::BlockGroup(cache) => {
                let Some(middle) = cache.middle_range(layers) else {
                    return run_plain(layers, initial, &mut run_layer, None, None, 0);
                };
                let decision = cache.plan(step, layers);
                if decision.reuse {
                    let cached = cache.get().ok_or_else(|| {
                        Error::other("计划复用但缓存残差不存在（内部状态不一致）")
                    })?;
                    if cached.len() != middle.len() {
                        return Err(Error::shape(format!(
                            "缓存中段层数 {} ≠ 当前中段层数 {}",
                            cached.len(),
                            middle.len()
                        )));
                    }
                    let mut current = initial.to_vec();
                    let mut recomputed = Vec::new();
                    let mut reused = Vec::new();
                    for layer in 0..layers {
                        if middle.contains(&layer) {
                            let delta = &cached[layer - middle.start];
                            if delta.len() != current.len() {
                                return Err(Error::shape(format!(
                                    "F06 缓存层 {layer} 残差长度 {} ≠ 隐藏长度 {}",
                                    delta.len(),
                                    current.len()
                                )));
                            }
                            for (value, residual) in current.iter_mut().zip(delta) {
                                *value += *residual;
                            }
                            reused.push(layer);
                        } else {
                            current = checked_layer(&mut run_layer, layer, &current)?;
                            recomputed.push(layer);
                        }
                    }
                    return Ok(LayerRunReport {
                        hidden: current,
                        recomputed,
                        reused,
                        first_block_delta: None,
                        group_reason: Some(decision.reason),
                        evicted_groups: 0,
                    });
                }

                let mut current = initial.to_vec();
                let mut recomputed = Vec::with_capacity(layers);
                let mut residuals = Vec::with_capacity(middle.len());
                for layer in 0..layers {
                    let output = checked_layer(&mut run_layer, layer, &current)?;
                    if middle.contains(&layer) {
                        residuals.push(difference(&output, &current));
                    }
                    current = output;
                    recomputed.push(layer);
                }
                let bytes = residuals
                    .iter()
                    .map(|row| row.len() * std::mem::size_of::<u16>())
                    .sum();
                let evicted_groups = cache.store(step, &residuals, bytes);
                Ok(LayerRunReport {
                    hidden: current,
                    recomputed,
                    reused: Vec::new(),
                    first_block_delta: None,
                    group_reason: Some(decision.reason),
                    evicted_groups,
                })
            }
        }
    }
}

fn checked_layer<F>(run_layer: &mut F, layer: usize, input: &[f32]) -> Result<Vec<f32>>
where
    F: FnMut(usize, &[f32]) -> Result<Vec<f32>>,
{
    let output = run_layer(layer, input)?;
    if output.len() != input.len() {
        return Err(Error::shape(format!(
            "层 {layer} 输出长度 {} ≠ 输入长度 {}",
            output.len(),
            input.len()
        )));
    }
    Ok(output)
}

fn difference(output: &[f32], input: &[f32]) -> Vec<f32> {
    output
        .iter()
        .zip(input)
        .map(|(&out, &inp)| out - inp)
        .collect()
}

fn run_plain<F>(
    layers: usize,
    initial: &[f32],
    run_layer: &mut F,
    first_block_delta: Option<f64>,
    group_reason: Option<GroupReason>,
    evicted_groups: usize,
) -> Result<LayerRunReport>
where
    F: FnMut(usize, &[f32]) -> Result<Vec<f32>>,
{
    let mut current = initial.to_vec();
    let mut recomputed = Vec::with_capacity(layers);
    for layer in 0..layers {
        current = checked_layer(run_layer, layer, &current)?;
        recomputed.push(layer);
    }
    Ok(LayerRunReport {
        hidden: current,
        recomputed,
        reused: Vec::new(),
        first_block_delta,
        group_reason,
        evicted_groups,
    })
}

/// 把层缓存钩子接到真实模型逐层前向（`dit::block::forward`）。
///
/// 输入布局同 `dit::block::forward`：`hidden [T,hidden]`、`rows [T]`、
/// `angles [T,3×频率数]`、`time_embedding [n_t,rank]`。返回最终隐藏态与逐层
/// 重算/复用记录；默认关闭时与按层直接调用 `block_forward` 逐位一致。
pub fn run_model_layers_cached(
    weights: &Weights,
    spec: &ModelSpec,
    hooks: &mut LayerCacheExecutor,
    step: usize,
    hidden: &[f32],
    rows: &[usize],
    angles: &[f32],
    time_embedding: &[f32],
) -> Result<LayerRunReport> {
    hooks.run(step, spec.layers, hidden, |layer, input| {
        block_forward(weights, spec, layer, input, rows, angles, time_embedding)
    })
}

// 让未直接使用的 seer 返回原因类型保持 API 可见性检查。
#[allow(dead_code)]
fn _refresh_reason_is_public(reason: SeerRefreshReason) -> SeerRefreshReason {
    reason
}

// 编译期确认 `BlockPlan` 决策钩子接口仍可被外部复用。
#[allow(dead_code)]
fn _block_plan_all(layers: usize) -> BlockPlan {
    BlockPlan::all(layers)
}
