//! 缓存与媒体：条件编码、适配器与媒体缓存。
//!
//! 公共基元（本文件）：
//! - [`CacheKey`]：可组合键（内容指纹 [u8;16] + 模板/格式版本 u32 + 代次 u64 + 通用参数），
//!   内容指纹直接复用 [`lora::fingerprint`] 的 FNV-1a 128（两个独立偏移基的 64 位
//!   FNV-1a 拼接，非密码学哈希，只为区分已知版本与检测内容变化）；
//! - [`Generation`]：单调代次，失效 = +1，永不回退；
//! - [`ByteBudget`]：字节上限 + 当前用量，超限按可配策略（FIFO/LRU）淘汰；
//! - [`InvalidateScope`]：失效作用域（哪些缓存域受影响）。
//!
//! 子模块（每项 D 任务一个，均为主机策略层，不假设 GPU 存在）：
//! - [`prompt_bpe`]：提示词 BPE 缓存；
//! - [`prefill_only`]：Qwen 因果 prefill-only 配置与校验；
//! - [`qwen_context`]：Qwen 未归一化 context 与标签缓存；
//! - [`refiner`]：Refiner 每条件只算一次缓存；
//! - [`latent`]：相同参考媒体 VAE latent 与静态输入投影缓存；
//! - [`chunked_fuse`]：Turbo LoRA 加载期分块融合计划与代次缓存；
//! - [`dual_gemm`]：低秩双 GEMM 挂载候选；
//! - [`video_tile`]：视频 VAE 空间 tile 与时间 chunk 流水计划；
//! - [`audio_seg`]：音频 VAE 分段卷积上下文计划；
//! - [`mux`]：视频回传与 CPU 编码并行计划。
//!
//! 约束：
//! - 对设备侧对象只依赖 trait/句柄抽象（`latent::LatentAsset`、`video_tile::VaeDecode`、
//!   `mux::Sink`），注释写明设备后端如何填充；本层不移动设备数据；
//! - 默认构建不依赖 CUDA、服务器绝对路径与外部 crate；
//! - 不以空测试、固定输出或放宽容差通过验收；不猜测 checkpoint 键、缩放因子、
//!   结构或数值，未知项报错。

pub mod audio_seg;
pub mod chunked_fuse;
pub mod dual_gemm;
pub mod latent;
pub mod mux;
pub mod prefill_only;
pub mod prompt_bpe;
pub mod qwen_context;
pub mod refiner;
pub mod video_tile;

/// 内容指纹基元（复用 `lora::fingerprint` 的 FNV-1a 128 实现，
/// 使 D 组各键与 `lora::cache` 的基模/适配器指纹同处一个 128 位空间）。
pub use crate::lora::fingerprint;
pub use crate::lora::fingerprint::{Fingerprint, Fnv128, fingerprint_bytes, fingerprint_file};

/// 缓存条目 id（各缓存单调分配，从 1 开始）。
pub type KeyId = u64;

/// 键片段（类型标签 + 载荷；顺序参与键相等性）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fragment {
    /// 内容指纹 [u8;16]（FNV-1a 128，见模块文档）。
    Fingerprint(Fingerprint),
    /// 模板/格式版本 u32（标签模板、编号规则、分片语义等变化时递增）。
    Version(u32),
    /// 代次 u64（见 [`Generation`]，失效 = +1）。
    Generation(u64),
    /// 通用整型参数（裁剪参数、计数、网格维数等）。
    U64(u64),
}

/// 可组合缓存键：有序片段序列。
///
/// 相等性 = 片段序列逐位相同（顺序敏感）；`merge` 把另一个键的全部片段
/// 按序追加，用于键嵌套。
/// `fingerprint_of` 产出规范 128 位摘要，供紧凑存储与跨模块比较。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    fragments: Box<[Fragment]>,
}

impl CacheKey {
    /// 空键。
    pub fn empty() -> Self {
        Self {
            fragments: Box::new([]),
        }
    }

    fn push(self, fragment: Fragment) -> Self {
        let mut fragments = self.fragments.into_vec();
        fragments.push(fragment);
        Self {
            fragments: fragments.into(),
        }
    }

    /// 追加内容指纹片段。
    pub fn fingerprint(self, value: Fingerprint) -> Self {
        self.push(Fragment::Fingerprint(value))
    }

    /// 追加模板/格式版本片段。
    pub fn version(self, value: u32) -> Self {
        self.push(Fragment::Version(value))
    }

    /// 追加代次片段。
    pub fn generation(self, value: u64) -> Self {
        self.push(Fragment::Generation(value))
    }

    /// 追加通用整型参数片段。
    pub fn u64(self, value: u64) -> Self {
        self.push(Fragment::U64(value))
    }

    /// 嵌套另一个键（按序追加其全部片段）。
    pub fn merge(self, other: CacheKey) -> Self {
        let mut fragments = self.fragments.into_vec();
        fragments.extend_from_slice(&other.fragments);
        Self {
            fragments: fragments.into(),
        }
    }

    /// 片段数（诊断用）。
    pub fn len(&self) -> usize {
        self.fragments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty()
    }

    /// 规范 128 位摘要：每片段喂「类型标签 + 载荷小端字节」，0xFF 分隔，
    /// 走 FNV-1a 128（确定性、无外部 crate）。
    pub fn fingerprint_of(&self) -> Fingerprint {
        let mut state = Fnv128::new();
        for (index, fragment) in self.fragments.iter().enumerate() {
            if index > 0 {
                state.update(&[0xFF]);
            }
            match fragment {
                Fragment::Fingerprint(bytes) => {
                    state.update(&[0]);
                    state.update(bytes);
                }
                Fragment::Version(value) => {
                    state.update(&[1]);
                    state.update(&value.to_le_bytes());
                }
                Fragment::Generation(value) => {
                    state.update(&[2]);
                    state.update(&value.to_le_bytes());
                }
                Fragment::U64(value) => {
                    state.update(&[3]);
                    state.update(&value.to_le_bytes());
                }
            }
        }
        state.finish()
    }
}

/// 单调代次。
///
/// 失效 = [`invalidate`](Self::invalidate)（+1，饱和）。代次只增不减、不重置
/// （重置只发生在整缓存重建）；新代次恒大于旧代次，因此「代次变化」⟺
/// 数值不同。u64 饱和后 `invalidate` 保持原值（实际不可达），调用方应重建缓存。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Generation {
    counter: u64,
}

impl Generation {
    /// 新缓存的初始代次（0）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 指定当前代次（从既有状态恢复）。
    pub fn from(counter: u64) -> Self {
        Self { counter }
    }

    /// 失效：代次 +1（饱和）。
    pub fn invalidate(&mut self) {
        self.counter = self.counter.saturating_add(1);
    }

    /// 当前代次值。
    pub fn current(&self) -> u64 {
        self.counter
    }

    /// 相对 `other` 是否变化（实际只增，故也等价于「已失效过」）。
    pub fn changed(&self, other: &Self) -> bool {
        self.counter != other.counter
    }
}

/// 超限淘汰策略。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// 按插入顺序淘汰（最旧优先）。
    #[default]
    Fifo,
    /// 按最后访问时间淘汰（最旧优先）；命中须 [`touch`](ByteBudget::touch)。
    Lru,
}

/// 字节预算：上限 + 当前用量 + 超限淘汰。
///
/// 纯主机侧记账：条目以 [`KeyId`] 标识（各缓存分配），字节数 = 该条目的
/// 存储字节（如 f32 主机数据按 4B/元素计；设备 FP16 按 2B/元素，由设备侧
/// 同接口另行记账）。`track` 超限按策略淘汰至用量 ≤ 上限；单条目自身超限
/// 时报「本次申请量与规划上限」（分配失败报告约定，AGENTS），不留存。
///
/// LRU 依赖 [`touch`](Self::touch) 更新访问顺序；FIFO 忽略 touch。
pub struct ByteBudget {
    limit: usize,
    used: usize,
    policy: EvictionPolicy,
    /// 插入顺序的条目（id + 最后访问 tick）。
    entries: Vec<(KeyId, u64)>,
    sizes: std::collections::HashMap<KeyId, usize>,
    tick: u64,
}

impl ByteBudget {
    /// 新建。
    ///
    /// 错误条件：上限为 0。
    pub fn new(limit: usize, policy: EvictionPolicy) -> Result<Self, crate::error::Error> {
        if limit == 0 {
            return Err(crate::error::Error::spec("字节预算上限须为正"));
        }
        Ok(Self {
            limit,
            used: 0,
            policy,
            entries: Vec::new(),
            sizes: std::collections::HashMap::new(),
            tick: 0,
        })
    }

    /// 规划上限（字节）。
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// 当前用量（字节）。
    pub fn used(&self) -> usize {
        self.used
    }

    /// 空闲量（上限 − 用量）。
    pub fn free(&self) -> usize {
        self.limit - self.used
    }

    /// 登记/更新条目字节数；超限按策略淘汰至用量 ≤ 上限。
    ///
    /// 同 id 重复登记视为原尺寸更新（不额外触发淘汰）。
    ///
    /// 返回本次触发淘汰的条目 id（调用方须同步移除对应缓存条目，
    /// 保持与预算记账一致）；未淘汰时为空。
    ///
    /// 错误条件：条目自身字节数超过上限（报申请量与规划上限，条目不留存、
    /// 用量不变）。
    pub fn track(&mut self, id: KeyId, bytes: usize) -> Result<Vec<KeyId>, crate::error::Error> {
        if bytes > self.limit {
            return Err(crate::error::Error::other(format!(
                "单条目 {bytes} 字节超过预算上限 {} 字节（本次申请 {bytes}，规划上限 {}）",
                self.limit, self.limit
            )));
        }
        let mut evicted = Vec::new();
        if let Some(size) = self.sizes.get_mut(&id) {
            self.used -= *size;
            *size = bytes;
            self.used += bytes;
            self.touch(id);
        } else {
            self.sizes.insert(id, bytes);
            self.used += bytes;
            self.tick = self.tick.saturating_add(1);
            self.entries.push((id, self.tick));
        }
        while self.used > self.limit {
            let Some((victim, _freed)) = self.evict_one() else {
                break;
            };
            evicted.push(victim);
        }
        Ok(evicted)
    }

    /// 更新最后访问（LRU 用；FIFO 为 no-op）。未知 id 忽略。
    pub fn touch(&mut self, id: KeyId) {
        if self.policy != EvictionPolicy::Lru {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        for entry in self.entries.iter_mut() {
            if entry.0 == id {
                entry.1 = self.tick;
                return;
            }
        }
    }

    /// 移除条目，返回释放字节（未知 id 返回 0）。
    pub fn release(&mut self, id: KeyId) -> usize {
        match self.sizes.remove(&id) {
            Some(bytes) => {
                self.used = self.used.saturating_sub(bytes);
                self.entries.retain(|(entry_id, _)| *entry_id != id);
                bytes
            }
            None => 0,
        }
    }

    /// 按策略淘汰一条，返回 (id, 释放字节)；空预算返回 None。
    pub fn evict_one(&mut self) -> Option<(KeyId, usize)> {
        let victim = match self.policy {
            EvictionPolicy::Fifo => self.entries.first().map(|(id, _)| *id),
            EvictionPolicy::Lru => self
                .entries
                .iter()
                .min_by_key(|(_, tick)| *tick)
                .map(|(id, _)| *id),
        }?;
        Some((victim, self.release(victim)))
    }

    /// 下一个将被淘汰的 id（报告用）；空预算返回 None。
    pub fn next_eviction(&self) -> Option<KeyId> {
        match self.policy {
            EvictionPolicy::Fifo => self.entries.first().map(|(id, _)| *id),
            EvictionPolicy::Lru => self
                .entries
                .iter()
                .min_by_key(|(_, tick)| *tick)
                .map(|(id, _)| *id),
        }
    }

    /// 驻留条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 当前策略。
    pub fn policy(&self) -> EvictionPolicy {
        self.policy
    }
}

/// 缓存域（各 D 项拥有的缓存）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheDomain {
    /// 提示词 BPE 缓存。
    PromptBpe,
    /// prefill-only 校验配置（配置级，失效 = 重新校验）。
    PrefillConfig,
    /// Qwen 未归一化 context 缓存。
    QwenContext,
    /// Refiner 每条件缓存。
    Refiner,
    /// latent 与静态投影缓存。
    LatentProjection,
    /// 代次融合结果缓存。
    FusedWeights,
    /// 双 GEMM 挂载计划。
    DualGemm,
    /// 视频 tile 流水计划（参数级）。
    VideoTile,
    /// 音频分段计划。
    AudioSegment,
    /// 封装队列与写状态（每请求重置）。
    Mux,
}

impl CacheDomain {
    const ALL: [CacheDomain; 10] = [
        CacheDomain::PromptBpe,
        CacheDomain::PrefillConfig,
        CacheDomain::QwenContext,
        CacheDomain::Refiner,
        CacheDomain::LatentProjection,
        CacheDomain::FusedWeights,
        CacheDomain::DualGemm,
        CacheDomain::VideoTile,
        CacheDomain::AudioSegment,
        CacheDomain::Mux,
    ];

    fn bit(self) -> u16 {
        1u16 << Self::ALL.iter().position(|d| *d == self).unwrap()
    }
}

/// 失效作用域：受影响的缓存域位集。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InvalidateScope(u16);

impl InvalidateScope {
    /// 空作用域（无缓存受影响）。
    pub fn none() -> Self {
        Self(0)
    }

    /// 全部 10 个缓存域（只置 10 个域位，`count` 恒为 10）。
    pub fn all() -> Self {
        let mut scope = Self(0);
        for domain in CacheDomain::ALL {
            scope = scope.insert(domain);
        }
        scope
    }

    /// 纯提示词变化（底模/适配器未变）。
    ///
    /// 对照 `lora::cache` 的 `prompt_generation` 语义：未修改 Qwen 的纯提示词
    /// 编码只在提示词内容变化时失效。
    pub fn prompt_change() -> Self {
        Self(CacheDomain::PromptBpe.bit() | CacheDomain::QwenContext.bit())
    }

    /// 适配器切换（适配器或强度位模式变化）。
    ///
    /// 对照 `lora::cache::GenerationCache`：`refiner_generation` 随适配器/强度
    pub fn adapter_change() -> Self {
        Self(
            CacheDomain::Refiner.bit()
                | CacheDomain::FusedWeights.bit()
                | CacheDomain::DualGemm.bit(),
        )
    }

    /// 条件（参考素材/条件 latent）变化。
    pub fn condition_change() -> Self {
        Self(CacheDomain::Refiner.bit() | CacheDomain::LatentProjection.bit())
    }

    /// 底模更换：全部缓存域（各缓存需整体重建）。
    pub fn base_change() -> Self {
        Self::all()
    }

    /// 加入一个缓存域。
    pub fn insert(self, domain: CacheDomain) -> Self {
        Self(self.0 | domain.bit())
    }

    /// 是否包含某缓存域。
    pub fn contains(&self, domain: CacheDomain) -> bool {
        self.0 & domain.bit() != 0
    }

    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    /// 作用域内缓存域个数。
    pub fn count(&self) -> usize {
        self.0.count_ones() as usize
    }
}
