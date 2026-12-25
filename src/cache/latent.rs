//! 相同参考媒体 VAE latent 与静态输入投影缓存。
//!
//! 键 = latent 内容指纹 + 归一化版本 + 权重版本 + 采样模式 + 空间网格版本
//! （[`LatentKey`]）；条目 = latent 数据 + 静态投影结果（patch_proj 后
//! token 序列 $[\text{tokens}, hidden]$）。
//!
//! 两种引用形态的关系：
//! - 主机参考：对 `vae::latent` 的具体类型**只读**引用其公开 API 取网格与
//!   指纹素材——网格经 [`SpatialGrid::from_video`] /
//!   [`SpatialGrid::from_audio`]，归一化版本经
//!   [`normalization_fingerprint`]（对 `LatentStats` 的 mean/std 内容做
//!   FNV-1a 128）；
//! - 设备端：实现 [`LatentAsset`] trait（fingerprint/grid/bytes）
//!   设备 latent 经 [`LatentCache::register_asset`] 接入。本模块对设备
//!   数据不取指针、不做拷贝——数据移动属于设备后端，本层只做键、预算与
//!   生命周期。
//!
//! 约束：纯主机策略层；静态投影由调用方（patch_proj）未命中时计算并随条目
//! 登记；不假设 GPU 存在。

use std::collections::HashMap;

use crate::cache::{ByteBudget, CacheKey, EvictionPolicy, Fingerprint, Fnv128, KeyId};
use crate::error::{Error, Result};
use crate::vae::latent::{AudioGrid, LatentStats, VideoGrid};

/// 采样模式（latent 的消费方式：完整解码 / 分块解码）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleMode {
    /// 完整（不分块）解码。
    Full,
    /// 分块解码（空间 tile × 时间 chunk，见 `cache::video_tile` /
    /// `cache::audio_seg`）。
    Tiled,
}

/// 空间网格版本（视频 latent $[frames, h, w]$；音频退化 $(frames, 0, 0)$）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpatialGrid {
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
}

impl SpatialGrid {
    /// 从 `vae::latent::VideoGrid` 取网格（只读引用其公开字段）。
    pub fn from_video(grid: &VideoGrid) -> Self {
        Self {
            latent_frames: grid.latent_frames,
            latent_height: grid.latent_height,
            latent_width: grid.latent_width,
        }
    }

    /// 从 `vae::latent::AudioGrid` 取网格（高/宽退化为 0）。
    pub fn from_audio(grid: &AudioGrid) -> Self {
        Self {
            latent_frames: grid.frames,
            latent_height: 0,
            latent_width: 0,
        }
    }
}

/// 归一化版本：对 `LatentStats`（latent mean/std 统计）内容做确定性指纹。
///
/// 统计量任一变化（权重里的 `latents_mean`/`latents_std`）即版本变化，
/// 旧 latent/投影条目失效（归一化正逆变换各只做一次，版本必须固定在键里）。
pub fn normalization_fingerprint(stats: &LatentStats) -> Fingerprint {
    let mut state = Fnv128::new();
    let feed = |state: &mut Fnv128, value: f32| {
        state.update(&value.to_bits().to_le_bytes());
        state.update(&[0xFF]);
    };
    for &mean in &stats.mean {
        feed(&mut state, mean);
    }
    state.update(&[0xEE]);
    for &std in &stats.std {
        feed(&mut state, std);
    }
    state.finish()
}

/// latent 数据源 trait。
///
/// 主机参考可把「数据 + 网格」实现为它（见 tests/cache.rs 的合成实现）；
/// 设备端在设备句柄上实现：`fingerprint` 取宿主侧计算的完整内容指纹，
/// `grid` 取网格元数据，`bytes` 为 FP16 存储字节（2B/元素）。本模块只消费
/// trait 方法，不接触数据指针。
pub trait LatentAsset {
    /// 本 latent 的完整内容指纹。
    fn fingerprint(&self) -> Fingerprint;

    /// 空间网格版本。
    fn grid(&self) -> SpatialGrid;

    /// 存储字节（FP16，2B/元素），供 `ByteBudget` 记账。
    fn bytes(&self) -> usize;
}

/// latent 缓存键（全键命中）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LatentKey {
    /// latent 内容指纹。
    pub content: Fingerprint,
    /// 归一化版本（`LatentStats` 指纹，见 [`normalization_fingerprint`]）。
    pub normalization: Fingerprint,
    /// 权重版本（VAE 编码器 + patch_proj 权重的内容指纹）。
    pub weights: Fingerprint,
    /// 采样模式。
    pub mode: SampleMode,
    /// 空间网格版本。
    pub grid: SpatialGrid,
    /// 模板/格式版本。
    pub version: u32,
    /// 代次（请求/会话代次，失效 = +1）。
    pub generation: u64,
}

impl LatentKey {
    /// latent 缓存版本。
    pub const VERSION: u32 = 1;

    /// 组装（便捷构造）。
    pub fn new(
        content: Fingerprint,
        normalization: Fingerprint,
        weights: Fingerprint,
        mode: SampleMode,
        grid: SpatialGrid,
        generation: u64,
    ) -> Self {
        Self {
            content,
            normalization,
            weights,
            mode,
            grid,
            version: Self::VERSION,
            generation,
        }
    }

    /// 组合成可组合键。
    pub fn cache_key(&self) -> CacheKey {
        CacheKey::empty()
            .fingerprint(self.content)
            .fingerprint(self.normalization)
            .fingerprint(self.weights)
            .u64(u64::from(matches!(self.mode, SampleMode::Tiled)))
            .u64(self.grid.latent_frames as u64)
            .u64(self.grid.latent_height as u64)
            .u64(self.grid.latent_width as u64)
            .version(self.version)
            .generation(self.generation)
    }

    /// 规范 128 位摘要。
    pub fn digest(&self) -> Fingerprint {
        self.cache_key().fingerprint_of()
    }
}

/// latent 条目：latent 数据 + 静态投影结果。
#[derive(Clone, Debug)]
pub struct LatentEntry {
    /// latent 数据（主机参考 f32，布局与 `vae::latent` 一致；
    /// 设备侧为 FP16 位模式，布局不变）。
    pub latent: Vec<f32>,
    /// patch_proj 后的 token 序列，行主序 $[\text{tokens}, hidden]$。
    pub projected: Vec<f32>,
    /// 隐藏宽（projected 列数）。
    pub hidden: usize,
    /// 登记时的代次。
    pub generation: u64,
    id: KeyId,
}

impl LatentEntry {
    /// 构造（条目 id 与代次由缓存登记时分配；`generation` 初值 0）。
    pub fn new(latent: Vec<f32>, projected: Vec<f32>, hidden: usize) -> Self {
        Self {
            latent,
            projected,
            hidden,
            generation: 0,
            id: 0,
        }
    }

    /// token 数。
    pub fn tokens(&self) -> usize {
        self.projected.len() / self.hidden
    }

    /// 存储字节（主机记账：f32 4B/元素 × 两份数据）。
    pub fn bytes(&self) -> usize {
        (self.latent.len() + self.projected.len()) * 4
    }
}

/// latent 缓存（全键命中）。
///
/// 所有权：持有 latent 与投影数据副本（主机参考）；字节预算走 `ByteBudget`
/// （FIFO）。设备侧数据不进入本结构，只登记预算（见 `register_asset`）。
pub struct LatentCache {
    budget: ByteBudget,
    entries: HashMap<LatentKey, LatentEntry>,
    next_id: KeyId,
}

impl LatentCache {
    /// 新建（字节上限，FIFO 淘汰）。
    ///
    /// 错误条件：上限为 0。
    pub fn new(limit_bytes: usize) -> Result<Self> {
        Ok(Self {
            budget: ByteBudget::new(limit_bytes, EvictionPolicy::Fifo)?,
            entries: HashMap::new(),
            next_id: 1,
        })
    }

    /// 查询（全键相等才命中）；命中更新访问顺序。
    pub fn get(&mut self, key: &LatentKey) -> Option<&LatentEntry> {
        if let Some(entry) = self.entries.get(key) {
            self.budget.touch(entry.id);
            return Some(entry);
        }
        None
    }

    /// 登记（同键覆盖）。
    ///
    /// 错误条件：projected 长度不是 hidden 整数倍；单条目超预算。
    pub fn insert(&mut self, key: LatentKey, entry: LatentEntry) -> Result<()> {
        if entry.hidden == 0 || entry.projected.len() % entry.hidden != 0 {
            return Err(Error::shape(format!(
                "投影 {} 不是隐藏宽 {} 的整数倍",
                entry.projected.len(),
                entry.hidden
            )));
        }
        if let Some(existing) = self.entries.remove(&key) {
            self.budget.release(existing.id);
        }
        let mut entry = entry;
        entry.id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let evicted = self.budget.track(entry.id, entry.bytes())?;
        for evicted_id in evicted {
            self.remove_by_id(evicted_id);
        }
        self.entries.insert(key, entry);
        Ok(())
    }

    /// 按条目 id 移除缓存条目（预算淘汰联动；未知 id 忽略）。
    fn remove_by_id(&mut self, id: KeyId) {
        if let Some(key) = self
            .entries
            .iter()
            .find(|(_, entry)| entry.id == id)
            .map(|(key, _)| key.clone())
        {
            self.entries.remove(&key);
        }
    }

    /// 设备端接入：从 [`LatentAsset`] 登记。
    ///
    /// 键的 content/grid 必须与资产一致（调用方从资产组键），此处复核
    /// 一致性防误登记；预算按资产的 FP16 字节登记。
    ///
    /// 错误条件：键与资产指纹/网格不符。
    pub fn register_asset<A: LatentAsset>(
        &mut self,
        key: LatentKey,
        asset: &A,
        entry: LatentEntry,
    ) -> Result<()> {
        if key.content != asset.fingerprint() {
            return Err(Error::spec("latent 键的内容指纹与资产不符（误登记防护）"));
        }
        if key.grid != asset.grid() {
            return Err(Error::spec("latent 键的网格与资产不符（误登记防护）"));
        }
        self.insert(key, entry)
    }

    /// 驻留条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 字节预算视图。
    pub fn budget(&self) -> &ByteBudget {
        &self.budget
    }
}
