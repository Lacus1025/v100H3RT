//! Refiner 每条件只算一次缓存。
//!
//! 键 = 底模指纹 + LoRA 代次 + 条件身份（条件 latent 内容指纹 +
//! 条件段布局）（[`RefinerKey`]）。LoRA 代次对齐
//! `lora::cache::GenerationCache::refiner_generation` 的语义：适配器/强度
//! 位模式任一变化即 +1（含「有适配器 → 无适配器」），键随之变化，旧条件
//! 结果自然失效。
//!
//! 不能跨步复用主干输出：步号不在键里（同一条件跨步复用），但作用域限定
//! Refiner 段——[`OutputScope::TrunkBlock`] 的登记被明确拒绝（测试验证），
//! 主干 block 输出不进本缓存（PIPELINE「只读条件每一步重新注入……不能
//! 缓存跨步主干 KV」）。
//!
//! 「每条件只算一次」：登记后同键（跨步）`needs_compute` 返回 false；
//! 键变化（条件/适配器代次/底模变化）返回 true。
//!
//! 所有权：持有每个条件的 Refiner 输出副本（主机 f32；设备侧 FP16 位
//! 模式，布局不变）；字节预算走 `ByteBudget`。

use std::collections::HashMap;

use crate::cache::{ByteBudget, CacheKey, EvictionPolicy, Fingerprint, KeyId};
use crate::error::{Error, Result};

/// Refiner 缓存版本（refiner 权重结构/输出布局语义变化时递增）。
pub const REFINER_VERSION: u32 = 1;

/// 输出作用域：只有 Refiner 段的条件输出可缓存。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputScope {
    /// 一个条件的 Refiner 段输出（可缓存）。
    RefinerCondition,
    /// 主干 block 输出（禁止缓存：主干不能跨步复用输出/KV）。
    TrunkBlock,
}

/// 条件段布局：条件 latent 在打包序列中的行段（左闭右开）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConditionLayout {
    /// 段起始行。
    pub start: u64,
    /// 段结束行（不含）。
    pub end: u64,
    /// 模态：0=视频 latent、1=音频 latent。
    pub modality: u8,
}

impl ConditionLayout {
    /// 段行数。
    pub fn rows(&self) -> u64 {
        self.end - self.start
    }

    /// 错误条件：end ≤ start。
    pub fn check(&self) -> Result<()> {
        if self.end <= self.start {
            return Err(Error::shape(format!(
                "条件段布局 {}..{} 为空（end 须大于 start）",
                self.start, self.end
            )));
        }
        Ok(())
    }
}

/// Refiner 缓存键（全键命中）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RefinerKey {
    /// 底模完整内容指纹。
    pub base: Fingerprint,
    /// LoRA 代次（`lora::cache` 的 `refiner_generation`：适配器/强度变化
    /// +1，「有 → 无适配器」同样 +1；无适配器时取当前代次值）。
    pub lora_generation: u64,
    /// 条件 latent 内容指纹。
    pub condition: Fingerprint,
    /// 条件段布局。
    pub layout: ConditionLayout,
    /// 版本。
    pub version: u32,
}

impl RefinerKey {
    /// 组装（便捷构造）。
    ///
    /// 错误条件：条件段布局为空。
    pub fn new(
        base: Fingerprint,
        lora_generation: u64,
        condition: Fingerprint,
        layout: ConditionLayout,
    ) -> Result<Self> {
        layout.check()?;
        Ok(Self {
            base,
            lora_generation,
            condition,
            layout,
            version: REFINER_VERSION,
        })
    }

    /// 组合成可组合键。
    pub fn cache_key(&self) -> CacheKey {
        CacheKey::empty()
            .fingerprint(self.base)
            .generation(self.lora_generation)
            .fingerprint(self.condition)
            .u64(self.layout.start)
            .u64(self.layout.end)
            .u64(u64::from(self.layout.modality))
            .version(self.version)
    }

    /// 规范 128 位摘要。
    pub fn digest(&self) -> Fingerprint {
        self.cache_key().fingerprint_of()
    }
}

/// 一个条件的 Refiner 输出（本卡视角；四卡各持一片时由调用方分别登记）。
#[derive(Clone, Debug)]
pub struct RefinerOutput {
    /// 精化后的条件状态，行主序 $[rows, hidden]$（主机 f32；
    /// 设备侧 FP16 位模式，布局不变）。
    pub data: Vec<f32>,
    /// 隐藏宽。
    pub hidden: usize,
    /// 条目 id（缓存内部记账，外部忽略）。
    id: KeyId,
}

impl RefinerOutput {
    /// 构造（条目 id 由缓存登记时分配）。
    pub fn new(data: Vec<f32>, hidden: usize) -> Self {
        Self {
            data,
            hidden,
            id: 0,
        }
    }

    /// 条件段行数。
    pub fn rows(&self) -> usize {
        self.data.len() / self.hidden
    }

    /// 存储字节（主机记账：f32 4B/元素）。
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// Refiner 每条件缓存（作用域限定 Refiner 段；主干输出明确不进本缓存）。
pub struct RefinerCache {
    budget: ByteBudget,
    entries: HashMap<RefinerKey, RefinerOutput>,
    next_id: KeyId,
}

impl RefinerCache {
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

    /// 是否需要计算（未驻留 = true）。
    pub fn needs_compute(&self, key: &RefinerKey) -> bool {
        !self.entries.contains_key(key)
    }

    /// 取输出（全键相等才命中）；命中更新访问顺序。
    pub fn get(&mut self, key: &RefinerKey) -> Option<&RefinerOutput> {
        if let Some(entry) = self.entries.get(key) {
            self.budget.touch(entry.id);
            return Some(entry);
        }
        None
    }

    /// 登记一个 Refiner 输出（同键覆盖）。
    ///
    /// 错误条件：
    /// - `scope == TrunkBlock`（主干 block 输出明确不进本缓存）；
    /// - data 长度不是 hidden 整数倍；
    /// - 单条目超预算（报申请量与规划上限）。
    pub fn insert(
        &mut self,
        scope: OutputScope,
        key: RefinerKey,
        output: RefinerOutput,
    ) -> Result<()> {
        if scope == OutputScope::TrunkBlock {
            return Err(Error::spec(
                "主干 block 输出禁止进入 Refiner 缓存（不能跨步复用主干输出）",
            ));
        }
        if key.layout.end <= key.layout.start {
            return Err(Error::shape("条件段布局为空"));
        }
        if output.hidden == 0 || output.data.len() % output.hidden != 0 {
            return Err(Error::shape(format!(
                "Refiner 输出 {} 不是隐藏宽 {} 的整数倍",
                output.data.len(),
                output.hidden
            )));
        }
        if let Some(existing) = self.entries.remove(&key) {
            self.budget.release(existing.id);
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let evicted = self.budget.track(id, output.bytes())?;
        for evicted_id in evicted {
            self.remove_by_id(evicted_id);
        }
        let mut entry = output;
        entry.id = id;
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
