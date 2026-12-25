//! Qwen 未归一化 context 与标签缓存。
//!
//! 键 = 底模指纹 + 提示词 BPE 缓存键 + 素材预处理参数（[`ContextKey`]）；
//! **不含** LoRA 指纹——纯提示词编码跨适配器切换可复用。对照
//! `lora::cache::GenerationCache` 的语义：`prompt_generation` 只在底模更换
//! （新建本缓存）时变化，适配器切换不动它；`refiner_generation` 才随
//! 适配器/强度变化。因此本缓存键只携带底模维度（`base` 指纹 + `generation`
//! 代次），LoRA 指纹永不进入键。
//!
//! 条目 = 未经最终 Norm 的 $[L, 5120]$ context + 逐 token 模态标签
//! （与 `text::qwen::Qwen::forward` 的输出语义一致：主机参考 f32，
//! 设备侧为 FP16 位模式，接口不变）。
//!
//! 视觉条件及其顺序变化必须失效：键嵌套提示词键，其中含每个视觉
//! 素材的内容指纹与数组顺序（任一素材变化即整体失效，说明见
//! [`super::prompt_bpe`] 模块文档）。

use std::collections::HashMap;

use crate::cache::{
    ByteBudget, CacheKey, EvictionPolicy, Fingerprint, Fnv128, KeyId, prompt_bpe::PromptKey,
};
use crate::error::{Error, Result};
use crate::text::{Tag, vision};

/// context 缓存版本（结构/输出布局语义变化时递增）。
pub const CONTEXT_VERSION: u32 = 1;

/// 视觉塔预处理参数
/// 与 `vision::VisionConfig` 的约定一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisionPreprocess {
    /// 视觉塔结构参数指纹（hidden/layers/heads/ffn/pos_grid/eps/gelu/rotary/
    /// deepstack，见 [`fingerprint_config`](Self::fingerprint_config)）。
    pub config: Fingerprint,
    /// ln epsilon（f32 位模式）。
    pub ln_eps_bits: u32,
    /// gelu 是否用 tanh 近似。
    pub gelu_tanh: bool,
}

impl VisionPreprocess {
    /// 确定性指纹一个 `vision::VisionConfig`（FNV-1a 128，同 `cache::CacheKey`
    /// 的 128 位空间）。
    pub fn fingerprint_config(config: &vision::VisionConfig) -> Fingerprint {
        let mut state = Fnv128::new();
        let feed = |state: &mut Fnv128, value: u64| {
            state.update(&value.to_le_bytes());
            state.update(&[0xFF]);
        };
        feed(&mut state, config.hidden as u64);
        feed(&mut state, config.out_dim as u64);
        feed(&mut state, config.layers as u64);
        feed(&mut state, config.heads as u64);
        feed(&mut state, config.head_dim as u64);
        feed(&mut state, config.ffn as u64);
        feed(&mut state, config.pos_grid as u64);
        feed(&mut state, config.ln_eps.to_bits() as u64);
        feed(&mut state, u64::from(config.gelu_tanh));
        feed(&mut state, config.rotary_theta.to_bits() as u64);
        match config.deepstack_layers {
            Some(layers) => {
                for layer in layers {
                    feed(&mut state, layer as u64);
                }
            }
            None => feed(&mut state, u64::MAX),
        }
        state.finish()
    }

    /// 组合成可组合键片段。
    pub fn cache_key(&self) -> CacheKey {
        CacheKey::empty()
            .fingerprint(self.config)
            .u64(u64::from(self.ln_eps_bits))
            .u64(u64::from(self.gelu_tanh))
    }
}

/// context 缓存键（全键命中）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ContextKey {
    /// 底模（Qwen 编码器）完整内容指纹。
    pub base: Fingerprint,
    /// 提示词 BPE 键：含素材内容/顺序/裁剪参数/tokenizer 版本。
    pub prompt: PromptKey,
    /// 视觉塔预处理参数。
    pub vision: VisionPreprocess,
    /// 模板/格式版本。
    pub version: u32,
    /// 底模代次（`lora::cache` 的 `prompt_generation` 语义：只随底模更换变化）。
    pub generation: u64,
}

impl ContextKey {
    /// 组装（便捷构造）。
    pub fn new(
        base: Fingerprint,
        prompt: PromptKey,
        vision_config: &vision::VisionConfig,
        generation: u64,
    ) -> Self {
        Self {
            base,
            prompt,
            vision: VisionPreprocess {
                config: VisionPreprocess::fingerprint_config(vision_config),
                ln_eps_bits: vision_config.ln_eps.to_bits(),
                gelu_tanh: vision_config.gelu_tanh,
            },
            version: CONTEXT_VERSION,
            generation,
        }
    }

    /// 组合成可组合键。
    pub fn cache_key(&self) -> CacheKey {
        CacheKey::empty()
            .fingerprint(self.base)
            .version(self.version)
            .generation(self.generation)
            .merge(self.vision.cache_key())
            .merge(self.prompt.cache_key())
    }

    /// 规范 128 位摘要。
    pub fn digest(&self) -> Fingerprint {
        self.cache_key().fingerprint_of()
    }
}

/// context 条目：$[L, hidden]$ 未归一化 context + 逐 token 模态标签。
#[derive(Clone, Debug)]
pub struct ContextEntry {
    /// 未经最终 Norm 的隐藏态，行主序 $[L, hidden]$（主机 f32；
    /// 设备侧为 FP16 位模式，布局不变）。
    pub context: Vec<f32>,
    /// 隐藏宽。
    pub hidden: usize,
    /// 逐 token 模态标签（长度 L；视觉占位 0、文本 1，不能全设为文本）。
    pub tags: Vec<Tag>,
    /// 登记时的代次。
    pub generation: u64,
    id: KeyId,
}

impl ContextEntry {
    /// token 数 L。
    pub fn length(&self) -> usize {
        self.context.len() / self.hidden
    }

    /// 存储字节（主机记账：f32 4B/元素 + 标签 1B）。
    pub fn bytes(&self) -> usize {
        self.context.len() * 4 + self.tags.len()
    }
}

/// Qwen context 缓存（全键命中）。
///
/// 键已含底模指纹与代次：适配器切换不影响本缓存（纯提示词编码复用，
/// 见模块文档）；底模更换后旧代次条目用
/// [`clear_before_generation`](Self::clear_before_generation) 释放。
pub struct ContextCache {
    budget: ByteBudget,
    entries: HashMap<ContextKey, ContextEntry>,
    next_id: KeyId,
}

impl ContextCache {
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
    pub fn get(&mut self, key: &ContextKey) -> Option<&ContextEntry> {
        if let Some(entry) = self.entries.get(key) {
            self.budget.touch(entry.id);
            return Some(entry);
        }
        None
    }

    /// 登记（同键覆盖）。
    ///
    /// 错误条件：context 长度不是 hidden 整数倍；标签数与 token 数不符；
    /// 单条目超预算。
    pub fn insert(
        &mut self,
        key: ContextKey,
        context: Vec<f32>,
        hidden: usize,
        tags: Vec<Tag>,
    ) -> Result<()> {
        if hidden == 0 || context.len() % hidden != 0 {
            return Err(Error::shape(format!(
                "context {} 不是隐藏宽 {hidden} 的整数倍",
                context.len()
            )));
        }
        if tags.len() != context.len() / hidden {
            return Err(Error::shape(format!(
                "标签数 {} 与 token 数 {} 不符",
                tags.len(),
                context.len() / hidden
            )));
        }
        if let Some(existing) = self.entries.remove(&key) {
            self.budget.release(existing.id);
        }
        let entry = ContextEntry {
            context,
            hidden,
            tags,
            generation: key.generation,
            id: self.next_id,
        };
        let bytes = entry.bytes();
        self.next_id = self.next_id.saturating_add(1);
        let evicted = self.budget.track(entry.id, bytes)?;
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

    /// 丢弃代次 < `generation` 的条目（底模更换后释放内存）。返回丢弃条数。
    pub fn clear_before_generation(&mut self, generation: u64) -> usize {
        let stale: Vec<ContextKey> = self
            .entries
            .keys()
            .filter(|key| key.generation < generation)
            .cloned()
            .collect();
        let count = stale.len();
        for key in stale {
            if let Some(entry) = self.entries.remove(&key) {
                self.budget.release(entry.id);
            }
        }
        count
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
