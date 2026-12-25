//! 提示词 BPE 缓存。
//!
//! 键 = 源内容指纹 + 裁剪参数 + 素材顺序 + tokenizer 版本（[`PromptKey`]）；
//! 条目 = token ID 序列 + 模态标签 + 位置元数据（`text::bpe::PromptTokens`）。
//! 命中要求全键相等；任一素材变化即整体失效——理由：Picture/Video/Audio
//! 标签按素材数组顺序从 1 编号（`text::bpe::h3_prompt`），素材的增删、换位
//! 或替换都会改变其后所有标签的编号与位置表，前缀部分复用会混入两套编号
//! 体系，因此不做部分失效。
//!
//! tokenizer 版本：`text::bpe::Tokenizer` 未暴露版本标识，按 AGENTS 约定用
//! 「来源标识 + 内容指纹」表达（词表/merges 文件指纹）：
//! - 内置 H3 词表（`Tokenizer::h3`）= `text::bpe::MERGES` 常量的内容指纹
//!   （词表由该 merges 文本唯一决定，等价于固定词表文件指纹）；
//! - 文件词表（`Tokenizer::h3_file`）= merges 文件全内容指纹
//!   （`fingerprint_file`，1 MiB 分块流式）。
//!
//! 约束：纯主机策略层。缓存只保存 `h3_prompt` 的结果，不运行 BPE（调用方
//! 未命中时计算并经 `insert` 登记）；字节预算按 [`entry_bytes`] 记账。

use std::collections::HashMap;
use std::path::Path;

use crate::cache::{
    ByteBudget, CacheKey, EvictionPolicy, Fingerprint, KeyId, fingerprint_bytes, fingerprint_file,
};
use crate::error::Result;
use crate::text::bpe::{LabelSpec, PromptTokens};

/// 标签模板/编号规则版本：模板串或编号规则变化时递增，使旧键失效。
pub const TEMPLATE_VERSION: u32 = 1;

/// tokenizer 版本 = 来源标识 + 内容指纹（见模块文档）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TokenizerVersion {
    /// 词表/merges 内容指纹。
    fingerprint: Fingerprint,
    /// 来源标识（内置常量名或文件路径，诊断用）。
    source: String,
}

impl TokenizerVersion {
    /// 内置 H3 词表（`text::bpe::Tokenizer::h3`，`MERGES` 常量）。
    pub fn builtin_h3() -> Self {
        Self {
            fingerprint: fingerprint_bytes(crate::text::bpe::MERGES.as_bytes()),
            source: "builtin:src/text/bpe/merges.txt".to_owned(),
        }
    }

    /// 运行时 merges 文件（全内容指纹）。
    ///
    /// 错误条件：文件不可读。
    pub fn file(path: &Path) -> Result<Self> {
        Ok(Self {
            fingerprint: fingerprint_file(path)?,
            source: path.display().to_string(),
        })
    }

    pub fn fingerprint(&self) -> &Fingerprint {
        &self.fingerprint
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}

/// 单个素材键：类型 + 内容指纹 + 几何/时序参数。
///
/// 素材顺序由其在 [`PromptKey::materials`] 中的位置表达（参与键相等性）。
#[derive(Clone, Debug)]
pub struct MaterialKey {
    /// 0=Picture、1=Video、2=Audio（与 `text::bpe::Material` 的枚举序一致）。
    pub kind: u8,
    /// 素材源内容指纹（文件字节；音频波形不进 Qwen，取源文件指纹）。
    pub content: Fingerprint,
    /// 空间网格（高、宽，latent 单位）；音频为 (0, 0)。
    pub grid: (usize, usize),
    /// 参考视频双帧块数（决定时间戳标签数量）；图/音频为 0。
    pub blocks: usize,
    /// 每块时间戳（秒，f32 位模式参与键），长度 = blocks；图/音频为空。
    pub times: Vec<f32>,
    /// 视频是否带对应音轨（音轨标签在视频标签之前）。
    pub audio: bool,
}

// f32 不实现 Eq/Hash：times 按位模式（to_bits）参与相等性与哈希，
// 键语义 = 位模式精确相等（NaN 位模式互异，符合「全键相等」约定）。
impl PartialEq for MaterialKey {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.content == other.content
            && self.grid == other.grid
            && self.blocks == other.blocks
            && self.audio == other.audio
            && self.times.len() == other.times.len()
            && self
                .times
                .iter()
                .zip(&other.times)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for MaterialKey {}

impl std::hash::Hash for MaterialKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.content.hash(state);
        self.grid.hash(state);
        self.blocks.hash(state);
        self.audio.hash(state);
        self.times.len().hash(state);
        for second in &self.times {
            second.to_bits().hash(state);
        }
    }
}

impl MaterialKey {
    /// 静图素材键。
    pub fn picture(content: Fingerprint, grid: (usize, usize)) -> Self {
        Self {
            kind: 0,
            content,
            grid,
            blocks: 0,
            times: Vec::new(),
            audio: false,
        }
    }

    /// 参考视频素材键。
    pub fn video(content: Fingerprint, grid: (usize, usize), times: Vec<f32>, audio: bool) -> Self {
        Self {
            kind: 1,
            content,
            grid,
            blocks: times.len(),
            times,
            audio,
        }
    }

    /// 独立音频素材键（无网格）。
    pub fn audio(content: Fingerprint) -> Self {
        Self {
            kind: 2,
            content,
            grid: (0, 0),
            blocks: 0,
            times: Vec::new(),
            audio: false,
        }
    }
}

/// 裁剪/预处理参数（对应 `text::display` 的展示预处理选项）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PreprocessParams {
    /// 奇数尾块处理（`text::display::OddTail` 的枚举序：0=DuplicateLast、
    /// 1=DropLast）。
    pub odd_tail: u8,
    /// 参考视频抽帧步长（`display::SAMPLE_STRIDE`，默认 12）。
    pub sample_stride: u32,
    /// 空间 merge 因子（`display::MERGE`，默认 2）。
    pub merge: u32,
    /// 时间帧对长度（`display::TEMPORAL`，默认 2）。
    pub temporal: u32,
}

impl PreprocessParams {
    /// H3 默认参数（取 `text::display` 常量）。
    pub fn h3_default() -> Self {
        Self {
            odd_tail: 0,
            sample_stride: crate::text::display::SAMPLE_STRIDE as u32,
            merge: crate::text::display::MERGE as u32,
            temporal: crate::text::display::TEMPORAL as u32,
        }
    }
}

/// 提示词 BPE 缓存键（全键；任一字段变化 = 未命中）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PromptKey {
    /// 提示词正文内容指纹。
    pub prompt: Fingerprint,
    /// 标签模板指纹（`LabelSpec` 四个模板串）。
    pub labels: Fingerprint,
    /// 裁剪/预处理参数。
    pub preprocess: PreprocessParams,
    /// 素材（请求数组顺序；顺序参与键）。
    pub materials: Vec<MaterialKey>,
    /// tokenizer 版本。
    pub tokenizer: TokenizerVersion,
    /// 模板/格式版本。
    pub template_version: u32,
    /// 代次（缓存全局代次，失效 = +1，见 `cache::Generation`）。
    pub generation: u64,
}

impl PromptKey {
    /// 组装（便捷构造）。
    pub fn new(
        prompt_text: &str,
        labels: LabelSpec,
        preprocess: PreprocessParams,
        materials: Vec<MaterialKey>,
        tokenizer: TokenizerVersion,
        generation: u64,
    ) -> Self {
        Self {
            prompt: fingerprint_bytes(prompt_text.as_bytes()),
            labels: fingerprint_bytes(&labels_fingerprint_bytes(labels)),
            preprocess,
            materials,
            tokenizer,
            template_version: TEMPLATE_VERSION,
            generation,
        }
    }

    /// 组合成可组合键。
    pub fn cache_key(&self) -> CacheKey {
        let mut key = CacheKey::empty()
            .fingerprint(self.prompt)
            .fingerprint(self.labels)
            .u64(u64::from(self.preprocess.odd_tail))
            .u64(u64::from(self.preprocess.sample_stride))
            .u64(u64::from(self.preprocess.merge))
            .u64(u64::from(self.preprocess.temporal))
            .version(self.template_version)
            .generation(self.generation)
            .fingerprint(*self.tokenizer.fingerprint());
        for material in &self.materials {
            key = key
                .u64(u64::from(material.kind))
                .fingerprint(material.content)
                .u64(material.grid.0 as u64)
                .u64(material.grid.1 as u64)
                .u64(material.blocks as u64)
                .u64(u64::from(material.audio));
            for &seconds in &material.times {
                key = key.u64(u64::from(seconds.to_bits()));
            }
        }
        key
    }

    /// 规范 128 位摘要。
    pub fn digest(&self) -> Fingerprint {
        self.cache_key().fingerprint_of()
    }
}

/// `LabelSpec` 四个模板串的确定性编码（模板是 `&'static str`，直接指纹拼接）。
fn labels_fingerprint_bytes(labels: LabelSpec) -> Vec<u8> {
    let mut bytes = Vec::new();
    for template in [labels.picture, labels.video, labels.audio, labels.time] {
        bytes.extend_from_slice(template.as_bytes());
        bytes.push(0xFF);
    }
    bytes
}

/// 条目存储字节（记账约定）：每 token 17B（ids u32 + tags u8 +
/// positions 3×u32），每视觉块 8B（vision_starts u32 + block_times f32）。
pub fn entry_bytes(tokens: &PromptTokens) -> usize {
    tokens.ids.len() * 17 + tokens.vision_starts.len() * 4 + tokens.block_times.len() * 4
}

/// 提示词 BPE 结果条目。
#[derive(Clone, Debug)]
pub struct PromptEntry {
    /// token 序列 + 模态标签 + 位置元数据。
    pub tokens: PromptTokens,
    /// 登记时的代次。
    pub generation: u64,
    id: KeyId,
}

/// 提示词 BPE 缓存（全键命中；任一素材变化整体失效）。
///
/// 所有权：持有 `PromptTokens` 副本（主机整数/f32 数据）；字节预算走
/// `ByteBudget`（FIFO，容量由构造参数给定）。
pub struct PromptBpeCache {
    budget: ByteBudget,
    entries: HashMap<PromptKey, PromptEntry>,
    next_id: KeyId,
}

impl PromptBpeCache {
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

    /// 查询（全键相等才命中）；命中更新访问顺序（供 LRU 语义扩展）。
    pub fn get(&mut self, key: &PromptKey) -> Option<&PromptTokens> {
        let id = self.entries.get(key).map(|entry| entry.id);
        if let Some(id) = id {
            self.budget.touch(id);
        }
        self.entries.get(key).map(|entry| &entry.tokens)
    }

    /// 登记结果（同键覆盖）。
    ///
    /// 错误条件：单条目超预算（报申请量与规划上限）。
    pub fn insert(&mut self, key: PromptKey, tokens: PromptTokens) -> Result<()> {
        let bytes = entry_bytes(&tokens);
        if let Some(existing) = self.entries.remove(&key) {
            self.budget.release(existing.id);
        }
        let generation = key.generation;
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let evicted = self.budget.track(id, bytes)?;
        for evicted_id in evicted {
            self.remove_by_id(evicted_id);
        }
        self.entries.insert(
            key,
            PromptEntry {
                tokens,
                generation,
                id,
            },
        );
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

    /// 丢弃代次 < `generation` 的条目（代次切换后释放内存；键已含代次，
    /// 查询侧天然未命中）。返回丢弃条数。
    pub fn clear_before_generation(&mut self, generation: u64) -> usize {
        let stale: Vec<PromptKey> = self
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
