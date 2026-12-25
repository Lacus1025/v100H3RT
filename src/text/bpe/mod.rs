//! 原始 BPE 词法分析与 H3 提示词构造。
//!
//! 移植自 mmh3 `crates/mmh3-core/src/tokenizer`（MIT, Yoshimasa Niwa，
//! 版本 63594b50；词表数据 Qwen3-VL tokenizer，Apache-2.0，见本目录 README）。
//! 逐字节保留 GPT-2/Qwen2 的字节级 BPE 行为：NFC 归一化 → Qwen2 预分词 →
//! 256 个字节替身 → 按 rank 合并；额外标记在输入中按原文（逐字）匹配，
//! 先最左、后最长，不在文本周围添加任何特殊 token（不套对话模板）。
//!
//! 词表构成（与 H3 发布 tokenizer 一致）：
//! - 0..256：256 个字节 token，id 按可打印替身排序；
//! - 256..151643：merges.txt 的 151387 条合并，逐条追加 id；
//! - 151643 起：Qwen 附加标记 26 个（对话标记、工具标记、思考标记等），
//!   其中视觉起止 `VISION_START`=151652、`VISION_END`=151653、
//!   图片占位 `IMAGE_PAD`=151655；
//! - 151669..151675：H3 额外标记 7 个（`<d>`、`<|cutoff|>`、
//!   lyrics/caption 起止）。
//!
//! 出处（MIT, Yoshimasa Niwa，mmh3 63594b50）：
//! - 本文件：字节级 BPE、附加标记与编解码（对应 mmh3 `tokenizer/mod.rs`）；
//! - `pretokenize.rs`：Qwen2 预分词正则的等值实现；
//! - `unicode.rs` / `unicode_tables.rs`：Unicode 字母分类与 NFC（表由
//!   Unicode 15.0.0 数据库生成，Unicode License V3，见本目录 README）。
//!
//! 错误条件：merges 文件不可读；某条 merge 引用尚不存在的 token 或重复合并；
//! 词表大小不等于 151643（H3 词表契约）；素材数超出对照节点上限。

mod pretokenize;
mod unicode;
#[rustfmt::skip]
mod unicode_tables;

pub use pretokenize::pretokenize;
pub use unicode::{is_letter, nfc};

use crate::error::{Error, Result};
use crate::text::Tag;
use crate::text::display::VisionGrid;

use std::collections::HashMap;
use std::path::Path;

/// Qwen3-VL tokenizer 的 merges（mmh3 内置数据，逐行「左 右」按 rank 升序）。
pub const MERGES: &str = include_str!("merges.txt");

/// BPE 词表大小（256 字节 + 151387 条 merge）。H3 词表契约。
pub const BPE_VOCAB_SIZE: u32 = 151_643;
/// 视觉块起始标记。
pub const VISION_START: u32 = 151_652;
/// 视觉块结束标记。
pub const VISION_END: u32 = 151_653;
/// 视觉嵌入占位：token id 中代表一个 merger 输出。
pub const IMAGE_PAD: u32 = 151_655;
/// 对照节点上限（PIPELINE）：图、视频、音频。
pub const MAX_PICTURES: usize = 9;
pub const MAX_VIDEOS: usize = 3;
pub const MAX_AUDIOS: usize = 3;

/// Qwen3 附加标记（mmh3 `QWEN_ADDED_TOKENS`），id 从 [`QWEN_FIRST_ADDED_ID`] 起。
const QWEN_ADDED_TOKENS: [&str; 26] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
];
const QWEN_FIRST_ADDED_ID: u32 = 151_643;

/// MiniMax H3 在 Qwen3 词表上追加的标记，id 为发布 tokenizer 的值。
pub const H3_EXTRA_TOKENS: [(&str, u32); 7] = [
    ("<d>", 151669),
    ("</d>", 151670),
    ("<|cutoff|>", 151671),
    ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673),
    ("<|caption_start|>", 151674),
    ("<|caption_end|>", 151675),
];

/// GPT-2 的 256 字节可打印替身。
fn byte_characters() -> [char; 256] {
    let mut characters = ['\0'; 256];
    let mut next = 256;
    for byte in 0..256u32 {
        let printable = (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte);
        characters[byte as usize] = if printable {
            char::from_u32(byte).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    characters
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    vocabulary: HashMap<String, u32>,
    /// 按 id 的 token 文本；BPE 词表为字节替身，附加标记为原文。
    tokens: HashMap<u32, String>,
    /// 每个可合并 id 对的 rank 与合并后 id。
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// 附加标记：输入中逐字匹配。
    added: Vec<(String, u32)>,
    byte_tokens: [u32; 256],
    character_bytes: HashMap<char, u8>,
}

impl Tokenizer {
    /// MiniMax H3 词表（内置 [`MERGES`]）：Qwen3 tokenizer + [`H3_EXTRA_TOKENS`]。
    pub fn h3() -> Result<Self> {
        Self::h3_from_merges(MERGES)
    }

    /// 从文件路径加载 merges（运行时参数），构造 H3 词表。
    ///
    /// `merges_path` 每行一条「左 右」merge，按 rank 升序；要求恰构成
    /// [`BPE_VOCAB_SIZE`] 大小的 BPE 词表，再追加 Qwen 与 H3 附加标记。
    /// 错误条件：文件不可读；merge 不合法；词表大小不符。
    pub fn h3_file(merges_path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(merges_path).map_err(|error| {
            Error::io(format!("merges 文件不可读: {error}"))
                .with_path(merges_path.display().to_string())
        })?;
        Self::h3_from_merges(&text)
            .map_err(|error| error.with_path(merges_path.display().to_string()))
    }

    fn h3_from_merges(merges: &str) -> Result<Self> {
        let mut tokenizer = Self::from_merges(merges)?;
        if tokenizer.vocabulary.len() as u32 != BPE_VOCAB_SIZE {
            return Err(Error::spec(format!(
                "BPE 词表大小 {} 不等于 {BPE_VOCAB_SIZE}，不是 H3 词表",
                tokenizer.vocabulary.len()
            )));
        }
        for (index, content) in QWEN_ADDED_TOKENS.into_iter().enumerate() {
            tokenizer.add_token(content, QWEN_FIRST_ADDED_ID + index as u32);
        }
        for (content, id) in H3_EXTRA_TOKENS {
            tokenizer.add_token(content, id);
        }
        Ok(tokenizer)
    }

    /// 字节级 BPE：256 字节 token 取 id 0..256（按可打印替身排序），
    /// 每条 merge 追加下一个 id（GPT-2 与 Qwen 词表约定）。
    fn from_merges(text: &str) -> Result<Self> {
        let characters = byte_characters();
        let mut stand_ins = characters;
        stand_ins.sort_unstable();
        let mut vocabulary: HashMap<String, u32> = stand_ins
            .iter()
            .enumerate()
            .map(|(id, character)| (character.to_string(), id as u32))
            .collect();

        let mut merges = HashMap::new();
        for (rank, line) in text.lines().enumerate() {
            let (left, right) = line
                .split_once(' ')
                .ok_or_else(|| Error::header(format!("merge {rank} 不是「左 右」对")))?;
            let id = |token: &str| -> Result<u32> {
                vocabulary.get(token).copied().ok_or_else(|| {
                    Error::header(format!("merge {rank} 合并了尚不存在的 token {token:?}"))
                })
            };
            let pair = (id(left)?, id(right)?);
            let token = format!("{left}{right}");
            if vocabulary.contains_key(&token) {
                return Err(Error::header(format!("merge {rank} 重新生成 {token:?}")));
            }
            let merged = vocabulary.len() as u32;
            vocabulary.insert(token, merged);
            merges.insert(pair, (rank as u32, merged));
        }
        let tokens = vocabulary
            .iter()
            .map(|(token, &id)| (id, token.clone()))
            .collect();

        let byte_tokens = characters.map(|character| vocabulary[&character.to_string()]);
        let character_bytes = characters
            .iter()
            .enumerate()
            .map(|(byte, &character)| (character, byte as u8))
            .collect();
        Ok(Tokenizer {
            vocabulary,
            tokens,
            merges,
            added: Vec::new(),
            byte_tokens,
            character_bytes,
        })
    }

    /// 追加一个逐字匹配的标记（Qwen tokenizer 特殊 token 的语义）。
    pub fn add_token(&mut self, content: &str, id: u32) {
        self.added.retain(|(existing, _)| existing != content);
        self.added.push((content.to_owned(), id));
        self.tokens.insert(id, content.to_owned());
    }

    /// token 文本对应的 id：先查附加标记，再查 BPE 词表。
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(content, _)| content == token)
            .map(|&(_, id)| id)
            .or_else(|| self.vocabulary.get(token).copied())
    }

    /// `text` 中最左、后最长的附加标记，返回字节偏移、长度与 id。
    fn next_added(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (content, id) in &self.added {
            if let Some(offset) = text.find(content.as_str()) {
                let better = match best {
                    None => true,
                    Some((best_offset, best_length, _)) => {
                        offset < best_offset
                            || (offset == best_offset && content.len() > best_length)
                    }
                };
                if better {
                    best = Some((offset, content.len(), *id));
                }
            }
        }
        best
    }

    fn encode_piece(&self, piece: &str, output: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = piece
            .bytes()
            .map(|byte| self.byte_tokens[byte as usize])
            .collect();
        loop {
            let best = symbols
                .windows(2)
                .filter_map(|pair| {
                    self.merges
                        .get(&(pair[0], pair[1]))
                        .map(|&(rank, merged)| (rank, (pair[0], pair[1]), merged))
                })
                .min_by_key(|&(rank, _, _)| rank);
            let Some((_, (left, right), merged)) = best else {
                break;
            };
            let mut merged_symbols = Vec::with_capacity(symbols.len());
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len()
                    && symbols[index] == left
                    && symbols[index + 1] == right
                {
                    merged_symbols.push(merged);
                    index += 2;
                } else {
                    merged_symbols.push(symbols[index]);
                    index += 1;
                }
            }
            symbols = merged_symbols;
        }
        output.extend(symbols);
    }

    /// 编码为 token id 序列。附加标记按原文匹配，其余走 NFC + 预分词 + BPE。
    /// 不在文本两端添加特殊 token。
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let (segment, added) = match self.next_added(rest) {
                Some((offset, length, id)) => {
                    let segment = &rest[..offset];
                    rest = &rest[offset + length..];
                    (segment, Some(id))
                }
                None => (std::mem::take(&mut rest), None),
            };
            for piece in pretokenize(&nfc(segment)) {
                self.encode_piece(&piece, &mut ids);
            }
            ids.extend(added);
        }
        ids
    }

    /// 解码：BPE token 还原字节替身后取回字节，附加标记按原文字节写回。
    /// 未知 id 跳过；非 UTF-8 字节走 lossy 替换。
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            let Some(token) = self.tokens.get(id) else {
                continue;
            };
            if self.added.iter().any(|&(_, added)| added == *id) {
                bytes.extend_from_slice(token.as_bytes());
            } else {
                bytes.extend(
                    token
                        .chars()
                        .filter_map(|character| self.character_bytes.get(&character)),
                );
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// BPE 词表大小（不含附加标记）。
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
}

/// 标签模板（显式参数，默认值对照 mmh3 `vision.rs::vision_prompt`，MIT）。
///
/// `{n}` 为分类型从 1 的编号，`{t}` 为一位小数秒。
/// 默认串「待对照服务器 comfy/text_encoders/minimax.py 复核」。
#[derive(Clone, Copy, Debug)]
pub struct LabelSpec {
    pub picture: &'static str,
    pub video: &'static str,
    pub audio: &'static str,
    pub time: &'static str,
}

impl Default for LabelSpec {
    fn default() -> Self {
        Self {
            picture: "<Picture {n}>: ",
            video: "<Video {n}>: ",
            audio: "<Audio {n}>: ",
            time: "<{t} seconds>",
        }
    }
}

/// 渲染 `{n}` 占位的标签模板（编号从 1）。
fn render_number(template: &str, n: usize) -> String {
    template.replace("{n}", &n.to_string())
}

/// 渲染 `{t}` 占位的时间戳模板（一位小数，f32 半值偶舍，
/// 与 mmh3 的 `{seconds:.1}` 一致）。
fn render_time(template: &str, seconds: f32) -> String {
    template.replace("{t}", &format!("{:.1}", seconds))
}

/// H3 素材（按请求素材数组顺序；音轨随视频对象绑定）。
#[derive(Clone, Debug)]
pub enum Material {
    /// 静图：补成帧对，2×2 空间 merge。
    Picture { grid: VisionGrid },
    /// 参考视频：双帧块，`times` 为每块时间戳（秒）；`audio` 为 true 时
    /// 对应音轨标签在视频标签之前。
    Video {
        grid: VisionGrid,
        times: Vec<f32>,
        audio: bool,
    },
    /// 独立音频：只有标签，波形不进 Qwen。
    Audio,
}

/// H3 提示词构造结果（不套对话模板）。
#[derive(Clone, Debug)]
pub struct PromptTokens {
    /// token id 序列；视觉占位为 [`IMAGE_PAD`]。
    pub ids: Vec<u32>,
    /// 逐 token 模态标签（[Tag]），与 ids 一一对应。
    pub tags: Vec<Tag>,
    /// 逐 token 整数 (时间, 高, 宽) 位置，供 [crate::text::mrope] 角度表。
    pub positions: Vec<[usize; 3]>,
    /// 每个视觉块的占位段起点（第一个 IMAGE_PAD 的下标）。
    pub vision_starts: Vec<usize>,
    /// 参考视频每块时间戳（秒），与 vision_starts 中的视频块顺序对应。
    pub block_times: Vec<f32>,
}

/// 追加文本 token：三轴位置连续推进。
fn push_text(result: &mut PromptTokens, next: &mut usize, ids: &[u32], tag: Tag) {
    for &id in ids {
        result.ids.push(id);
        result.tags.push(tag);
        result.positions.push([*next; 3]);
        *next += 1;
    }
}

/// 追加视觉起止标记与占位段。
///
/// 占位段共享块起点的时间位置，按行、列展开；块结束后文本位置越过
/// 该块最大坐标（mmh3 `push_block`，MIT）。
fn push_block(result: &mut PromptTokens, next: &mut usize, grid: &VisionGrid, tag: Tag, pad: u32) {
    push_text(result, next, &[VISION_START], tag);
    result.vision_starts.push(result.ids.len());
    let (rows, columns) = (grid.height / 2, grid.width / 2);
    for row in 0..rows {
        for column in 0..columns {
            result.ids.push(pad);
            result.tags.push(tag);
            result.positions.push([*next, *next + row, *next + column]);
        }
    }
    *next += rows.max(columns);
    push_text(result, next, &[VISION_END], tag);
}

/// H3 提示词：分类型从 1 编号，按素材数组顺序拼接 Picture/Video/Audio
/// 标签与提示词，不套对话模板。
///
/// 顺序（mmh3 `vision_prompt`，MIT + PIPELINE「对应音轨标签在视频之前」）：
/// - 图：`<Picture i>: `（文本）+ 视觉块；
/// - 视频：有音轨时先 `<Audio j>: `（音频标签），再 `<Video k>: `（文本），
///   每双帧块一个 `<t seconds>` 时间戳标签 + 视觉块；
/// - 独立音频：`<Audio j>: `（音频标签）；
/// - 最后提示词（文本）。
///
/// 标签串由 `labels` 提供（默认 [`LabelSpec::default`]）。
/// 错误条件：图超过 [`MAX_PICTURES`]、视频超过 [`MAX_VIDEOS`]、
/// 音频超过 [`MAX_AUDIOS`]；参考视频块数为 0。
pub fn h3_prompt(
    tokenizer: &Tokenizer,
    labels: LabelSpec,
    materials: &[Material],
    prompt: &str,
) -> Result<PromptTokens> {
    let mut result = PromptTokens {
        ids: Vec::new(),
        tags: Vec::new(),
        positions: Vec::new(),
        vision_starts: Vec::new(),
        block_times: Vec::new(),
    };
    let mut next = 0usize;
    let (mut pictures, mut videos, mut audios) = (0usize, 0usize, 0usize);
    let mut standalone_audio = 0;
    for material in materials {
        match material {
            Material::Picture { grid } => {
                pictures += 1;
                if pictures > MAX_PICTURES {
                    return Err(Error::spec(format!(
                        "图数量 {pictures} 超过对照上限 {MAX_PICTURES}"
                    )));
                }
                let label = tokenizer.encode(&render_number(labels.picture, pictures));
                push_text(&mut result, &mut next, &label, Tag::Text);
                push_block(&mut result, &mut next, grid, Tag::Vision, IMAGE_PAD);
            }
            Material::Video { grid, times, audio } => {
                videos += 1;
                if videos > MAX_VIDEOS {
                    return Err(Error::spec(format!(
                        "视频数量 {videos} 超过对照上限 {MAX_VIDEOS}"
                    )));
                }
                if times.is_empty() {
                    return Err(Error::spec("参考视频至少一个双帧块"));
                }
                if *audio {
                    audios += 1;
                    let label = tokenizer.encode(&render_number(labels.audio, audios));
                    push_text(&mut result, &mut next, &label, Tag::Audio);
                }
                let label = tokenizer.encode(&render_number(labels.video, videos));
                push_text(&mut result, &mut next, &label, Tag::Text);
                for seconds in times {
                    let label = tokenizer.encode(&render_time(labels.time, *seconds));
                    push_text(&mut result, &mut next, &label, Tag::Text);
                    push_block(&mut result, &mut next, grid, Tag::Vision, IMAGE_PAD);
                    result.block_times.push(*seconds);
                }
            }
            Material::Audio => {
                audios += 1;
                standalone_audio += 1;
                if standalone_audio > MAX_AUDIOS {
                    return Err(Error::spec(format!(
                        "独立音频数量 {standalone_audio} 超过对照上限 {MAX_AUDIOS}"
                    )));
                }
                let label = tokenizer.encode(&render_number(labels.audio, audios));
                push_text(&mut result, &mut next, &label, Tag::Audio);
            }
        }
    }
    push_text(&mut result, &mut next, &tokenizer.encode(prompt), Tag::Text);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 256 字节 token + "ab"、"abc"、" a" 三条 merge + 附加标记 "<|x|>"。
    fn tiny_tokenizer() -> Tokenizer {
        let space = byte_characters()[b' ' as usize];
        let mut tokenizer = Tokenizer::from_merges(&format!("a b\nab c\n{space} a\n")).unwrap();
        tokenizer.add_token("<|x|>", 300);
        tokenizer
    }

    #[test]
    fn merges_by_rank_and_splits_added_tokens() {
        let tokenizer = tiny_tokenizer();
        let byte = |value: u8| tokenizer.byte_tokens[value as usize];
        assert_eq!(tokenizer.encode("abc"), [257]);
        assert_eq!(tokenizer.encode("abab"), [256, 256]);
        assert_eq!(tokenizer.encode("x ac"), [byte(b'x'), 258, byte(b'c')]);
        assert_eq!(tokenizer.encode("x abc"), [byte(b'x'), byte(b' '), 257]);
        assert_eq!(tokenizer.encode("ab<|x|>c"), [256, 300, byte(b'c')]);
        assert_eq!(
            tokenizer.decode(&tokenizer.encode("x abc<|x|>é")),
            "x abc<|x|>é"
        );
    }

    #[test]
    fn numbers_bytes_like_gpt2() {
        let tokenizer = tiny_tokenizer();
        assert_eq!(
            (
                tokenizer.byte_tokens[b'!' as usize],
                tokenizer.byte_tokens[0],
                tokenizer.byte_tokens[b' ' as usize]
            ),
            (0, 188, 220)
        );
    }

    #[test]
    fn rejects_merges_of_unknown_tokens() {
        assert!(Tokenizer::from_merges("ab c\n").is_err());
        assert!(Tokenizer::from_merges("a b\na b\n").is_err());
    }
}
