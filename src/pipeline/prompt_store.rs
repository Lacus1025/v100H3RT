//! 提示词编码结果的保存与读取（标准 safetensors，v100h3rt-prompt-v2）。
//!
//! `encode-prompt` 只跑提示词链路（解复用 + 展示预处理、视觉塔、BPE、
//! MRoPE、Qwen prefill），不加载 DiT/VAE/采样器；结果保存为 4 字节小端
//! 头长布局：
//! - `prompt.context`：F32，形状 `[1, L, E]`，Qwen 输出的未归一化
//!   context（行主序 `[L, E]`）；
//! - `prompt.tags`：U8，形状 `[L]`，取值 0/1/2 = Vision/Text/Audio
//!   （`crate::text::Tag`）；
//! - `__metadata__`（全部字符串）：`format`、`token_count`（L 十进制）、
//!   `hidden`（E 十进制）、`input_fingerprint`（u64 十进制）、
//!   `prompt_text`（提示词原文）、`text_model`（文本模型相对路径）、
//!   `ref_digest`（参考素材部分指纹，u64 十进制）。
//!
//! 约束：
//! - 原子写 + 覆盖保护：先写同目录临时文件，全部成功后 rename；任何失败
//!   删除临时文件，原文件保持不动；输出已存在时默认拒绝替换
//!   （`overwrite=false`）。
//! - `input_fingerprint` 识别影响编码结果的输入（提示词文本、文本模型/
//!   配置/模板版本、参考素材种类/顺序/内容/实际视觉预处理输入），不含
//!   seed/steps/output/overwrite 等采样参数。
//! - `generate --saved-prompt` 复用前经 [`load_for_request`] 重核
//!   input_fingerprint 各分量（提示词文本/文本模型/参考素材实际视觉
//!   预处理输入；带 backend-config 时再核全值），任一不符即拒绝。
//! - 零外部 crate：JSON 头手工拼装，数值用标准库。

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::media::tool::FfmpegTool;
use crate::pipeline::Reference;
use crate::pipeline::execute::{
    GenerateRequest, demux_video_frames, fnv1a, plan_prompt_conditions,
};
use crate::pipeline::prompt::{MaterialDigest, reference_digests};
use crate::pipeline::prompt::{PictureInput, PromptHost, PromptJob, VideoInput};
use crate::text::Tag;
use crate::weights::header::{Index, TensorInfo};

/// 格式版本标识（`__metadata__` 的 `format` 值）。
pub const FORMAT: &str = "v100h3rt-prompt-v2";
/// context 张量键（F32，形状 `[1, L, E]`）。
pub const CONTEXT_KEY: &str = "prompt.context";
/// 标签张量键（U8，形状 `[L]`，取值 0/1/2）。
pub const TAGS_KEY: &str = "prompt.tags";
/// 提示词原文元数据键（与请求 JSON 的 `prompt` 一致）。
pub const PROMPT_TEXT_KEY: &str = "prompt_text";
/// 文本模型相对路径元数据键（与请求 `models.text` 一致）。
pub const TEXT_MODEL_KEY: &str = "text_model";
/// 参考素材部分指纹元数据键（u64 十进制；见 [`reference_fingerprint`]）。
pub const REF_DIGEST_KEY: &str = "ref_digest";

/// 提示词编码结果（读取校验后的内存视图）。
///
/// 形状：`context` 行主序 `[L, hidden]`（batch 维已剥离）；`tags` 长度 L。
/// 单位：token。所有权：独立持有（文件读入后即关闭）。
#[derive(Debug)]
pub struct PromptStore {
    /// 未归一化 context `[L, hidden]`（行主序）。
    pub context: Vec<f32>,
    /// 逐 token 模态标签（Vision=0 / Text=1 / Audio=2）。
    pub tags: Vec<Tag>,
    /// 隐藏宽（= DiT text_dim）。
    pub hidden: usize,
    /// token 总数 L。
    pub token_count: usize,
    /// 影响编码结果的输入指纹。
    pub input_fingerprint: u64,
    /// 提示词原文（写入时来自请求）。
    pub prompt_text: String,
    /// 文本模型相对路径（写入时来自请求 models.text）。
    pub text_model: String,
    /// 参考素材部分指纹（`ref_digest`；含参考种类/顺序与视觉预处理输入）。
    pub ref_digest: u64,
}

impl PromptStore {
    /// 原子写 + 覆盖保护。
    ///
    /// 形状/单位：`context` 行主序 `[L, hidden]`（长度须 = hidden × L，
    /// L>0、hidden>0）；`tags` 长度须 = L（Rust `Tag` 保证取值只含
    /// 0/1/2）；`input_fingerprint` 为 u64。
    /// `ref_digest`/`prompt_text`/`text_model` 写入 `__metadata__`（JSON
    /// 字符串转义；v2 格式）。
    /// 所有权：非拥有视图；文件写入后关闭。
    /// 错误条件：长度/有限性校验失败（Shape/Tensor，带路径）；输出路径是
    /// 目录（Io，带路径）；文件已存在且 overwrite=false（Io，带路径，
    /// 文案同 CLI 步骤 4）；写盘或 rename 失败（Io，带路径，临时文件
    /// 已删、原文件不动）。
    pub fn write(
        path: &Path,
        context: &[f32],
        tags: &[Tag],
        hidden: usize,
        input_fingerprint: u64,
        ref_digest: u64,
        prompt_text: &str,
        text_model: &str,
        overwrite: bool,
    ) -> Result<()> {
        let path_text = path.display().to_string();
        let token_count = tags.len();
        let expected = hidden
            .checked_mul(token_count)
            .ok_or_else(|| Error::shape("context 元素数溢出").with_path(path_text.clone()))?;
        if token_count == 0 || hidden == 0 {
            return Err(Error::shape(format!(
                "{CONTEXT_KEY} 需要正 token 数与隐藏宽（收到 L={token_count}, E={hidden}）"
            ))
            .with_path(path_text));
        }
        if context.len() != expected {
            return Err(Error::shape(format!(
                "{CONTEXT_KEY} 需 {expected} 个元素，实际 {} 个",
                context.len()
            ))
            .with_path(path_text));
        }
        let non_finite = context.iter().filter(|value| !value.is_finite()).count();
        if non_finite > 0 {
            return Err(
                Error::tensor(CONTEXT_KEY, format!("含 {non_finite} 个非有限值"))
                    .with_path(path_text),
            );
        }
        if path.is_dir() {
            return Err(Error::io(format!("输出路径是目录：{path_text}")).with_path(path_text));
        }
        if path.exists() && !overwrite {
            return Err(Error::io(format!(
                "输出文件已存在：{path_text}；使用 --overwrite 允许替换（失败时保留旧文件）"
            ))
            .with_path(path_text));
        }

        let context_bytes = context.len() * 4;
        let header = format!(
            "{{\"{CONTEXT_KEY}\":{{\"dtype\":\"F32\",\"shape\":[1,{token_count},{hidden}],\"data_offsets\":[0,{context_bytes}]}}\
             ,\"{TAGS_KEY}\":{{\"dtype\":\"U8\",\"shape\":[{token_count}],\"data_offsets\":[{context_bytes},{total}]}}\
             ,\"__metadata__\":{{\"format\":\"{FORMAT}\",\"token_count\":\"{token_count}\",\"hidden\":\"{hidden}\",\"input_fingerprint\":\"{input_fingerprint}\",\"{PROMPT_TEXT_KEY}\":{prompt_json},\"{TEXT_MODEL_KEY}\":{model_json},\"{REF_DIGEST_KEY}\":\"{ref_digest}\"}}}}",
            total = context_bytes + token_count,
            prompt_json = json_escape(prompt_text),
            model_json = json_escape(text_model),
        );

        // 先写同目录临时文件，全部成功后 rename；任何失败删除临时文件，原文件不动。
        let temp = temp_path(path);
        if let Err(error) = write_file(&temp, &header, context, tags) {
            let _ = std::fs::remove_file(&temp);
            return Err(error.with_path(path_text));
        }
        std::fs::rename(&temp, path).map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            Error::io(format!("rename 失败: {e}")).with_path(path_text)
        })?;
        Ok(())
    }

    /// 读取并校验。
    ///
    /// 错误条件（均带文件路径）：
    /// - 结构：恰好两个张量（多出/缺失即 Header/MissingKey 错）；
    /// - 元数据：`format` 须为 [`FORMAT`]，`token_count`/`hidden`/
    ///   `input_fingerprint` 须为十进制整数且与 shape 一致（Header，带键名）；
    ///   `prompt_text`/`text_model` 须为字符串、`ref_digest` 须为十进制
    ///   整数（v2；缺失报 Header，带键名）；
    /// - dtype：context F32 / tags U8（Tensor，带键名）；
    /// - shape：context `[1, L, E]`、tags `[L]`、batch=1、L>0（Shape）；
    /// - `expected_hidden` 为 Some 时须等于 E（Spec）；
    /// - context 全有限（Tensor）；tag 取值 0/1/2（Tensor，带位置）；
    /// - 被截断文件必报错（头内越界由 `Index::open` 抓，数据区截断由
    ///   `read_exact` 失败抓）。
    pub fn load(path: &Path, expected_hidden: Option<usize>) -> Result<Self> {
        let path_text = path.display().to_string();
        let index = Index::open(path)?;
        if index.tensors().len() != 2 {
            return Err(Error::header(format!(
                "须恰好两个张量（{CONTEXT_KEY} + {TAGS_KEY}），实际 {} 个",
                index.tensors().len()
            ))
            .with_path(path_text.clone()));
        }
        let context_info = index
            .get(CONTEXT_KEY)
            .ok_or_else(|| Error::missing_key(CONTEXT_KEY).with_path(path_text.clone()))?;
        let tags_info = index
            .get(TAGS_KEY)
            .ok_or_else(|| Error::missing_key(TAGS_KEY).with_path(path_text.clone()))?;

        let format = Self::metadata_str(&index, "format", &path_text)?;
        if format != FORMAT {
            return Err(
                Error::header(format!("format 不符：实际 {format:?}，期望 {FORMAT:?}"))
                    .with_key("format")
                    .with_path(path_text.clone()),
            );
        }
        let token_meta = Self::metadata_usize(&index, "token_count", &path_text)?;
        let hidden_meta = Self::metadata_usize(&index, "hidden", &path_text)?;
        let fingerprint_text = Self::metadata_str(&index, "input_fingerprint", &path_text)?;
        let input_fingerprint: u64 = fingerprint_text.parse().map_err(|_| {
            Error::header(format!(
                "input_fingerprint 必须是非负整数，实际 {fingerprint_text:?}"
            ))
            .with_key("input_fingerprint")
            .with_path(path_text.clone())
        })?;
        let prompt_text = Self::metadata_str(&index, PROMPT_TEXT_KEY, &path_text)?;
        let text_model = Self::metadata_str(&index, TEXT_MODEL_KEY, &path_text)?;
        let ref_digest_text = Self::metadata_str(&index, REF_DIGEST_KEY, &path_text)?;
        let ref_digest: u64 = ref_digest_text.parse().map_err(|_| {
            Error::header(format!(
                "{REF_DIGEST_KEY} 必须是非负整数，实际 {ref_digest_text:?}"
            ))
            .with_key(REF_DIGEST_KEY)
            .with_path(path_text.clone())
        })?;

        if context_info.dtype != crate::weights::header::DType::F32 {
            return Err(Error::tensor(
                CONTEXT_KEY,
                format!("dtype 须为 F32，实际 {:?}", context_info.dtype),
            )
            .with_path(path_text.clone()));
        }
        if tags_info.dtype != crate::weights::header::DType::U8 {
            return Err(Error::tensor(
                TAGS_KEY,
                format!("dtype 须为 U8，实际 {:?}", tags_info.dtype),
            )
            .with_path(path_text.clone()));
        }
        if context_info.shape.len() != 3 || context_info.shape[0] != 1 {
            return Err(Error::shape(format!(
                "{CONTEXT_KEY} 须为 3 维 [1, L, E] 且 batch=1，实际 {:?}",
                context_info.shape
            ))
            .with_shape(context_info.shape.clone())
            .with_path(path_text.clone()));
        }
        let (token_count, hidden) = (context_info.shape[1], context_info.shape[2]);
        if token_count == 0 || hidden == 0 {
            return Err(Error::shape(format!(
                "{CONTEXT_KEY} 各维须为正，实际 [1, {token_count}, {hidden}]"
            ))
            .with_shape(context_info.shape.clone())
            .with_path(path_text.clone()));
        }
        if tags_info.shape.len() != 1 || tags_info.shape[0] != token_count {
            return Err(Error::shape(format!(
                "{TAGS_KEY} 须为 1 维 [L] 且与 {CONTEXT_KEY} 一致（L={token_count}），实际 {:?}",
                tags_info.shape
            ))
            .with_shape(tags_info.shape.clone())
            .with_path(path_text.clone()));
        }
        if let Some(expected) = expected_hidden {
            if hidden != expected {
                return Err(Error::spec(format!(
                    "{CONTEXT_KEY} hidden {hidden} 与期望 {expected} 不符"
                ))
                .with_path(path_text.clone()));
            }
        }
        if token_meta != token_count {
            return Err(Error::header(format!(
                "token_count 元数据 {token_meta} 与形状 L={token_count} 不符"
            ))
            .with_key("token_count")
            .with_path(path_text.clone()));
        }
        if hidden_meta != hidden {
            return Err(Error::header(format!(
                "hidden 元数据 {hidden_meta} 与形状 E={hidden} 不符"
            ))
            .with_key("hidden")
            .with_path(path_text.clone()));
        }

        let (context, tags) = Self::read_tensors(&index, context_info, tags_info, &path_text)?;
        let non_finite = context.iter().filter(|value| !value.is_finite()).count();
        if non_finite > 0 {
            return Err(
                Error::tensor(CONTEXT_KEY, format!("含 {non_finite} 个非有限值"))
                    .with_path(path_text.clone()),
            );
        }
        Ok(Self {
            context,
            tags,
            hidden,
            token_count,
            input_fingerprint,
            prompt_text,
            text_model,
            ref_digest,
        })
    }

    /// `__metadata__` 字符串项（缺失报 Header，带键名与路径）。
    fn metadata_str(index: &Index, key: &str, path_text: &str) -> Result<String> {
        index
            .metadata()
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
            .ok_or_else(|| {
                Error::header(format!("__metadata__ 缺少 {key}"))
                    .with_key(key)
                    .with_path(path_text.to_owned())
            })
    }

    /// `__metadata__` 十进制整数项（不可解析报 Header，带键名与路径）。
    fn metadata_usize(index: &Index, key: &str, path_text: &str) -> Result<usize> {
        let text = Self::metadata_str(index, key, path_text)?;
        text.parse::<usize>().map_err(|_| {
            Error::header(format!("{key} 必须是非负整数，实际 {text:?}"))
                .with_key(key)
                .with_path(path_text.to_owned())
        })
    }

    /// 读两个张量数据区（定位 + 读满；context 解 f32，tags 解 0/1/2）。
    fn read_tensors(
        index: &Index,
        context_info: &TensorInfo,
        tags_info: &TensorInfo,
        path_text: &str,
    ) -> Result<(Vec<f32>, Vec<Tag>)> {
        let mut file = File::open(index.path())
            .map_err(|e| Error::io(e.to_string()).with_path(path_text.to_owned()))?;
        let mut raw = vec![0u8; context_info.byte_count()];
        file.seek(SeekFrom::Start(index.file_offset(context_info) as u64))
            .map_err(|e| {
                Error::io(format!("数据区定位失败: {e}")).with_path(path_text.to_owned())
            })?;
        file.read_exact(&mut raw).map_err(|e| {
            Error::io(format!("数据区读取失败（文件截断？）: {e}")).with_path(path_text.to_owned())
        })?;
        let context = raw
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();

        let mut tag_bytes = vec![0u8; tags_info.byte_count()];
        file.seek(SeekFrom::Start(index.file_offset(tags_info) as u64))
            .map_err(|e| {
                Error::io(format!("数据区定位失败: {e}")).with_path(path_text.to_owned())
            })?;
        file.read_exact(&mut tag_bytes).map_err(|e| {
            Error::io(format!("数据区读取失败（文件截断？）: {e}")).with_path(path_text.to_owned())
        })?;
        let mut tags = Vec::with_capacity(tag_bytes.len());
        for (position, &byte) in tag_bytes.iter().enumerate() {
            let tag = match byte {
                0 => Tag::Vision,
                1 => Tag::Text,
                2 => Tag::Audio,
                other => {
                    return Err(Error::tensor(
                        TAGS_KEY,
                        format!("标签取值须为 0/1/2，位置 {position} 实际 {other}"),
                    )
                    .with_path(path_text.to_owned()));
                }
            };
            tags.push(tag);
        }
        Ok((context, tags))
    }
}

/// 同目录临时文件名（带进程号避免并发碰撞）。
fn temp_path(path: &Path) -> PathBuf {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("prompt.safetensors");
    dir.join(format!("{stem}.tmp.{}", std::process::id()))
}

/// 把 4 字节头长 + 头 + context 字节 + tags 字节写入指定文件。
fn write_file(path: &Path, header: &str, context: &[f32], tags: &[Tag]) -> Result<()> {
    let path_text = path.display().to_string();
    let mut file =
        File::create(path).map_err(|e| Error::io(e.to_string()).with_path(path_text.clone()))?;
    file.write_all(&(header.len() as u32).to_le_bytes())
        .map_err(|e| Error::io(format!("写入头长失败: {e}")).with_path(path_text.clone()))?;
    file.write_all(header.as_bytes())
        .map_err(|e| Error::io(format!("写入头部失败: {e}")).with_path(path_text.clone()))?;
    for value in context {
        file.write_all(&value.to_le_bytes()).map_err(|e| {
            Error::io(format!("写入 {CONTEXT_KEY} 失败: {e}")).with_path(path_text.clone())
        })?;
    }
    for tag in tags {
        file.write_all(&[tag.as_usize() as u8]).map_err(|e| {
            Error::io(format!("写入 {TAGS_KEY} 失败: {e}")).with_path(path_text.clone())
        })?;
    }
    file.flush()
        .map_err(|e| Error::io(format!("刷新失败: {e}")).with_path(path_text.clone()))?;
    file.sync_all()
        .map_err(|e| Error::io(format!("落盘失败: {e}")).with_path(path_text))
}

/// 参考素材在请求中的顺序化视图（指纹分量；顺序 = 请求 references 列表序，
/// 图/剪辑/音频交错）。
///
/// `kind`：0=Picture、1=Clip、2=Audio（与 [`Reference`] 变体对应）；
/// 视觉素材（kind 0/1）携带「实际视觉预处理输入」摘要，音频为 `None`
/// （音频没有视觉摘要，但 `<Audio j>` 占位标签位置随列表序变化，
/// 种类与位置本身参与编码结果）。
#[derive(Debug, Clone)]
pub struct ReferencePart {
    /// 种类：0=Picture、1=Clip、2=Audio。
    pub kind: u8,
    /// 视觉素材摘要（kind 0/1 为 Some；kind 2 为 None）。
    pub digest: Option<MaterialDigest>,
}

/// 请求 references → 顺序化视图（视觉摘要按视觉参考出现序逐一挂载）。
///
/// `digests` 须为视觉塔实际输入顺序（= 视觉参考列表序）的摘要；数量与
/// 视觉参考数不符即报错（Shape）。
pub fn reference_parts(
    request: &GenerateRequest,
    digests: &[MaterialDigest],
) -> Result<Vec<ReferencePart>> {
    let mut parts: Vec<ReferencePart> = Vec::with_capacity(request.references.len());
    let mut visual = 0usize;
    for reference in &request.references {
        match reference {
            Reference::Audio(_) => parts.push(ReferencePart {
                kind: 2,
                digest: None,
            }),
            Reference::Picture(_) | Reference::Clip { .. } => {
                if visual >= digests.len() {
                    let expected = request
                        .references
                        .iter()
                        .filter(|r| !matches!(r, Reference::Audio(_)))
                        .count();
                    return Err(Error::shape(format!(
                        "视觉素材摘要不足：参考列表需 {expected} 份，实际 {} 份",
                        digests.len()
                    )));
                }
                let kind = if matches!(reference, Reference::Picture(_)) {
                    0
                } else {
                    1
                };
                parts.push(ReferencePart {
                    kind,
                    digest: Some(digests[visual].clone()),
                });
                visual += 1;
            }
        }
    }
    if visual != digests.len() {
        return Err(Error::shape(format!(
            "视觉素材摘要数（{}）与视觉参考数（{visual}）不符",
            digests.len()
        )));
    }
    Ok(parts)
}

/// 顺序化视图字节段（指纹的素材部分；每份参考先写 kind u8，视觉素材
/// 再写 grid.height u32LE、grid.width u32LE、frames u32LE、
/// has_soundtrack u8、content u64LE；顺序 = 请求 references 列表序）。
pub fn reference_bytes(parts: &[ReferencePart]) -> Vec<u8> {
    let mut data = Vec::new();
    for part in parts {
        data.push(part.kind);
        if let Some(digest) = &part.digest {
            data.extend_from_slice(&(digest.grid.height as u32).to_le_bytes());
            data.extend_from_slice(&(digest.grid.width as u32).to_le_bytes());
            data.extend_from_slice(&(digest.frames as u32).to_le_bytes());
            data.push(digest.has_soundtrack as u8);
            data.extend_from_slice(&digest.content.to_le_bytes());
        }
    }
    data
}

/// input_fingerprint 计算（FNV-1a；识别影响编码结果的输入）。
///
/// 布局：`b"v100h3rt-prompt-v2:h3:"` + model（request.models.text 相对路径）
/// + 0x00 + config_digest + 0x00 + prompt 原文 + 0x00 + 逐参考
/// （[`reference_bytes`]：kind u8 + 视觉素材 grid/frames/has_soundtrack/
/// content，顺序 = 请求 references 列表序）。前缀中的 `h3` 是模板版本
/// 标记（Tokenizer::h3 + LabelSpec::default + h3_prompt 固定组合）。
///
/// 不含 seed/steps/output/overwrite 等采样参数。
pub fn input_fingerprint(
    model: &str,
    config_digest: &[u8],
    prompt: &str,
    parts: &[ReferencePart],
) -> u64 {
    let mut data = Vec::new();
    data.extend_from_slice(FORMAT.as_bytes());
    data.extend_from_slice(b":h3:");
    data.extend_from_slice(model.as_bytes());
    data.push(0);
    data.extend_from_slice(config_digest);
    data.push(0);
    data.extend_from_slice(prompt.as_bytes());
    data.push(0);
    data.extend_from_slice(&reference_bytes(parts));
    fnv1a(&data)
}

/// 参考素材部分指纹 = `fnv1a(reference_bytes)`（写入 `ref_digest` 元数据；
/// generate --saved-prompt 侧用它核"参考素材种类/顺序/内容/实际视觉
/// 预处理输入"是否变化，无需 backend-config）。
pub fn reference_fingerprint(parts: &[ReferencePart]) -> u64 {
    fnv1a(&reference_bytes(parts))
}

/// backend-config `text` 段的规范化摘要（供 input_fingerprint 用）。
///
/// 递归渲染 json::Value：每值带类型标签字节（Null=0x00、Bool=0x01、
/// Number=0x02、String=0x03、Array=0x04、Object=0x05）；Number 按 f64
/// 位模式 8 字节小端；String 原样；Bool 0x01/0x00；Object 按文档顺序，
/// Array/Object 每项之后带 0x00 分隔符。
pub fn config_digest(text_cfg: &crate::json::Value) -> Vec<u8> {
    let mut out = Vec::new();
    render_value(text_cfg, &mut out);
    out
}

fn render_value(value: &crate::json::Value, out: &mut Vec<u8>) {
    match value {
        crate::json::Value::Null => out.push(0x00),
        crate::json::Value::Bool(flag) => {
            out.push(0x01);
            out.push(u8::from(*flag));
        }
        crate::json::Value::Number(number) => {
            out.push(0x02);
            out.extend_from_slice(&number.to_bits().to_le_bytes());
        }
        crate::json::Value::String(text) => {
            out.push(0x03);
            out.extend_from_slice(text.as_bytes());
            out.push(0x00);
        }
        crate::json::Value::Array(items) => {
            out.push(0x04);
            for item in items {
                render_value(item, out);
                out.push(0x00);
            }
        }
        crate::json::Value::Object(members) => {
            out.push(0x05);
            for (key, item) in members {
                out.extend_from_slice(key.as_bytes());
                out.push(0x00);
                render_value(item, out);
                out.push(0x00);
            }
        }
    }
}

/// 一次编码并写文件的摘要。
///
/// 单位：token、视觉素材条数；`elapsed` 为编码起点到文件落盘。
pub struct EncodeReport {
    pub token_count: usize,
    pub hidden: usize,
    /// 视觉素材数（prepared.digests 长度；独立音频不计）。
    pub materials: usize,
    pub input_fingerprint: u64,
    /// 输出的提示词文件。
    pub output: PathBuf,
    pub elapsed: Duration,
}

/// 编码编排：计划 → 解复用 → 组装 PromptJob → prepare_ordered → forward →
/// 后检查 → 算指纹 → PromptStore::write。
///
/// 内部流程严格对齐 `execute::Executor::run_prompt` 的素材顺序与后检查
/// （不复制其缓存钩子逻辑）。临时解复用文件放
/// `env::temp_dir()/v100h3rt-encode-{pid}-{纳秒戳}` 目录，RAII 退出即删。
///
/// 错误条件：素材 probe/解复用失败（Io/Spec/Shape，带路径）；展示/视觉塔/
/// prefill 失败（见 `PromptHost`）；后检查失败（Shape/Tensor/Spec）；
/// 写文件失败（见 `PromptStore::write`）。
/// `model_id` 为请求 `models.text` 相对路径（指纹分量）；
/// `config_digest` 为 backend-config `text` 段摘要（见 [`config_digest`]）。
pub fn encode_to_file(
    request: &GenerateRequest,
    host: &PromptHost,
    tool: &FfmpegTool,
    model_id: &str,
    config_digest: &[u8],
    output: &Path,
    overwrite: bool,
) -> Result<EncodeReport> {
    let started = Instant::now();
    let temp = TempDir::new()?;

    // 条件计划（probe 素材 → 画布/帧数）。
    let (visual_plans, audio_plans) = plan_prompt_conditions(request, tool)?;
    // 逐视觉计划解复用（raw 临时文件放本目录，RAII 退出即删）。
    let mut pixel_buffers: Vec<Vec<Vec<f32>>> = Vec::with_capacity(visual_plans.len());
    for (index, plan) in visual_plans.iter().enumerate() {
        let out = temp.path.join(format!("frame{index}.raw"));
        let frames = demux_video_frames(tool, plan, &out)?;
        let _ = std::fs::remove_file(&out);
        pixel_buffers.push(frames);
    }
    // 组装输入视图（静图 → 视频，顺序与 run_prompt 一致）。
    let mut picture_inputs: Vec<PictureInput> = Vec::new();
    let mut video_inputs: Vec<VideoInput> = Vec::new();
    let mut clip_slices: Vec<Vec<&[f32]>> = Vec::new();
    for (index, plan) in visual_plans.iter().enumerate() {
        if plan.frames > 1 {
            let frames = &pixel_buffers[index];
            clip_slices.push(frames.iter().map(|frame| frame.as_slice()).collect());
        }
    }
    let mut clip_index = 0;
    for (index, plan) in visual_plans.iter().enumerate() {
        let frames = &pixel_buffers[index];
        if plan.frames == 1 {
            picture_inputs.push(PictureInput {
                width: plan.canvas.0,
                height: plan.canvas.1,
                pixels: &frames[0],
                frame_index: 0,
            });
        } else {
            let slices = &clip_slices[clip_index];
            clip_index += 1;
            video_inputs.push(VideoInput {
                width: plan.canvas.0,
                height: plan.canvas.1,
                frames: slices,
                has_soundtrack: audio_plans.iter().any(|plan| plan.slot == Some(index)),
            });
        }
    }
    let audios = audio_plans
        .iter()
        .filter(|plan| plan.slot.is_none())
        .count();
    let has_visual = !picture_inputs.is_empty() || !video_inputs.is_empty();
    let job = PromptJob {
        prompt: &request.prompt,
        pictures: &picture_inputs,
        videos: &video_inputs,
        audios,
    };

    // prepare_ordered → forward（主机参考或 GPU 文本后端）。
    let prepared = host.prepare_ordered(&job, &request.references)?;
    let prompt_output = host.forward(&prepared)?;
    let hidden = host.hidden();

    // 后检查（与 run_prompt 相同）：形状 + 非有限 + 有视觉素材时标签不能全为文本。
    if prompt_output.context.len() != prepared.token_count * hidden {
        return Err(Error::shape(format!(
            "Prompt 交接：context {} 元素 ≠ {} token × {hidden}",
            prompt_output.context.len(),
            prepared.token_count
        )));
    }
    let non_finite = prompt_output
        .context
        .iter()
        .filter(|value| !value.is_finite())
        .count();
    if non_finite > 0 {
        return Err(Error::tensor(
            "context",
            format!("含 {non_finite} 个非有限值"),
        ));
    }
    if has_visual && prepared.tags.iter().all(|tag| *tag == Tag::Text) {
        return Err(Error::spec(
            "Prompt 标签全为文本（视觉占位必须为 Vision，不能全设为文本）",
        ));
    }

    // 指纹 + 原子写（覆盖保护见 PromptStore::write）。
    let parts = reference_parts(request, &prepared.digests)?;
    let input_fingerprint = input_fingerprint(model_id, config_digest, &request.prompt, &parts);
    let ref_digest = reference_fingerprint(&parts);
    PromptStore::write(
        output,
        &prompt_output.context,
        &prompt_output.tags,
        hidden,
        input_fingerprint,
        ref_digest,
        &request.prompt,
        model_id,
        overwrite,
    )?;
    Ok(EncodeReport {
        token_count: prepared.token_count,
        hidden,
        materials: prepared.digests.len(),
        input_fingerprint,
        output: output.to_path_buf(),
        elapsed: started.elapsed(),
    })
}

/// 重算当前请求参考素材的「实际视觉预处理输入」视图（probe + 解复用 +
/// 展示，不跑视觉塔、不跑 Qwen、不加载任何模型权重）。
///
/// 返回请求 references 的顺序化视图（[`reference_parts`]）：视觉摘要按
/// 视觉参考出现序挂载（视觉塔实际输入顺序），音频仅保留种类与位置。
/// 无视觉参考时不触碰工具链。
///
/// 错误条件：素材 probe/解复用/展示失败（与 encode-prompt 前置一致，
/// 带路径）；摘要数量与视觉参考数不符（Shape）。
pub fn reference_evidence(
    request: &GenerateRequest,
    tool: &FfmpegTool,
) -> Result<Vec<ReferencePart>> {
    // 条件计划（probe 素材 → 画布/帧数）。
    let (visual_plans, audio_plans) = plan_prompt_conditions(request, tool)?;
    if visual_plans.is_empty() {
        return reference_parts(request, &[]);
    }
    let temp = TempDir::new()?;
    // 逐视觉计划解复用（raw 临时文件放本目录，RAII 退出即删）。
    let mut pixel_buffers: Vec<Vec<Vec<f32>>> = Vec::with_capacity(visual_plans.len());
    for (index, plan) in visual_plans.iter().enumerate() {
        let out = temp.path.join(format!("frame{index}.raw"));
        let frames = demux_video_frames(tool, plan, &out)?;
        let _ = std::fs::remove_file(&out);
        pixel_buffers.push(frames);
    }
    // 组装输入视图（静图 → 视频，顺序与 run_prompt 一致）。
    let mut picture_inputs: Vec<PictureInput> = Vec::new();
    let mut video_inputs: Vec<VideoInput> = Vec::new();
    let mut clip_slices: Vec<Vec<&[f32]>> = Vec::new();
    for (index, plan) in visual_plans.iter().enumerate() {
        if plan.frames > 1 {
            let frames = &pixel_buffers[index];
            clip_slices.push(frames.iter().map(|frame| frame.as_slice()).collect());
        }
    }
    let mut clip_index = 0;
    for (index, plan) in visual_plans.iter().enumerate() {
        let frames = &pixel_buffers[index];
        if plan.frames == 1 {
            picture_inputs.push(PictureInput {
                width: plan.canvas.0,
                height: plan.canvas.1,
                pixels: &frames[0],
                frame_index: 0,
            });
        } else {
            let slices = &clip_slices[clip_index];
            clip_index += 1;
            video_inputs.push(VideoInput {
                width: plan.canvas.0,
                height: plan.canvas.1,
                frames: slices,
                has_soundtrack: audio_plans.iter().any(|plan| plan.slot == Some(index)),
            });
        }
    }
    let audios = audio_plans
        .iter()
        .filter(|plan| plan.slot.is_none())
        .count();
    let job = PromptJob {
        prompt: &request.prompt,
        pictures: &picture_inputs,
        videos: &video_inputs,
        audios,
    };
    // 摘要走展示预处理（无视觉塔、无 Qwen）。
    let digests = reference_digests(&job, &request.references)?;
    reference_parts(request, &digests)
}

/// `generate --saved-prompt` 的加载 + 校验入口（在任何 GPU/VAE 资源
/// 初始化之前调用；错误退出码由 CLI 映射为 1）。
///
/// 校验顺序：
/// 1. 文件可读 + 结构校验（format/dtype/shape/长度/有限值/L>0）与
///    `E == text_dim`（当前 DiT 头推导，见 [`PromptStore::load`]）；
/// 2. 含视觉参考时 tags 不能全为 Text（与 Prompt 后检查一致）；
/// 3. input_fingerprint 逐分量重核（提示词文本、文本模型、参考素材
///    顺序/内容/实际视觉预处理输入）；任一不符拒绝并给出分量级诊断；
/// 4. `config_digest` 为 Some（调用方带 `--backend-config`）时再核
///    input_fingerprint 全值（覆盖文本配置段）。
/// seed/steps/output/overwrite/video-only/save-wav/save-latent/budget/
/// window 不在指纹内，允许变化。
///
/// 错误：文件/结构错误带提示词文件路径（见 `load`）；分量不符报 Spec，
/// 带提示词文件路径与具体分量（附「请重新 encode-prompt」指引）。
pub fn load_for_request(
    path: &Path,
    request: &GenerateRequest,
    text_dim: usize,
    tool: &FfmpegTool,
    config_digest: Option<&[u8]>,
) -> Result<PromptStore> {
    let store = PromptStore::load(path, Some(text_dim))?;
    let path_text = path.display().to_string();
    // 含视觉参考时标签不能全为文本（视觉占位必须为 Vision）。
    if request.has_visual() && store.tags.iter().all(|tag| *tag == Tag::Text) {
        return Err(Error::spec(format!(
            "含视觉参考时标签不能全为 Text（L={}；视觉占位必须为 Vision）；请重新 encode-prompt",
            store.token_count
        ))
        .with_path(path_text));
    }
    if store.prompt_text != request.prompt {
        return Err(Error::spec(format!(
            "提示词文本已变化：文件 {stored:?} ≠ 请求 {current:?}；请重新 encode-prompt",
            stored = store.prompt_text,
            current = request.prompt
        ))
        .with_path(path_text));
    }
    if store.text_model != request.models.text {
        return Err(Error::spec(format!(
            "文本模型已变化：文件 {} ≠ 请求 models.text {}；请重新 encode-prompt",
            store.text_model, request.models.text
        ))
        .with_path(path_text));
    }
    let parts = reference_evidence(request, tool)?;
    let ref_digest = reference_fingerprint(&parts);
    if ref_digest != store.ref_digest {
        return Err(Error::spec(format!(
            "参考素材已变化（顺序/内容/实际视觉预处理输入）：ref_digest {:016x} ≠ 重算 {:016x}；请重新 encode-prompt",
            store.ref_digest, ref_digest
        ))
        .with_path(path_text));
    }
    if let Some(config) = config_digest {
        let fingerprint = input_fingerprint(&request.models.text, config, &request.prompt, &parts);
        if fingerprint != store.input_fingerprint {
            return Err(Error::spec(format!(
                "input_fingerprint 全值不符（文本配置段已变化）：文件 {:016x} ≠ 重算 {:016x}；请重新 encode-prompt",
                store.input_fingerprint, fingerprint
            ))
            .with_path(path_text));
        }
    }
    Ok(store)
}

/// JSON 字符串转义（`__metadata__` 值嵌入手工拼装的头部；
/// 与 `crate::json` 的转义解析对齐）。
fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// 解复用临时目录（RAII：退出即删）。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("v100h3rt-encode-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path).map_err(|error| {
            Error::io(format!("创建临时目录失败: {error}")).with_path(path.display().to_string())
        })?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Kind;
    use crate::pipeline::prompt::MaterialDigest;
    use crate::text::display::VisionGrid;

    fn temp(tag: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!(
            "v100h3rt-prompt-store-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    /// 4 字节 LE 头长 + 头 + 数据（直接拼字节，不依赖 PromptStore::write）。
    fn raw_file(dir: &TempDir, name: &str, header: &str, data: Vec<u8>) -> PathBuf {
        let path = dir.path.join(name);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&data);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn ctx_bytes(context: &[f32]) -> Vec<u8> {
        context
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// 数据区 = context f32 字节 + tags u8 字节（+ extra 张量 1 字节）。
    fn file_data(context: &[f32], tags: &[u8], extra: bool) -> Vec<u8> {
        let mut out = ctx_bytes(context);
        out.extend_from_slice(tags);
        if extra {
            out.push(0);
        }
        out
    }

    /// 手工拼标准头（文档顺序与 PromptStore::write 一致）。
    fn standard_header(
        ctx_dtype: &str,
        ctx_element_bytes: usize,
        ctx_shape: &[usize],
        tags_shape: &[usize],
        format: &str,
        omit: &str,
        extra_tensor: bool,
    ) -> String {
        let ctx_bytes: usize = ctx_shape.iter().product::<usize>() * ctx_element_bytes;
        let tags_bytes: usize = tags_shape.iter().product::<usize>();
        let total = ctx_bytes + tags_bytes;
        let shape = |dims: &[usize]| {
            dims.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        let mut tensors = vec![
            format!(
                "\"{CONTEXT_KEY}\":{{\"dtype\":\"{ctx_dtype}\",\"shape\":[{}],\"data_offsets\":[0,{ctx_bytes}]}}",
                shape(ctx_shape)
            ),
            format!(
                "\"{TAGS_KEY}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{ctx_bytes},{total}]}}",
                shape(tags_shape)
            ),
        ];
        if extra_tensor {
            tensors.push(format!(
                "\"extra\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[{total},{plus}]}}",
                plus = total + 1
            ));
        }
        let token_count = ctx_shape.get(1).copied().unwrap_or(0);
        let hidden = ctx_shape.get(2).copied().unwrap_or(0);
        let mut meta = vec![format!("\"format\":\"{format}\"")];
        if omit != "token_count" {
            meta.push(format!("\"token_count\":\"{token_count}\""));
        }
        if omit != "hidden" {
            meta.push(format!("\"hidden\":\"{hidden}\""));
        }
        if omit != "input_fingerprint" {
            meta.push("\"input_fingerprint\":\"123\"".to_owned());
        }
        if omit != PROMPT_TEXT_KEY {
            meta.push(format!("\"{PROMPT_TEXT_KEY}\":\"a cat\""));
        }
        if omit != TEXT_MODEL_KEY {
            meta.push(format!("\"{TEXT_MODEL_KEY}\":\"text.safetensors\""));
        }
        if omit != REF_DIGEST_KEY {
            meta.push(format!("\"{REF_DIGEST_KEY}\":\"42\""));
        }
        format!(
            "{{{},\"__metadata__\":{{{} }}}}",
            tensors.join(","),
            meta.join(",")
        )
    }

    #[test]
    fn write_load_roundtrip() {
        let dir = temp("roundtrip");
        let path = dir.path.join("prompt.safetensors");
        let context: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let tags = [Tag::Vision, Tag::Text, Tag::Audio];
        PromptStore::write(
            &path,
            &context,
            &tags,
            4,
            0xDEAD_BEEF,
            0x1234,
            "a \"cat\" with \\ newline\n中文",
            "text/qwen.safetensors",
            false,
        )
        .unwrap();
        let store = PromptStore::load(&path, Some(4)).unwrap();
        assert_eq!(store.context, context);
        assert_eq!(store.tags, tags);
        assert_eq!(store.hidden, 4);
        assert_eq!(store.token_count, 3);
        assert_eq!(store.input_fingerprint, 0xDEAD_BEEF);
        assert_eq!(store.ref_digest, 0x1234);
        assert_eq!(store.prompt_text, "a \"cat\" with \\ newline\n中文");
        assert_eq!(store.text_model, "text/qwen.safetensors");
        let index = Index::open(&path).unwrap();
        assert_eq!(
            index
                .metadata()
                .iter()
                .find(|(key, _)| key == "format")
                .unwrap()
                .1,
            FORMAT
        );
    }

    #[test]
    fn load_rejects_wrong_format() {
        let dir = temp("format");
        // v1 旧格式同样拒绝（元数据缺 prompt_text/text_model/ref_digest）。
        let header = standard_header("F32", 4, &[1, 2, 1], &[2], "v100h3rt-prompt-v1", "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 2.0], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Header);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_tag_length_mismatch() {
        // context [1, 2, 1]（L=2）但 tags 形状 [3]（长度 ≠ L）。
        let dir = temp("taglen");
        let header = standard_header("F32", 4, &[1, 2, 1], &[3], FORMAT, "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 1.0, 1.0, 1.0], &[1, 1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Shape);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_missing_prompt_text_metadata() {
        let dir = temp("prompttext");
        let header = standard_header("F32", 4, &[1, 2, 1], &[2], FORMAT, PROMPT_TEXT_KEY, false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 1.0], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Header);
        assert!(err.key().is_some_and(|key| key == PROMPT_TEXT_KEY));
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_truncated_data() {
        let dir = temp("trunc");
        let path = dir.path.join("p.safetensors");
        PromptStore::write(
            &path,
            &[1.0; 8],
            &[Tag::Text, Tag::Vision],
            4,
            7,
            1,
            "p",
            "m",
            false,
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        let err = PromptStore::load(&path, Some(4)).unwrap_err();
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_non_finite_context() {
        let dir = temp("nan");
        // 0x7FC00000 为 +NaN 位模式。
        let header = standard_header("F32", 4, &[1, 2, 1], &[2], FORMAT, "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, f32::from_bits(0x7FC0_0000)], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Tensor);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_invalid_tag() {
        let dir = temp("tag");
        let header = standard_header("F32", 4, &[1, 2, 1], &[2], FORMAT, "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 1.0], &[1, 3], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Tensor);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_batch_not_one() {
        let dir = temp("batch");
        // [2, 2, 2]：字节数与 [1, 4, 2] 相同，batch ≠ 1。
        let header = standard_header("F32", 4, &[2, 2, 2], &[2], FORMAT, "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[0.0; 8], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(2)).unwrap_err();
        assert_eq!(err.kind(), Kind::Shape);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_zero_tokens() {
        let dir = temp("zero");
        let header = standard_header("F32", 4, &[1, 0, 4], &[0], FORMAT, "", false);
        let path = raw_file(&dir, "p.safetensors", &header, file_data(&[], &[], false));
        let err = PromptStore::load(&path, Some(4)).unwrap_err();
        assert_eq!(err.kind(), Kind::Shape);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_wrong_context_dtype() {
        let dir = temp("dtype");
        let header = standard_header("BF16", 2, &[1, 2, 1], &[2], FORMAT, "", false);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 2.0], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Tensor);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_extra_tensor() {
        let dir = temp("extra");
        let header = standard_header("F32", 4, &[1, 2, 1], &[2], FORMAT, "", true);
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 2.0], &[1, 1], true),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Header);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_missing_fingerprint_metadata() {
        let dir = temp("meta");
        let header = standard_header(
            "F32",
            4,
            &[1, 2, 1],
            &[2],
            FORMAT,
            "input_fingerprint",
            false,
        );
        let path = raw_file(
            &dir,
            "p.safetensors",
            &header,
            file_data(&[1.0, 2.0], &[1, 1], false),
        );
        let err = PromptStore::load(&path, Some(1)).unwrap_err();
        assert_eq!(err.kind(), Kind::Header);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn load_rejects_unexpected_hidden() {
        let dir = temp("hidden");
        let path = dir.path.join("p.safetensors");
        PromptStore::write(
            &path,
            &[1.0; 4],
            &[Tag::Text, Tag::Vision],
            2,
            9,
            1,
            "p",
            "m",
            false,
        )
        .unwrap();
        let err = PromptStore::load(&path, Some(99)).unwrap_err();
        assert_eq!(err.kind(), Kind::Spec);
        assert_eq!(
            err.path().map(String::from),
            Some(path.display().to_string())
        );
    }

    #[test]
    fn write_refuses_overwrite_without_flag() {
        let dir = temp("overwrite");
        let path = dir.path.join("p.safetensors");
        let context_a = vec![1.0; 4];
        let context_b = vec![2.0; 4];
        let tags = [Tag::Text, Tag::Vision];
        PromptStore::write(&path, &context_a, &tags, 2, 1, 1, "p", "m", false).unwrap();
        let bytes_a = std::fs::read(&path).unwrap();
        let err =
            PromptStore::write(&path, &context_b, &tags, 2, 2, 1, "p", "m", false).unwrap_err();
        assert_eq!(err.kind(), Kind::Io);
        assert!(err.path().is_some());
        assert_eq!(std::fs::read(&path).unwrap(), bytes_a);
        PromptStore::write(&path, &context_b, &tags, 2, 2, 1, "p", "m", true).unwrap();
        let store = PromptStore::load(&path, Some(2)).unwrap();
        assert_eq!(store.context, context_b);
        assert_eq!(store.input_fingerprint, 2);
    }

    #[test]
    fn write_rejects_directory_output() {
        let dir = temp("atomic");
        let out = dir.path.join("outdir");
        std::fs::create_dir_all(&out).unwrap();
        let err = PromptStore::write(&out, &[1.0, 2.0], &[Tag::Text], 2, 3, 1, "p", "m", true)
            .unwrap_err();
        assert_eq!(err.kind(), Kind::Io);
        assert!(err.path().is_some());
        assert!(out.is_dir(), "目录须保留");
        for entry in std::fs::read_dir(&out).unwrap() {
            let name = entry.unwrap().file_name();
            assert!(
                !name.to_string_lossy().contains(".tmp."),
                "目录中不应有临时残留：{name:?}"
            );
        }
    }

    fn parts_fixture() -> Vec<ReferencePart> {
        vec![
            ReferencePart {
                kind: 0,
                digest: Some(MaterialDigest {
                    grid: VisionGrid {
                        height: 2,
                        width: 3,
                    },
                    frames: 1,
                    has_soundtrack: false,
                    content: 0x1111,
                }),
            },
            ReferencePart {
                kind: 2,
                digest: None,
            },
            ReferencePart {
                kind: 1,
                digest: Some(MaterialDigest {
                    grid: VisionGrid {
                        height: 4,
                        width: 5,
                    },
                    frames: 17,
                    has_soundtrack: true,
                    content: 0x2222,
                }),
            },
        ]
    }

    #[test]
    fn input_fingerprint_tracks_inputs() {
        let parts = parts_fixture();
        let base = input_fingerprint("text/qwen.safetensors", b"cfg", "a cat", &parts);
        assert_eq!(
            base,
            input_fingerprint("text/qwen.safetensors", b"cfg", "a cat", &parts)
        );
        assert_ne!(
            base,
            input_fingerprint("text/qwen.safetensors", b"cfg", "another", &parts)
        );
        assert_ne!(
            base,
            input_fingerprint("text/other.safetensors", b"cfg", "a cat", &parts)
        );
        let mut extra_audio = parts.clone();
        extra_audio.push(ReferencePart {
            kind: 2,
            digest: None,
        });
        assert_ne!(
            base,
            input_fingerprint("text/qwen.safetensors", b"cfg", "a cat", &extra_audio)
        );
        assert_ne!(
            base,
            input_fingerprint("text/qwen.safetensors", b"cfgx", "a cat", &parts)
        );
        let mut swapped = parts.clone();
        swapped.swap(0, 1);
        assert_ne!(
            base,
            input_fingerprint("text/qwen.safetensors", b"cfg", "a cat", &swapped)
        );
    }

    #[test]
    fn reference_reorder_picture_audio_changes_fingerprint() {
        // 音频占位标签位置随参考列表序变化 ⇒ 编码结果变化 ⇒ 指纹必须不同
        //（旧口径仅视觉摘要 + 音频计数，无法区分 [图, 音频] 与 [音频, 图]）。
        let picture = ReferencePart {
            kind: 0,
            digest: Some(MaterialDigest {
                grid: VisionGrid {
                    height: 2,
                    width: 3,
                },
                frames: 1,
                has_soundtrack: false,
                content: 0x1111,
            }),
        };
        let audio = ReferencePart {
            kind: 2,
            digest: None,
        };
        let picture_first = vec![picture.clone(), audio.clone()];
        let audio_first = vec![audio, picture];
        assert_ne!(
            reference_fingerprint(&picture_first),
            reference_fingerprint(&audio_first)
        );
        assert_ne!(
            input_fingerprint("m", b"c", "p", &picture_first),
            input_fingerprint("m", b"c", "p", &audio_first)
        );
    }

    #[test]
    fn config_digest_is_deterministic_and_sensitive() {
        use crate::json::Value;
        let value = Value::Object(vec![
            ("dtype".to_owned(), Value::String("bf16".to_owned())),
            ("layers".to_owned(), Value::Number(50.0)),
        ]);
        let digest = config_digest(&value);
        assert_eq!(digest, config_digest(&value));
        let changed = Value::Object(vec![
            ("dtype".to_owned(), Value::String("fp16".to_owned())),
            ("layers".to_owned(), Value::Number(50.0)),
        ]);
        assert_ne!(digest, config_digest(&changed));
        let reordered = Value::Object(vec![
            ("layers".to_owned(), Value::Number(50.0)),
            ("dtype".to_owned(), Value::String("bf16".to_owned())),
        ]);
        assert_ne!(digest, config_digest(&reordered));
    }

    /// 全链路（纯 T2VA、无素材）：tiny Qwen + 视觉塔内存权重 →
    /// `encode_to_file` → `PromptStore::load`。不触碰 DiT/VAE 权重文件，
    /// 不生成视频；同时验证指纹稳定性与提示词敏感性。
    #[test]
    fn encode_to_file_t2va_end_to_end() {
        use crate::text::bpe::{LabelSpec, Tokenizer};
        use crate::text::display::PATCH_VALUES;
        use crate::text::qwen::{EmbedStore, Qwen, QwenConfig, QwenLayerWeights, QwenWeights};
        use crate::text::vision::{
            BlockWeights, MergerWeights, Vision, VisionConfig, VisionWeights,
        };

        // 确定性非零值（RMSNorm 除零会产生 NaN）。
        let fill = |n: usize, phase: usize| -> Vec<f32> {
            (0..n)
                .map(|i| 0.05 + ((i + phase) % 7) as f32 * 0.01)
                .collect()
        };
        let tokenizer = Tokenizer::h3().unwrap();
        let vocab = tokenizer.vocab_size();
        let qwen_cfg = QwenConfig {
            vocab,
            layers: 2,
            hidden: 32,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 16,
            ffn: 32,
            rope_freqs: 2,
            rope_base: 100.0,
            rms_eps: 1e-6,
        };
        let qwen = QwenWeights {
            layers: (0..qwen_cfg.layers)
                .map(|l| QwenLayerWeights {
                    input_ln: fill(32, l),
                    q_proj: fill(32 * 32, l * 3 + 1),
                    k_proj: fill(16 * 32, l * 3 + 2),
                    v_proj: fill(16 * 32, l * 3 + 4),
                    q_norm: fill(16, l * 5 + 1),
                    k_norm: fill(16, l * 5 + 2),
                    o_proj: fill(32 * 32, l * 5 + 3),
                    post_ln: fill(32, l * 5 + 4),
                    gate: fill(32 * 32, l * 5 + 5),
                    up: fill(32 * 32, l * 5 + 6),
                    down: fill(32 * 32, l * 5 + 7),
                })
                .collect(),
        };
        let vision_cfg = VisionConfig {
            hidden: 8,
            out_dim: 8,
            layers: 1,
            heads: 1,
            head_dim: 8,
            ffn: 16,
            pos_grid: 2,
            ln_eps: 1e-6,
            gelu_tanh: true,
            rotary_theta: 10_000.0,
            deepstack_layers: None,
        };
        let vision = VisionWeights {
            patch_proj: fill(8 * PATCH_VALUES, 11),
            patch_bias: fill(8, 12),
            pos_embed: fill(4 * 8, 13),
            blocks: vec![BlockWeights {
                norm1: fill(8, 21),
                norm1_bias: fill(8, 22),
                qkv: fill(24 * 8, 23),
                qkv_bias: fill(24, 24),
                proj: fill(8 * 8, 25),
                proj_bias: fill(8, 26),
                norm2: fill(8, 27),
                norm2_bias: fill(8, 28),
                fc1: fill(16 * 8, 29),
                fc1_bias: fill(16, 30),
                fc2: fill(8 * 16, 31),
                fc2_bias: fill(8, 32),
            }],
            merger: MergerWeights {
                norm_dim: 8,
                norm: fill(8, 41),
                norm_bias: fill(8, 42),
                fc1: fill(32 * 32, 43),
                fc1_bias: fill(32, 44),
                fc2: fill(8 * 32, 45),
                fc2_bias: fill(8, 46),
            },
            // DeepStack 必须恰 3 个（norm_dim = 4×hidden）；None 源层时不接通。
            deepstack: (0..3)
                .map(|l| MergerWeights {
                    norm_dim: 32,
                    norm: fill(32, 51 + l * 4),
                    norm_bias: fill(32, 52 + l * 4),
                    fc1: fill(32 * 32, 53 + l * 4),
                    fc1_bias: fill(32, 54 + l * 4),
                    fc2: fill(8 * 32, 55 + l * 4),
                    fc2_bias: fill(8, 56 + l * 4),
                })
                .collect(),
        };
        let host = PromptHost::new(
            LabelSpec::default(),
            tokenizer,
            Vision::new(vision_cfg, vision).unwrap(),
            Qwen::new(qwen_cfg, qwen).unwrap(),
            EmbedStore::new(fill(vocab * 32, 51), vocab, 32).unwrap(),
        );

        let dir = temp("e2e");
        let request_path = dir.path.join("request.json");
        std::fs::write(
            &request_path,
            r#"{
              "family": "ref2va",
              "prompt": "a cat sits on the windowsill",
              "width": 832,
              "height": 480,
              "frames": 81,
              "seed": 0,
              "steps": 8,
              "models": {
                "dit": "dit.safetensors",
                "text": "text.safetensors",
                "video_vae": "video_vae.safetensors",
                "audio_vae": "audio_vae.safetensors"
              },
              "output": "out.mp4"
            }"#,
        )
        .unwrap();
        let request = GenerateRequest::read(&request_path).unwrap();
        let tool = FfmpegTool::default_paths();
        let out = dir.path.join("prompt.safetensors");
        let report = encode_to_file(
            &request,
            &host,
            &tool,
            "text.safetensors",
            b"digest",
            &out,
            false,
        )
        .unwrap();
        assert!(report.token_count > 0);
        assert_eq!(report.hidden, 32);
        assert_eq!(report.materials, 0);

        let store = PromptStore::load(&out, Some(32)).unwrap();
        assert_eq!(store.token_count, report.token_count);
        assert_eq!(store.hidden, 32);
        assert_eq!(store.input_fingerprint, report.input_fingerprint);
        // 纯 T2VA：标签全为文本。
        assert!(store.tags.iter().all(|tag| *tag == Tag::Text));

        // 同一输入重跑：context 与指纹逐位一致。
        let out2 = dir.path.join("prompt2.safetensors");
        let report2 = encode_to_file(
            &request,
            &host,
            &tool,
            "text.safetensors",
            b"digest",
            &out2,
            false,
        )
        .unwrap();
        let store2 = PromptStore::load(&out2, Some(32)).unwrap();
        assert_eq!(store2.context, store.context);
        assert_eq!(report2.input_fingerprint, report.input_fingerprint);

        // 提示词变化 → 指纹变化。
        let mut request2 = request.clone();
        request2.prompt = "another completely different prompt".to_owned();
        let out3 = dir.path.join("prompt3.safetensors");
        let report3 = encode_to_file(
            &request2,
            &host,
            &tool,
            "text.safetensors",
            b"digest",
            &out3,
            false,
        )
        .unwrap();
        assert_ne!(report3.input_fingerprint, report.input_fingerprint);
        // 编码不生成视频。
        assert!(!dir.path.join("out.mp4").exists());
    }
}
