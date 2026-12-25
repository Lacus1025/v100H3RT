//! 输入输出。
//!
//! 功能：
//! - `Request::read`：读 request.safetensors，解出 context/video/audio（f32）与
//!   两个 shift，供引擎使用。
//! - `write_output`：把采样结果写成标准 4 字节头长 safetensors（latent.video/
//!   latent.audio 为 F32，形状保持输入），并写入 steps 与 shifts 元数据。
//!
//! 约束：
//! - 只做 FP16 路径的宿主侧编解码：请求张量接受 F32/F16/BF16 源精度，统一还原
//!   为 f32（FP32 属内部数值处理，不做精度选择，不新增量化后端）。
//! - 校验 batch 维 == 1、各维为正、音频声道侧维 == 2、数值有限；元数据 shift
//!   必须为有限正数。
//! - 写输出失败不覆盖已有有效文件：先写同目录临时文件，全部成功后 rename；
//!   任何失败删除临时文件，原文件保持不动。
//! - 零外部 crate：JSON 头手工拼装，数值用标准库。

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::weights::header::{DType, Index};
use crate::weights::load::f16_to_f32_bits;

/// 采样请求（主机侧；输入是已生成的固定噪声，所有 rank 共用）。
///
/// 形状、布局、单位：所有张量为行主序 f32，batch 维已剥离；
/// `video_shape`/`audio_shape` 为剥离 batch 后的维度，与对应 vec 的元素数一致。
/// 所有权：vec 独立持有数据，与源文件解耦（文件读入后即关闭）。
pub struct Request {
    /// [L, E] 行主序（batch 维已剥离）
    pub context: Vec<f32>,
    /// [Cv, F, H, W] 行主序
    pub video: Vec<f32>,
    /// [Ca, 2, S] 行主序（通道、声道侧、帧）
    pub audio: Vec<f32>,
    pub video_shape: [usize; 4],
    pub audio_shape: [usize; 3],
    /// 有限正数
    pub shift_video: f32,
    /// 有限正数
    pub shift_audio: f32,
}

impl Request {
    /// 读 request.safetensors：
    /// 必需键 input.context [1,L,E]、input.video [1,Cv,F,H,W]、input.audio [1,Ca,S,A]
    /// （dtype ∈ F32/F16/BF16，解码为 f32；出现非有限值报 Tensor 错误，带键名）；
    /// `__metadata__` 中 shift_video/shift_audio（字符串 → 有限正 f32，缺失/不可解析/
    /// 非有限/≤0 报 Header 错误，带键名）。
    /// 校验：batch 维 == 1、各维为正、音频声道侧维 == 2、数值有限。
    /// 所有权：文件读入内存后关闭；错误带路径。
    pub fn read(path: &Path) -> Result<Self> {
        let index = Index::open(path)?;
        let path_text = path.display().to_string();

        let (ctx_shape, context) = read_tensor_f32(&index, "input.context")?;
        check_request_shape("input.context", &ctx_shape, 3, &path_text)?;
        let (vid_shape, video) = read_tensor_f32(&index, "input.video")?;
        // input.video 为 [1,Cv,F,H,W]（5 维，含 batch）。
        check_request_shape("input.video", &vid_shape, 5, &path_text)?;
        let (aud_shape, audio) = read_tensor_f32(&index, "input.audio")?;
        check_request_shape("input.audio", &aud_shape, 4, &path_text)?;
        check_audio_side("input.audio", &aud_shape, &path_text)?;

        require_finite("input.context", &context, &path_text)?;
        require_finite("input.video", &video, &path_text)?;
        require_finite("input.audio", &audio, &path_text)?;

        let shift_video = read_shift(&index, "shift_video", &path_text)?;
        let shift_audio = read_shift(&index, "shift_audio", &path_text)?;

        Ok(Self {
            context,
            video,
            audio,
            video_shape: [vid_shape[1], vid_shape[2], vid_shape[3], vid_shape[4]],
            audio_shape: [aud_shape[1], aud_shape[2], aud_shape[3]],
            shift_video,
            shift_audio,
        })
    }
}

/// 读单个张量并解码为 f32。
///
/// 返回（行主序形状，行主序 f32 值）。
/// 错误条件：键缺失（MissingKey，带路径）；dtype 不是 F32/F16/BF16（Tensor，带键名）；
/// 文件打开/定位/读取失败（Io，带键名与路径）。
fn read_tensor_f32(index: &Index, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let path_text = index.path().display().to_string();
    let info = index
        .get(key)
        .ok_or_else(|| Error::missing_key(key).with_path(path_text.clone()))?;
    let dtype = info.dtype;
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(Error::tensor(
            key,
            format!("不支持的 dtype {dtype:?}（只支持 F32/F16/BF16）"),
        )
        .with_path(path_text));
    }
    let elements = info.element_count();
    let byte_count = info.byte_count();
    let start = index.file_offset(info);

    let mut file = File::open(index.path()).map_err(|e| {
        Error::io(e.to_string())
            .with_key(key)
            .with_path(path_text.clone())
    })?;
    file.seek(SeekFrom::Start(start as u64)).map_err(|e| {
        Error::io(format!("数据区定位失败: {e}"))
            .with_key(key)
            .with_path(path_text.clone())
    })?;
    let mut raw = vec![0u8; byte_count];
    file.read_exact(&mut raw).map_err(|e| {
        Error::io(format!("数据区读取失败（文件截断？）: {e}"))
            .with_key(key)
            .with_path(path_text.clone())
    })?;

    let mut values = Vec::with_capacity(elements);
    for i in 0..elements {
        values.push(match dtype {
            DType::F32 => {
                f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
            }
            DType::F16 => f32::from_bits(f16_to_f32_bits(u16::from_le_bytes([
                raw[2 * i],
                raw[2 * i + 1],
            ]))),
            DType::BF16 => {
                f32::from_bits(u32::from(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) << 16)
            }
            _ => unreachable!("dtype 已限定为 F32/F16/BF16"),
        });
    }
    Ok((info.shape.clone(), values))
}

/// 校验 batch 维 == 1、维数正确、各维为正。
fn check_request_shape(key: &str, shape: &[usize], ndim: usize, path: &str) -> Result<()> {
    if shape.len() != ndim {
        return Err(
            Error::shape(format!("{key} 应为 {ndim} 维，实际 {shape:?}"))
                .with_key(key)
                .with_shape(shape.to_vec())
                .with_path(path),
        );
    }
    if shape[0] != 1 {
        return Err(
            Error::shape(format!("{key} batch 维必须为 1，实际 {}", shape[0]))
                .with_key(key)
                .with_shape(shape.to_vec())
                .with_path(path),
        );
    }
    for (i, dim) in shape.iter().enumerate() {
        if *dim == 0 {
            return Err(
                Error::shape(format!("{key} 第 {} 维必须为正，实际 0", i + 1))
                    .with_key(key)
                    .with_shape(shape.to_vec())
                    .with_path(path),
            );
        }
    }
    Ok(())
}

/// 校验音频声道侧维（第 3 维）为 2。
fn check_audio_side(key: &str, shape: &[usize], path: &str) -> Result<()> {
    if shape.len() == 4 && shape[2] != 2 {
        return Err(
            Error::shape(format!("{key} 声道侧维必须为 2，实际 {}", shape[2]))
                .with_key(key)
                .with_shape(shape.to_vec())
                .with_path(path),
        );
    }
    Ok(())
}

/// 出现非有限值报 Tensor 错误（带键名与计数）。
fn require_finite(key: &str, values: &[f32], path: &str) -> Result<()> {
    let bad = values.iter().filter(|v| !v.is_finite()).count();
    if bad > 0 {
        return Err(Error::tensor(key, format!("含 {bad} 个非有限值（NaN/±Inf）")).with_path(path));
    }
    Ok(())
}

/// 读 `__metadata__` 中的 shift（字符串 → 有限正 f32）。
fn read_shift(index: &Index, key: &str, path: &str) -> Result<f32> {
    let text = index
        .metadata()
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.clone());
    let text = match text {
        Some(value) => value,
        None => {
            return Err(Error::header(format!("__metadata__ 缺少 {key}"))
                .with_key(key)
                .with_path(path));
        }
    };
    let parsed: f32 = text.parse().map_err(|_| {
        Error::header(format!("{key} 不可解析: {text:?}"))
            .with_key(key)
            .with_path(path)
    })?;
    if !parsed.is_finite() {
        return Err(
            Error::header(format!("{key} 必须为有限正数，实际 {text:?}"))
                .with_key(key)
                .with_path(path),
        );
    }
    if parsed <= 0.0 {
        return Err(Error::header(format!("{key} 必须为正数，实际 {text:?}"))
            .with_key(key)
            .with_path(path));
    }
    Ok(parsed)
}

/// 写采样输出：safetensors（标准 4 字节头长布局），键 latent.video [1,C,F,H,W]、
/// latent.audio [1,Ca,2,S]（F32，保持输入形状）+ `__metadata__`（steps、shift_video、
/// shift_audio 字符串）。失败不覆盖已有有效文件：先写同目录临时文件，全部成功后
/// rename；任何失败删除临时文件，原文件保持不动。
///
/// 形状、布局、单位：video/audio 为行主序 f32，长度必须分别等于
/// video_shape/audio_shape 各维之积（写入头部时补 batch 维 1）。
/// 错误条件：长度与形状不符（Shape）；目录不存在、写盘或 rename 失败（Io，带路径）。
pub fn write_output(
    path: &Path,
    video: &[f32],
    video_shape: [usize; 4],
    audio: &[f32],
    audio_shape: [usize; 3],
    steps: usize,
    shift_video: f32,
    shift_audio: f32,
) -> Result<()> {
    let path_text = path.display().to_string();
    let video_elements: usize = video_shape.iter().product();
    if video_elements != video.len() {
        return Err(Error::shape(format!(
            "latent.video 需 {video_elements} 个元素，实际 {} 个",
            video.len()
        ))
        .with_path(path_text));
    }
    let audio_elements: usize = audio_shape.iter().product();
    if audio_elements != audio.len() {
        return Err(Error::shape(format!(
            "latent.audio 需 {audio_elements} 个元素，实际 {} 个",
            audio.len()
        ))
        .with_path(path_text));
    }

    let mut vshape: Vec<usize> = Vec::with_capacity(5);
    vshape.push(1);
    vshape.extend_from_slice(&video_shape);
    let mut ashape: Vec<usize> = Vec::with_capacity(4);
    ashape.push(1);
    ashape.extend_from_slice(&audio_shape);

    let video_bytes = video.len() * 4;
    let header = format!(
        "{{\"latent.video\":{{\"dtype\":\"F32\",\"shape\":[{vs}],\"data_offsets\":[0,{vb}]}}\
         ,\"latent.audio\":{{\"dtype\":\"F32\",\"shape\":[{as_}],\"data_offsets\":[{vb},{total}]}}\
         ,\"__metadata__\":{{\"steps\":\"{steps}\",\"shift_video\":\"{sv}\",\"shift_audio\":\"{sa}\"}}}}",
        vs = shape_str(&vshape),
        vb = video_bytes,
        as_ = shape_str(&ashape),
        total = video_bytes + audio.len() * 4,
        steps = steps,
        sv = shift_video,
        sa = shift_audio,
    );

    // 先写同目录临时文件，全部成功后 rename；任何失败删除临时文件，原文件不动。
    let temp = temp_path(path);
    if let Err(error) = write_safetensors(&temp, &header, video, audio) {
        let _ = std::fs::remove_file(&temp);
        return Err(error.with_path(path_text));
    }
    std::fs::rename(&temp, path).map_err(|e| {
        let _ = std::fs::remove_file(&temp);
        Error::io(format!("rename 失败: {e}")).with_path(path_text)
    })?;
    Ok(())
}

/// 同目录临时文件名（带进程号避免并发碰撞）。
fn temp_path(path: &Path) -> PathBuf {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.safetensors");
    dir.join(format!("{stem}.tmp.{}", std::process::id()))
}

/// 把 4 字节头长 + 头 + video 字节 + audio 字节写入指定文件。
fn write_safetensors(path: &Path, header: &str, video: &[f32], audio: &[f32]) -> Result<()> {
    let path_text = path.display().to_string();
    let mut file =
        File::create(path).map_err(|e| Error::io(e.to_string()).with_path(path_text.clone()))?;
    file.write_all(&(header.len() as u32).to_le_bytes())
        .map_err(|e| Error::io(format!("写入头长失败: {e}")).with_path(path_text.clone()))?;
    file.write_all(header.as_bytes())
        .map_err(|e| Error::io(format!("写入头部失败: {e}")).with_path(path_text.clone()))?;
    file.write_all(&f32_bytes(video)).map_err(|e| {
        Error::io(format!("写入 latent.video 失败: {e}")).with_path(path_text.clone())
    })?;
    file.write_all(&f32_bytes(audio)).map_err(|e| {
        Error::io(format!("写入 latent.audio 失败: {e}")).with_path(path_text.clone())
    })?;
    file.flush()
        .map_err(|e| Error::io(format!("刷新失败: {e}")).with_path(path_text.clone()))?;
    file.sync_all()
        .map_err(|e| Error::io(format!("落盘失败: {e}")).with_path(path_text))
}

/// f32 切片的小端字节序列。
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// 维度数组转 JSON 内容（不含方括号）。
fn shape_str(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
