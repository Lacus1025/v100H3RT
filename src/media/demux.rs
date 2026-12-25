//! 解复用参数数组构造与 24 fps 时间戳映射。
//!
//! 功能：
//! - [`probe_args`]：ffprobe 参数数组（JSON 输出 format + streams 元数据结构）；
//! - [`probe_media`]：执行一次 ffprobe 并解析为 [`MediaProbe`]（画布/时长/
//!   音视频流属性；素材类型诊断）；
//! - [`VideoDemux`]：视频流解复用到 rawvideo rgb24，24 fps 重采样并缩放到
//!   目标画布（静图无 fps 重采样，取第 1 帧）；
//! - [`AudioDemux`]：音频流解复用到 s16le raw，32 kHz 双声道；
//! - 时间戳 → 24 fps 帧索引映射：[`ts_to_frame`]、[`duration_to_frames`]、
//!   [`reference_frames`]（参考视频先限制目标长度再向下对齐 $17k+5$）。
//!
//! 约束：
//! - 参数数组是纯构造函数（无副作用），测试逐字固定值；实际执行由调用方经
//!   [`super::tool::FfmpegTool::run`] 完成（二进制缺失报「工具缺失」）；
//! - 真实素材解码留； 用自生成小文件（或字节 + 元数据桩）验证
//!   解复用参数与映射边界。
//!
//! 形状/单位约定：
//! - 视频输出为 rgb24 行主序字节，每帧 `width × height × 3`；
//! - 音频输出为 s16le 小端字节，双声道交织，每声道样本数 × 2 × 2 字节；
//! - 时间单位：秒（f64）；帧索引 0 起。

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::media::tool::FfmpegTool;
use crate::pipeline::Grid;

/// 目标视频帧率（帧/秒）。
pub const TARGET_FPS: f64 = 24.0;
/// 目标音频采样率（Hz）。
pub const AUDIO_RATE: usize = 32_000;
/// 目标音频声道数（双声道）。
pub const AUDIO_CHANNELS: usize = 2;

/// ffprobe 参数数组（probe 格式与全部流，JSON 输出）。
///
/// 逐字固定值：`-v error -print_format json -show_format -show_streams <input>`。
pub fn probe_args(input: &Path) -> Vec<String> {
    vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-print_format".to_owned(),
        "json".to_owned(),
        "-show_format".to_owned(),
        "-show_streams".to_owned(),
        input.display().to_string(),
    ]
}

/// 视频解复用计划：输入 → rawvideo rgb24（24 fps、目标画布）。
///
/// 形状/布局：`out` 为原始 rgb24 字节流，每帧 `width × height × 3` 字节。
/// 单位：像素、帧。所有权：值类型。
/// 错误条件：`args` 纯构造无错误；执行错误见 [`super::tool::FfmpegTool`]。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoDemux {
    /// 输入素材路径（相对于请求文件目录，已由调用方解析）。
    pub input: PathBuf,
    /// raw 输出路径（本次临时文件，由调用方登记）。
    pub out: PathBuf,
    /// 目标画布宽（像素，32 倍数）。
    pub width: usize,
    /// 目标画布高（像素，32 倍数）。
    pub height: usize,
    /// 输出帧数上限；0 = 不限制。
    pub max_frames: usize,
    /// `true` 为静图（单帧，不做 fps 重采样）。
    pub still: bool,
    /// `true` = 等比覆盖后居中裁切（`scale=WxH:force_original_aspect_ratio=
    /// increase,crop=WxH`，尾帧语义）；`false` = 直接拉伸（首帧与参考素材）。
    pub cover: bool,
}

impl VideoDemux {
    /// 参数数组
    /// - 视频：`-v error -y -i <in> [-frames:v N] -vf fps=24,scale=WxH:flags=bicubic
    ///   -pix_fmt rgb24 -f rawvideo <out>`；
    /// - 静图（拉伸）：`-v error -y -i <in> -frames:v 1
    ///   -vf scale=WxH:flags=bicubic -pix_fmt rgb24 -f rawvideo <out>`；
    /// - 静图（等比覆盖居中裁切）：`-v error -y -i <in> -frames:v 1
    ///   -vf scale=WxH:force_original_aspect_ratio=increase:flags=bicubic,
    ///   crop=W:H -pix_fmt rgb24 -f rawvideo <out>`（bicubic 归 scale，crop 无
    ///   flags 选项，宽高以冒号分隔）。
    pub fn args(&self) -> Vec<String> {
        let mut args = vec![
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            self.input.display().to_string(),
        ];
        if self.still {
            let scale = if self.cover {
                format!(
                    "scale={}x{}:force_original_aspect_ratio=increase:flags=bicubic,crop={}:{}",
                    self.width, self.height, self.width, self.height
                )
            } else {
                format!("scale={}x{}:flags=bicubic", self.width, self.height)
            };
            args.push("-frames:v".to_owned());
            args.push("1".to_owned());
            args.push("-vf".to_owned());
            args.push(scale);
        } else {
            if self.max_frames > 0 {
                args.push("-frames:v".to_owned());
                args.push(self.max_frames.to_string());
            }
            args.push("-vf".to_owned());
            args.push(format!(
                "fps={TARGET_FPS:.0},scale={}x{}:flags=bicubic",
                self.width, self.height
            ));
        }
        args.push("-pix_fmt".to_owned());
        args.push("rgb24".to_owned());
        args.push("-f".to_owned());
        args.push("rawvideo".to_owned());
        args.push(self.out.display().to_string());
        args
    }

    /// 单帧字节数（rgb24）。
    pub fn frame_bytes(&self) -> usize {
        self.width * self.height * 3
    }

    /// `frames` 帧的 raw 字节数。
    pub fn raw_bytes(&self, frames: usize) -> usize {
        self.frame_bytes() * frames
    }
}

/// 音频解复用计划：输入 → s16le raw（32 kHz 双声道）。
///
/// 形状/布局：`out` 为 s16le 小端字节，双声道交织。
/// 单位：样本（每声道）。所有权：值类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDemux {
    /// 输入素材路径。
    pub input: PathBuf,
    /// raw 输出路径（本次临时文件）。
    pub out: PathBuf,
    /// 每声道样本数上限；0 = 不限制。
    pub max_samples: usize,
}

impl AudioDemux {
    /// 参数数组
    /// `-v error -y -i <in> -vn -ac 2 -ar 32000 [-af atrim=end_sample=N]
    /// -f s16le <out>`（样本上限用 `atrim`，ffmpeg 无 `-samples` 选项）。
    pub fn args(&self) -> Vec<String> {
        let mut args = vec![
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            self.input.display().to_string(),
            "-vn".to_owned(),
            "-ac".to_owned(),
            AUDIO_CHANNELS.to_string(),
            "-ar".to_owned(),
            AUDIO_RATE.to_string(),
        ];
        if self.max_samples > 0 {
            args.push("-af".to_owned());
            args.push(format!("atrim=end_sample={}", self.max_samples));
        }
        args.push("-f".to_owned());
        args.push("s16le".to_owned());
        args.push(self.out.display().to_string());
        args
    }

    /// `samples`（每声道）对应的 raw 字节数。
    pub fn raw_bytes(&self, samples: usize) -> usize {
        samples * AUDIO_CHANNELS * 2
    }
}

/// 时间戳（秒）→ 24 fps 帧索引：$\lfloor ts \cdot 24 \rfloor$，负值与
/// 非有限值夹回 0。首帧时间戳 0 映射到索引 0。
pub fn ts_to_frame(timestamp: f64) -> usize {
    if !timestamp.is_finite() || timestamp <= 0.0 {
        return 0;
    }
    let scaled = timestamp * TARGET_FPS;
    // 精确整数帧（如 0.25 秒）可能因浮点误差落在 N−1e-12，此时取 N。
    let rounded = scaled.round();
    if (scaled - rounded).abs() <= 1e-9 {
        rounded as usize
    } else {
        scaled.floor() as usize
    }
}

/// 时长（秒）→ 帧数：非整除时长向上对齐 $\lceil d \cdot 24 \rceil$。
/// 非有限或负时长为 0。
pub fn duration_to_frames(duration: f64) -> usize {
    if !duration.is_finite() || duration <= 0.0 {
        return 0;
    }
    let scaled = duration * TARGET_FPS;
    let rounded = scaled.round();
    if (scaled - rounded).abs() <= 1e-9 {
        rounded as usize
    } else {
        scaled.ceil() as usize
    }
}

/// 参考视频帧数：先按时长向上取帧并限制为目标长度，再向下对齐
/// $17k+5$ 网格；少于 5 帧报错（`Kind::Shape`）。
///
/// 公式：$\mathrm{cap}=\min(\lceil d\cdot24\rceil,\ F_{target})$，
/// $k=\lfloor(\mathrm{cap}-5)/17\rfloor$，输出 $17k+5$。
pub fn reference_frames(grid: &Grid, duration: f64) -> Result<usize> {
    let available = duration_to_frames(duration).min(grid.frames);
    grid.reference_frames(available)
}

/// 素材探测结果（ffprobe `format` + 首个视频/音频流）。
///
/// 形状/单位：像素；秒（f64）；Hz；声道数。
/// 所有权：值类型。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediaProbe {
    /// 视频流画布宽（像素；纯音频素材为 0）。
    pub width: usize,
    /// 视频流画布高（像素；纯音频素材为 0）。
    pub height: usize,
    /// 总时长（秒）：优先 format.duration，缺省回退视频流 duration；
    /// 都缺失为 0。
    pub duration_secs: f64,
    pub is_video: bool,
    pub is_audio: bool,
    /// 音频流采样率（Hz；无音频流为 0）。
    pub sample_rate: u64,
    /// 音频流声道数（无音频流为 0）。
    pub channels: u64,
}

/// ffprobe 数字字段（JSON 数字或字符串都接受）。
fn json_number(value: &crate::json::Value) -> Option<u64> {
    if let Some(n) = value.as_u64() {
        return Some(n);
    }
    value.as_str().and_then(|text| text.parse().ok())
}

/// ffprobe 数字字段（f64，JSON 数字或字符串都接受）。
fn json_f64(value: &crate::json::Value) -> Option<f64> {
    if let Some(n) = value.as_f64() {
        return Some(n);
    }
    value.as_str().and_then(|text| text.parse().ok())
}

/// 执行一次 ffprobe（[`probe_args`] 参数数组）并解析为 [`MediaProbe`]。
///
/// 素材前置检查用：画布（参考图 `reference_image_size` 入参）
/// 时长（参考视频 `reference_frames` 入参）、音视频流类型（素材诊断）。
///
/// 错误条件：工具缺失/非零退出（`Kind::Io`，「工具缺失」文案）；JSON 损坏
/// （`Kind::Header`，带 offset）；无可用视频/音频流（`Kind::Spec`，带路径）。
pub fn probe_media(tool: &FfmpegTool, path: &Path) -> Result<MediaProbe> {
    let (stdout, _) = tool.run_ffprobe(&probe_args(path))?;
    let text = String::from_utf8_lossy(&stdout);
    let path_text = path.display().to_string();
    let root = crate::json::parse(&text).map_err(|error| {
        crate::error::Error::header(format!(
            "ffprobe JSON 解析失败：{}（offset {}）",
            error.message, error.offset
        ))
        .with_path(path_text.clone())
    })?;
    let streams = root
        .get("streams")
        .and_then(crate::json::Value::as_array)
        .ok_or_else(|| {
            crate::error::Error::spec("ffprobe JSON 缺 streams 数组").with_path(path_text.clone())
        })?;

    let mut width = 0usize;
    let mut height = 0usize;
    let mut is_video = false;
    let mut is_audio = false;
    let mut sample_rate = 0u64;
    let mut channels = 0u64;
    let mut stream_duration = None;
    for stream in streams {
        let codec = stream
            .get("codec_type")
            .and_then(crate::json::Value::as_str)
            .unwrap_or_default();
        match codec {
            "video" if !is_video => {
                width = stream.get("width").and_then(json_number).unwrap_or(0) as usize;
                height = stream.get("height").and_then(json_number).unwrap_or(0) as usize;
                is_video = true;
                stream_duration = stream.get("duration").and_then(json_f64);
            }
            "audio" if !is_audio => {
                sample_rate = stream.get("sample_rate").and_then(json_number).unwrap_or(0);
                channels = stream.get("channels").and_then(json_number).unwrap_or(0);
                is_audio = true;
                if stream_duration.is_none() {
                    stream_duration = stream.get("duration").and_then(json_f64);
                }
            }
            _ => {}
        }
    }
    if !is_video && !is_audio {
        return Err(
            crate::error::Error::spec(format!("素材无可用视频或音频流（{path_text}）"))
                .with_path(path_text.clone()),
        );
    }
    let duration_secs = root
        .get("format")
        .and_then(|format_value| format_value.get("duration"))
        .and_then(json_f64)
        .or(stream_duration)
        .unwrap_or(0.0);
    Ok(MediaProbe {
        width,
        height,
        duration_secs,
        is_video,
        is_audio,
        sample_rate,
        channels,
    })
}
