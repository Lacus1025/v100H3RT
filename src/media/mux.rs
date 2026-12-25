//! MP4/WAV 封装（参数数组 + 有界队列 + 原子改名）。
//!
//! 功能：
//! - [`MuxPlan`]：视频临时流（rgb24 raw）+ PCM（s16le raw）→ MP4 的参数数组，
//!   可选 WAV 输出；latent 输出由执行器走 `io::write_output`（本模块不管）；
//! - [`MediaQueues`]：视频帧队列与 PCM 队列分开的有界 CPU 队列
//!   本模块自实现队列封装，不依赖 D 组；队列语义复用
//!   [`crate::trace::BoundedQueue`]：Reject 策略、禁止静默丢弃、计数）；
//! - [`Muxer::run`]：封装前置 = 视频队列 drain + 音频队列 drain（时间戳重排、
//!   连续性校验）→ 写临时流 → FFmpeg 封装 → 验证帧数/时间戳/音轨长度
//!   （[`validate_probe`]）→ 原子改名（temp + rename，复用 io::write_output
//!   风格：失败不覆盖已有成品，清理本次临时文件）；
//! - [`validate_probe`]：ffprobe JSON 验证。
//!
//! 约束：
//! - 只经 `std::process` 调 FFmpeg 参数数组；二进制缺失报「工具缺失」；
//! - 队列有界：满即报错（Reject），不丢帧不丢样本；
//! - 临时文件带进程号命名，改名前全部验证；失败路径清理本次产物，
//!   不删除已有文件。
//!
//! 形状/单位约定：
//! - 视频帧 chunk 携带 24 fps 帧索引（0 起）与 rgb24 字节（W×H×3）；
//! - PCM chunk 携带每声道起始样本索引与 s16le 字节（样本 × 2 声道 × 2 字节）。

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::media::demux::{AUDIO_CHANNELS, AUDIO_RATE, TARGET_FPS};
use crate::media::tool::FfmpegTool;
use crate::trace::{BoundedQueue, QueuePolicy};

/// 视频帧 chunk（携带 24 fps 帧索引，用于重排与连续性校验）。
///
/// 形状：`bytes` 为 rgb24 行主序，长度 = W×H×3。单位：帧。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoChunk {
    /// 帧索引（0 起，24 fps 时间轴）。
    pub index: usize,
    /// rgb24 帧字节。
    pub bytes: Vec<u8>,
}

/// PCM chunk（携带每声道起始样本索引，32 kHz）。
///
/// 形状：`bytes` 为 s16le 小端、双声道交织，长度 = 样本 × 2 × 2。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcmChunk {
    /// 起始样本索引（每声道，0 起）。
    pub start_sample: usize,
    /// s16le 字节。
    pub bytes: Vec<u8>,
}

/// 封装计划（路径与期望值）。
///
/// 单位：帧（24 fps）、样本（32 kHz 每声道）、字节。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuxPlan {
    /// 视频临时流（rgb24 raw，本次临时文件）。
    pub video_raw: PathBuf,
    /// PCM 临时流（s16le raw，本次临时文件）。
    pub pcm_raw: PathBuf,
    pub width: usize,
    pub height: usize,
    /// 期望帧数（24 fps）。
    pub frames: usize,
    /// 期望每声道样本数（32 kHz）。
    pub samples: usize,
    /// 成品 MP4 最终路径。
    pub out_mp4: PathBuf,
    /// 可选 WAV 最终路径。
    pub out_wav: Option<PathBuf>,
}

impl MuxPlan {
    /// MP4 封装参数数组
    /// `-v error -y -f rawvideo -pix_fmt rgb24 -s WxH -r 24 -i <video_raw>
    ///  -f s16le -ar 32000 -ac 2 -i <pcm_raw>
    ///  -c:v libx264 -preset veryfast -pix_fmt yuv420p
    ///  -c:a aac -b:a 192k -f mp4 <out_mp4>`（显式 `-f mp4`：
    /// 实际先写临时文件 `{out}.tmp.{pid}`，文件名不能推断封装格式）。
    ///
    /// 不用 `-shortest`：两路输入都是长度已知的精确 raw 流，生产上音/视频
    /// 时长按构造一致（$T_a$ 由 $F$ 推出）；若按较短一路截断，stub 场景
    /// （tiny 音频远短于视频）会把视频截到 0 帧、MP4 直接缺视频流，与
    /// 封装后验证（帧数 = 计划帧数）矛盾。长度失配由 [`validate_probe`]
    /// 的帧数/音轨时长检查兜底。
    pub fn mp4_args(&self) -> Vec<String> {
        vec![
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-f".to_owned(),
            "rawvideo".to_owned(),
            "-pix_fmt".to_owned(),
            "rgb24".to_owned(),
            "-s".to_owned(),
            format!("{}x{}", self.width, self.height),
            "-r".to_owned(),
            TARGET_FPS.to_string(),
            "-i".to_owned(),
            self.video_raw.display().to_string(),
            "-f".to_owned(),
            "s16le".to_owned(),
            "-ar".to_owned(),
            AUDIO_RATE.to_string(),
            "-ac".to_owned(),
            AUDIO_CHANNELS.to_string(),
            "-i".to_owned(),
            self.pcm_raw.display().to_string(),
            "-c:v".to_owned(),
            "libx264".to_owned(),
            "-preset".to_owned(),
            "veryfast".to_owned(),
            "-pix_fmt".to_owned(),
            "yuv420p".to_owned(),
            "-c:a".to_owned(),
            "aac".to_owned(),
            "-b:a".to_owned(),
            "192k".to_owned(),
            "-f".to_owned(),
            "mp4".to_owned(),
            self.out_mp4.display().to_string(),
        ]
    }

    /// WAV 封装参数数组
    /// `-v error -y -f s16le -ar 32000 -ac 2 -i <pcm_raw> -c copy -f wav
    /// <out_wav>`（显式 `-f wav`，同临时文件原因）。
    pub fn wav_args(&self, out_wav: &Path) -> Vec<String> {
        vec![
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-f".to_owned(),
            "s16le".to_owned(),
            "-ar".to_owned(),
            AUDIO_RATE.to_string(),
            "-ac".to_owned(),
            AUDIO_CHANNELS.to_string(),
            "-i".to_owned(),
            self.pcm_raw.display().to_string(),
            "-c".to_owned(),
            "copy".to_owned(),
            "-f".to_owned(),
            "wav".to_owned(),
            out_wav.display().to_string(),
        ]
    }
}

/// 有界媒体队列：视频帧与 PCM 分开
/// 避免串行解码互相等待）。
///
/// 形状/布局：FIFO。单位：chunk 个数。
/// 错误条件：`push_*` 队列满 → `Kind::Other`（带长度/容量，计数），
/// 不丢弃任何数据。
#[derive(Clone, Debug)]
pub struct MediaQueues {
    video: BoundedQueue<VideoChunk>,
    pcm: BoundedQueue<PcmChunk>,
}

impl MediaQueues {
    /// 新建（容量必须 > 0：封装必须有界队列，禁用态无意义）。
    pub fn new(video_capacity: usize, pcm_capacity: usize) -> Result<Self> {
        if video_capacity == 0 || pcm_capacity == 0 {
            return Err(Error::spec("媒体队列容量必须为正（有界）"));
        }
        Ok(Self {
            video: BoundedQueue::new(video_capacity, QueuePolicy::Reject),
            pcm: BoundedQueue::new(pcm_capacity, QueuePolicy::Reject),
        })
    }

    /// 入队一帧（满即报错，不丢帧）。
    pub fn push_video(&mut self, chunk: VideoChunk) -> Result<()> {
        self.video.push(chunk)
    }

    /// 入队一段 PCM（满即报错，不丢样本）。
    pub fn push_pcm(&mut self, chunk: PcmChunk) -> Result<()> {
        self.pcm.push(chunk)
    }

    pub fn video_len(&self) -> usize {
        self.video.len()
    }

    pub fn pcm_len(&self) -> usize {
        self.pcm.len()
    }

    /// 出队全部（封装前置 drain）。
    fn drain_video(&mut self) -> Vec<VideoChunk> {
        let mut out = Vec::new();
        while let Some(chunk) = self.video.pop() {
            out.push(chunk);
        }
        out
    }

    fn drain_pcm(&mut self) -> Vec<PcmChunk> {
        let mut out = Vec::new();
        while let Some(chunk) = self.pcm.pop() {
            out.push(chunk);
        }
        out
    }
}

/// probe 验证结果（ffprobe 实测值）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeReport {
    pub video_frames: usize,
    pub video_width: usize,
    pub video_height: usize,
    /// 视频帧率（num/den，期望 24/1）。
    pub video_rate: (u64, u64),
    pub audio_rate: u64,
    pub audio_channels: u64,
    /// 音轨时长（秒）。
    pub audio_duration: f64,
}

/// probe 期望值。
#[derive(Clone, Copy, Debug)]
pub struct ProbeExpectation {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    /// 期望每声道样本数（期望音轨时长 = samples / 32000）。
    pub samples: usize,
    /// 音轨时长容差（秒，编码 priming 样本等）。
    pub audio_tolerance_secs: f64,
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

/// 校验 ffprobe JSON（纯函数）。
///
/// 检查：存在视频流（帧数 = 期望、画布 = 期望、帧率 24/1）；存在音频流
/// （32 kHz、双声道、音轨时长 ≈ samples/32000，容差内）。
///
/// 错误条件：JSON 不是对象或不是数组（`Kind::Header`）；缺流、字段缺失、
/// 数值不符（`Kind::Spec`，带期望与实际）。
pub fn validate_probe(json_text: &str, expected: &ProbeExpectation) -> Result<ProbeReport> {
    let root = crate::json::parse(json_text).map_err(|error| {
        Error::header(format!(
            "ffprobe JSON 解析失败：{}（offset {}）",
            error.message, error.offset
        ))
    })?;
    let streams = root
        .get("streams")
        .and_then(crate::json::Value::as_array)
        .ok_or_else(|| Error::spec("ffprobe JSON 缺 streams 数组"))?;

    let mut video = None;
    let mut audio = None;
    for stream in streams {
        let codec = stream
            .get("codec_type")
            .and_then(crate::json::Value::as_str)
            .unwrap_or_default();
        match codec {
            "video" => {
                let width = json_number(stream.get("width").unwrap())
                    .ok_or_else(|| Error::spec("ffprobe 视频流缺 width"))?
                    as usize;
                let height = json_number(stream.get("height").unwrap())
                    .ok_or_else(|| Error::spec("ffprobe 视频流缺 height"))?
                    as usize;
                let frames = json_number(stream.get("nb_frames").unwrap())
                    .ok_or_else(|| Error::spec("ffprobe 视频流缺 nb_frames"))?
                    as usize;
                let rate = stream
                    .get("r_frame_rate")
                    .and_then(crate::json::Value::as_str)
                    .ok_or_else(|| Error::spec("ffprobe 视频流缺 r_frame_rate"))?
                    .split_once('/')
                    .map(|(num, den)| {
                        (
                            num.parse::<u64>().unwrap_or(0),
                            den.parse::<u64>().unwrap_or(1),
                        )
                    })
                    .unwrap_or((0, 1));
                video = Some((frames, width, height, rate));
            }
            "audio" => {
                let rate = json_number(stream.get("sample_rate").unwrap())
                    .ok_or_else(|| Error::spec("ffprobe 音频流缺 sample_rate"))?;
                let channels = json_number(stream.get("channels").unwrap())
                    .ok_or_else(|| Error::spec("ffprobe 音频流缺 channels"))?;
                let duration = stream
                    .get("duration")
                    .and_then(json_f64)
                    .or_else(|| {
                        root.get("format")
                            .and_then(|format_value| format_value.get("duration"))
                            .and_then(json_f64)
                    })
                    .ok_or_else(|| Error::spec("ffprobe 缺音轨时长"))?;
                audio = Some((rate, channels, duration));
            }
            _ => {}
        }
    }
    let (frames, width, height, rate) = video.ok_or_else(|| Error::spec("ffprobe 缺视频流"))?;
    let (audio_rate, audio_channels, audio_duration) =
        audio.ok_or_else(|| Error::spec("ffprobe 缺音频流"))?;

    if frames != expected.frames {
        return Err(Error::spec(format!(
            "封装验证失败：帧数 {frames} ≠ 期望 {}",
            expected.frames
        )));
    }
    if (width, height) != (expected.width, expected.height) {
        return Err(Error::spec(format!(
            "封装验证失败：画布 {width}×{height} ≠ 期望 {}×{}",
            expected.width, expected.height
        )));
    }
    if rate != (24, 1) {
        return Err(Error::spec(format!(
            "封装验证失败：视频帧率 {}/{} ≠ 24/1",
            rate.0, rate.1
        )));
    }
    if audio_rate != AUDIO_RATE as u64 {
        return Err(Error::spec(format!(
            "封装验证失败：音频采样率 {audio_rate} ≠ {AUDIO_RATE}"
        )));
    }
    if audio_channels != AUDIO_CHANNELS as u64 {
        return Err(Error::spec(format!(
            "封装验证失败：音频声道 {audio_channels} ≠ {AUDIO_CHANNELS}"
        )));
    }
    let expected_duration = expected.samples as f64 / AUDIO_RATE as f64;
    if (audio_duration - expected_duration).abs() > expected.audio_tolerance_secs {
        return Err(Error::spec(format!(
            "封装验证失败：音轨时长 {audio_duration} 秒偏离期望 {expected_duration} 秒超过容差 {} 秒",
            expected.audio_tolerance_secs
        )));
    }

    Ok(ProbeReport {
        video_frames: frames,
        video_width: width,
        video_height: height,
        video_rate: rate,
        audio_rate,
        audio_channels,
        audio_duration,
    })
}

/// 封装报告。
#[derive(Clone, Debug, PartialEq)]
pub struct MuxReport {
    pub frames: usize,
    pub samples: usize,
    pub probe: ProbeReport,
    /// 实际写出的 WAV（None = 未请求）。
    pub wav: Option<PathBuf>,
}

/// 封装器：两个有界队列 + FFmpeg 工具链。
///
/// 形状/布局：队列容量见构造参数。单位：chunk。
/// 所有权：独占队列；`run` 消费队列。
/// 错误条件：工具缺失；队列 drain 校验失败（Shape）；FFmpeg 失败（Io）；
/// probe 验证失败（Spec）；改名失败（Io，已有成品不动）。
pub struct Muxer {
    tool: FfmpegTool,
    queues: MediaQueues,
    width: usize,
    height: usize,
}

impl Muxer {
    /// 新建（队列容量必须为正）。
    pub fn new(
        tool: FfmpegTool,
        video_capacity: usize,
        pcm_capacity: usize,
        width: usize,
        height: usize,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::spec("封装画布不能为 0"));
        }
        Ok(Self {
            tool,
            queues: MediaQueues::new(video_capacity, pcm_capacity)?,
            width,
            height,
        })
    }

    pub fn push_video(&mut self, chunk: VideoChunk) -> Result<()> {
        self.queues.push_video(chunk)
    }

    pub fn push_pcm(&mut self, chunk: PcmChunk) -> Result<()> {
        self.queues.push_pcm(chunk)
    }

    pub fn video_len(&self) -> usize {
        self.queues.video_len()
    }

    pub fn pcm_len(&self) -> usize {
        self.queues.pcm_len()
    }

    /// 封装全流程：drain（重排 + 连续性校验）→ 写临时流 → FFmpeg →
    /// probe 验证 → 原子改名 → 清理临时流。
    ///
    /// 失败时清理本次创建的临时文件（含临时成品），不删除已有文件；
    /// 改名成功即原子替换（io::write_output 风格）。
    pub fn run(&mut self, plan: &MuxPlan) -> Result<MuxReport> {
        self.tool.check()?;
        if plan.width != self.width || plan.height != self.height {
            return Err(Error::spec(format!(
                "封装计划画布 {}×{} 与封装器 {}×{} 不符",
                plan.width, plan.height, self.width, self.height
            )));
        }

        let mut created: Vec<PathBuf> = Vec::new();
        let result = (|| -> Result<MuxReport> {
            let video_chunks = self.queues.drain_video();
            write_video_raw(plan, &video_chunks)?;
            created.push(plan.video_raw.clone());
            let pcm_chunks = self.queues.drain_pcm();
            write_pcm_raw(plan, &pcm_chunks)?;
            created.push(plan.pcm_raw.clone());

            let mp4_tmp = temp_sibling(&plan.out_mp4);
            created.push(mp4_tmp.clone());
            let mut args = plan.mp4_args();
            // 参数数组以真实路径固定值；实际先写临时文件再原子改名。
            *args.last_mut().expect("mp4_args 以输出结尾") = mp4_tmp.display().to_string();
            self.tool.run_ffmpeg(&args)?;

            let probe = probe_file(&self.tool, &mp4_tmp, plan)?;

            std::fs::rename(&mp4_tmp, &plan.out_mp4).map_err(|error| {
                Error::io(format!("rename 失败（已有成品不动）: {error}"))
                    .with_path(plan.out_mp4.display().to_string())
            })?;

            let mut wav = None;
            if let Some(out_wav) = &plan.out_wav {
                let wav_tmp = temp_sibling(out_wav);
                created.push(wav_tmp.clone());
                let mut args = plan.wav_args(out_wav);
                *args.last_mut().expect("wav_args 以输出结尾") = wav_tmp.display().to_string();
                self.tool.run_ffmpeg(&args)?;
                std::fs::rename(&wav_tmp, out_wav).map_err(|error| {
                    Error::io(format!("rename 失败（已有成品不动）: {error}"))
                        .with_path(out_wav.display().to_string())
                })?;
                wav = Some(out_wav.clone());
            }
            Ok(MuxReport {
                frames: plan.frames,
                samples: plan.samples,
                probe,
                wav,
            })
        })();
        // 失败清理本次临时文件（成功时清理临时流，保留成品）。
        for path in &created {
            if result.is_err() || path == &plan.video_raw || path == &plan.pcm_raw {
                let _ = std::fs::remove_file(path);
            }
        }
        result
    }
}

/// 同目录临时文件名（带进程号，避免并发碰撞）。
fn temp_sibling(path: &Path) -> PathBuf {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("output.mp4");
    dir.join(format!("{stem}.tmp.{}", std::process::id()))
}

/// drain 后的视频 chunk：时间戳重排 + 连续性/帧数/字节数校验 + 写 raw。
fn write_video_raw(plan: &MuxPlan, chunks: &[VideoChunk]) -> Result<()> {
    let frame_bytes = plan.width * plan.height * 3;
    if chunks.len() != plan.frames {
        return Err(Error::shape(format!(
            "视频队列 {} 帧 ≠ 期望 {} 帧（封装前 drain）",
            chunks.len(),
            plan.frames
        )));
    }
    let mut ordered = chunks.to_vec();
    ordered.sort_by_key(|chunk| chunk.index);
    for (position, chunk) in ordered.iter().enumerate() {
        if chunk.index != position {
            return Err(Error::shape(format!(
                "视频帧时间戳不连续：第 {position} 帧索引为 {}（封装前 drain）",
                chunk.index
            )));
        }
        if chunk.bytes.len() != frame_bytes {
            return Err(Error::shape(format!(
                "视频帧 {} 字节数 {} ≠ {}（{}×{}×3）",
                chunk.index,
                chunk.bytes.len(),
                frame_bytes,
                plan.width,
                plan.height
            )));
        }
    }
    let mut bytes = Vec::with_capacity(plan.frames * plan.width * plan.height * 3);
    for chunk in &ordered {
        bytes.extend_from_slice(&chunk.bytes);
    }
    write_file(&plan.video_raw, &bytes)
}

/// drain 后的 PCM chunk：时间戳重排 + 连续性/总长校验 + 写 raw。
fn write_pcm_raw(plan: &MuxPlan, chunks: &[PcmChunk]) -> Result<()> {
    if chunks.is_empty() && plan.samples == 0 {
        write_file(&plan.pcm_raw, &[])?;
        return Ok(());
    }
    let mut ordered = chunks.to_vec();
    ordered.sort_by_key(|chunk| chunk.start_sample);
    let mut cursor = 0usize;
    for chunk in &ordered {
        if chunk.start_sample != cursor {
            return Err(Error::shape(format!(
                "PCM 时间戳不连续：期望起始样本 {cursor}，实际 {}（封装前 drain）",
                chunk.start_sample
            )));
        }
        if chunk.bytes.len() % 4 != 0 {
            return Err(Error::shape(format!(
                "PCM 段 {} 字节数 {} 不是双声道 s16le 的 4 字节整数倍",
                chunk.start_sample,
                chunk.bytes.len()
            )));
        }
        cursor += chunk.bytes.len() / 4;
    }
    if cursor != plan.samples {
        return Err(Error::shape(format!(
            "PCM 总样本 {cursor} ≠ 期望 {}（封装前 drain）",
            plan.samples
        )));
    }
    let mut bytes = Vec::with_capacity(plan.samples * AUDIO_CHANNELS * 2);
    for chunk in &ordered {
        bytes.extend_from_slice(&chunk.bytes);
    }
    write_file(&plan.pcm_raw, &bytes)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::fs::File;
    use std::io::Write;
    let path_text = path.display().to_string();
    let mut file = File::create(path)
        .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?;
    file.write_all(bytes).map_err(|error| {
        Error::io(format!("写入临时流失败: {error}")).with_path(path_text.clone())
    })?;
    file.sync_data()
        .map_err(|error| Error::io(format!("落盘失败: {error}")).with_path(path_text))
}

/// ffprobe 一次并验证（工具缺失报「工具缺失」）。
fn probe_file(tool: &FfmpegTool, file: &Path, plan: &MuxPlan) -> Result<ProbeReport> {
    let (stdout, _) = tool.run_ffprobe(&crate::media::demux::probe_args(file))?;
    let text = String::from_utf8_lossy(&stdout);
    let expectation = ProbeExpectation {
        frames: plan.frames,
        width: plan.width,
        height: plan.height,
        samples: plan.samples,
        audio_tolerance_secs: 0.25,
    };
    validate_probe(&text, &expectation)
}
