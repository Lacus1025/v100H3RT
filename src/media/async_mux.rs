//! 有界队列异步回传 + FFmpeg 封装流水（`media` 层）。
//!
//! 解码与输出设计：视频帧（rgb24，24 fps 帧索引）与
//! PCM 段（s16le 双声道，32 kHz 起始样本索引）由生产线程（GPU 解码
//! 收集线程）异步回传；独立工作线程独占 [`Muxer`]，按到达顺序入其时间戳
//! 队列，收到 `Finish` 后一次 `Muxer::run`：drain（重排 + 连续性校验）→
//! 写临时视频/PCM 流 → FFmpeg 封装 → ffprobe 验证 → 原子改名 → 清理临时
//! 文件。两条流不互相等待：解码线程在 GPU 算下一片时，工作线程可并行
//! 接收上一片并（在 `run` 阶段）写盘/编码。
//!
//! 有界性：生产线程 ↔ 工作线程之间是 `std::sync::mpsc::sync_channel`，
//! 容量 = `video_capacity + pcm_capacity`（chunk 数）。`try_push_*` 在队列满
//! 时**拒绝**并带容量/类型诊断（不丢弃、不静默覆盖）；`push_*` 阻塞等待
//! 空位（背压）。工作线程立即把收到的 chunk 交给其独占 `Muxer` 的时间戳
//! 队列（按 `MuxPlan::frames/samples` 预留容量，不在途中丢弃任何帧/样本）；
//! 因此“有界”约束的是生产者在途 chunk 数，而不是最终成片大小。
//!
//! 取消与失败清理：
//! - `cancel(self)`：丢弃发送端 → 工作线程在排空已入队消息后退出（不调用
//!   FFmpeg、不改名成品），清理本次临时 raw 流与可能的临时成品，返回 Ok；
//! - `Drop`（未 `finish` 也未 `cancel`）：同取消，清理后回收线程；
//! - `finish(self)` 失败（工具缺失、FFmpeg 非零退出、probe 不符、队列溢出
//!   等）：`Muxer::run` 清理它创建的临时文件；本层再清理 raw 流，已有成品
//!   不动；
//! - 覆盖保护：`spawn` 在 `overwrite=false` 且 `out_mp4` 或 `out_wav` 已存在
//!   时直接拒绝（`Kind::Io`，带路径），不触碰已有文件；`overwrite=true` 时
//!   仍由 `Muxer::run` 的临时文件 + 原子改名替换。
//!
//! 外部依赖：仅可选运行时工具 ffmpeg/ffprobe（[`FfmpegTool`]，缺失由
//! `FfmpegTool::check/run` 报「工具缺失」并带路径）。本模块不依赖 CUDA/GPU。

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender, TrySendError};
use std::thread::JoinHandle;

use crate::error::{Error, Result};
use crate::media::mux::{MuxPlan, MuxReport, Muxer, PcmChunk, VideoChunk};
use crate::media::tool::FfmpegTool;

/// 异步封装配置。
///
/// 单位：容量为 chunk 数；其余见 [`MuxPlan`]。
/// 所有权：`plan` 移入工作线程；`tool` 复制给其独占的 `Muxer`。
#[derive(Clone, Debug)]
pub struct AsyncMuxConfig {
    pub tool: FfmpegTool,
    pub plan: MuxPlan,
    /// 在途视频 chunk 容量（> 0）。
    pub video_capacity: usize,
    /// 在途 PCM chunk 容量（> 0）。
    pub pcm_capacity: usize,
    /// 是否允许覆盖已存在的成品（false = 覆盖保护拒绝）。
    pub overwrite: bool,
}

impl AsyncMuxConfig {
    /// 校验配置：容量为正、画布/帧数为正、成品与临时流路径不冲突。
    pub fn validate(&self) -> Result<()> {
        if self.video_capacity == 0 || self.pcm_capacity == 0 {
            return Err(Error::spec("异步封装队列容量必须为正（有界）"));
        }
        let plan = &self.plan;
        if plan.width == 0 || plan.height == 0 || plan.frames == 0 {
            return Err(Error::spec(format!(
                "异步封装计划非法：画布 {}×{}，帧数 {}",
                plan.width, plan.height, plan.frames
            )));
        }
        for (name, raw) in [("video_raw", &plan.video_raw), ("pcm_raw", &plan.pcm_raw)] {
            if *raw == plan.out_mp4 || plan.out_wav.as_ref() == Some(raw) {
                return Err(Error::spec(format!(
                    "异步封装临时流 {name}（{}）不得与成品路径相同",
                    raw.display()
                )));
            }
        }
        Ok(())
    }

    /// 覆盖保护：`overwrite=false` 时任一成品已存在即拒绝（带路径）。
    pub fn check_overwrite(&self) -> Result<()> {
        if self.overwrite {
            return Ok(());
        }
        let mut targets: Vec<&PathBuf> = vec![&self.plan.out_mp4];
        if let Some(wav) = &self.plan.out_wav {
            targets.push(wav);
        }
        for target in targets {
            if target.exists() {
                return Err(Error::io(format!(
                    "输出文件已存在，拒绝覆盖（覆盖保护；需显式 overwrite=true）：{}",
                    target.display()
                ))
                .with_path(target.display().to_string()));
            }
        }
        Ok(())
    }
}

enum MuxMessage {
    Video(VideoChunk),
    Pcm(PcmChunk),
    Finish(Sender<Result<MuxReport>>),
}

/// 清理本层临时 raw 流（只删本次路径；成品路径不在此列）。
fn cleanup_raw(plan: &MuxPlan) {
    for raw in [&plan.video_raw, &plan.pcm_raw] {
        match std::fs::remove_file(raw) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {}
        }
    }
}

/// 异步封装流水（生产者句柄）。
///
/// 所有权：独占发送端与工作线程句柄；工作线程独占 `Muxer` 与 `MuxPlan`。
/// 错误条件：见 `spawn` / `push_*` / `finish`。
pub struct AsyncMuxPipeline {
    config: AsyncMuxConfig,
    tx: Option<SyncSender<MuxMessage>>,
    handle: Option<JoinHandle<()>>,
    video_submitted: Arc<AtomicUsize>,
    pcm_submitted: Arc<AtomicUsize>,
    settled: bool,
}

impl std::fmt::Debug for AsyncMuxPipeline {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AsyncMuxPipeline")
            .field("out_mp4", &self.config.plan.out_mp4)
            .field("frames", &self.config.plan.frames)
            .field("samples", &self.config.plan.samples)
            .field("video_capacity", &self.config.video_capacity)
            .field("pcm_capacity", &self.config.pcm_capacity)
            .field("settled", &self.settled)
            .finish()
    }
}

impl AsyncMuxPipeline {
    /// 启动异步封装工作线程。
    ///
    /// 错误条件：配置非法（`Kind::Spec`）；覆盖保护拒绝（`Kind::Io`）；
    /// 线程创建失败（`Kind::Other`）。此时不创建任何文件。
    pub fn spawn(config: AsyncMuxConfig) -> Result<Self> {
        Self::spawn_inner(config, true)
    }

    fn spawn_inner(config: AsyncMuxConfig, start: bool) -> Result<Self> {
        config.validate()?;
        config.check_overwrite()?;
        let plan = config.plan.clone();
        let staging_video = plan.frames.max(1);
        let staging_pcm = plan.samples.max(1);
        let mut muxer = Muxer::new(
            config.tool.clone(),
            staging_video,
            staging_pcm,
            plan.width,
            plan.height,
        )?;
        let capacity = config.video_capacity.saturating_add(config.pcm_capacity);
        let (tx, rx) = mpsc::sync_channel::<MuxMessage>(capacity.max(1));
        let video_submitted = Arc::new(AtomicUsize::new(0));
        let pcm_submitted = Arc::new(AtomicUsize::new(0));
        let worker_plan = plan.clone();
        let handle = std::thread::Builder::new()
            .name("h3rt-async-mux".to_string())
            .spawn(move || {
                if !start {
                    while let Ok(message) = rx.recv() {
                        if let MuxMessage::Finish(ack) = message {
                            let report = muxer.run(&worker_plan);
                            if report.is_err() {
                                cleanup_raw(&worker_plan);
                            }
                            let _ = ack.send(report);
                            return;
                        }
                    }
                    cleanup_raw(&worker_plan);
                    return;
                }
                let mut pending_error: Option<Error> = None;
                loop {
                    match rx.recv() {
                        Ok(MuxMessage::Video(chunk)) => {
                            if pending_error.is_none() {
                                if let Err(error) = muxer.push_video(chunk) {
                                    pending_error = Some(error);
                                }
                            }
                        }
                        Ok(MuxMessage::Pcm(chunk)) => {
                            if pending_error.is_none() {
                                if let Err(error) = muxer.push_pcm(chunk) {
                                    pending_error = Some(error);
                                }
                            }
                        }
                        Ok(MuxMessage::Finish(ack)) => {
                            let report = match pending_error.take() {
                                Some(error) => Err(error),
                                None => muxer.run(&worker_plan),
                            };
                            if report.is_err() {
                                cleanup_raw(&worker_plan);
                            }
                            let _ = ack.send(report);
                            return;
                        }
                        Err(_) => {
                            // 发送端被丢弃（cancel 或 Drop）：不封装、不改名。
                            cleanup_raw(&worker_plan);
                            return;
                        }
                    }
                }
            })
            .map_err(|error| Error::other(format!("创建异步封装线程失败：{error}")))?;
        Ok(Self {
            config,
            tx: Some(tx),
            handle: Some(handle),
            video_submitted,
            pcm_submitted,
            settled: false,
        })
    }

    /// 配置（只读）。
    pub fn config(&self) -> &AsyncMuxConfig {
        &self.config
    }

    /// 已成功入队（提交）的视频 chunk 数。
    pub fn video_submitted(&self) -> usize {
        self.video_submitted.load(Ordering::Relaxed)
    }

    /// 已成功入队（提交）的 PCM chunk 数。
    pub fn pcm_submitted(&self) -> usize {
        self.pcm_submitted.load(Ordering::Relaxed)
    }

    /// 非阻塞提交一帧：队列满即拒绝（不阻塞、不丢帧）。
    ///
    /// 错误条件：已 finish/cancel；队列满（带容量与帧索引）；工作线程已
    /// 退出。
    pub fn try_push_video(&mut self, chunk: VideoChunk) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| Error::other("异步封装流水已结束，不能再提交视频帧"))?;
        match tx.try_send(MuxMessage::Video(chunk)) {
            Ok(()) => {
                self.video_submitted.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(TrySendError::Full(MuxMessage::Video(chunk))) => Err(Error::other(format!(
                "异步封装有界队列已满（容量 {} 个 chunk），拒绝视频帧 {}（不丢弃其他帧）",
                self.config.video_capacity + self.config.pcm_capacity,
                chunk.index
            ))),
            Err(TrySendError::Full(_)) => Err(Error::other("异步封装有界队列已满")),
            Err(TrySendError::Disconnected(_)) => {
                Err(Error::other("异步封装工作线程已退出，拒绝视频帧"))
            }
        }
    }

    /// 非阻塞提交一段 PCM：队列满即拒绝。
    pub fn try_push_pcm(&mut self, chunk: PcmChunk) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| Error::other("异步封装流水已结束，不能再提交 PCM"))?;
        match tx.try_send(MuxMessage::Pcm(chunk)) {
            Ok(()) => {
                self.pcm_submitted.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(TrySendError::Full(MuxMessage::Pcm(chunk))) => Err(Error::other(format!(
                "异步封装有界队列已满（容量 {} 个 chunk），拒绝起始样本 {} 的 PCM 段",
                self.config.video_capacity + self.config.pcm_capacity,
                chunk.start_sample
            ))),
            Err(TrySendError::Full(_)) => Err(Error::other("异步封装有界队列已满")),
            Err(TrySendError::Disconnected(_)) => {
                Err(Error::other("异步封装工作线程已退出，拒绝 PCM 段"))
            }
        }
    }

    /// 阻塞提交一帧（背压：队列满时等待工作线程取走）。
    pub fn push_video(&mut self, chunk: VideoChunk) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| Error::other("异步封装流水已结束，不能再提交视频帧"))?;
        tx.send(MuxMessage::Video(chunk))
            .map_err(|_| Error::other("异步封装工作线程已退出，拒绝视频帧"))?;
        self.video_submitted.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// 阻塞提交一段 PCM（背压）。
    pub fn push_pcm(&mut self, chunk: PcmChunk) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| Error::other("异步封装流水已结束，不能再提交 PCM"))?;
        tx.send(MuxMessage::Pcm(chunk))
            .map_err(|_| Error::other("异步封装工作线程已退出，拒绝 PCM 段"))?;
        self.pcm_submitted.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// 结束提交并等待封装完成（FFmpeg + probe + 原子改名）。
    ///
    /// 错误条件：工作线程已退出/异常；FFmpeg 工具缺失或执行失败；probe
    /// 不符；队列溢出。失败时临时文件已清理、已有成品不动。
    pub fn finish(mut self) -> Result<MuxReport> {
        let tx = self
            .tx
            .take()
            .ok_or_else(|| Error::other("异步封装流水已结束"))?;
        let (ack_tx, ack_rx) = mpsc::channel::<Result<MuxReport>>();
        let send_result = tx.send(MuxMessage::Finish(ack_tx));
        drop(tx);
        let joined = match self.handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| Error::other("异步封装线程异常退出（panic）")),
            None => Ok(()),
        };
        self.settled = true;
        if send_result.is_err() {
            cleanup_raw(&self.config.plan);
            joined?;
            return Err(Error::other("异步封装工作线程已退出，未能提交完成请求"));
        }
        let report = ack_rx
            .recv()
            .map_err(|_| Error::other("异步封装线程未返回报告"))?;
        joined?;
        if report.is_err() {
            cleanup_raw(&self.config.plan);
        }
        report
    }

    /// 取消：停止后续提交，等待工作线程排空并退出（不调用 FFmpeg），清理
    /// 本次临时 raw 流；已有成品不动。
    pub fn cancel(mut self) -> Result<()> {
        self.stop_and_cleanup()
    }

    fn stop_and_cleanup(&mut self) -> Result<()> {
        self.tx.take();
        let joined = match self.handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| Error::other("异步封装线程异常退出（panic）")),
            None => Ok(()),
        };
        cleanup_raw(&self.config.plan);
        self.settled = true;
        joined
    }
}

impl Drop for AsyncMuxPipeline {
    /// 未 `finish`/`cancel` 即离开作用域（错误提前返回等）：按取消清理。
    fn drop(&mut self) {
        if !self.settled {
            let _ = self.stop_and_cleanup();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn unique_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("h3rt-async-mux-{tag}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn config(dir: &PathBuf, out_name: &str, overwrite: bool) -> AsyncMuxConfig {
        AsyncMuxConfig {
            tool: FfmpegTool::with_paths("/nonexistent/ffmpeg", "/nonexistent/ffprobe"),
            plan: MuxPlan {
                video_raw: dir.join("v.raw"),
                pcm_raw: dir.join("a.pcm"),
                width: 32,
                height: 32,
                frames: 2,
                samples: 4,
                out_mp4: dir.join(out_name),
                out_wav: Some(dir.join("out.wav")),
            },
            video_capacity: 2,
            pcm_capacity: 2,
            overwrite,
        }
    }

    #[test]
    fn overwrite_protection_rejects_existing_output() {
        let dir = unique_dir("overwrite");
        let existing = dir.join("out.mp4");
        std::fs::write(&existing, b"keep").unwrap();
        let error = AsyncMuxPipeline::spawn(config(&dir, "out.mp4", false)).unwrap_err();
        assert!(error.detail().contains("覆盖保护"), "{}", error.detail());
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
        // overwrite=true 时允许启动（不触碰已有文件，直到 finish）。
        let pipeline = AsyncMuxPipeline::spawn(config(&dir, "out.mp4", true)).unwrap();
        pipeline.cancel().unwrap();
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capacity_zero_and_path_collision_rejected() {
        let dir = unique_dir("config");
        let mut bad = config(&dir, "out.mp4", true);
        bad.video_capacity = 0;
        assert_eq!(
            AsyncMuxPipeline::spawn(bad).unwrap_err().kind(),
            crate::error::Kind::Spec
        );
        let mut collide = config(&dir, "out.mp4", true);
        collide.plan.video_raw = collide.plan.out_mp4.clone();
        assert_eq!(
            AsyncMuxPipeline::spawn(collide).unwrap_err().kind(),
            crate::error::Kind::Spec
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_queue_rejects_when_full_and_cancel_cleans_raw() {
        let dir = unique_dir("full");
        // 容量 2+2 = 4；start=false 的工作线程只收 Finish，不消费其他消息。
        let pipeline = AsyncMuxPipeline::spawn_inner(config(&dir, "out.mp4", true), false).unwrap();
        let mut pipeline = pipeline;
        let frame = |index: usize| VideoChunk {
            index,
            bytes: vec![0u8; 32 * 32 * 3],
        };
        for index in 0..4 {
            pipeline.try_push_video(frame(index)).unwrap();
        }
        let error = pipeline.try_push_video(frame(4)).unwrap_err();
        assert!(error.detail().contains("已满"), "{}", error.detail());
        assert_eq!(pipeline.video_submitted(), 4);
        // 模拟本次临时流已落盘，取消后必须清理；成品不动。
        std::fs::write(dir.join("v.raw"), b"raw").unwrap();
        std::fs::write(dir.join("out.mp4"), b"existing").unwrap();
        pipeline.cancel().unwrap();
        assert!(!dir.join("v.raw").exists());
        assert_eq!(std::fs::read(dir.join("out.mp4")).unwrap(), b"existing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_tool_reports_diagnostic_and_cleans_temp() {
        let dir = unique_dir("missing");
        let mut pipeline = AsyncMuxPipeline::spawn(config(&dir, "out.mp4", true)).unwrap();
        pipeline
            .push_video(VideoChunk {
                index: 0,
                bytes: vec![0u8; 32 * 32 * 3],
            })
            .unwrap();
        let error = pipeline.finish().unwrap_err();
        assert!(error.detail().contains("工具缺失"), "{}", error.detail());
        assert!(!dir.join("v.raw").exists());
        assert!(!dir.join("out.mp4").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_without_finish_cleans_temp_thread() {
        let dir = unique_dir("drop");
        {
            let _pipeline = AsyncMuxPipeline::spawn(config(&dir, "out.mp4", true)).unwrap();
            std::fs::write(dir.join("v.raw"), b"raw").unwrap();
            std::fs::write(dir.join("a.pcm"), b"pcm").unwrap();
        }
        assert!(!dir.join("v.raw").exists());
        assert!(!dir.join("a.pcm").exists());
        assert!(!dir.join("out.mp4").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
