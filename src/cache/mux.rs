//! 视频回传与 CPU 编码并行计划。
//!
//! [`MuxPipeline { queue_capacity }`]：
//! - 双有界队列：视频 tile → 临时流、音频 chunk → PCM，互相独立
//!   （一条流溢出不阻塞另一条；背压报错、不静默丢块）；
//!   时间戳重排：乱序完成 → 按时间戳排序输出（队列内部恒按时间戳升序
//!   插入，pop 取最早；乱序事件计数供诊断）；
//! - 异步写盘：写任务先入队（`queue_write` 立即返回），`flush_writes`
//!   顺序执行；视频写盘失败不阻塞音频流（失败记录在案，后续音频写
//!   照常执行，测试验证）；
//! - 封装前置状态机：MP4 封装 = 视频队列 drain + 音频队列 drain：
//!   `Running →（视频空）VideoDrained →（音频空）AudioDrained →
//!   （写任务完成）Finalized`。
//!
//! 主机可测：写盘走 [`Sink`] trait（测试用内存记录实现），不落真实文件。

use crate::error::{Error, Result};

/// 流类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamKind {
    /// 视频临时流。
    Video,
    /// 音频 PCM。
    Audio,
}

/// 视频时间戳（毫秒）：帧号 / 24 fps。
pub fn video_ts_ms(frame: usize) -> i64 {
    frame as i64 * 1000 / 24
}

/// 音频时间戳（毫秒）：起始样本数 / 32 kHz。
pub fn audio_ts_ms(samples: usize) -> i64 {
    samples as i64 * 1000 / 32_000
}

/// 一个带时间戳的块。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block<T> {
    /// 时间戳（毫秒）。
    pub timestamp: i64,
    pub payload: T,
}

/// 有界时间戳队列（背压 + 时间戳重排）。
///
/// 内部恒按时间戳升序持有：乱序完成的块直接插到正确位置，pop 恒取最早；
/// 溢出时 push 报错（当前数/容量），不静默丢弃。
#[derive(Clone, Debug)]
pub struct BoundedQueue<T> {
    cap: usize,
    items: Vec<Block<T>>,
    out_of_order: usize,
    last_push: Option<i64>,
}

impl<T> BoundedQueue<T> {
    /// 新建。
    ///
    /// 错误条件：容量为 0。
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::spec("队列容量须为正"));
        }
        Ok(Self {
            cap: capacity,
            items: Vec::new(),
            out_of_order: 0,
            last_push: None,
        })
    }

    /// 推入一块（按时间戳插入；乱序完成允许）。
    ///
    /// 错误条件：溢出（报当前数与容量）。
    pub fn push(&mut self, timestamp: i64, payload: T) -> Result<()> {
        if self.items.len() >= self.cap {
            return Err(Error::other(format!(
                "队列溢出：当前 {} / 容量 {}（背压，不静默丢块）",
                self.items.len(),
                self.cap
            )));
        }
        if let Some(last) = self.last_push {
            if timestamp < last {
                self.out_of_order += 1;
            }
        }
        let position = self
            .items
            .partition_point(|block| block.timestamp <= timestamp);
        self.items.insert(position, Block { timestamp, payload });
        self.last_push = Some(timestamp);
        Ok(())
    }

    /// 弹出一个最早时间戳块。
    pub fn pop(&mut self) -> Option<Block<T>> {
        if self.items.is_empty() {
            None
        } else {
            Some(self.items.remove(0))
        }
    }

    /// 按时间戳序取出全部（drain，封装前置状态用）。
    pub fn drain_ordered(&mut self) -> Vec<Block<T>> {
        std::mem::take(&mut self.items)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// 乱序完成事件数（push 时间戳 < 上一次 push 时间戳）。
    pub fn out_of_order_events(&self) -> usize {
        self.out_of_order
    }
}

/// 写盘后端。
pub trait Sink {
    /// 写一块（`stream` 标识流、`block` 为块数据）。
    ///
    /// 错误条件：写失败（视频流失败不阻塞后续音频写，见
    /// [`MuxPipeline::flush_writes`]）。
    fn write(&mut self, stream: StreamKind, block: &[u8]) -> Result<()>;
}

/// 写任务（异步写盘队列条目）。
#[derive(Clone, Debug)]
struct WriteJob {
    stream: StreamKind,
    timestamp: i64,
    bytes: Vec<u8>,
}

/// 封装前置状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuxState {
    /// 进行中：接受视频/音频块。
    Running,
    /// 视频已 drain（音频仍可到达——音频后完成，避免互相等待）。
    VideoDrained,
    /// 音频已 drain：两队列空；写任务进行中。
    AudioDrained,
    /// 已封装：全部写任务完成。
    Finalized,
}

/// 视频回传 + CPU 编码并行计划（双有界队列 + 时间戳重排 + 异步写盘 +
/// 封装前置状态机）。
pub struct MuxPipeline {
    video: BoundedQueue<Vec<u8>>,
    audio: BoundedQueue<Vec<u8>>,
    writes: Vec<WriteJob>,
    state: MuxState,
    failures: Vec<(StreamKind, i64, String)>,
}

impl MuxPipeline {
    /// 新建（双队列同容量）。
    ///
    /// 错误条件：queue_capacity 为 0。
    pub fn new(queue_capacity: usize) -> Result<Self> {
        Ok(Self {
            video: BoundedQueue::new(queue_capacity)?,
            audio: BoundedQueue::new(queue_capacity)?,
            writes: Vec::new(),
            state: MuxState::Running,
            failures: Vec::new(),
        })
    }

    /// 推入一个视频 tile（`frame` = 像素帧号，时间戳 = 帧号/24s）。
    ///
    /// 错误条件：队列溢出；状态已离开 Running（视频 drain 后不得再有视频）。
    pub fn push_video(&mut self, frame: usize, tile: Vec<u8>) -> Result<()> {
        if self.state != MuxState::Running {
            return Err(Error::spec(format!(
                "状态 {:?} 不得再推视频（视频队列已 drain）",
                self.state
            )));
        }
        self.video.push(video_ts_ms(frame), tile)
    }

    /// 推入一个音频 chunk（`sample_start` = 起始样本，时间戳 = 样本/32kHz）。
    ///
    /// 错误条件：队列溢出；状态为 Finalized。
    pub fn push_audio(&mut self, sample_start: usize, pcm: Vec<u8>) -> Result<()> {
        if self.state == MuxState::Finalized {
            return Err(Error::spec("状态 Finalized 不得再推音频"));
        }
        self.audio.push(audio_ts_ms(sample_start), pcm)
    }

    /// 按时间戳序弹出下一个视频块。
    pub fn pop_video(&mut self) -> Option<(i64, Vec<u8>)> {
        self.video
            .pop()
            .map(|block| (block.timestamp, block.payload))
    }

    /// 按时间戳序弹出下一个音频块。
    pub fn pop_audio(&mut self) -> Option<(i64, Vec<u8>)> {
        self.audio
            .pop()
            .map(|block| (block.timestamp, block.payload))
    }

    /// 提交一个写盘任务（异步：立即返回，`flush_writes` 时执行）。
    ///
    /// 错误条件：状态为 Finalized。
    pub fn queue_write(
        &mut self,
        stream: StreamKind,
        timestamp: i64,
        bytes: Vec<u8>,
    ) -> Result<()> {
        if self.state == MuxState::Finalized {
            return Err(Error::spec("状态 Finalized 不得再提交写任务"));
        }
        self.writes.push(WriteJob {
            stream,
            timestamp,
            bytes,
        });
        Ok(())
    }

    /// 顺序执行全部写盘任务。
    ///
    /// 视频写盘失败不阻塞音频流：失败记录在 `failures`（本次返回值也含
    /// 全部失败），后续写（含音频）照常执行。
    pub fn flush_writes(&mut self, sink: &mut dyn Sink) -> Vec<(StreamKind, i64, String)> {
        let mut failed = Vec::new();
        for job in self.writes.drain(..) {
            if let Err(error) = sink.write(job.stream, &job.bytes) {
                failed.push((job.stream, job.timestamp, error.detail().to_owned()));
            }
        }
        self.failures.extend_from_slice(&failed);
        failed
    }

    /// 封装前置状态机推进（幂等；按当前队列/写任务状态迁移）。
    ///
    /// MP4 封装 = 视频队列 drain + 音频队列 drain：
    /// `Running →（视频空）VideoDrained →（音频空）AudioDrained →
    /// （写任务完成）Finalized`。
    pub fn advance(&mut self) -> MuxState {
        match self.state {
            MuxState::Running if self.video.is_empty() => self.state = MuxState::VideoDrained,
            MuxState::VideoDrained if self.audio.is_empty() => self.state = MuxState::AudioDrained,
            MuxState::AudioDrained if self.writes.is_empty() => self.state = MuxState::Finalized,
            _ => {}
        }
        self.state
    }

    pub fn state(&self) -> MuxState {
        self.state
    }

    /// 累计写失败记录（流、时间戳、错误详情）。
    pub fn failures(&self) -> &[(StreamKind, i64, String)] {
        &self.failures
    }

    pub fn video_len(&self) -> usize {
        self.video.len()
    }

    pub fn audio_len(&self) -> usize {
        self.audio.len()
    }

    pub fn write_queue_len(&self) -> usize {
        self.writes.len()
    }

    /// 两队列的乱序完成事件数（视频, 音频）。
    pub fn out_of_order(&self) -> (usize, usize) {
        (
            self.video.out_of_order_events(),
            self.audio.out_of_order_events(),
        )
    }
}
