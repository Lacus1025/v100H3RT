//! 长序列分块写回与调试 trace 的有界 CPU 队列。
//!
//! 生产默认不保留中间层副本：默认 `capacity = 0`（禁用），任何 push
//! 都失败并计数；需要 trace/排错时显式以 `capacity > 0` 开启。满队列
//! 两种策略可配：`Reject`（满即报错，不丢数据）与 `DropOldest`（丢弃
//! 最旧，记录丢弃计数）——两种策略都记录计数，禁止静默丢弃。
//!
//! 约束：
//! - 纯主机侧（无 GPU 符号）；队列在 CPU 线程内使用，不跨线程；
//! - 分块文件按全局 token 区间命名（`chunk_{start}-{end}.bin`，10 位
//!   零填充），写入走临时文件 + 原子 rename：最终路径永不出现半截
//!   内容；同名的重复写原子替换；
//! - 不检查/不驱逐其他用户进程；磁盘配额由调用方管理。

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;

use crate::error::{Error, Result};

/// 满队列策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuePolicy {
    /// 满即报错（返回被拒元素），不丢弃任何数据。
    Reject,
    /// 丢弃最旧元素，记录丢弃计数。
    DropOldest,
}

/// 有界 CPU 队列。
///
/// 形状/布局：FIFO，容量 `capacity`（0 = 禁用）。单位：元素个数。
/// 所有权：独占；不跨线程。
/// 错误条件（[`push`]）：容量 0（禁用）或满且策略为 Reject——错误带
/// 当前长度/容量与策略；返回被拒元素（调用方自决）。
#[derive(Clone, Debug)]
pub struct BoundedQueue<T> {
    capacity: usize,
    policy: QueuePolicy,
    items: VecDeque<T>,
    /// DropOldest 策略下丢弃的最旧元素个数。
    dropped: usize,
    /// Reject 策略下被拒绝（队列满）的 push 次数。
    rejected: usize,
}

impl<T> BoundedQueue<T> {
    /// 新建有界队列。`capacity = 0` 即禁用（生产默认）。
    pub fn new(capacity: usize, policy: QueuePolicy) -> Self {
        Self {
            capacity,
            policy,
            items: VecDeque::new(),
            dropped: 0,
            rejected: 0,
        }
    }

    /// 生产默认：禁用（capacity 0）。
    pub fn disabled() -> Self {
        Self::new(0, QueuePolicy::Reject)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn policy(&self) -> QueuePolicy {
        self.policy
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 丢弃计数（DropOldest 策略）。
    pub fn dropped(&self) -> usize {
        self.dropped
    }

    /// 拒绝计数（Reject 策略，队列满时的 push 次数）。
    pub fn rejected(&self) -> usize {
        self.rejected
    }

    /// 入队。
    ///
    /// 错误条件：容量 0（禁用）或满且策略 Reject（带长度/容量/策略）。
    pub fn push(&mut self, item: T) -> Result<()> {
        if self.capacity == 0 {
            self.rejected += 1;
            return Err(Error::other(format!(
                "有界队列已禁用（容量 0），生产默认不保留中间层副本；拒绝元素（累计拒绝 {}）",
                self.rejected
            )));
        }
        if self.items.len() >= self.capacity {
            match self.policy {
                QueuePolicy::Reject => {
                    self.rejected += 1;
                    return Err(Error::other(format!(
                        "有界队列满（{}/{}，策略 Reject，累计拒绝 {}）",
                        self.items.len(),
                        self.capacity,
                        self.rejected
                    )));
                }
                QueuePolicy::DropOldest => {
                    self.items.pop_front();
                    self.dropped += 1;
                }
            }
        }
        self.items.push_back(item);
        Ok(())
    }

    /// 出队（最旧）。空队列返回 None。
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop_front()
    }

    /// 队首（最旧）视图。
    pub fn front(&self) -> Option<&T> {
        self.items.front()
    }
}

/// 按全局 token 区间命名分块文件：`chunk_{start}-{end}.bin`（10 位
/// 零填充，按 start 字典序即按区间序）。
pub fn chunk_file_name(range: Range<usize>) -> String {
    format!("chunk_{:010}-{:010}.bin", range.start, range.end)
}

/// 分块临时目录 + 原子落盘（手写 tempfile 语义，不引外部 crate）。
///
/// 形状/布局：`dir` 下最终文件按 [`chunk_file_name`] 命名；写入先落到
/// `dir/.tmp-{name}`，`sync_data` 后 rename 覆盖最终路径。
/// 单位：字节。所有权：不持有文件句柄（每次写打开/关闭）。
/// 错误条件：目录创建/打开失败；写入失败；sync 失败；rename 失败
/// （Io，带目标路径）。rename 成功后无 `.tmp-*` 残留。
#[derive(Clone, Debug)]
pub struct ChunkStore {
    dir: PathBuf,
}

impl ChunkStore {
    /// 创建（或复用）分块目录。
    pub fn create(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| Error::io(e.to_string()).with_path(dir.display().to_string()))?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// 原子写入一个分块（临时文件 + rename）。
    pub fn write_chunk(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let final_path = self.dir.join(name);
        let tmp_path = self.dir.join(format!(".tmp-{name}"));
        let result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)
                .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))?;
            file.write_all(bytes)
                .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))?;
            file.sync_data()
                .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))?;
            std::fs::rename(&tmp_path, &final_path).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                Error::io(e.to_string()).with_path(final_path.display().to_string())
            })?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        result
    }

    /// 读取一个分块（只认最终路径；`.tmp-*` 不算）。
    pub fn read_chunk(&self, name: &str) -> Result<Vec<u8>> {
        let path = self.dir.join(name);
        let mut file = File::open(&path)
            .map_err(|e| Error::io(e.to_string()).with_path(path.display().to_string()))?;
        let mut bytes = Vec::new();
        use std::io::Read;
        file.read_to_end(&mut bytes)
            .map_err(|e| Error::io(e.to_string()).with_path(path.display().to_string()))?;
        Ok(bytes)
    }

    /// 列出已落盘分块名（不含 `.tmp-*`），按字典序。
    pub fn list(&self) -> Result<Vec<String>> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&self.dir)
            .map_err(|e| Error::io(e.to_string()).with_path(self.dir.display().to_string()))?
        {
            let name = entry
                .map_err(|e| Error::io(e.to_string()).with_path(self.dir.display().to_string()))?
                .file_name()
                .to_string_lossy()
                .into_owned();
            if !name.starts_with(".tmp-") && name.ends_with(".bin") {
                names.push(name);
            }
        }
        names.sort();
        Ok(names)
    }

    /// 删除一个分块（不存在视为已删除）。
    pub fn remove_chunk(&self, name: &str) -> Result<()> {
        let path = self.dir.join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::io(e.to_string()).with_path(path.display().to_string())),
        }
    }
}
