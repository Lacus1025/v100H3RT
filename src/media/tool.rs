//! FFmpeg 二进制定位与缺失检测。
//!
//! 功能：
//! - [`FfmpegTool`]：ffmpeg/ffprobe 路径（绝对路径或 PATH 搜索名，可配）；
//! - `check`：spawn `-version` 探测可用性，缺失报「工具缺失」；
//! - `run`：以参数数组执行一次命令，返回 stdout/stderr。
//!
//! 约束：
//! - 只经 `std::process` 调二进制参数数组，不链接任何 FFmpeg 库；
//! - 二进制缺失（spawn 失败）报 `Kind::Io`「工具缺失」，不 panic；
//! - 非零退出报 `Kind::Io`（带退出码与 stderr 尾部），由调用方带阶段名包装。

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// FFmpeg 工具链定位。
///
/// 形状/布局：两个路径（二进制）。单位：无。
/// 所有权：值类型，可 Clone。
/// 错误条件：见 `check`/`run`。
#[derive(Clone, Debug)]
pub struct FfmpegTool {
    /// ffmpeg 二进制（绝对路径或 PATH 搜索名）。
    pub ffmpeg: PathBuf,
    /// ffprobe 二进制（绝对路径或 PATH 搜索名）。
    pub ffprobe: PathBuf,
}

impl FfmpegTool {
    /// 默认按 PATH 搜索名 `ffmpeg` / `ffprobe`。
    pub fn default_paths() -> Self {
        Self {
            ffmpeg: PathBuf::from("ffmpeg"),
            ffprobe: PathBuf::from("ffprobe"),
        }
    }

    /// 指定二进制路径（可配）。
    pub fn with_paths(ffmpeg: impl Into<PathBuf>, ffprobe: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg: ffmpeg.into(),
            ffprobe: ffprobe.into(),
        }
    }

    /// 校验两个二进制都可运行（各 spawn 一次 `-version`，丢弃输出）。
    ///
    /// 错误条件：spawn 失败（缺失或不可执行）→ `Kind::Io`「工具缺失」，带路径。
    pub fn check(&self) -> Result<()> {
        Self::check_binary(&self.ffmpeg)?;
        Self::check_binary(&self.ffprobe)
    }

    fn check_binary(bin: &Path) -> Result<()> {
        let path_text = bin.display().to_string();
        match std::process::Command::new(bin).arg("-version").output() {
            Ok(_) => Ok(()),
            Err(error) => Err(
                Error::io(format!("工具缺失：无法运行 {path_text}（{error}）"))
                    .with_path(path_text),
            ),
        }
    }

    /// 以参数数组执行一次命令（无 stdin），返回 (stdout, stderr)。
    ///
    /// 错误条件：spawn 失败 → 「工具缺失」；退出码非 0 → `Kind::Io`
    /// （带退出码与 stderr 尾部，带路径）。
    pub fn run(&self, bin: &Path, args: &[String]) -> Result<(Vec<u8>, Vec<u8>)> {
        let path_text = bin.display().to_string();
        let output = std::process::Command::new(bin)
            .args(args)
            .output()
            .map_err(|error| {
                Error::io(format!("工具缺失：无法运行 {path_text}（{error}）"))
                    .with_path(path_text.clone())
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(Error::io(format!(
                "{path_text} 退出码 {}：{}",
                output.status.code().unwrap_or(-1),
                stderr.trim()
            ))
            .with_path(path_text));
        }
        Ok((output.stdout, output.stderr))
    }

    /// 执行 ffmpeg（参数数组），返回 (stdout, stderr)。
    pub fn run_ffmpeg(&self, args: &[String]) -> Result<(Vec<u8>, Vec<u8>)> {
        self.run(&self.ffmpeg, args)
    }

    /// 执行 ffprobe（参数数组），返回 (stdout, stderr)。
    pub fn run_ffprobe(&self, args: &[String]) -> Result<(Vec<u8>, Vec<u8>)> {
        self.run(&self.ffprobe, args)
    }
}
