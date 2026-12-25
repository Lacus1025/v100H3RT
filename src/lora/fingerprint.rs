//! 内容指纹（主机侧，无外部 crate）。
//!
//! 128 位 FNV-1a：两个独立偏移基的 64 位 FNV-1a 拼接。用于代次缓存键中的
//! 基模与适配器“完整内容指纹”（不是文件名、不是头摘要）。非密码学哈希，
//! 只为区分已知版本与检测内容变化。
//!
//! `fingerprint_file` 按 1 MiB 块流式读取，内存占用有界，多 GB 权重文件
//! 不需要整文件读入。

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};

/// 128 位指纹（两个 64 位 FNV-1a，小端拼接）。
pub type Fingerprint = [u8; 16];

const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
const OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
const OFFSET_B: u64 = 0x9dc8_8135_9c82_4b1d;

/// 增量 128 位 FNV-1a 状态。
#[derive(Clone, Copy)]
pub struct Fnv128 {
    a: u64,
    b: u64,
}

impl Fnv128 {
    pub fn new() -> Self {
        Self {
            a: OFFSET_A,
            b: OFFSET_B,
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.a ^= byte as u64;
            self.a = self.a.wrapping_mul(FNV_PRIME);
            self.b ^= byte as u64;
            self.b = self.b.wrapping_mul(FNV_PRIME);
        }
    }

    pub fn finish(self) -> Fingerprint {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.a.to_le_bytes());
        out[8..].copy_from_slice(&self.b.to_le_bytes());
        out
    }
}

/// 对内存字节计算指纹。
pub fn fingerprint_bytes(data: &[u8]) -> Fingerprint {
    let mut state = Fnv128::new();
    state.update(data);
    state.finish()
}

/// 流式读整文件计算指纹（1 MiB 分块，不整文件读入）。
///
/// 错误条件：文件打开或读取失败。
pub fn fingerprint_file(path: &Path) -> Result<Fingerprint> {
    let mut file = File::open(path)
        .map_err(|error| Error::io(error.to_string()).with_path(path.display().to_string()))?;
    let mut state = Fnv128::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => state.update(&buffer[..count]),
            Err(error) => {
                return Err(Error::io(error.to_string()).with_path(path.display().to_string()));
            }
        }
    }
    Ok(state.finish())
}
