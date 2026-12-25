//! 在线分卡包：每 rank 顺序读写最终 FP16 投影，记录边界由受检模型决定，
//! 不从磁盘信任尺寸。与离线 manifest 区分；只用于可信本机不可变源文件。
use crate::{
    error::{Error, Result},
    lora::fingerprint::{Fingerprint, Fnv128, fingerprint_bytes},
    weights::prepack::fingerprint_hex,
};
use std::{
    fs::File,
    hash::{DefaultHasher, Hasher},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};
fn io(e: std::io::Error) -> Error {
    Error::io(format!("TP4 权重包: {e}"))
}
// 分区完整读取，按固定顺序汇总，不依赖路径或 mtime，也不改变旧缓存指纹。
fn source(path: &Path) -> Result<Fingerprint> {
    let len = path.metadata().map_err(io)?.len();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8)
            .map(|i| {
                scope.spawn(move || -> Result<Fingerprint> {
                    let mut f = File::open(path).map_err(io)?;
                    let start = len / 8 * i;
                    f.seek(SeekFrom::Start(start)).map_err(io)?;
                    let mut left = if i == 7 { len - start } else { len / 8 };
                    let mut buf = vec![0; 1 << 20];
                    let mut state = Fnv128::new();
                    while left > 0 {
                        let n = left.min(buf.len() as u64) as usize;
                        f.read_exact(&mut buf[..n]).map_err(io)?;
                        state.update(&buf[..n]);
                        left -= n as u64;
                    }
                    Ok(state.finish())
                })
            })
            .collect();
        let mut h = Fnv128::new();
        h.update(&len.to_le_bytes());
        for j in jobs {
            h.update(&j.join().map_err(|_| Error::other("源指纹线程失败"))??);
        }
        Ok(h.finish())
    })
}

// 可信本机源文件的快速身份：大小、mtime 纳秒与（Unix）ctime/设备/inode。
// 完整内容指纹只在首次建包或身份变化时计算；侧车随包目录保存，缓存键仍由
// 内容指纹决定。
fn source_identity(label: &str, layout: &str, base: &Path) -> Result<String> {
    let meta = std::fs::metadata(base).map_err(io)?;
    let canonical = std::fs::canonicalize(base).map_err(io)?;
    let modified = meta.modified().map_err(io)?;
    let since = modified
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| io(std::io::Error::other("源文件 mtime 早于 UNIX_EPOCH")))?;
    #[cfg(unix)]
    let (ctime_s, ctime_ns, dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.ctime(), meta.ctime_nsec(), meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (ctime_s, ctime_ns, dev, ino) = (0i64, 0i64, 0u64, 0u64);
    Ok(format!(
        "h3-stream-source-v1\n{label}\n{layout}\n{}\n{}\n{}.{:09}\n{}.{:09}\n{dev}/{ino}\n",
        canonical.display(),
        meta.len(),
        since.as_secs(),
        since.subsec_nanos(),
        ctime_s,
        ctime_ns
    ))
}

#[derive(Clone, Debug)]
pub(crate) struct Key(PathBuf);
impl Key {
    #[cfg(feature = "sm70")]
    pub(crate) fn new(
        label: &str,
        layout: &str,
        base: &Path,
        adapter: Option<(&Path, u32)>,
    ) -> Result<Option<Self>> {
        let Some(dir) = std::env::var_os("H3RT_PACK_DIR") else {
            return Ok(None);
        };
        if dir.is_empty() {
            return Err(Error::spec("H3RT_PACK_DIR 不可为空"));
        }
        if let Some(names) = std::env::var_os("H3RT_PACK_MODELS") {
            let names = names.to_string_lossy();
            if names
                .split(',')
                .any(|n| !matches!(n.trim(), "qwen" | "dit" | "vae"))
            {
                return Err(Error::spec(
                    "H3RT_PACK_MODELS 只接受 qwen,dit,vae 的逗号分隔子集",
                ));
            }
            if !names.split(',').any(|n| n.trim() == label) {
                return Ok(None);
            }
        }
        Self::in_root(Path::new(&dir), label, layout, base, adapter).map(Some)
    }

    fn in_root(
        root: &Path,
        label: &str,
        layout: &str,
        base: &Path,
        adapter: Option<(&Path, u32)>,
    ) -> Result<Self> {
        let mut identity = source_identity(label, layout, base)?;
        if let Some((adapter_path, gain)) = adapter {
            identity.push_str("adapter\n");
            identity.push_str(&source_identity("adapter", layout, adapter_path)?);
            identity.push_str(&format!("gain={gain:08x}\n"));
        }
        let prefix = format!("{label}-");
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                if !entry.file_name().to_string_lossy().starts_with(&prefix) {
                    continue;
                }
                if let Ok(saved) = std::fs::read_to_string(entry.path().join("source.meta")) {
                    if saved == identity {
                        return Ok(Self(entry.path()));
                    }
                }
            }
        }
        let key = Self::in_dir(root, label, layout, base, adapter)?;
        let tmp = key
            .0
            .join(format!("source.meta.{}.tmp", std::process::id()));
        if std::fs::write(&tmp, &identity).is_ok() {
            let _ = std::fs::rename(&tmp, key.0.join("source.meta"));
        }
        Ok(key)
    }
    fn in_dir(
        dir: &Path,
        label: &str,
        layout: &str,
        base: &Path,
        adapter: Option<(&Path, u32)>,
    ) -> Result<Self> {
        let mut h = Fnv128::new();
        h.update(b"h3-stream-fp16-v1");
        h.update(layout.as_bytes());
        h.update(&source(base)?);
        if let Some((path, gain)) = adapter {
            h.update(&source(path)?);
            h.update(&gain.to_le_bytes());
        }
        let root = PathBuf::from(dir).join(format!("{label}-{}", fingerprint_hex(h.finish())));
        std::fs::create_dir_all(&root).map_err(io)?;
        Ok(Self(root))
    }
    pub(crate) fn open(&self, rank: usize) -> Result<Pack> {
        let path = self.0.join(format!("rank{rank}.h3p"));
        let identity = fingerprint_bytes(path.file_name().unwrap().as_encoded_bytes());
        let header = fingerprint_bytes(
            &[self.0.file_name().unwrap().as_encoded_bytes(), &identity].concat(),
        );
        match File::open(&path) {
            Ok(mut f) => {
                let mut got = [0; 16];
                f.read_exact(&mut got).map_err(io)?;
                if got != header {
                    return Err(Error::spec("权重包代次或 rank 错误"));
                }
                eprintln!("读取权重包 {}", path.display());
                Ok(Pack {
                    f,
                    path,
                    tmp: None,
                    seq: 0,
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
                let f = File::create_new(&tmp).map_err(io)?;
                let mut p = Pack {
                    f,
                    path,
                    tmp: Some(tmp),
                    seq: 0,
                };
                p.f.write_all(&header).map_err(io)?;
                Ok(p)
            }
            Err(e) => Err(io(e)),
        }
    }
}
pub(crate) struct Pack {
    f: File,
    path: PathBuf,
    tmp: Option<PathBuf>,
    seq: u64,
}

static PACK_READ_NS: AtomicU64 = AtomicU64::new(0);
static PACK_HASH_NS: AtomicU64 = AtomicU64::new(0);

/// 读取包与校验哈希的累计墙钟（纳秒，仅诊断用）。
#[cfg(feature = "sm70")]
pub(crate) fn pack_profile_reset() {
    PACK_READ_NS.store(0, Ordering::Relaxed);
    PACK_HASH_NS.store(0, Ordering::Relaxed);
}

#[cfg(feature = "sm70")]
pub(crate) fn pack_profile_ns() -> (u64, u64) {
    (
        PACK_READ_NS.load(Ordering::Relaxed),
        PACK_HASH_NS.load(Ordering::Relaxed),
    )
}
impl Drop for Pack {
    fn drop(&mut self) {
        if let Some(p) = &self.tmp {
            let _ = std::fs::remove_file(p);
        }
    }
}
impl Pack {
    pub(crate) fn reading(&self) -> bool {
        self.tmp.is_none()
    }
    fn check(&mut self, b: &[u8]) -> [u8; 8] {
        let mut h = DefaultHasher::new();
        h.write_u64(self.seq);
        self.seq += 1;
        h.write(b);
        h.finish().to_le_bytes()
    }
    pub(crate) fn write(&mut self, b: &[u8]) -> Result<()> {
        let sum = self.check(b);
        self.f
            .write_all(&sum)
            .and_then(|_| self.f.write_all(b))
            .map_err(io)
    }
    pub(crate) fn read(&mut self, b: &mut [u8]) -> Result<()> {
        let t0 = Instant::now();
        let mut sum = [0; 8];
        self.f
            .read_exact(&mut sum)
            .and_then(|_| self.f.read_exact(b))
            .map_err(io)?;
        let t1 = Instant::now();
        let expected = self.check(b);
        PACK_READ_NS.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        PACK_HASH_NS.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if sum != expected {
            return Err(Error::spec(format!(
                "权重包校验失败 {} #{}",
                self.path.display(),
                self.seq
            )));
        }
        Ok(())
    }
    pub(crate) fn finish(mut self) -> Result<()> {
        if let Some(tmp) = &self.tmp {
            self.f.sync_all().map_err(io)?;
            std::fs::rename(tmp, &self.path).map_err(io)?;
            self.tmp = None;
            eprintln!("发布权重包 {}", self.path.display());
        } else if self.f.read(&mut [0]).map_err(io)? != 0 {
            return Err(Error::spec("权重包尾部多余数据"));
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_atomic_checksum() {
        let dir = std::env::temp_dir().join(format!("h3pack-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = dir.join("model");
        std::fs::write(&base, b"0123456789").unwrap();
        let key = Key::in_dir(&dir, "test", "tp4", &base, None).unwrap();
        std::fs::write(&base, b"0123456780").unwrap();
        assert_ne!(
            key.0,
            Key::in_dir(&dir, "test", "tp4", &base, None).unwrap().0
        );
        assert_ne!(
            key.0,
            Key::in_dir(&dir, "test", "tp4", &base, Some((&base, 0)))
                .unwrap()
                .0
        );
        drop(key.open(0).unwrap());
        assert_eq!(key.0.read_dir().unwrap().count(), 0);
        let mut w = key.open(0).unwrap();
        w.write(b"abc").unwrap();
        w.finish().unwrap();
        let mut r = key.open(0).unwrap();
        assert!(r.reading());
        let mut b = [0; 3];
        r.read(&mut b).unwrap();
        assert_eq!(&b, b"abc");
        r.finish().unwrap();
        let path = key.0.join("rank0.h3p");
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(key.open(0).unwrap().read(&mut b).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn metadata_sidecar_hits_and_invalidates_on_adapter_change() {
        let dir = std::env::temp_dir().join(format!("h3meta-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = dir.join("base.safetensors");
        let adapter = dir.join("adapter.safetensors");
        std::fs::write(&base, b"base-v1").unwrap();
        std::fs::write(&adapter, b"adapter-v1").unwrap();
        let gain = 1.0f32.to_bits();
        let first = Key::in_root(&dir, "dit", "layout", &base, Some((&adapter, gain))).unwrap();
        let cached = Key::in_root(&dir, "dit", "layout", &base, Some((&adapter, gain))).unwrap();
        assert_eq!(first.0, cached.0, "未变化源应命中侧车目录");
        let changed_gain = Key::in_root(
            &dir,
            "dit",
            "layout",
            &base,
            Some((&adapter, 0.5f32.to_bits())),
        )
        .unwrap();
        assert_ne!(first.0, changed_gain.0, "适配器强度变化须换缓存键");
        std::fs::write(&adapter, b"adapter-v2").unwrap();
        let changed_adapter =
            Key::in_root(&dir, "dit", "layout", &base, Some((&adapter, gain))).unwrap();
        assert_ne!(first.0, changed_adapter.0, "适配器内容变化须失效侧车");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
