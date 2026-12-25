//! 只读回放 generate 保存的 F32 latent.video [1,C,T,H,W]；TP4 输出 RGB24 到 stdout。
//! 参数：视频 VAE、latent、tile 像素边长、最小重叠像素。错误返回非零，不覆盖任何文件。
#[cfg(not(feature = "sm70"))]
fn main() {
    panic!("需要 --features sm70")
}
#[cfg(feature = "sm70")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        io::{Read, Seek, SeekFrom, Write},
        path::Path,
    };
    use v100h3rt::{
        error::Error,
        vae::{
            gpu::video_decode::VideoDecoderGpu,
            latent::LatentStats,
            video::{VideoDecoderConfig, VideoDecoderWeights},
        },
        weights::header::{DType, Index},
    };
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 5 {
        return Err("需要 VAE latent tile overlap".into());
    }
    let idx = Index::open(Path::new(&a[2]))?;
    let info = idx.get("latent.video").ok_or("缺 latent.video")?;
    let [1, c, t, h, w] = info.shape[..] else {
        return Err("要求 [1,C,T,H,W]".into());
    };
    if info.dtype != DType::F32 {
        return Err("要求 F32 latent".into());
    }
    let mut f = std::fs::File::open(idx.path())?;
    f.seek(SeekFrom::Start(idx.file_offset(info) as u64))?;
    let mut bytes = vec![0; info.byte_count()];
    f.read_exact(&mut bytes)?;
    let latent: Vec<_> = bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    if latent.iter().any(|x| !x.is_finite()) {
        return Err("latent 非有限".into());
    }
    let idx = Index::open(Path::new(&a[1]))?;
    let cfg = VideoDecoderConfig::h3();
    let stats = LatentStats::from_index(&idx, c)?;
    let weights = VideoDecoderWeights::from_index(&idx, &cfg)?;
    let mut gpu = VideoDecoderGpu::new_tp4(&weights, cfg, &stats, a[3].parse()?, a[4].parse()?)?;
    let start = std::time::Instant::now();
    let mut out = std::io::stdout().lock();
    let frames = gpu.decode_each_chunk(&latent, [c, t, h, w], &mut |chunk| {
        let n = chunk.planes.len() / 3;
        let mut rgb = Vec::with_capacity(3 * n);
        for i in 0..n {
            for channel in 0..3 {
                let x = chunk.planes[i + channel * n];
                if !x.is_finite() {
                    return Err(Error::spec("解码非有限"));
                }
                rgb.push((x.clamp(0., 1.) * 255.).round() as u8);
            }
        }
        out.write_all(&rgb).map_err(|e| Error::io(e.to_string()))
    })?;
    eprintln!("回放 {frames} 帧 {:.3}s", start.elapsed().as_secs_f64());
    Ok(())
}
