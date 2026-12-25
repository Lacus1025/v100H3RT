//! 用已保存的 F32 latent 只跑 VAE 解码，不采样 DiT、不写 RGB/MP4。
//! 参数：视频 VAE、latent、tile 像素边长、最小重叠像素。
#[cfg(not(feature = "sm70"))]
fn main() {
    panic!("需要 --features sm70");
}

#[cfg(feature = "sm70")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        io::{Read, Seek},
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
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("需要 VAE latent tile overlap".into());
    }
    let latent_index = Index::open(Path::new(&args[2]))?;
    let info = latent_index.get("latent.video").ok_or("缺 latent.video")?;
    let [1, c, t, h, w] = info.shape[..] else {
        return Err("要求 [1,C,T,H,W]".into());
    };
    if info.dtype != DType::F32 {
        return Err("要求 F32 latent".into());
    }
    let mut file = std::fs::File::open(latent_index.path())?;
    file.seek(std::io::SeekFrom::Start(
        latent_index.file_offset(info) as u64
    ))?;
    let mut bytes = vec![0; info.byte_count()];
    file.read_exact(&mut bytes)?;
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    if latent.iter().any(|x| !x.is_finite()) {
        return Err("latent 非有限".into());
    }
    let vae_index = Index::open(Path::new(&args[1]))?;
    let cfg = VideoDecoderConfig::h3();
    let stats = LatentStats::from_index(&vae_index, c)?;
    let weights = VideoDecoderWeights::from_index(&vae_index, &cfg)?;
    let build_start = std::time::Instant::now();
    let mut decoder =
        VideoDecoderGpu::new_tp4(&weights, cfg, &stats, args[3].parse()?, args[4].parse()?)?;
    let build_ms = build_start.elapsed().as_secs_f64() * 1e3;
    let run_start = std::time::Instant::now();
    let frames =
        decoder.decode_each_chunk(&latent, [c, t, h, w], &mut |_chunk| Ok::<(), Error>(()))?;
    let run_ms = run_start.elapsed().as_secs_f64() * 1e3;
    println!(
        "VAE_PROFILE latent=[{c},{t},{h},{w}] frames={frames} build_ms={build_ms:.3} decode_ms={run_ms:.3}"
    );
    Ok(())
}
