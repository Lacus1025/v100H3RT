//! 音频 VAE 离线回放（sm_70）：读取 generate 保存的 latent.audio，GPU 分段解码为 32 kHz 双声道 WAV。
//!
//! 功能：验证联合采样得到的音频 latent 可独立解码，或在视频/音频封装失败时恢复无损 PCM。
//! 用法：`redecode_audio <audio_vae.safetensors> <latent.safetensors> <out.wav> [segment_frames=32]`
//!
//! 约束：仅 sm_70、FP16 GPU 数据路径（FP32 仅内部累加）；latent.audio 为 F32 [1,32,2,F]；
//! 输出 PCM s16le、32 kHz、双声道。错误（缺键/非有限/设备失败/IO）返回非零，不写半成品。
#![cfg(feature = "sm70")]

use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;
use v100h3rt::vae::audio::{AudioDecoderConfig, AudioDecoderWeights};
use v100h3rt::vae::gpu::audio_decode::AudioDecoderGpu;
use v100h3rt::vae::latent::LatentStats;
use v100h3rt::weights::header::Index;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 || a.len() > 5 {
        return Err("用法：redecode_audio <audio_vae.safetensors> <latent.safetensors> <out.wav> [segment_frames=32]".into());
    }
    let segment: usize = if a.len() == 5 { a[4].parse()? } else { 32 };
    let idx = Index::open(&std::path::Path::new(&a[1]))?;
    let cfg = AudioDecoderConfig::h3();
    let weights = AudioDecoderWeights::from_index(&idx, &cfg)?;
    let stats = LatentStats::from_index(&idx, cfg.latent_channels)?;
    drop(idx);

    // 读标准 4 字节头 safetensors 中的 latent.audio；形状须 [1, C, 2, F]。
    let mut f = std::fs::File::open(&a[2])?;
    let mut n4 = [0u8; 4];
    f.read_exact(&mut n4)?;
    let n = u32::from_le_bytes(n4) as usize;
    let mut hb = vec![0u8; n];
    f.read_exact(&mut hb)?;
    let header = String::from_utf8(hb)?;
    let pos = header.find("\"latent.audio\"").ok_or("latent.audio 缺失")?;
    let tail = &header[pos..];
    let ds = tail
        .find("\"data_offsets\":[")
        .ok_or("latent.audio 缺 data_offsets")?
        + "\"data_offsets\":[".len();
    let de = tail[ds..].find(']').ok_or("latent.audio 偏移损坏")? + ds;
    let mut it = tail[ds..de].split(',');
    let data_start: u64 = it.next().ok_or("缺少起点")?.trim().parse()?;
    let end: u64 = it.next().ok_or("缺少终点")?.trim().parse()?;
    let ns = tail.find("\"shape\":[").ok_or("latent.audio 缺 shape")? + "\"shape\":[".len();
    let ne = tail[ns..].find(']').ok_or("shape 损坏")? + ns;
    let shape: Vec<usize> = tail[ns..ne]
        .split(',')
        .map(|v| v.trim().parse::<usize>())
        .collect::<Result<_, _>>()?;
    if shape.len() != 4 || shape[0] != 1 || shape[1] != cfg.latent_channels || shape[2] != 2 {
        return Err(format!(
            "latent.audio 形状 {shape:?} 应为 [1,{},2,F]",
            cfg.latent_channels
        )
        .into());
    }
    let frames = shape[3];
    let mut bytes = vec![0u8; (end - data_start) as usize];
    f.seek(SeekFrom::Start(4 + n as u64 + data_start))?;
    f.read_exact(&mut bytes)?;
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if latent.len() != cfg.latent_channels * 2 * frames || latent.iter().any(|v| !v.is_finite()) {
        return Err("latent.audio 长度不符或含非有限值".into());
    }

    let t0 = Instant::now();
    let mut gpu = AudioDecoderGpu::new(0, &weights, cfg, &stats)?;
    let wave = gpu.decode_segmented(&latent, [shape[1], 2, frames], segment)?;
    let samples_per_side = wave.shape()[1];
    let peak = wave.as_slice().iter().fold(0f32, |m, &v| m.max(v.abs()));
    let rms = (wave
        .as_slice()
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        / wave.as_slice().len() as f64)
        .sqrt();
    if wave.non_finite_count() != 0 {
        return Err("解码波形含非有限值".into());
    }

    // 写标准 44 字节 RIFF/WAVE，PCM s16le 双声道 32 kHz。
    let data_bytes = samples_per_side * 2 * 2;
    if data_bytes > u32::MAX as usize - 36 {
        return Err("WAV 超过 4 GiB".into());
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3])?);
    out.write_all(b"RIFF")?;
    out.write_all(&((36 + data_bytes) as u32).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?;
    out.write_all(&2u16.to_le_bytes())?;
    out.write_all(&32_000u32.to_le_bytes())?;
    out.write_all(&(32_000u32 * 4).to_le_bytes())?;
    out.write_all(&4u16.to_le_bytes())?;
    out.write_all(&16u16.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&(data_bytes as u32).to_le_bytes())?;
    let (l, r) = (wave.channel(0), wave.channel(1));
    for i in 0..samples_per_side {
        for v in [l[i], r[i]] {
            let q = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.write_all(&q.to_le_bytes())?;
        }
    }
    out.flush()?;
    eprintln!(
        "音频回放完成：{} 帧 → {:.3} s，峰值 {:.4}，RMS {:.4}，耗时 {:.3} s；输出 {}",
        frames,
        samples_per_side as f64 / 32_000.0,
        peak,
        rms,
        t0.elapsed().as_secs_f64(),
        a[3]
    );
    Ok(())
}
