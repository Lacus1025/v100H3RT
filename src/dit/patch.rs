//! 潜变量变换。
//!
//! 视频 latent `[C, F, H, W]` 与 token 行之间互为逆变换：行序
//! 帧 → patch_y → patch_x → 通道 → 块内 (oy, ox)，元素
//! latent[((c·F + f)·H + y)·W + x]，y = patch_y·2 + oy，x = patch_x·2 + ox。
//! 音频 latent `[C, S, F]`：行序 声道侧 → 帧 → 通道，元素
//! latent[(c·S + side)·F + frame]。
//!
//! 约束：视频高宽必须为偶数（2×2 patch）；输入切片长度必须等于形状乘积，
//! 否则按越界索引失败。unpack(pack(x)) == x，长度不变。

/// 视频 latent → token 行（2×2 patch，块内通道、局部行、局部列）。
pub fn pack_video(
    latent: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut rows = Vec::with_capacity(latent.len());
    for frame in 0..frames {
        for patch_y in 0..height / 2 {
            for patch_x in 0..width / 2 {
                for channel in 0..channels {
                    for offset_y in 0..2 {
                        for offset_x in 0..2 {
                            let (y, x) = (patch_y * 2 + offset_y, patch_x * 2 + offset_x);
                            rows.push(
                                latent[((channel * frames + frame) * height + y) * width + x],
                            );
                        }
                    }
                }
            }
        }
    }
    rows
}

/// `pack_video` 的逆：行 → 视频 latent `[C, F, H, W]`。
pub fn unpack_video(
    rows: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut latent = vec![0.0; rows.len()];
    let mut index = 0;
    for frame in 0..frames {
        for patch_y in 0..height / 2 {
            for patch_x in 0..width / 2 {
                for channel in 0..channels {
                    for offset_y in 0..2 {
                        for offset_x in 0..2 {
                            let (y, x) = (patch_y * 2 + offset_y, patch_x * 2 + offset_x);
                            latent[((channel * frames + frame) * height + y) * width + x] =
                                rows[index];
                            index += 1;
                        }
                    }
                }
            }
        }
    }
    latent
}

/// 音频 latent → token 行，声道侧优先，其次帧，块内为特征通道。
pub fn pack_audio(latent: &[f32], channels: usize, stereo: usize, frames: usize) -> Vec<f32> {
    let mut rows = Vec::with_capacity(latent.len());
    for side in 0..stereo {
        for frame in 0..frames {
            rows.extend(
                (0..channels).map(|channel| latent[(channel * stereo + side) * frames + frame]),
            );
        }
    }
    rows
}

/// `pack_audio` 的逆：行 → 音频 latent `[C, S, F]`。
pub fn unpack_audio(rows: &[f32], channels: usize, stereo: usize, frames: usize) -> Vec<f32> {
    let mut latent = vec![0.0; rows.len()];
    for side in 0..stereo {
        for frame in 0..frames {
            for channel in 0..channels {
                latent[(channel * stereo + side) * frames + frame] =
                    rows[(side * frames + frame) * channels + channel];
            }
        }
    }
    latent
}
