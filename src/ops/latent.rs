//! GPU 常驻 latent 的 patch 变换与 Euler 更新。
//!
//! 设备端内核位于 `native/sm70/euler.cu` 与 `native/sm70/patchify.cu`，C ABI
//! 见 `native/include/h3rt.h`：
//!
//! - `euler_update`：平铺 FP16 Euler 更新
//!   $$\mathrm{latent}[i] \leftarrow \mathrm{latent}[i] +
//!   (\sigma_{\text{next}}-\sigma)\,\mathrm{velocity}[i]$$
//!   （FP32 乘加、FP16 存取；与 `src/runtime/ffi.rs` 的
//!   `h3rt_euler_update_fp16` 平铺签名逐字段一致）。
//! - `patchify_video` / `unpatchify_video`：视频 latent
//!   `[C, F, H, W]` 与 2×2 patch token 行
//!   `[F, H/2, W/2, C·4]` 的互逆搬运，行序 帧 → patch_y → patch_x →
//!   通道 → 块内 `(oy, ox)`，元素
//!   `latent[((c·F+f)·H+y)·W+x]`，`y = py·2+oy`，`x = px·2+ox`；与
//!   `src/dit/patch.rs` 的 `pack_video`/`unpack_video` 布局相同。
//! - `vel_sign_euler_video`：融合「unpatchify + 速度取负 + Euler」：
//!   $$\mathrm{latent}[i] \leftarrow \mathrm{latent}[i] +
//!   (\sigma_{\text{next}}-\sigma)\bigl(-\mathrm{unpatchify}(\mathrm{velocity})[i]\bigr)$$
//!   `velocity` 为终层投影写出的 patch-packed 原始行（未取负，见
//!   `dit/tp4` 的「读回时取负一次」约定）。
//!
//! 约束：仅 FP16 数据路径，FP32 只用于内部乘加；默认构建只做参数校验并
//! 返回“无 GPU 后端”错误（不是 CPU 回退）；`sm70` 下真正调用项目内原生
//! 库。所有缓冲由调用方持有，本模块只在传入的非默认流上入队，不转移
//! 所有权。
//!
//! 尚未验证：所有 `.cu` 未在本机构建；`tp4::write_latent_gpu` 的
//! 音频速度缓冲仍是 `[2, S, C]` packed 布局，不满足平铺 `euler_update`
//! 的「velocity 与 latent 同元素序」前置条件，需后续融合音频 unpatchify
//! 内核或调用方先重排（本模块不含音频布局专用内核）。

use crate::error::{Error, Result};
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::expect_aligned16;
use crate::runtime::ffi::ranges_overlap;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 校验视频 latent 维度并返回元素数对应的字节数（FP16）。
///
/// 错误条件：任一维为 0、溢出、超过 `i32::MAX`、高/宽为奇数。
fn video_bytes(
    name: &str,
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<usize> {
    for (dim_name, value) in [
        ("channels", channels),
        ("frames", frames),
        ("height", height),
        ("width", width),
    ] {
        if value == 0 {
            return Err(Error::shape(format!("{name}: {dim_name} 必须为正")));
        }
        if value > i32::MAX as usize {
            return Err(Error::shape(format!(
                "{name}: {dim_name}={value} 超过描述符 i32 上界"
            )));
        }
    }
    if height % 2 != 0 || width % 2 != 0 {
        return Err(Error::shape(format!(
            "{name}: 2×2 patch 要求 height/width 为偶数（height={height}, width={width}）"
        )));
    }
    check_dims(name, &[channels, frames, height, width], FP16_BYTES)
}

/// 平铺 FP16 Euler 更新：`latent[i] += (sigma_next − sigma)·velocity[i]`。
///
/// 形状/布局：`latent` 与 `velocity` 均为连续的 `tokens` 个 FP16 元素（同一
/// 元素序，`tokens = latent.len()/2`）；`latent` 原地更新。单位：`sigma` /
/// `sigma_next` 为无量纲时间步（与采样器一致）。所有权：缓冲由调用方持有，
/// 只在 `stream` 上入队。
/// 错误条件：长度为零/奇数/与 velocity 不等；指针不满足 16 字节对齐；
/// 两者重叠；不同设备；默认构建（无 GPU 后端）；内核返回非 OK。
pub fn euler_update(
    latent: &DeviceSlice,
    velocity: &DeviceSlice,
    sigma: f32,
    sigma_next: f32,
    stream: OnecatStream,
) -> Result<()> {
    if latent.len() == 0 || latent.len() % FP16_BYTES != 0 {
        return Err(Error::shape(format!(
            "euler_update: latent 字节数必须为正的 FP16 元素整数倍，实际 {}",
            latent.len()
        )));
    }
    if velocity.len() != latent.len() {
        return Err(Error::shape(format!(
            "euler_update: velocity 实际 {} 字节，期望与 latent 相同 {}",
            velocity.len(),
            latent.len()
        )));
    }
    expect_aligned16("latent", latent.as_ptr())?;
    expect_aligned16("velocity", velocity.as_ptr())?;
    same_device(&[*latent, *velocity])?;
    if ranges_overlap(
        latent.as_ptr(),
        latent.len(),
        velocity.as_ptr(),
        velocity.len(),
    ) {
        return Err(Error::shape(
            "euler_update: latent 与 velocity 重叠（内核按 restrict 读 velocity 后写 latent）",
        ));
    }
    let tokens = (latent.len() / FP16_BYTES) as i64;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtStatus;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::h3rt_status_error;

        let status = unsafe {
            c::h3rt_euler_update_fp16(
                latent.as_mut_ptr(),
                velocity.as_ptr(),
                sigma,
                sigma_next,
                tokens,
                stream.as_raw(),
            )
        };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "euler_update"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (latent, velocity, sigma, sigma_next, tokens, stream);
        Err(backend_missing("euler_update"))
    }
}

/// 视频 latent → 2×2 patch token 行。
///
/// 形状/布局：`latent` 为 `[channels, frames, height, width]` FP16；`rows` 为
/// `[frames, height/2, width/2, channels·4]` FP16（元素数相同）。`height` /
/// `width` 必须为偶数。所有权：只读 `latent`、写 `rows`，由调用方持有；只在
/// `stream` 上入队。
/// 错误条件：维度非法/奇数；字节数与形状不符；指针未 16 字节对齐；两者
/// 重叠；不同设备；默认构建；内核返回非 OK。
pub fn patchify_video(
    latent: &DeviceSlice,
    rows: &DeviceSlice,
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    stream: OnecatStream,
) -> Result<()> {
    let expected = video_bytes("patchify_video", channels, frames, height, width)?;
    if latent.len() != expected {
        return Err(Error::shape(format!(
            "patchify_video: latent 实际 {} 字节，期望 {expected} 字节",
            latent.len()
        )));
    }
    if rows.len() != expected {
        return Err(Error::shape(format!(
            "patchify_video: rows 实际 {} 字节，期望 {expected} 字节",
            rows.len()
        )));
    }
    expect_aligned16("latent", latent.as_ptr())?;
    expect_aligned16("rows", rows.as_ptr())?;
    same_device(&[*latent, *rows])?;
    if ranges_overlap(latent.as_ptr(), latent.len(), rows.as_ptr(), rows.len()) {
        return Err(Error::shape("patchify_video: latent 与 rows 重叠"));
    }

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtStatus;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = abi::H3rtPatchifyVideoDesc {
            latent: latent.as_ptr(),
            rows: rows.as_mut_ptr(),
            channels: channels as i32,
            frames: frames as i32,
            height: height as i32,
            width: width as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_patchify_video_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "patchify_video"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (latent, rows, channels, frames, height, width, stream);
        Err(backend_missing("patchify_video"))
    }
}

/// 2×2 patch token 行 → 视频 latent。
///
/// 形状/布局：`rows` 为 `[frames, height/2, width/2, channels·4]` FP16；
/// `latent` 为 `[channels, frames, height, width]` FP16。约束同
/// [`patchify_video`]。
pub fn unpatchify_video(
    rows: &DeviceSlice,
    latent: &DeviceSlice,
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    stream: OnecatStream,
) -> Result<()> {
    let expected = video_bytes("unpatchify_video", channels, frames, height, width)?;
    if rows.len() != expected {
        return Err(Error::shape(format!(
            "unpatchify_video: rows 实际 {} 字节，期望 {expected} 字节",
            rows.len()
        )));
    }
    if latent.len() != expected {
        return Err(Error::shape(format!(
            "unpatchify_video: latent 实际 {} 字节，期望 {expected} 字节",
            latent.len()
        )));
    }
    expect_aligned16("rows", rows.as_ptr())?;
    expect_aligned16("latent", latent.as_ptr())?;
    same_device(&[*rows, *latent])?;
    if ranges_overlap(rows.as_ptr(), rows.len(), latent.as_ptr(), latent.len()) {
        return Err(Error::shape("unpatchify_video: rows 与 latent 重叠"));
    }

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtStatus;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = abi::H3rtUnpatchifyVideoDesc {
            rows: rows.as_ptr(),
            latent: latent.as_mut_ptr(),
            channels: channels as i32,
            frames: frames as i32,
            height: height as i32,
            width: width as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_unpatchify_video_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "unpatchify_video"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (rows, latent, channels, frames, height, width, stream);
        Err(backend_missing("unpatchify_video"))
    }
}

/// 融合「unpatchify + 速度取负 + Euler」。
///
/// `latent[i] += (sigma_next − sigma)·(−unpatchify(velocity)[i])`，其中
/// `velocity` 为 `[frames, height/2, width/2, channels·4]` FP16（终层投影
/// 写出的未取负原始行），`latent` 为 `[channels, frames, height, width]`
/// FP16 原地更新。与「unpatchify + 取负 + euler_update」三步共用同一
/// 解包后 FP16 舍入边界。
/// 错误条件：同 [`patchify_video`]，另 `latent` 与 `velocity` 重叠即报错。
pub fn vel_sign_euler_video(
    latent: &DeviceSlice,
    velocity: &DeviceSlice,
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    sigma: f32,
    sigma_next: f32,
    stream: OnecatStream,
) -> Result<()> {
    let expected = video_bytes("vel_sign_euler_video", channels, frames, height, width)?;
    if latent.len() != expected {
        return Err(Error::shape(format!(
            "vel_sign_euler_video: latent 实际 {} 字节，期望 {expected} 字节",
            latent.len()
        )));
    }
    if velocity.len() != expected {
        return Err(Error::shape(format!(
            "vel_sign_euler_video: velocity 实际 {} 字节，期望 {expected} 字节",
            velocity.len()
        )));
    }
    expect_aligned16("latent", latent.as_ptr())?;
    expect_aligned16("velocity", velocity.as_ptr())?;
    same_device(&[*latent, *velocity])?;
    if ranges_overlap(
        latent.as_ptr(),
        latent.len(),
        velocity.as_ptr(),
        velocity.len(),
    ) {
        return Err(Error::shape(
            "vel_sign_euler_video: latent 与 velocity 重叠",
        ));
    }

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtStatus;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = abi::H3rtVelSignEulerVideoDesc {
            latent_inout: latent.as_mut_ptr(),
            velocity: velocity.as_ptr(),
            channels: channels as i32,
            frames: frames as i32,
            height: height as i32,
            width: width as i32,
            sigma,
            sigma_next,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_vel_sign_euler_video_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "vel_sign_euler_video"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            latent, velocity, channels, frames, height, width, sigma, sigma_next, stream,
        );
        Err(backend_missing("vel_sign_euler_video"))
    }
}

/// 平铺 Euler 更新主机高精度参考（f64 入出，仅参考/测试用）。
///
/// 语义：$\mathrm{out}[i] = \mathrm{latent}[i] + (\sigma_{\text{next}}-\sigma)\,
/// \mathrm{velocity}[i]$。错误条件：两输入长度不等（panic，参考函数误用）。
pub fn euler_update_reference(
    latent: &[f64],
    velocity: &[f64],
    sigma: f64,
    sigma_next: f64,
) -> Vec<f64> {
    assert_eq!(
        latent.len(),
        velocity.len(),
        "euler_update_reference: latent 与 velocity 长度不符"
    );
    let delta = sigma_next - sigma;
    latent
        .iter()
        .zip(velocity.iter())
        .map(|(x, v)| x + delta * v)
        .collect()
}

/// 视频 patchify 主机高精度参考（f64 入出，仅参考/测试用）。
///
/// 形状/布局：`latent` 为 `[channels, frames, height, width]`，输出为
/// `[frames, height/2, width/2, channels·4]`；行序与 `dit/patch.rs` 的
/// `pack_video` 完全一致。错误条件：高/宽非偶数、长度不符（panic）。
pub fn patchify_video_reference(
    latent: &[f64],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f64> {
    assert!(
        height % 2 == 0 && width % 2 == 0,
        "patchify_video_reference: height/width 必须为偶数"
    );
    assert_eq!(
        latent.len(),
        channels * frames * height * width,
        "patchify_video_reference: latent 长度不符"
    );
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

/// 视频 unpatchify 主机高精度参考（f64 入出，仅参考/测试用）。
///
/// 形状/布局：`rows` 为 `[frames, height/2, width/2, channels·4]`，输出为
/// `[channels, frames, height, width]`；为 `patchify_video_reference` 的逆。
/// 错误条件：高/宽非偶数、长度不符（panic）。
pub fn unpatchify_video_reference(
    rows: &[f64],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f64> {
    assert!(
        height % 2 == 0 && width % 2 == 0,
        "unpatchify_video_reference: height/width 必须为偶数"
    );
    assert_eq!(
        rows.len(),
        channels * frames * height * width,
        "unpatchify_video_reference: rows 长度不符"
    );
    let mut latent = vec![0.0f64; rows.len()];
    let mut index = 0usize;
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

/// 融合「unpatchify + 取负 + Euler」主机高精度参考（f64 入出）。
///
/// 语义：$\mathrm{out}[i] = \mathrm{latent}[i] +
/// (\sigma_{\text{next}}-\sigma)(-\mathrm{unpatchify}(\mathrm{velocity\_rows})[i])$。
/// 与「`unpatchify_video_reference` → 取负 → `euler_update_reference`」在
/// f64 下逐位等价。错误条件：高/宽非偶数、长度不符（panic）。
pub fn vel_sign_euler_reference(
    latent: &[f64],
    velocity_rows: &[f64],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    sigma: f64,
    sigma_next: f64,
) -> Vec<f64> {
    assert_eq!(
        latent.len(),
        velocity_rows.len(),
        "vel_sign_euler_reference: latent 与 velocity_rows 长度不符"
    );
    let unpacked = unpatchify_video_reference(velocity_rows, channels, frames, height, width);
    let neg_velocity: Vec<f64> = unpacked.iter().map(|v| -v).collect();
    euler_update_reference(latent, &neg_velocity, sigma, sigma_next)
}

#[cfg(feature = "sm70")]
mod abi {
    //! 本地 ABI（设计决策 D7）：新增描述符的 repr(C) 定义与 extern
    //! 声明。字段序与 `native/include/h3rt.h` 严格同步；平铺
    //! `h3rt_euler_update_fp16` 已在 `src/runtime/ffi.rs` 声明，此处不重复。

    use crate::runtime::ffi::bindings::H3rtStatus;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtPatchifyVideoDesc {
        pub latent: *const c_void,
        pub rows: *mut c_void,
        pub channels: i32,
        pub frames: i32,
        pub height: i32,
        pub width: i32,
        pub stream: *mut c_void,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtUnpatchifyVideoDesc {
        pub rows: *const c_void,
        pub latent: *mut c_void,
        pub channels: i32,
        pub frames: i32,
        pub height: i32,
        pub width: i32,
        pub stream: *mut c_void,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtVelSignEulerVideoDesc {
        pub latent_inout: *mut c_void,
        pub velocity: *const c_void,
        pub channels: i32,
        pub frames: i32,
        pub height: i32,
        pub width: i32,
        pub sigma: f32,
        pub sigma_next: f32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_patchify_video_fp16(desc: *const H3rtPatchifyVideoDesc) -> H3rtStatus;
        pub fn h3rt_unpatchify_video_fp16(desc: *const H3rtUnpatchifyVideoDesc) -> H3rtStatus;
        pub fn h3rt_vel_sign_euler_video_fp16(desc: *const H3rtVelSignEulerVideoDesc)
        -> H3rtStatus;
    }

    #[cfg(test)]
    mod tests {
        //! 偏移固定值（clang 对 h3rt.h 求 offsetof，见 tests/abi.rs 的说明）；
        //! 只读布局、不引用 extern 符号。
        use super::*;

        #[test]
        #[cfg(target_pointer_width = "64")]
        fn patchify_unpatchify_velsign_layout() {
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, latent), 0);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, rows), 8);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, channels), 16);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, frames), 20);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, height), 24);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, width), 28);
            assert_eq!(std::mem::offset_of!(H3rtPatchifyVideoDesc, stream), 32);
            assert_eq!(std::mem::size_of::<H3rtPatchifyVideoDesc>(), 40);

            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, rows), 0);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, latent), 8);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, channels), 16);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, frames), 20);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, height), 24);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, width), 28);
            assert_eq!(std::mem::offset_of!(H3rtUnpatchifyVideoDesc, stream), 32);
            assert_eq!(std::mem::size_of::<H3rtUnpatchifyVideoDesc>(), 40);

            assert_eq!(
                std::mem::offset_of!(H3rtVelSignEulerVideoDesc, latent_inout),
                0
            );
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, velocity), 8);
            assert_eq!(
                std::mem::offset_of!(H3rtVelSignEulerVideoDesc, channels),
                16
            );
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, frames), 20);
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, height), 24);
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, width), 28);
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, sigma), 32);
            assert_eq!(
                std::mem::offset_of!(H3rtVelSignEulerVideoDesc, sigma_next),
                36
            );
            assert_eq!(std::mem::offset_of!(H3rtVelSignEulerVideoDesc, stream), 40);
            assert_eq!(std::mem::size_of::<H3rtVelSignEulerVideoDesc>(), 48);
        }
    }
}
