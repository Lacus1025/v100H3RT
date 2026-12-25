//! VAE 设备会话与 30 个媒体内核的一对一安全封装（仅 `sm70`）。
//!
//! 所有权：`VaeDevice` 独占一个 `RankContext` 会话（含 compute/copy/comm
//! 三条流）；`DevTensor` 独占一段会话显存（`DeviceBuf` + 16 字节对齐偏移）。
//! 所有内核都提交到 `compute_stream`；H2D/D2H 走 `copy_stream` 并由事件与
//! 计算流排序。临时张量在函数结束前必须 `sync_compute`，否则显存回收会与
//! 在途内核竞争（各网络执行函数在返回前同步一次）。

use std::ffi::c_void;

use crate::error::{Error, Result};
use crate::runtime::device::RankContext;
use crate::runtime::events::Fence;
use crate::runtime::ffi::bindings::{OnecatSession, OnecatStatus, OnecatStream};
use crate::runtime::ffi::{c, status_error};
use crate::runtime::memory::{DeviceBuf, DeviceSlice, copy_d2h, copy_h2d};
use crate::vae::abi::{self, *};

/// 16 字节对齐的设备张量（独占）。
///
/// 形状/布局：连续 `len` 字节，起始地址 16 字节对齐（底层多申请 16 字节
/// 以容纳对齐偏移）。单位：字节。
/// 所有权：独占底层 `DeviceBuf`；Drop 时归还会话显存（调用方保证在途工作
/// 已同步）。
pub struct DevTensor {
    raw: DeviceBuf,
    offset: usize,
    len: usize,
}

impl DevTensor {
    /// 只读设备指针。
    pub fn ptr(&self) -> *const c_void {
        (self.raw.as_ptr() as usize + self.offset) as *const c_void
    }

    /// 可写设备指针。
    pub fn mut_ptr(&self) -> *mut c_void {
        (self.raw.as_ptr() as usize + self.offset) as *mut c_void
    }

    /// 字节长度（不含对齐填充）。
    pub fn len(&self) -> usize {
        self.len
    }

    /// 是否为空（构造时拒绝 0 字节，恒为 false）。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 非拥有视图（供 `runtime::memory` 拷贝函数使用）。
    pub fn view(&self) -> DeviceSlice {
        DeviceSlice::from_raw(self.ptr(), self.len, self.raw.session())
    }
}

fn check_onecat(status: OnecatStatus, op: &str) -> Result<()> {
    if status.is_ok() {
        Ok(())
    } else {
        Err(status_error(status, op))
    }
}

/// VAE 设备会话（独立于 DiT 的 TP4 worker 线程）。
///
/// 单位：`device_id` 为 `CUDA_VISIBLE_DEVICES` 可见集合内的序号。
/// 错误条件：会话创建/线程绑定失败（显存/设备错误带上下文）。
pub struct VaeDevice {
    ctx: RankContext,
}

impl VaeDevice {
    /// 在 `device_id` 上创建会话并绑定当前线程（driver 线程）。
    pub fn new(device_id: i32) -> Result<Self> {
        Ok(Self {
            ctx: RankContext::new(0, device_id)?,
        })
    }

    /// 所属会话。
    pub fn session(&self) -> OnecatSession {
        self.ctx.session()
    }

    /// 计算流（全部媒体内核提交到这里）。
    pub fn compute(&self) -> OnecatStream {
        self.ctx.compute_stream()
    }

    /// 拷贝流（H2D/D2H）。
    pub fn copy(&self) -> OnecatStream {
        self.ctx.copy_stream()
    }

    /// 等待计算流上已提交工作完成。
    pub fn sync_compute(&self) -> Result<()> {
        let status = unsafe { c::onecat_stream_sync(self.compute()) };
        check_onecat(status, "VAE 计算流同步")
    }

    fn sync_copy(&self) -> Result<()> {
        let status = unsafe { c::onecat_stream_sync(self.copy()) };
        check_onecat(status, "VAE 拷贝流同步")
    }

    /// 分配 `bytes` 字节显存（16 字节对齐子视图）。
    ///
    /// 错误条件：`bytes` 为 0；分配失败（错误带本次申请量）。
    pub fn alloc(&self, name: &str, bytes: usize) -> Result<DevTensor> {
        if bytes == 0 {
            return Err(Error::shape(format!("{name}: 申请 0 字节显存")));
        }
        if bytes.checked_add(16).is_none() {
            return Err(Error::shape(format!("{name}: 显存申请字节数溢出")));
        }
        let raw = DeviceBuf::alloc(self.session(), bytes + 16).map_err(|error| {
            Error::device(format!("{name}: 申请 {bytes} 字节失败：{}", error.detail()))
        })?;
        let misalign = (raw.as_ptr() as usize) % 16;
        let offset = if misalign == 0 { 0 } else { 16 - misalign };
        Ok(DevTensor {
            raw,
            offset,
            len: bytes,
        })
    }

    /// 上传原始字节（经拷贝流，完成后返回）。
    pub fn upload_bytes(&self, name: &str, bytes: &[u8]) -> Result<DevTensor> {
        let tensor = self.alloc(name, bytes.len())?;
        let view = tensor.view();
        copy_h2d(&view, bytes, self.copy())?;
        self.sync_copy()?;
        Ok(tensor)
    }

    /// 上传 FP32 参数/偏置数组（原样按小端字节拷贝，不做精度转换）。
    pub fn upload_f32(&self, name: &str, values: &[f32]) -> Result<DevTensor> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.upload_bytes(name, &bytes)
    }

    /// 受检 f32 → FP16 转换后上传（非有限或 |x| > 65504 拒绝）。
    pub fn upload_f16(&self, name: &str, values: &[f32]) -> Result<DevTensor> {
        let bytes = abi::f32_slice_to_f16_bytes_checked(name, values)?;
        self.upload_bytes(name, &bytes)
    }

    /// 把受检 f32→FP16 转换后的数据写入已有张量的前缀（复用缓冲）。
    ///
    /// 错误条件：转换后字节数超过张量容量；拷贝失败。
    pub fn upload_into_f16(&self, name: &str, tensor: &DevTensor, values: &[f32]) -> Result<()> {
        let bytes = abi::f32_slice_to_f16_bytes_checked(name, values)?;
        if bytes.len() > tensor.len() {
            return Err(Error::shape(format!(
                "{name}: 上传 {} 字节超过缓冲容量 {} 字节",
                bytes.len(),
                tensor.len()
            )));
        }
        let view = DeviceSlice::from_raw(tensor.ptr(), bytes.len(), self.session());
        copy_h2d(&view, &bytes, self.copy())?;
        self.sync_copy()
    }

    /// 上传 `i32` 计划数组（tile 起点/重叠等）。
    pub fn upload_i32(&self, name: &str, values: &[i32]) -> Result<DevTensor> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.upload_bytes(name, &bytes)
    }

    /// 下载 FP16 张量并在主机侧转回 f32（仅格式转换，不做数值计算）。
    pub fn download_f16(&self, name: &str, tensor: &DevTensor) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; tensor.len()];
        let view = tensor.view();
        let fence = Fence::new(self.session())?;
        fence.record(self.compute())?;
        fence.wait(self.copy())?;
        copy_d2h(&mut bytes, &view, self.copy())?;
        self.sync_copy()?;
        abi::f16_bytes_to_f32(name, &bytes)
    }

    /// 下载 FP16 张量的一段字节区间（`[byte_offset, byte_offset + bytes)`）
    /// 并在主机侧转回 f32（仅格式转换，不做数值计算）。
    ///
    /// 错误条件：区间越界或字节数为奇数。
    pub fn download_f16_region(
        &self,
        name: &str,
        tensor: &DevTensor,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<Vec<f32>> {
        if byte_offset + bytes > tensor.len() || bytes == 0 {
            return Err(Error::shape(format!(
                "{name}: 回读区间 {byte_offset}+{bytes} 超出张量 {} 字节",
                tensor.len()
            )));
        }
        let mut host = vec![0u8; bytes];
        let view = DeviceSlice::from_raw(
            (tensor.ptr() as usize + byte_offset) as *const c_void,
            bytes,
            tensor.view().session(),
        );
        let fence = Fence::new(self.session())?;
        fence.record(self.compute())?;
        fence.wait(self.copy())?;
        copy_d2h(&mut host, &view, self.copy())?;
        self.sync_copy()?;
        abi::f16_bytes_to_f32(name, &host)
    }

    /// 设备内清零（`compute` 流上 `memset`，字节值 0）。
    pub fn zero(&self, name: &str, tensor: &DevTensor) -> Result<()> {
        let status =
            unsafe { c::onecat_memset_async(tensor.mut_ptr(), 0, tensor.len(), self.compute()) };
        check_onecat(status, &format!("{name}: 设备清零"))
    }

    /// 设备内区间拷贝（`compute` 流；`dst` 与 `src` 不得重叠）。
    pub fn copy_d2d(
        &self,
        name: &str,
        dst: &DevTensor,
        dst_offset: usize,
        src: &DevTensor,
        src_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if dst_offset + bytes > dst.len() || src_offset + bytes > src.len() {
            return Err(Error::shape(format!(
                "{name}: 设备拷贝越界（dst {dst_offset}+{bytes} / {}，src {src_offset}+{bytes} / {}）",
                dst.len(),
                src.len()
            )));
        }
        let status = unsafe {
            c::onecat_memcpy_d2d_async(
                (dst.mut_ptr() as usize + dst_offset) as *mut c_void,
                (src.ptr() as usize + src_offset) as *const c_void,
                bytes,
                self.compute(),
            )
        };
        check_onecat(status, name)
    }

    fn finish(&self, status: i32, op: &str) -> Result<()> {
        if status == abi::H3RT_OK {
            Ok(())
        } else {
            Err(abi::status_error(status, op))
        }
    }

    // -----------------------------------------------------------------------
    // 30 个内核的安全封装（形状/单位见 abi.rs 各描述符与 .cu 头注释；
    // 设备端还会再次做防御性校验，失败映射为 H3RT 状态错误）。
    // -----------------------------------------------------------------------

    /// 因果 3D 卷积（`media_conv.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_causal(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: Option<&DevTensor>,
        out: &DevTensor,
        t: usize,
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        taps: usize,
        time_stride: usize,
        spatial_stride: usize,
    ) -> Result<()> {
        let desc = H3rtMediaConv3dCausalDesc {
            x: x.ptr(),
            weight: weight.ptr(),
            bias: bias.map_or(std::ptr::null(), |b| b.ptr() as *const f32),
            out: out.mut_ptr(),
            t: t as i32,
            h: h as i32,
            w: w as i32,
            cin: cin as i32,
            cout: cout as i32,
            taps: taps as i32,
            time_stride: time_stride as i32,
            spatial_stride: spatial_stride as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_conv3d_causal_fp16(&desc) };
        self.finish(status, "conv3d_causal")
    }

    /// 1D 零 pad 卷积（`media_conv.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: Option<&DevTensor>,
        out: &DevTensor,
        length: usize,
        cin: usize,
        cout: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        padding: usize,
    ) -> Result<()> {
        let desc = H3rtMediaConv1dDesc {
            x: x.ptr(),
            weight: weight.ptr(),
            bias: bias.map_or(std::ptr::null(), |b| b.ptr() as *const f32),
            out: out.mut_ptr(),
            length: length as i32,
            cin: cin as i32,
            cout: cout as i32,
            kernel: kernel as i32,
            dilation: dilation as i32,
            stride: stride as i32,
            padding: padding as i32,
            has_bias: i32::from(bias.is_some()),
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_conv1d_fp16(&desc) };
        self.finish(status, "conv1d")
    }

    /// 1D 转置卷积（`media_conv.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_transpose(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: &DevTensor,
        out: &DevTensor,
        length: usize,
        cin: usize,
        cout: usize,
        kernel: usize,
        rate: usize,
        padding: usize,
    ) -> Result<()> {
        let desc = H3rtMediaConv1dTransposeDesc {
            x: x.ptr(),
            weight: weight.ptr(),
            bias: bias.ptr() as *const f32,
            out: out.mut_ptr(),
            length: length as i32,
            cin: cin as i32,
            cout: cout as i32,
            kernel: kernel as i32,
            rate: rate as i32,
            padding: padding as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_conv1d_transpose_fp16(&desc) };
        self.finish(status, "conv1d_transpose")
    }

    /// 行主序线性层（`media_conv.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: Option<&DevTensor>,
        out: &DevTensor,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        let desc = H3rtMediaLinearDesc {
            x: x.ptr(),
            weight: weight.ptr(),
            bias: bias.map_or(std::ptr::null(), |b| b.ptr() as *const f32),
            out: out.mut_ptr(),
            rows: rows as i32,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
            has_bias: i32::from(bias.is_some()),
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_linear_fp16(&desc) };
        self.finish(status, "linear")
    }

    /// GroupNorm + SiLU（`media_norm.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: &DevTensor,
        out: &DevTensor,
        t: usize,
        h: usize,
        w: usize,
        channels: usize,
        groups: usize,
        epsilon: f32,
    ) -> Result<()> {
        let desc = H3rtMediaGroupNormSiluDesc {
            x: x.ptr(),
            weight: weight.ptr() as *const f32,
            bias: bias.ptr() as *const f32,
            out: out.mut_ptr(),
            t: t as i32,
            h: h as i32,
            w: w as i32,
            channels: channels as i32,
            groups: groups as i32,
            epsilon,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_group_norm_silu_fp16(&desc) };
        self.finish(status, "group_norm_silu")
    }

    /// RMSNorm（`media_norm.cu`）。
    pub fn rms_norm(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        out: &DevTensor,
        rows: usize,
        dim: usize,
        epsilon: f32,
    ) -> Result<()> {
        let desc = H3rtMediaRmsNormDesc {
            x: x.ptr(),
            weight: weight.ptr() as *const f32,
            out: out.mut_ptr(),
            rows: rows as i32,
            dim: dim as i32,
            epsilon,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_rms_norm_fp16(&desc) };
        self.finish(status, "rms_norm")
    }

    /// LayerNorm（`media_norm.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        x: &DevTensor,
        weight: &DevTensor,
        bias: &DevTensor,
        out: &DevTensor,
        rows: usize,
        dim: usize,
        epsilon: f32,
    ) -> Result<()> {
        let desc = H3rtMediaLayerNormDesc {
            x: x.ptr(),
            weight: weight.ptr() as *const f32,
            bias: bias.ptr() as *const f32,
            out: out.mut_ptr(),
            rows: rows as i32,
            dim: dim as i32,
            epsilon,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_layer_norm_fp16(&desc) };
        self.finish(status, "layer_norm")
    }

    /// SiLU（`media_act.cu`）。
    pub fn silu(&self, x: &DevTensor, out: &DevTensor, n: usize) -> Result<()> {
        let desc = H3rtMediaSiluDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            n: n as i64,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_silu_fp16(&desc) };
        self.finish(status, "silu")
    }

    /// SwiGLU（`media_act.cu`）。
    pub fn swiglu(&self, x: &DevTensor, out: &DevTensor, rows: usize, ffn: usize) -> Result<()> {
        let desc = H3rtMediaSwigluDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            rows: rows as i32,
            ffn: ffn as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_swiglu_fp16(&desc) };
        self.finish(status, "swiglu")
    }

    /// 编码器 snake（`media_act.cu`）。
    pub fn snake_encoder(
        &self,
        x: &DevTensor,
        alpha: &DevTensor,
        out: &DevTensor,
        length: usize,
        channels: usize,
    ) -> Result<()> {
        let desc = H3rtMediaSnakeEncoderDesc {
            x: x.ptr(),
            alpha: alpha.ptr() as *const f32,
            out: out.mut_ptr(),
            length: length as i32,
            channels: channels as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_snake_encoder_fp16(&desc) };
        self.finish(status, "snake_encoder")
    }

    /// 解码器 SnakeBeta（12-tap 抗混叠重采样，`media_act.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn snake_decoder(
        &self,
        x: &DevTensor,
        alpha_raw: &DevTensor,
        beta_raw: &DevTensor,
        upsample_filter: &DevTensor,
        downsample_filter: &DevTensor,
        out: &DevTensor,
        length: usize,
        channels: usize,
    ) -> Result<()> {
        let desc = H3rtMediaSnakeDecoderDesc {
            x: x.ptr(),
            alpha_raw: alpha_raw.ptr() as *const f32,
            beta_raw: beta_raw.ptr() as *const f32,
            upsample_filter: upsample_filter.ptr() as *const f32,
            downsample_filter: downsample_filter.ptr() as *const f32,
            out: out.mut_ptr(),
            length: length as i32,
            channels: channels as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_snake_decoder_fp16(&desc) };
        self.finish(status, "snake_decoder")
    }

    /// GeGLU（`media_act.cu`）。
    pub fn geglu(
        &self,
        gate: &DevTensor,
        value: &DevTensor,
        out: &DevTensor,
        n: usize,
    ) -> Result<()> {
        let desc = H3rtMediaGegluDesc {
            gate: gate.ptr(),
            value: value.ptr(),
            out: out.mut_ptr(),
            n: n as i64,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_geglu_fp16(&desc) };
        self.finish(status, "geglu")
    }

    /// 后验分布参数拆分（`media_act.cu`）。
    pub fn posterior_split(
        &self,
        moments: &DevTensor,
        mean: &DevTensor,
        std: &DevTensor,
        plane: usize,
        c: usize,
        dist: usize,
    ) -> Result<()> {
        let desc = H3rtMediaPosteriorSplitDesc {
            moments: moments.ptr(),
            mean: mean.mut_ptr(),
            std: std.mut_ptr(),
            plane: plane as i32,
            c: c as i32,
            dist: dist as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_posterior_split_fp16(&desc) };
        self.finish(status, "posterior_split")
    }

    /// 按通道缩放（`media_act.cu`）。`forward=true`: (x−μ)/σ；否则 x·σ+μ。
    #[allow(clippy::too_many_arguments)]
    pub fn channel_scale(
        &self,
        x: &DevTensor,
        mean: &DevTensor,
        std: &DevTensor,
        out: &DevTensor,
        n: usize,
        c: usize,
        plane: usize,
        forward: bool,
    ) -> Result<()> {
        let desc = H3rtMediaChannelScaleDesc {
            x: x.ptr(),
            mean: mean.ptr() as *const f32,
            std: std.ptr() as *const f32,
            out: out.mut_ptr(),
            n: n as i64,
            c: c as i32,
            plane: plane as i64,
            forward: i32::from(forward),
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_channel_scale_fp16(&desc) };
        self.finish(status, "channel_scale")
    }

    /// 逐元素加（`media_act.cu`）。
    pub fn add(&self, a: &DevTensor, b: &DevTensor, out: &DevTensor, n: usize) -> Result<()> {
        let desc = H3rtMediaAddDesc {
            a: a.ptr(),
            b: b.ptr(),
            out: out.mut_ptr(),
            n: n as i64,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_add_fp16(&desc) };
        self.finish(status, "add")
    }

    /// 逐元素线性组合 out = α·a + β·b（`media_act.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn axpby(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        out: &DevTensor,
        alpha: f32,
        beta: f32,
        n: usize,
    ) -> Result<()> {
        let desc = H3rtMediaAxpbyDesc {
            a: a.ptr(),
            b: b.ptr(),
            out: out.mut_ptr(),
            alpha,
            beta,
            n: n as i64,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_axpby_fp16(&desc) };
        self.finish(status, "axpby")
    }

    /// 单卡门控残差 x += delta·scale[d]。x 和 delta 为 [rows,dim] FP16，scale 为 [dim] FP32。
    /// 缓冲归调用方所有；形状不匹配或入队失败报错。
    pub fn gated_add(
        &self,
        x: &DevTensor,
        delta: &DevTensor,
        scale: &DevTensor,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        self.reduce_gated_add(x, &[delta], None, scale, rows, dim)
    }

    /// 根卡融合 1/4 卡 [rows,dim] FP16 SUM、偏置 [dim] 和门控残差（`media_act.cu`）。
    pub(crate) fn reduce_gated_add(
        &self,
        x: &DevTensor,
        deltas: &[&DevTensor],
        bias: Option<&DevTensor>,
        scale: &DevTensor,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if !matches!(deltas.len(), 1 | 4)
            || deltas.iter().any(|d| d.len() != x.len())
            || rows > i32::MAX as usize
            || dim > i32::MAX as usize
            || rows.checked_mul(dim).and_then(|x| x.checked_mul(2)) != Some(x.len())
            || bias.is_some_and(|b| b.len() != dim * 2)
            || scale.len() != dim * 4
        {
            return Err(Error::shape("VAE 残差形状不符"));
        }
        let desc = H3rtMediaGatedAddDesc {
            peers: std::array::from_fn(|i| deltas.get(i + 1).map_or(std::ptr::null(), |v| v.ptr())),
            bias: bias.map_or(std::ptr::null(), DevTensor::ptr),
            x: x.mut_ptr(),
            delta: deltas[0].ptr(),
            scale: scale.ptr() as *const f32,
            rows: rows as i32,
            dim: dim as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_gated_add_fp16(&desc) };
        self.finish(status, "gated_add")
    }

    /// 夹取（`media_act.cu`）。
    pub fn clamp(&self, x: &DevTensor, out: &DevTensor, n: usize, lo: f32, hi: f32) -> Result<()> {
        let desc = H3rtMediaClampDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            n: n as i64,
            lo,
            hi,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_clamp_fp16(&desc) };
        self.finish(status, "clamp")
    }

    /// Q/K 原地 RMSNorm + split-half 旋转（`media_attn.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        qkv: &DevTensor,
        angles: &DevTensor,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        pairs: usize,
        eps: f32,
    ) -> Result<()> {
        let desc = H3rtMediaQkNormRopeDesc {
            x: qkv.ptr(),
            angles: angles.ptr() as *const f32,
            tokens: tokens as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            pairs: pairs as i32,
            eps,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_qk_norm_rope_fp16(&desc) };
        self.finish(status, "qk_norm_rope")
    }

    /// 视频解码器双向注意力（`media_attn.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn vit_attention(
        &self,
        qkv: &DevTensor,
        out: &DevTensor,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let desc = H3rtMediaVitAttentionDesc {
            qkv: qkv.ptr(),
            out: out.mut_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            scale,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_vit_attention_fp16(&desc) };
        self.finish(status, "vit_attention")
    }

    /// 音频编码器因果注意力（`media_attn.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn causal_attention(
        &self,
        qkv: &DevTensor,
        out: &DevTensor,
        frames: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let desc = H3rtMediaCausalAttentionDesc {
            qkv: qkv.ptr(),
            out: out.mut_ptr(),
            frames: frames as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            scale,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_causal_attention_fp16(&desc) };
        self.finish(status, "causal_attention")
    }

    /// 跨头均值池化（`media_attn.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn pool_heads(
        &self,
        attn: &DevTensor,
        out: &DevTensor,
        frames: usize,
        heads: usize,
        head_dim: usize,
        latent: usize,
    ) -> Result<()> {
        let desc = H3rtMediaPoolHeadsDesc {
            attn: attn.ptr(),
            out: out.mut_ptr(),
            frames: frames as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            latent: latent as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_pool_heads_fp16(&desc) };
        self.finish(status, "pool_heads")
    }

    /// 单 tile latent 收集（`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn tile_gather(
        &self,
        latent: &DevTensor,
        out: &DevTensor,
        channels: usize,
        frames: usize,
        latent_h: usize,
        latent_w: usize,
        tile_h: usize,
        tile_w: usize,
        start_y: usize,
        start_x: usize,
        first: usize,
        count: usize,
    ) -> Result<()> {
        let desc = H3rtMediaTileGatherDesc {
            latent: latent.ptr(),
            out: out.mut_ptr(),
            channels: channels as i32,
            frames: frames as i32,
            latent_h: latent_h as i32,
            latent_w: latent_w as i32,
            tile_h: tile_h as i32,
            tile_w: tile_w as i32,
            start_y: start_y as i32,
            start_x: start_x as i32,
            first: first as i32,
            count: count as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_tile_gather_fp16(&desc) };
        self.finish(status, "tile_gather")
    }

    /// 反铺 + 空间重叠融合（`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    /// tile_h、tile_w 为 latent 单元；起点、重叠、height 和 width 为像素。
    pub fn unpatchify_blend(
        &self,
        projected: &DevTensor,
        out: &DevTensor,
        row_starts: &DevTensor,
        row_overlaps: Option<&DevTensor>,
        tiles_y: usize,
        col_starts: &DevTensor,
        col_overlaps: Option<&DevTensor>,
        tiles_x: usize,
        canvas_frames: usize,
        height: usize,
        width: usize,
        tile_h: usize,
        tile_w: usize,
        tile_tokens: usize,
        patch_frames: usize,
    ) -> Result<()> {
        let required = canvas_frames
            .checked_div(patch_frames)
            .and_then(|f| f.checked_mul(tile_h))
            .and_then(|v| v.checked_mul(tile_w))
            .ok_or_else(|| Error::shape("反铺 tile 维度非法或溢出"))?;
        if canvas_frames % patch_frames != 0 || required > tile_tokens {
            return Err(Error::shape(format!(
                "反铺需要 {required} 个 token，tile 只有 {tile_tokens} 个"
            )));
        }
        let desc = H3rtMediaUnpatchifyBlendDesc {
            projected: projected.ptr(),
            out: out.mut_ptr(),
            row_starts: row_starts.ptr() as *const i32,
            row_overlaps: row_overlaps.map_or(std::ptr::null(), |t| t.ptr() as *const i32),
            tiles_y: tiles_y as i32,
            col_starts: col_starts.ptr() as *const i32,
            col_overlaps: col_overlaps.map_or(std::ptr::null(), |t| t.ptr() as *const i32),
            tiles_x: tiles_x as i32,
            canvas_frames: canvas_frames as i32,
            height: height as i32,
            width: width as i32,
            tile_h: tile_h as i32,
            tile_w: tile_w as i32,
            tile_tokens: tile_tokens as i32,
            patch_frames: patch_frames as i32,
            blend4: i32::from(std::env::var_os("H3RT_VAE_BLEND4").is_some_and(|x| x == "1")),
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_unpatchify_blend_fp16(&desc) };
        self.finish(status, "unpatchify_blend")
    }

    /// canvas 段 → 输出平面（`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn temporal_emit(
        &self,
        canvas: &DevTensor,
        out: &DevTensor,
        pixel_mean: &DevTensor,
        pixel_std: &DevTensor,
        canvas_frames: usize,
        height: usize,
        width: usize,
        first: usize,
        count: usize,
        out_frames: usize,
        out_offset: usize,
        overlap: Option<&DevTensor>,
        blend: bool,
        overlap_frames: usize,
    ) -> Result<()> {
        let desc = H3rtMediaTemporalEmitDesc {
            canvas: canvas.ptr(),
            out: out.mut_ptr(),
            pixel_mean: pixel_mean.ptr() as *const f32,
            pixel_std: pixel_std.ptr() as *const f32,
            canvas_frames: canvas_frames as i32,
            height: height as i32,
            width: width as i32,
            first: first as i32,
            count: count as i32,
            out_frames: out_frames as i32,
            out_offset: out_offset as i32,
            overlap: overlap.map_or(std::ptr::null(), |t| t.ptr()),
            blend: i32::from(blend),
            overlap_frames: overlap_frames as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_temporal_emit_fp16(&desc) };
        self.finish(status, "temporal_emit")
    }

    /// 保存尾段 canvas 到重叠缓冲（`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn overlap_save(
        &self,
        canvas: &DevTensor,
        overlap: &DevTensor,
        canvas_frames: usize,
        height: usize,
        width: usize,
        tail_first: usize,
        tail_count: usize,
        overlap_frames: usize,
    ) -> Result<()> {
        let desc = H3rtMediaOverlapSaveDesc {
            canvas: canvas.ptr(),
            overlap: overlap.mut_ptr(),
            canvas_frames: canvas_frames as i32,
            height: height as i32,
            width: width as i32,
            tail_first: tail_first as i32,
            tail_count: tail_count as i32,
            overlap_frames: overlap_frames as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_overlap_save_fp16(&desc) };
        self.finish(status, "overlap_save")
    }

    /// 音频 latent 反归一化 + 逐声道行转置（`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn audio_denorm_transpose(
        &self,
        x: &DevTensor,
        out: &DevTensor,
        mean: &DevTensor,
        std: &DevTensor,
        channels: usize,
        sides: usize,
        frames: usize,
    ) -> Result<()> {
        let desc = H3rtMediaAudioDenormTransposeDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            mean: mean.ptr() as *const f32,
            std: std.ptr() as *const f32,
            channels: channels as i32,
            sides: sides as i32,
            frames: frames as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_audio_denorm_transpose_fp16(&desc) };
        self.finish(status, "audio_denorm_transpose")
    }

    /// 音频编码器输出行散布回 [C, sides, F]（可选归一化，`media_vae_io.cu`）。
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_scatter(
        &self,
        rows: &DevTensor,
        out: &DevTensor,
        mean: Option<&DevTensor>,
        std: Option<&DevTensor>,
        channels: usize,
        sides: usize,
        frames: usize,
        side: usize,
        normalize: bool,
    ) -> Result<()> {
        let desc = H3rtMediaEncoderScatterDesc {
            rows: rows.ptr(),
            out: out.mut_ptr(),
            mean: mean.map_or(std::ptr::null(), |t| t.ptr() as *const f32),
            std: std.map_or(std::ptr::null(), |t| t.ptr() as *const f32),
            channels: channels as i32,
            sides: sides as i32,
            frames: frames as i32,
            side: side as i32,
            normalize: i32::from(normalize),
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_encoder_scatter_fp16(&desc) };
        self.finish(status, "encoder_scatter")
    }

    /// [plane, C] → [C, plane] 转置（`media_vae_io.cu`）。
    pub fn transpose_plane_channel(
        &self,
        x: &DevTensor,
        out: &DevTensor,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let desc = H3rtMediaTransposePlaneChannelDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            rows: rows as i32,
            cols: cols as i32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_transpose_plane_channel_fp16(&desc) };
        self.finish(status, "transpose_plane_channel")
    }

    /// 视频编码器像素输入归一化（`media_vae_io.cu`）。
    pub fn pixel_norm(
        &self,
        x: &DevTensor,
        out: &DevTensor,
        n: usize,
        mean3: &DevTensor,
        std3: &DevTensor,
    ) -> Result<()> {
        let desc = H3rtMediaPixelNormDesc {
            x: x.ptr(),
            out: out.mut_ptr(),
            n: n as i64,
            mean3: mean3.ptr() as *const f32,
            std3: std3.ptr() as *const f32,
            stream: self.compute().0 as *mut c_void,
        };
        let status = unsafe { h3rt_media_pixel_norm_fp16(&desc) };
        self.finish(status, "pixel_norm")
    }
}
