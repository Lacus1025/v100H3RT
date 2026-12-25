//! 原生边界：1CatRT C ABI 与 H3 补充内核 C ABI。
//!
//! 分层约定：`bindings` 只放 repr(C) 数据；`c` 只放 extern 声明且仅在
//! `sm70` 特性下编译，默认构建不存在对任何 GPU 符号的引用。unsafe 只出现在
//! 调用 `c::*` 的极小包裹里（各 runtime/ops 模块），其余全部是安全封装。
//!
//! 指针与流的所有权（与 onecat-sys 一致）：
//! - `OnecatSession` 拥有 compute/copy/comm 三条内置流与全部 `vram_alloc`
//!   内存；事件也隶属于创建它的会话。
//! - 所有异步工作必须显式传 `OnecatStream`，不使用默认流；同一指针的并发
//!   访问必须用事件或通信端点排序。
//! - 释放顺序逆序：事件 -> 显存指针 -> 池 -> 自建流 -> 会话。
//!
//! ABI 核对（2026-12-23，v100 `~/1catrt/dev/pp2-1287944/src`，只读）：
//! - `bindings` 中 1CatRT 类型逐字段核对 `crates/onecat-sys/src/ffi.rs`；
//!   符号存在性核对 `build/cpp/lib1cat_sm70.so` 的 `nm -D`。
//! - H3 补充描述符（`H3rt*`）为本项目新增，内核未构建，尚未与实物核对。
//!
//! ABI 核对（2026-12-25，C 组通信与运行时，v100 只读 ssh）：
//! - NCCL 后端入口存在（`nm -D` 命中）：`onecat_comm_get_nccl_unique_id`
//!   （128 字节 uid，头文件无 session 参数）与 `onecat_comm_create`
//!   （world>1 且 uid 非空时走 NCCL 后端；`nccl_comm.cpp` 运行时
//!   `dlopen("libnccl.so.2")`，编译期不链接 libnccl）。
//! - 集合原语存在：`onecat_comm_all_gather`（首维 AllGather，每 rank
//!   `send_count` 元素）、`onecat_comm_send/recv`（点对点）、
//!   `onecat_comm_pair_exchange`（一跳双向交换）。**无裸 ReduceScatter
//!   符号**。
//! - 固定桶 CUDA Graph 缓存 API 存在（`runtime.h` + `graph_cache.cpp`，
//!   库内部完成 `cudaStreamBeginCapture(Relaxed)`/`EndCapture`/
//!   `InstantiateWithFlags`，`bucket_key` 为 u64，重复 key 覆盖实例）：
//!   `onecat_graph_cache_create/destroy`、`onecat_graph_begin_capture`、
//!   `onecat_graph_end_capture`、`onecat_graph_has`、`onecat_graph_launch`、
//!   `onecat_graph_count`。捕获必须用非默认流（库对 legacy default
//!   stream 直接报错）。
//! - P2P all_reduce 为**单次直传**：`nvlink_allreduce.cu` Kernel 4 注释
//!   “handles arbitrary tensor sizes (up to 100M+ elems) in ONE kernel
//!   launch”，内核内部走 `kStageSlotBytes = 16 MiB`（`nvlink_comm_common.cuh`）
//!   双缓冲分段循环；调用方无需分段。
//! - 新增 H3 内核 `h3rt_euler_update_fp16`：按任务约定平铺签名
//!   声明；实现位于本项目 `native/sm70/euler.cu`（本机未编译、未在 v100
//!   上运行核对）。`h3rt_patchify_video_fp16` / `h3rt_unpatchify_video_fp16`
//!   / `h3rt_vel_sign_euler_video_fp16`（`native/sm70/patchify.cu`、
//!   `euler.cu`）与 `h3rt_adaln_project_fp16`（`native/sm70/adaln_project.cu`）
//!   描述符/声明本地化在 `src/ops/latent.rs`、`src/ops/algotable.rs` 的 ABI
//!   模块，字段序与 `native/include/h3rt.h` 严格同步。
//!
//! 自包含化（2026-12-26）：`sm70` 路径不再链接服务器上的 `lib1cat_sm70.so`。
//! `native/onecat/{runtime,ops,comm,graph}.cu` 依据本文件 `bindings`/`c` 的
//! 类型布局与语义注释，在项目内重建了实际用到的最小 C ABI 实现（会话/流/
//! 事件/显存/锁页/拷贝、FP16 GEMM/RMSNorm/SwiGLU/add/变长 SDPA、Local P2P
//! 与运行期 dlopen NCCL 通信、固定桶 Graph 缓存），由 `native/CMakeLists.txt`
//! 与 `libh3rt_sm70.so` 一起编译。系统级依赖仅 CUDA Toolkit（cudart/cuBLAS）；
//! NCCL 运行期 dlopen、编译期不链接。`build.rs` 不再读取
//! `ONECAT_SM70_LIB_DIR`。该重建实现未在 v100 上编译/运行核对，属缺口。

/// 项目内使用的固定 rank 数（TP4，见 TP4 规则）。
pub const WORLD_SIZE: usize = 4;

/// 16 字节对齐（SDPA 四指针快路径与内核向量化要求）。
pub const ALIGN16: usize = 16;

/// FP16 每元素字节数。
pub const FP16_BYTES: usize = 2;

/// FP32 每元素字节数。
pub const FP32_BYTES: usize = 4;

/// i32 每元素字节数。
pub const I32_BYTES: usize = 4;

/// NCCL unique ID 字节数（2026-12-25 核对 `comm.h`：
/// `#define ONECAT_NCCL_ID_BYTES 128u`）。
pub const NCCL_ID_BYTES: usize = 128;

/// 把字节数向上取整到 16 字节对齐。
pub fn align16(bytes: usize) -> usize {
    bytes.div_ceil(ALIGN16) * ALIGN16
}

/// 判断两个地址区间 `[a, a+len_a)` 与 `[b, b+len_b)` 是否重叠。
pub fn ranges_overlap(
    a: *const std::ffi::c_void,
    len_a: usize,
    b: *const std::ffi::c_void,
    len_b: usize,
) -> bool {
    let (start_a, end_a) = (a as usize, a as usize + len_a);
    let (start_b, end_b) = (b as usize, b as usize + len_b);
    start_a < end_b && start_b < end_a
}

/// 校验实际字节数与期望一致，否则给出带上下文的形状错误。
pub fn expect_len(actual: usize, expected: usize, what: &str) -> crate::error::Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(crate::error::Error::shape(format!(
            "{what}: 实际 {actual} 字节，期望 {expected} 字节"
        )))
    }
}

/// 校验设备指针满足 16 字节对齐（SDPA 快路径前提）。
pub fn expect_aligned16(name: &str, ptr: *const std::ffi::c_void) -> crate::error::Result<()> {
    if (ptr as usize) & (ALIGN16 - 1) == 0 {
        Ok(())
    } else {
        Err(crate::error::Error::shape(format!(
            "{name}: 指针 {ptr:p} 不满足 16 字节对齐"
        )))
    }
}

/// 校验形状维度均为正，返回维度积乘每元素字节数（溢出或为零时报形状错误）。
pub fn check_dims(
    name: &str,
    dims: &[usize],
    bytes_per_elem: usize,
) -> crate::error::Result<usize> {
    if dims.is_empty() {
        return Err(crate::error::Error::shape(format!("{name}: 形状为空")));
    }
    let mut total: u128 = 1;
    for dim in dims {
        if *dim == 0 {
            return Err(crate::error::Error::shape(format!("{name}: 形状含 0 维")));
        }
        total = total
            .checked_mul(*dim as u128)
            .ok_or_else(|| crate::error::Error::shape(format!("{name}: 维度积溢出")))?;
    }
    let total = total
        .checked_mul(bytes_per_elem as u128)
        .ok_or_else(|| crate::error::Error::shape(format!("{name}: 字节数溢出")))?;
    usize::try_from(total).map_err(|_| crate::error::Error::shape(format!("{name}: 字节数溢出")))
}

/// 默认构建下调用 GPU 路径的统一错误（不是 CPU 回退，只是报告后端缺失）。
pub fn backend_missing(op: &str) -> crate::error::Error {
    crate::error::Error::other(format!(
        "{op}: 默认构建无 GPU 后端，请用 --features sm70 构建"
    ))
}

/// repr(C) 类型与句柄。
pub mod bindings {
    use std::ffi::c_void;

    /// 1CatRT 状态码。
    ///
    /// 与 `onecat-sys/src/ffi.rs` 的 `OnecatStatus` 逐值核对（2026-12-23）。
    #[repr(C)]
    #[allow(non_camel_case_types)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum OnecatStatus {
        ONECAT_OK = 0,
        ONECAT_ERR_INVALID_ARG = 1,
        ONECAT_ERR_CUDA = 2,
        ONECAT_ERR_OOM = 3,
        ONECAT_ERR_UNSUPPORTED = 4,
        ONECAT_ERR_COMM = 5,
        ONECAT_ERR_IO = 6,
        ONECAT_ERR_CHECKSUM = 7,
        ONECAT_ERR_ABORTED = 8,
        ONECAT_ERR_FALLBACK_FORBIDDEN = 9,
        ONECAT_ERR_INTERNAL = 10,
    }

    impl OnecatStatus {
        /// 是否为成功。
        pub fn is_ok(self) -> bool {
            self == OnecatStatus::ONECAT_OK
        }

        /// 静态说明文本（错误报告用）。
        pub fn static_detail(self) -> &'static str {
            match self {
                OnecatStatus::ONECAT_OK => "OK",
                OnecatStatus::ONECAT_ERR_INVALID_ARG => "参数非法",
                OnecatStatus::ONECAT_ERR_CUDA => "CUDA 错误",
                OnecatStatus::ONECAT_ERR_OOM => "显存不足",
                OnecatStatus::ONECAT_ERR_UNSUPPORTED => "不支持",
                OnecatStatus::ONECAT_ERR_COMM => "通信错误",
                OnecatStatus::ONECAT_ERR_IO => "I/O 错误",
                OnecatStatus::ONECAT_ERR_CHECKSUM => "校验和错误",
                OnecatStatus::ONECAT_ERR_ABORTED => "被中止",
                OnecatStatus::ONECAT_ERR_FALLBACK_FORBIDDEN => "禁止回退",
                OnecatStatus::ONECAT_ERR_INTERNAL => "内部错误",
            }
        }
    }

    /// 1CatRT 数据类型。
    ///
    /// 与 `OnecatDtype` 逐值核对；本项目只用 FP16/FP32/INT32，
    /// 完整枚举保留以便通信 dtype 参数直接透传。
    #[repr(C)]
    #[allow(non_camel_case_types)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum OnecatDtype {
        ONECAT_DTYPE_FP16 = 0,
        ONECAT_DTYPE_BF16 = 1,
        ONECAT_DTYPE_FP32 = 2,
        ONECAT_DTYPE_FP8_E4M3 = 3,
        ONECAT_DTYPE_FP8_E5M2 = 4,
        ONECAT_DTYPE_INT8 = 5,
        ONECAT_DTYPE_UINT8 = 6,
        ONECAT_DTYPE_INT32 = 7,
        ONECAT_DTYPE_INT64 = 8,
        ONECAT_DTYPE_NVFP4_E2M1 = 9,
        ONECAT_DTYPE_MXFP4_E2M1 = 10,
        ONECAT_DTYPE_INT4_AWQ = 11,
        ONECAT_DTYPE_INT4_GPTQ = 12,
        ONECAT_DTYPE_W8A16 = 13,
        ONECAT_DTYPE_GGUF_RAW = 14,
    }

    /// 不透明实现类型（与 onecat-sys 相同，禁止在 Rust 侧探入布局）。
    #[repr(C)]
    pub struct OnecatSessionImpl {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct OnecatStreamImpl {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct OnecatEventImpl {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct OnecatCommImpl {
        _private: [u8; 0],
    }

    /// 固定桶 CUDA Graph 缓存的不透明实现（2026-12-25 核对
    /// `types.h`：`typedef struct OnecatGraphCacheImpl* OnecatGraphCache`）。
    #[repr(C)]
    pub struct OnecatGraphCacheImpl {
        _private: [u8; 0],
    }

    /// 会话句柄。拥有 compute/copy/comm 流与显存分配；由 `RankContext` 独占。
    pub type OnecatSession = *mut OnecatSessionImpl;

    /// 事件句柄。隶属创建它的会话；由 `Fence` 独占。
    pub type OnecatEvent = *mut OnecatEventImpl;

    /// 通信端点句柄。由 `Group` 统一持有，禁止跨线程共享单个端点。
    pub type OnecatComm = *mut OnecatCommImpl;

    /// 固定桶 CUDA Graph 缓存句柄（`runtime.h`）。由 `graph::GraphCache`
    /// 独占；缓存内每个 `bucket_key`（u64）对应一个已实例化图。
    pub type OnecatGraphCache = *mut OnecatGraphCacheImpl;

    /// 不透明 CUDA 流句柄。
    ///
    /// 与 onecat-sys 的 `OnecatStream` 相同：repr(transparent) 包装
    /// `OnecatStreamImpl*`，防止误用裸指针。会话内置流由会话释放；
    /// 用 `onecat_stream_create` 自建的流必须先于会话销毁。
    #[repr(transparent)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
    pub struct OnecatStream(pub *mut OnecatStreamImpl);

    unsafe impl Send for OnecatStream {}
    unsafe impl Sync for OnecatStream {}

    impl OnecatStream {
        /// 空流句柄（仅用于构造，传给库函数会报错）。
        pub const fn null() -> Self {
            Self(std::ptr::null_mut())
        }

        /// 是否为空。
        pub const fn is_null(self) -> bool {
            self.0.is_null()
        }

        /// 取底层指针（仅用于 H3 内核 ABI，其 C 侧直接收 cudaStream_t）。
        #[cfg(feature = "sm70")]
        pub(crate) const fn as_raw(self) -> *mut c_void {
            self.0 as *mut c_void
        }
    }

    impl Default for OnecatStream {
        fn default() -> Self {
            Self::null()
        }
    }

    /// FP16 GEMM 描述符。
    ///
    /// 字段顺序与 `OnecatGemmFp16Desc` 逐一核对（2026-12-23）：
    /// `a, b, bias, c, m, n, k, alpha, beta, out_fp32, accumulate_fp32`。
    /// 行主序语义（核对 `fp16_cublas.cu`）：`C[M,N] = A[M,K]·B[N,K]ᵀ`，
    /// bias 在 GEMM 之后以独立 epilogue 按列广播相加；`k == 0` 时只做
    /// `c = beta·c + alpha·bias`（行并行 bias 归约后加一次即用它）。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct OnecatGemmFp16Desc {
        pub a: *const c_void,
        pub b: *const c_void,
        pub bias: *const c_void,
        pub c: *mut c_void,
        pub m: i32,
        pub n: i32,
        pub k: i32,
        pub alpha: f32,
        pub beta: f32,
        pub out_fp32: bool,
        pub accumulate_fp32: bool,
    }

    /// RMSNorm 描述符。
    ///
    /// 字段顺序与 `OnecatRmsNormDesc` 逐一核对（2026-12-23）。标准路径
    /// （`gemma_style == false`）语义（核对 `rmsnorm.cu`）：
    /// `y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/H + eps)·weight[d]`，统计量 FP32。
    /// 本项目只用 `input/weight/output/num_tokens/hidden_size/eps` 六个字段，
    /// 其余置空。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct OnecatRmsNormDesc {
        pub input: *const c_void,
        pub hidden_inout: *mut c_void,
        pub residual_inout: *mut c_void,
        pub gate_z: *const c_void,
        pub weight: *const c_void,
        pub output: *mut c_void,
        pub num_tokens: i32,
        pub num_heads: i32,
        pub hidden_size: i32,
        pub eps: f32,
        pub gemma_style: bool,
    }

    /// 变长 SDPA 描述符。
    ///
    /// 字段顺序与 `OnecatVisionSdpaDesc` 逐一核对（2026-12-23）。
    /// q/k/v/output 形状均为 `[total_tokens, num_heads, head_dim]` FP16；
    /// `cu_seqlens` 为设备端 i32 数组（`num_images + 1` 个边界，含首尾）；
    /// 四个数据指针均 16 字节对齐时走 D=128 快路径（核对 `vit_ops.cu`）。
    /// `softmax_scale <= 0` 时库默认 `1/√head_dim`。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct OnecatVisionSdpaDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub cu_seqlens: *const i32,
        pub output: *mut c_void,
        pub total_tokens: i32,
        pub num_images: i32,
        pub num_heads: i32,
        pub head_dim: i32,
        pub softmax_scale: f32,
    }

    /// H3 补充内核状态码。
    ///
    /// 数值与 1CatRT 状态码约定保持一致（内核由本项目 native/CMakeLists
    /// 构建，尚未构建，ABI 未与实物核对）。
    #[repr(C)]
    #[allow(non_camel_case_types)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum H3rtStatus {
        H3RT_OK = 0,
        H3RT_ERR_INVALID_ARG = 1,
        H3RT_ERR_CUDA = 2,
        H3RT_ERR_OOM = 3,
        H3RT_ERR_UNSUPPORTED = 4,
        H3RT_ERR_INTERNAL = 10,
    }

    /// 调制 RMSNorm（adaln）描述符，H3 补充内核。
    ///
    /// `y[t,d] = x_normed[t,d]·(1 + scale[t,d]) + shift[t,d]`，其中
    /// `x_normed = rmsnorm(x, weight, eps)`（FP32 统计）。scale/shift 由
    /// 每 token 的调制行 `rows[t]` 与块索引 `scale_chunk`/`shift_chunk`
    /// 从 `mod_table[row, chunk, :]` 取出。内核未构建，未与实物核对。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtAdalnModulatedRmsDesc {
        pub x: *const c_void,
        pub weight: *const c_void,
        pub mod_table: *const c_void,
        pub rows: *const i32,
        pub scale_chunk: i32,
        pub shift_chunk: i32,
        pub output: *mut c_void,
        pub tokens: i32,
        pub hidden: i32,
        pub eps: f32,
        pub stream: *mut c_void,
    }

    /// 门控残差描述符，H3 补充内核。
    ///
    /// `hidden[t,d] += delta[t,d]·gate[t,d]`，gate 行同 adaln 描述符；
    /// 乘加用 FP32。必须在组内 SUM 完成后调用。内核未构建，未与实物核对。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtAdalnGatedAddDesc {
        pub hidden_inout: *mut c_void,
        pub delta: *const c_void,
        pub mod_table: *const c_void,
        pub rows: *const i32,
        pub gate_chunk: i32,
        pub tokens: i32,
        pub hidden: i32,
        pub stream: *mut c_void,
    }

    /// QKV 拆分 + Q/K 按头 RMSNorm + 旋转描述符，H3 补充内核。
    ///
    /// 输入 `qkv [tokens, 3·heads·head_dim]` 按 token 切三段（段内行跨度
    /// 不同，不能只移动基址）；Q/K 每头做 RMSNorm（FP32 统计、`eps`）
    /// 后对前缀 `2·rope_half` 维按对 `(i, i+rope_half)`（`i < rope_half`）
    /// 旋转，角度 `angles[t, i]`（FP32，轴主序：3 坐标 × 频率数）；
    /// 尾维与 V 原样。内核未构建，未与实物核对。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtQkvSplitQkRopeDesc {
        pub qkv: *const c_void,
        pub q_norm: *const c_void,
        pub k_norm: *const c_void,
        pub angles: *const f32,
        pub q: *mut c_void,
        pub k: *mut c_void,
        pub v: *mut c_void,
        pub tokens: i32,
        pub heads: i32,
        pub head_dim: i32,
        pub rope_half: i32,
        pub eps: f32,
        pub stream: *mut c_void,
    }
}

/// C ABI 声明。仅在 sm70 特性下编译。
///
/// 1CatRT 部分与 `onecat-sys/src/ffi.rs` 的 extern 块签名逐一核对
/// （2026-12-23，v100 只读）；符号已用 `nm -D lib1cat_sm70.so` 确认存在。
/// H3 部分为本项目新增，内核未构建。
#[cfg(feature = "sm70")]
pub mod c {
    use super::bindings::*;
    use std::ffi::c_void;

    unsafe extern "C" {
        // --- 元信息 ---
        pub fn onecat_abi_version() -> u32;
        pub fn onecat_last_error() -> *const std::ffi::c_char;

        // --- runtime.h ---
        pub fn onecat_device_count(out_count: *mut i32) -> OnecatStatus;
        pub fn onecat_session_create(device_id: i32, out_sess: *mut OnecatSession) -> OnecatStatus;
        pub fn onecat_session_destroy(sess: OnecatSession);
        pub fn onecat_session_device_id(sess: OnecatSession) -> i32;
        pub fn onecat_session_compute_stream(sess: OnecatSession) -> OnecatStream;
        pub fn onecat_session_copy_stream(sess: OnecatSession) -> OnecatStream;
        pub fn onecat_session_comm_stream(sess: OnecatSession) -> OnecatStream;
        pub fn onecat_session_bind_thread(sess: OnecatSession) -> OnecatStatus;
        pub fn onecat_stream_create(
            sess: OnecatSession,
            high_priority: i32,
            out_stream: *mut OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_stream_destroy(stream: OnecatStream);
        pub fn onecat_stream_sync(stream: OnecatStream) -> OnecatStatus;
        pub fn onecat_event_create(
            sess: OnecatSession,
            enable_timing: bool,
            out_event: *mut OnecatEvent,
        ) -> OnecatStatus;
        pub fn onecat_event_destroy(event: OnecatEvent);
        pub fn onecat_event_record(event: OnecatEvent, stream: OnecatStream) -> OnecatStatus;
        pub fn onecat_stream_wait_event(stream: OnecatStream, event: OnecatEvent) -> OnecatStatus;
        pub fn onecat_event_sync(event: OnecatEvent) -> OnecatStatus;
        pub fn onecat_event_query(event: OnecatEvent, out_ready: *mut bool) -> OnecatStatus;
        pub fn onecat_event_elapsed_us(
            start: OnecatEvent,
            end: OnecatEvent,
            out_us: *mut f32,
        ) -> OnecatStatus;
        pub fn onecat_vram_alloc(
            sess: OnecatSession,
            nbytes: usize,
            out_ptr: *mut *mut c_void,
        ) -> OnecatStatus;
        pub fn onecat_vram_free(sess: OnecatSession, ptr: *mut c_void);
        pub fn onecat_memcpy_h2d_async(
            dst_dev: *mut c_void,
            src_host: *const c_void,
            nbytes: usize,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_memcpy_d2h_async(
            dst_host: *mut c_void,
            src_dev: *const c_void,
            nbytes: usize,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_memcpy_d2d_async(
            dst_dev: *mut c_void,
            src_dev: *const c_void,
            nbytes: usize,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_memset_async(
            dst_dev: *mut c_void,
            value: i32,
            nbytes: usize,
            stream: OnecatStream,
        ) -> OnecatStatus;
        // --- 锁页（2026-12-24 核对 v100 实物，nm -D 符号存在）---
        pub fn onecat_pinned_alloc(out_ptr: *mut *mut c_void, bytes: usize) -> OnecatStatus;
        pub fn onecat_pinned_free(ptr: *mut c_void);

        // --- comm.h（NCCL SUM 版本；不使用 LLM 残差融合版本）---
        pub fn onecat_comm_has_nvlink_p2p(a: OnecatSession, b: OnecatSession) -> bool;
        pub fn onecat_comm_create_local_p2p(
            sessions: *const OnecatSession,
            world_size: i32,
            out_comms: *mut OnecatComm,
        ) -> OnecatStatus;
        pub fn onecat_comm_destroy(comm: OnecatComm);
        pub fn onecat_comm_rank(comm: OnecatComm) -> i32;
        pub fn onecat_comm_world_size(comm: OnecatComm) -> i32;
        pub fn onecat_comm_all_reduce(
            comm: OnecatComm,
            send_buf: *const c_void,
            recv_buf: *mut c_void,
            count: usize,
            dtype: OnecatDtype,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_comm_barrier(comm: OnecatComm, stream: OnecatStream) -> OnecatStatus;

        // --- comm.h 扩展（2026-12-25 核对 v100 实物，nm -D 全部命中）---
        // NCCL 后端：rank 0 生成 128 字节 uid（头文件无 session 参数；
        // 单进程下由 driver 线程调用一次，设备上下文行为留核对）。
        pub fn onecat_comm_get_nccl_unique_id(out_id: *mut u8) -> OnecatStatus;
        pub fn onecat_comm_create(
            sess: OnecatSession,
            rank: i32,
            world_size: i32,
            local_rank: i32,
            local_world_size: i32,
            unique_id: *const u8,
            ipc_shm_prefix: *const std::ffi::c_char,
            out_comm: *mut OnecatComm,
        ) -> OnecatStatus;
        // 首维 AllGather：每 rank 贡献 `send_count` 个元素。
        pub fn onecat_comm_all_gather(
            comm: OnecatComm,
            send_buf: *const c_void,
            recv_buf: *mut c_void,
            send_count: usize,
            dtype: OnecatDtype,
            stream: OnecatStream,
        ) -> OnecatStatus;
        // 点对点。
        pub fn onecat_comm_send(
            comm: OnecatComm,
            buf: *const c_void,
            nbytes: usize,
            peer_rank: i32,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_comm_recv(
            comm: OnecatComm,
            buf: *mut c_void,
            nbytes: usize,
            peer_rank: i32,
            stream: OnecatStream,
        ) -> OnecatStatus;
        // 一跳双向 NVLink P2P 交换。
        pub fn onecat_comm_pair_exchange(
            comm: OnecatComm,
            send_buf: *const c_void,
            recv_buf: *mut c_void,
            self_dst: *mut c_void,
            nbytes: usize,
            peer_rank: i32,
            stream: OnecatStream,
        ) -> OnecatStatus;

        // --- CUDA Graph 固定桶缓存（runtime.h，2026-12-25 核对）---
        pub fn onecat_graph_cache_create(
            sess: OnecatSession,
            out_cache: *mut OnecatGraphCache,
        ) -> OnecatStatus;
        pub fn onecat_graph_cache_destroy(cache: OnecatGraphCache);
        pub fn onecat_graph_begin_capture(
            cache: OnecatGraphCache,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_graph_end_capture(
            cache: OnecatGraphCache,
            bucket_key: u64,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_graph_has(cache: OnecatGraphCache, bucket_key: u64) -> bool;
        pub fn onecat_graph_launch(
            cache: OnecatGraphCache,
            bucket_key: u64,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_graph_count(cache: OnecatGraphCache) -> u32;

        // --- ops ---
        pub fn onecat_convrot_i8(
            sess: OnecatSession,
            stream: OnecatStream,
            w: *mut std::ffi::c_void,
            scratch: *mut std::ffi::c_void,
            packed: *const u8,
            groups: i32,
        ) -> OnecatStatus;
        pub fn onecat_lora_merge(
            sess: OnecatSession,
            stream: OnecatStream,
            w: *mut std::ffi::c_void,
            scratch: *mut std::ffi::c_void,
            a: *const u16,
            b: *const u16,
            n: i32,
            k: i32,
            r: i32,
            gain: f32,
        ) -> OnecatStatus;
        pub fn onecat_gemm_fp16(
            sess: OnecatSession,
            desc: *const OnecatGemmFp16Desc,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_rms_norm_fp16(
            desc: *const OnecatRmsNormDesc,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_silu_and_mul_fp16(
            gate_up: *const c_void,
            output: *mut c_void,
            num_tokens: i32,
            intermediate_size: i32,
            limit: f32,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn h3rt_scale_fp16(
            data: *mut c_void,
            count: i64,
            scale: f32,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn h3rt_swiglu_scaled_fp16(
            gate_up: *const c_void,
            output: *mut c_void,
            rows: i32,
            width: i32,
            scale: f32,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_add_fp16(
            a: *const c_void,
            b: *const c_void,
            output: *mut c_void,
            numel: i64,
            stream: OnecatStream,
        ) -> OnecatStatus;
        pub fn onecat_vision_varlen_sdpa_fp16(
            desc: *const OnecatVisionSdpaDesc,
            stream: OnecatStream,
        ) -> OnecatStatus;

        // --- H3 补充内核（native/libh3rt_sm70，未构建）---
        pub fn h3rt_adaln_modulated_rms_fp16(desc: *const H3rtAdalnModulatedRmsDesc) -> H3rtStatus;
        pub fn h3rt_adaln_gated_add_fp16(desc: *const H3rtAdalnGatedAddDesc) -> H3rtStatus;
        pub fn h3rt_qkv_split_qk_rope_fp16(desc: *const H3rtQkvSplitQkRopeDesc) -> H3rtStatus;

        // --- GPU 常驻 Euler 更新（实现见 native/sm70/euler.cu，未编译）---
        // 语义：`latent[i] += (sigma_next - sigma) * velocity[i]`，FP16 存取、
        // FP32 累加；`tokens` 为元素数（latent 与 velocity 等长）；stream 为
        // cudaStream_t（非默认流）。签名按任务约定平铺声明，未与实物核对。
        pub fn h3rt_euler_update_fp16(
            latent: *mut c_void,
            velocity: *const c_void,
            sigma: f32,
            sigma_next: f32,
            tokens: i64,
            stream: *mut c_void,
        ) -> H3rtStatus;
    }
}

/// 把 1CatRT 状态码转为项目错误；sm70 下追加库的 last_error 文本。
#[cfg(feature = "sm70")]
pub(crate) fn status_error(status: bindings::OnecatStatus, op: &str) -> crate::error::Error {
    let detail = unsafe {
        let ptr = c::onecat_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    let base = crate::error::Error::device(format!(
        "{op}: 1CatRT 状态 {}（{}）",
        format!("{status:?}").to_ascii_lowercase(),
        status.static_detail()
    ));
    if detail.is_empty() {
        base
    } else {
        crate::error::Error::device(format!("{base}; 库信息: {detail}"))
    }
}

/// 把 H3 补充内核状态码转为项目错误。
#[cfg(feature = "sm70")]
pub(crate) fn h3rt_status_error(status: bindings::H3rtStatus, op: &str) -> crate::error::Error {
    match status {
        bindings::H3rtStatus::H3RT_OK => {
            crate::error::Error::other(format!("{op}: 内核状态异常（成功但被当作失败）"))
        }
        other => crate::error::Error::device(format!("{op}: h3rt 内核失败（状态 {other:?}）")),
    }
}
