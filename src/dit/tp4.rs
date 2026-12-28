//! TP4 单 rank 设备请求。
//!
//! `Tp4Request` 是四卡 TP4 前向中每个 rank 的设备请求：`build` 完成权重核对、
//! 位置表/cu_seqlens 上传、refiner 文本态缓存与 scratch 一次性分配；`step` 从
//! 本 rank 设备 latent 缓冲计算本 rank 音视频速度并写回 vel 设备缓冲。
//!
//! 数值语义与主机参考 `dit::model::Dit::forward` 一致；验收目标为同输入
//! rel-L2 ≤ 0.01、cosine ≥ 0.999，golden 容差不可放宽。
//!
//! 约束：
//! - 只做 FP16 路径：权重/激活/通信数据 FP16，GEMM FP32 累加，RMS/softmax
//!   统计 FP32；主机侧小表（终层调制、pack/unpack）属内部数值处理，允许
//!   高精度，不设精度选择器。
//! - 热路径零分配：设备 scratch 在 `build` 一次性分配（单个 `Arena`），
//!   跨层跨步复用；步内先释放上一阶段临时量再复用（refiner 临时量与主干
//!   同一组槽位，L ≤ T；Angles/CuSeqlens 在 build 内先 refiner 值后主干值
//!   顺序复用）。请求销毁时物理释放顺序为分配逆序（`scratch_free_order`）。
//! - 行/列并行：qkv 与 fc1 按行段分片（每卡行完整、局部 GEMM 即完整值，
//!   不归约）；out_proj 与 fc2 按列分片（局部 GEMM 后各一次原地 SUM，不得
//!   平均，归约前不得重复加残差）；注意力不交换 KV，每卡对全序列做本卡
//!   heads/4 个完整头的双向稠密注意力。
//! - 锁步：每次 SUM 走 `CommRendezvous`（归约次序见 `ReductionPlan` 与
//!   TP4 规则，完整主干每步 100 次）；本 rank 任何错误先调
//!   `rendezvous.abort(rank)` 放行其余 rank，错误带 rank 上下文。
//! - 计时：计算阶段（qkv/sdpa/out_proj/ffn）用 `Timer` CUDA 事件，通信
//!   阶段用本 rank 线程主机时钟（进 rendezvous 前到 wait 返回后），
//!   refiner_us 为 build 中 refiner 段主机时钟。四卡并行区域（各卡计算流
//!   与主机等待）不可直接相加。
//!
//! 通信与运行时选项：
//! - `ReductionMode::Chunked(PipelinePlan)`：`out_proj` 与 FFN 支路按行段
//!   分块，每段使用独立的单调 reduction id；QKV、SDPA 与终层保持整段。
//!   该模式下每段完成后在主机侧提交下一次 SUM，当前未重叠设备计算与通信。
//! - `ReductionMode::RsAg` / `SeqParallel`：`step_inner_sharded` 执行
//!   ReduceScatter、行段门控与 AllGather，数值语义与整段 SUM 基线一致，
//!   区别在集合顺序与激活布局。
//! - `LatentMode::GpuResident`：latent 常驻 patch-packed 设备缓冲，由
//!   `h3rt_euler_update_fp16` 完成 Euler 更新，避免每步 D2H/H2D。
//!   默认 `HostPack` 保留主机侧打包路径。
//!
//! 特性门控：`ReductionPlan`、`PhaseTiming`、阶段顺序与 scratch 顺序为
//! 纯主机逻辑（非门控，内联单测）；设备部分（含 `Tp4Request`）`sm70`。

use std::ops::Range;

use crate::error::{Error, Result};
use crate::weights::shard::RANKS;

/// 归约次序计划（纯主机）。
///
/// 全局归约 id：build（refiner）段在前，每层 2 次（out_proj 后、fc2 后），
/// id 为 `0..refiner()`；其后每个采样步 `per_step()` 次（每主干层 2 次），
/// 严格单调递增。完整主干每步 100 次（50 层 × 2）。
pub struct ReductionPlan {
    layers: usize,
    refiner_layers: usize,
}

impl ReductionPlan {
    /// 按主干层数与 refiner 层数构造计划。
    pub fn new(layers: usize, refiner_layers: usize) -> Self {
        Self {
            layers,
            refiner_layers,
        }
    }

    /// 单次采样步内的原地 SUM 数（主干每层 2 次：out_proj 后、fc2 后）。
    pub fn per_step(&self) -> u64 {
        (2 * self.layers) as u64
    }

    /// build 阶段（refiner）的原地 SUM 数（每层 2 次）。
    pub fn refiner(&self) -> u64 {
        (2 * self.refiner_layers) as u64
    }

    /// 全局归约 id：`refiner() + step × per_step() + within_step`。
    ///
    /// refiner（build）段为 `0..refiner()`；第 0 步从 `refiner()` 起，
    /// 第 1 步接其后。`within_step` 取值 `0..per_step()`（层 l 的 out_proj
    /// 归约为 2l，fc2 归约为 2l+1）。
    pub fn step_reduction(&self, step: usize, within_step: u64) -> u64 {
        self.refiner() + (step as u64) * self.per_step() + within_step
    }

    /// 本 rank 本地头区间 `[start, end)`（每卡 heads/4 个完整头）。
    ///
    /// `heads` 不能被 4 整除（或 `rank ≥ 4`）时返回空区间 `0..0`。
    pub fn heads_of(rank: usize, heads: usize) -> Range<usize> {
        if rank >= RANKS || heads % RANKS != 0 {
            return 0..0;
        }
        let per_rank = heads / RANKS;
        rank * per_rank..(rank + 1) * per_rank
    }

    /// 分段流水：每步归约数（每层 2 支路 × 每支路 `per_branch_chunks` 段）。
    pub fn chunked_per_step(&self, per_branch_chunks: usize) -> u64 {
        (2 * self.layers * per_branch_chunks) as u64
    }

    /// 分段流水：全局归约 id（每段一个 reduction id，单调性保持）。
    ///
    /// `id = refiner() + step × per_step_chunked + (layer × 2 + branch) ×
    /// per_branch_chunks + chunk`，branch 0 = 注意力支路、1 = FFN 支路。
    /// refiner build 段仍占 `0..refiner()`（不拆分）；第 0 步自 `refiner()`
    /// 起接龙，id 全局严格单调（worker 到齐序与 driver 提交序一致）。
    ///
    /// 错误条件：`layer ≥ layers`；`branch > 1`；`chunk ≥ per_branch_chunks`
    ///（Spec）。
    pub fn chunked_id(
        &self,
        step: usize,
        layer: usize,
        branch: u64,
        chunk: usize,
        per_branch_chunks: usize,
    ) -> Result<u64> {
        if layer >= self.layers {
            return Err(Error::spec(format!(
                "chunked_id: 层 {layer} 越界（共 {} 层）",
                self.layers
            )));
        }
        if branch > 1 {
            return Err(Error::spec(format!(
                "chunked_id: branch {branch} 越界（0/1）"
            )));
        }
        if chunk >= per_branch_chunks {
            return Err(Error::spec(format!(
                "chunked_id: chunk {chunk} 越界（每支路 {per_branch_chunks} 段）"
            )));
        }
        let within = (layer * 2 + branch as usize) as u64 * per_branch_chunks as u64 + chunk as u64;
        Ok(self.refiner() + (step as u64) * self.chunked_per_step(per_branch_chunks) + within)
    }

    /// RsAg 每步集合数：每层 4 次（RS(attn)、AG、RS(ffn)、AG）。
    pub fn rsag_per_step(&self) -> u64 {
        4 * self.layers as u64
    }

    /// RsAg 全局 id：`refiner() + step × 4L + layer × 4 + op`
    /// op 0=attn RS、1=AG(hidden)、2=ffn RS、3=AG(hidden)。
    pub fn rsag_id(&self, step: usize, layer: usize, op: u64) -> Result<u64> {
        if layer >= self.layers {
            return Err(Error::spec(format!(
                "rsag_id: 层 {layer} 越界（共 {} 层）",
                self.layers
            )));
        }
        if op > 3 {
            return Err(Error::spec(format!("rsag_id: op {op} 越界（0..4）")));
        }
        Ok(self.refiner() + (step as u64) * self.rsag_per_step() + (layer as u64) * 4 + op)
    }

    /// 序列并行每步集合数：每层 4 次 + 终层 1 次 AG。
    pub fn seq_per_step(&self) -> u64 {
        4 * self.layers as u64 + 1
    }

    /// 序列并行全局 id：layer 为 0..layers，op 0..4；op 0=AG(before_qkv)
    /// 1=RS(attn)、2=AG(before_ffn)、3=RS(ffn)；终层 AG 为
    /// `seq_final_id(step)`（= layer=layers, op=0）。
    pub fn seq_id(&self, step: usize, layer: usize, op: u64) -> Result<u64> {
        if layer >= self.layers {
            return Err(Error::spec(format!(
                "seq_id: 层 {layer} 越界（共 {} 层）",
                self.layers
            )));
        }
        if op > 3 {
            return Err(Error::spec(format!("seq_id: op {op} 越界（0..4）")));
        }
        Ok(self.refiner() + (step as u64) * self.seq_per_step() + (layer as u64) * 4 + op)
    }

    /// 终层 AG id（每步最后一个集合）。
    pub fn seq_final_id(&self, step: usize) -> u64 {
        self.refiner() + (step as u64) * self.seq_per_step() + 4 * self.layers as u64
    }

    /// ring KV 每步集合数：每层 1 次环形交换 + 2 次 SUM。
    pub fn ring_kv_per_step(&self) -> u64 {
        3 * self.layers as u64
    }

    /// ring KV 全局 id：op 0=ring 交换、1=attn SUM、2=ffn SUM。
    pub fn ring_kv_id(&self, step: usize, layer: usize, op: u64) -> Result<u64> {
        if layer >= self.layers {
            return Err(Error::spec(format!(
                "ring_kv_id: 层 {layer} 越界（共 {} 层）",
                self.layers
            )));
        }
        if op > 2 {
            return Err(Error::spec(format!("ring_kv_id: op {op} 越界（0..3）")));
        }
        Ok(self.refiner() + (step as u64) * self.ring_kv_per_step() + (layer as u64) * 3 + op)
    }
}

/// 行分片流水归约计划。
///
/// 分块 GEMM 完成后启动通信，下一块计算与上一块通信并行
///（`overlap: 1` = 一块通信压一块计算）。每块一个 reduction id（严格
/// 单调，见 `ReductionPlan::chunked_id`）。与的整段归约模式**互斥**
///（引擎层开关 `ReductionMode`，默认整段）。
///
/// 形状：`rows_per_chunk` 为每块行数。单位：行。
/// 所有权：纯数据（Copy）。
/// 错误条件：`rows_per_chunk == 0`（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelinePlan {
    rows_per_chunk: usize,
    overlap: usize,
}

impl PipelinePlan {
    /// 默认流水深度：一块通信与下一块计算重叠。
    pub const OVERLAP: usize = 1;

    pub fn new(rows_per_chunk: usize) -> Result<Self> {
        if rows_per_chunk == 0 {
            return Err(Error::spec("PipelinePlan: rows_per_chunk 必须为正"));
        }
        Ok(Self {
            rows_per_chunk,
            overlap: Self::OVERLAP,
        })
    }

    /// 每块行数。
    pub const fn rows_per_chunk(&self) -> usize {
        self.rows_per_chunk
    }

    /// 流水深度（固定 1：一块通信压一块计算）。
    pub const fn overlap(&self) -> usize {
        self.overlap
    }

    /// 把 `tokens` 行切成块：不重叠、不遗漏，尾块可小于 `rows_per_chunk`。
    ///
    /// 返回左闭右开行区间序列。`tokens == 0` 返回空序列。
    pub fn chunks(&self, tokens: usize) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        if tokens == 0 {
            return out;
        }
        let mut start = 0;
        while start < tokens {
            let end = (start + self.rows_per_chunk).min(tokens);
            out.push(start..end);
            start = end;
        }
        out
    }

    /// `tokens` 行的块数（= `chunks(tokens).len()`）。
    pub fn chunk_count(&self, tokens: usize) -> usize {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.rows_per_chunk)
        }
    }

    /// 每层归约数（2 支路 × 块数）。
    pub fn per_layer(&self, tokens: usize) -> usize {
        2 * self.chunk_count(tokens)
    }
}

/// 单个流水 chunk 内的事件序列。
///
/// 语义：块 GEMM 完成后即启动该段通信；`FenceComputeToComm` 保证通信流
/// 读到的是本块 GEMM 之后的值；`FenceCommToCompute` 保证消费（add_gated）
/// 在归约之后。`overlap: 1` 时下一块 GEMM 在上一块 `Sum` 期间已入队
///（计算流推进，主机等待不阻塞流）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkEvent {
    /// 本块 GEMM（局部列段部分和写入完整缓冲的对应行段）。
    LocalGemm,
    /// 计算流 → 通信流 fence（SUM 前）。
    FenceComputeToComm,
    /// 该段原地 SUM（一个 reduction id）。
    Sum,
    /// 通信流 → 计算流 fence（归约后）。
    FenceCommToCompute,
}

/// 单 chunk 事件顺序。
pub fn chunk_event_order() -> &'static [ChunkEvent] {
    &[
        ChunkEvent::LocalGemm,
        ChunkEvent::FenceComputeToComm,
        ChunkEvent::Sum,
        ChunkEvent::FenceCommToCompute,
    ]
}

/// 归约模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionMode {
    /// 整段归约。
    WholeSegment,
    /// 行分片流水归约。
    Chunked(PipelinePlan),
    /// ReduceScatter + AllGather 试验**协议骨架，尚未验证**
    /// 显式开启；与 Chunked 互斥）。
    RsAg,
    /// 序列并行：每层 AG→attn→RS→行段门控→AG→ffn→RS→行段门控
    /// 层末后终层 AG；每步集合数 4L+1。与 Chunked/RsAg 互斥，默认关闭。
    SeqParallel,
}

/// latent 模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentMode {
    /// 现有 f32 主机路径：latent D2H → 主机 pack/Euler → H2D（对照路径）。
    HostPack,
    /// GPU 常驻：latent 常驻设备缓冲，Euler 更新由设备端内核完成
    /// 未编译；默认关闭）。
    GpuResident,
}

/// `Tp4Request` 选项纯主机数据；engine 经
/// `build_with_options` 传入）。
///
/// 形状/布局：无。所有权：纯数据（Copy）。
/// 错误条件：无（校验在 engine 选项层）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp4Options {
    /// 归约模式（默认 WholeSegment；Chunked 与 RsAg 互斥，引擎层保证）。
    pub reduction: ReductionMode,
    /// latent 模式（默认 HostPack）。
    pub latent: LatentMode,
    /// 固定形状 CUDA Graph 捕获/重放（仅 WholeSegment 且非 ring_kv）。
    pub graphs: bool,
    /// 环形 K/V partial 交换 + 在线归并（仅 WholeSegment 且非 graphs）。
    pub ring_kv: bool,
}

impl Default for Tp4Options {
    fn default() -> Self {
        Self {
            reduction: ReductionMode::WholeSegment,
            latent: LatentMode::HostPack,
            graphs: false,
            ring_kv: false,
        }
    }
}

/// 每 rank 每阶段计时（µs）。
///
/// 四卡并行：计算阶段是本卡计算流上的 CUDA 事件时长，通信阶段是本 rank
/// 线程主机时钟（进 rendezvous 前到 wait 返回后）。并行区域不可直接相加
/// （四卡计时之和不等于端到端墙钟）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTiming {
    /// build 阶段一次性 refiner 主机时钟。
    pub refiner_us: f32,
    /// 主干每层 qkv 阶段（modulated_rms(norm1) + qkv_proj GEMM）累加。
    pub qkv_us: f32,
    /// 主干每层 sdpa 阶段（prepare_qkv + dense_sdpa）累加。
    pub sdpa_us: f32,
    /// 主干每层 out_proj GEMM 累加。
    pub out_proj_us: f32,
    /// 主干每层注意力支路归约（主机时钟）累加。
    pub comm_attn_us: f32,
    /// 主干每层 ffn 阶段（modulated_rms(norm2) + fc1 + swiglu + fc2）累加。
    pub ffn_us: f32,
    /// 主干每层 FFN 支路归约（主机时钟）累加。
    pub comm_ffn_us: f32,
}

/// 单步阶段（顺序契约，见 `step_phase_order`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// modulated_rms(norm1) + qkv_proj GEMM（本卡列段）。
    Qkv,
    /// prepare_qkv（拆 Q/K/V、逐头 RMSNorm、旋转）+ dense_sdpa。
    Sdpa,
    /// out_proj GEMM（本卡列段，局部部分和）。
    OutProj,
    /// 注意力支路归约（rendezvous 锁步原地 SUM）。
    CommAttn,
    /// 注意力支路门控残差 add_gated（必须在 CommAttn 之后）。
    GatedAttn,
    /// modulated_rms(norm2) + fc1 GEMM + swiglu + fc2 GEMM。
    Ffn,
    /// FFN 支路归约。
    CommFfn,
    /// FFN 支路门控残差（必须在 CommFfn 之后）。
    GatedFfn,
}

/// 单步阶段顺序：qkv→sdpa→out_proj→comm→gated→ffn→comm→gated；
/// 每个 gated 紧跟在对应 comm 之后。
pub fn step_phase_order() -> Vec<Phase> {
    vec![
        Phase::Qkv,
        Phase::Sdpa,
        Phase::OutProj,
        Phase::CommAttn,
        Phase::GatedAttn,
        Phase::Ffn,
        Phase::CommFfn,
        Phase::GatedFfn,
    ]
}

/// 设备 scratch 槽位（分配顺序契约，见 `scratch_alloc_order`）。
///
/// 括号内为形状（T=token 总数，L=文本 token 数，H=hidden，I=inner/4，
/// F=ffn/4，rh=3×频率数，V=视频 token 行数，A=音频行数=2×帧数，
/// Cv/Ca=视频/音频通道数）；refiner（L ≤ T）复用主干同一组槽位的
/// 前缀 `[L, …]`，不另设缓冲。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScratchSlot {
    /// 残差主链 [T, H]（每步重新组装；refiner 前缀 [L, H] 不用）。
    Hidden,
    /// modulated_rms 输出 [T, H]（FFN 支路复用注意力支路的同一槽位）。
    Norm,
    /// qkv 投影输出 [T, 3·I]（refiner 前缀）。
    Qkv,
    /// Q [T, I]（refiner 前缀）。
    Q,
    /// K [T, I]（refiner 前缀）。
    K,
    /// V [T, I]（refiner 前缀）。
    V,
    /// SDPA 输出 [T, I]（refiner 前缀）。
    AttnOut,
    /// out_proj 局部输出 / 注意力支路 SUM 缓冲 [T, H]（refiner 前缀）。
    AttnDelta,
    /// fc1 局部输出 [T, 2·F]（refiner 前缀）。
    Fc1,
    /// swiglu 输出 [T, F]（refiner 前缀）。
    SwigluOut,
    /// fc2 局部输出 / FFN 支路 SUM 缓冲 [T, H]（refiner 前缀）。
    FfnDelta,
    /// 主干调制行号 [T] i32（每步上传）。
    Rows,
    /// 终层调制行号 [T] i32（时间索引、无模态维，每步上传）。
    RowsHead,
    /// 旋转角度 [T, rh] f32（build 上传一次；refiner 先上传前缀零角度）。
    Angles,
    /// cu_seqlens [2] i32（refiner [0, L] → 主干 [0, T]，build 内顺序复用）。
    CuSeqlens,
    /// 主干调制表 [6, 6, H] f16（n_t ≤ 2，实际用前缀 [n_t·3, 6, H]）。
    ModTable,
    /// 终层调制表 [2, 6, H] f16（chunk 0=shift、1=scale，其余清零）。
    HeadModTable,
    /// 时间嵌入 [2, adaln_rank] f16（每步上传前缀 [n_t, …]）。
    TimeEmb,
    /// refiner 文本态 [L, H] f16（build 内缓存到请求销毁；同时是 refiner
    /// 残差工作缓冲与 condition_proj 输出）。
    TextStates,
    /// 文本条件暂存 [L, text_dim] f16（build 上传一次）。
    Context,
    /// 视频 pack 暂存 [V, 4·Cv] f16（每步 h2d）。
    PackVideo,
    /// 音频 pack 暂存 [A, Ca] f16（每步 h2d）。
    PackAudio,
    /// 视频 latent [Cv·F·H·W] f16（build 分配；`write_latent` 更新）。
    LatentVideo,
    /// 音频 latent [Ca·2·S] f16（build 分配；`write_latent` 更新）。
    LatentAudio,
    /// 视频终层投影输出 [V, 4·Cv] f16（读回时解包并取负一次）。
    VelVideo,
    /// 音频终层投影输出 [A, Ca] f16（读回时解包并取负一次）。
    VelAudio,
    /// ring ReduceScatter 接收暂存 [T/4, H] f16（按需分配）。
    CommScratch,
    /// ring KV partial m 槽位 [4, T, H/4] f32（按需分配）。
    RingM,
    /// ring KV partial l 槽位 [4, T, H/4] f32。
    RingL,
    /// ring KV partial o 槽位 [4, T, H/4, D] f16。
    RingO,
    /// 在线归并全头输出 [T, H*D] f16（pack 后进 AttnOut）。
    RingMergeOut,
}

impl ScratchSlot {
    /// 固定序数（= `scratch_alloc_order` 中的下标）。
    pub const fn ordinal(self) -> usize {
        match self {
            ScratchSlot::Hidden => 0,
            ScratchSlot::Norm => 1,
            ScratchSlot::Qkv => 2,
            ScratchSlot::Q => 3,
            ScratchSlot::K => 4,
            ScratchSlot::V => 5,
            ScratchSlot::AttnOut => 6,
            ScratchSlot::AttnDelta => 7,
            ScratchSlot::Fc1 => 8,
            ScratchSlot::SwigluOut => 9,
            ScratchSlot::FfnDelta => 10,
            ScratchSlot::Rows => 11,
            ScratchSlot::RowsHead => 12,
            ScratchSlot::Angles => 13,
            ScratchSlot::CuSeqlens => 14,
            ScratchSlot::ModTable => 15,
            ScratchSlot::HeadModTable => 16,
            ScratchSlot::TimeEmb => 17,
            ScratchSlot::TextStates => 18,
            ScratchSlot::Context => 19,
            ScratchSlot::PackVideo => 20,
            ScratchSlot::PackAudio => 21,
            ScratchSlot::LatentVideo => 22,
            ScratchSlot::LatentAudio => 23,
            ScratchSlot::VelVideo => 24,
            ScratchSlot::VelAudio => 25,
            ScratchSlot::CommScratch => 26,
            ScratchSlot::RingM => 27,
            ScratchSlot::RingL => 28,
            ScratchSlot::RingO => 29,
            ScratchSlot::RingMergeOut => 30,
        }
    }
}

/// scratch 物理分配顺序（build 按此顺序一次性写入 `ArenaPlan`）。
pub fn scratch_alloc_order() -> Vec<ScratchSlot> {
    vec![
        ScratchSlot::Hidden,
        ScratchSlot::Norm,
        ScratchSlot::Qkv,
        ScratchSlot::Q,
        ScratchSlot::K,
        ScratchSlot::V,
        ScratchSlot::AttnOut,
        ScratchSlot::AttnDelta,
        ScratchSlot::Fc1,
        ScratchSlot::SwigluOut,
        ScratchSlot::FfnDelta,
        ScratchSlot::Rows,
        ScratchSlot::RowsHead,
        ScratchSlot::Angles,
        ScratchSlot::CuSeqlens,
        ScratchSlot::ModTable,
        ScratchSlot::HeadModTable,
        ScratchSlot::TimeEmb,
        ScratchSlot::TextStates,
        ScratchSlot::Context,
        ScratchSlot::PackVideo,
        ScratchSlot::PackAudio,
        ScratchSlot::LatentVideo,
        ScratchSlot::LatentAudio,
        ScratchSlot::VelVideo,
        ScratchSlot::VelAudio,
    ]
}

/// scratch 物理释放顺序（请求销毁时整块释放；必须为分配逆序）。
pub fn scratch_free_order() -> Vec<ScratchSlot> {
    scratch_alloc_order().into_iter().rev().collect()
}

/// 按选项扩展的 scratch 分配顺序（前 26 项与 `scratch_alloc_order` 完全
/// 一致，保持旧契约固定值；仅显式开启时追加对应槽位）。
pub fn scratch_alloc_order_for(options: &Tp4Options) -> Vec<ScratchSlot> {
    let mut order = scratch_alloc_order();
    if matches!(
        options.reduction,
        ReductionMode::RsAg | ReductionMode::SeqParallel
    ) {
        order.push(ScratchSlot::CommScratch);
    }
    if options.ring_kv {
        order.push(ScratchSlot::RingM);
        order.push(ScratchSlot::RingL);
        order.push(ScratchSlot::RingO);
        order.push(ScratchSlot::RingMergeOut);
    }
    order
}

/// 按选项扩展的释放顺序（分配逆序）。
pub fn scratch_free_order_for(options: &Tp4Options) -> Vec<ScratchSlot> {
    scratch_alloc_order_for(options).into_iter().rev().collect()
}

// ---------------------------------------------------------------------------
// 设备部分（sm70）。默认构建不编译，引用 CommRendezvous / DeviceRankWeights
// 等引擎与装载接口。
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
use std::time::Instant;

#[cfg(feature = "sm70")]
use std::cell::Cell;
#[cfg(feature = "sm70")]
use std::ffi::c_void;

#[cfg(feature = "sm70")]
use crate::config::{ModelSpec, NORM_EPS};
#[cfg(feature = "sm70")]
use crate::dit::layout::{ConditionSegmentKind as SegmentKind, ConditionalLayout as PackedLayout};
#[cfg(feature = "sm70")]
use crate::dit::model::linear as host_linear;
#[cfg(feature = "sm70")]
use crate::dit::patch;
#[cfg(feature = "sm70")]
use crate::dit::timestep::ConditionalStepTimesteps as StepTimesteps;
#[cfg(feature = "sm70")]
use crate::engine::CommRendezvous;
#[cfg(feature = "sm70")]
use crate::ops::attention;
#[cfg(feature = "sm70")]
use crate::ops::ffn;
#[cfg(feature = "sm70")]
use crate::ops::linear;
#[cfg(feature = "sm70")]
use crate::ops::norm;
#[cfg(feature = "sm70")]
use crate::ops::residual;
#[cfg(feature = "sm70")]
use crate::ops::rope;
#[cfg(feature = "sm70")]
use crate::runtime::comm::CollectivePayload;
#[cfg(feature = "sm70")]
use crate::runtime::device::RankContext;
#[cfg(feature = "sm70")]
use crate::runtime::events::{Fence, Timer};
#[cfg(feature = "sm70")]
use crate::runtime::ffi::bindings::OnecatStream;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::bindings::{H3rtStatus, OnecatRmsNormDesc};
#[cfg(feature = "sm70")]
use crate::runtime::ffi::c;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::status_error;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::{FP16_BYTES, FP32_BYTES, I32_BYTES, check_dims};
#[cfg(feature = "sm70")]
use crate::runtime::graph::{GraphCache, GraphPlan, GraphShape};
#[cfg(feature = "sm70")]
use crate::runtime::memory::{
    Arena, ArenaPlan, DeviceBuf, DeviceSlice, copy_d2d, copy_d2h, copy_h2d, same_device,
};
#[cfg(feature = "sm70")]
use crate::weights::load::{DeviceRankWeights, f16_to_f32_bits, f32_to_f16_bits};
#[cfg(feature = "sm70")]
use crate::weights::shard::ShardPlan;

// 补充内核（项目内 native/onecat_comm/ring_kv.cu）。返回 H3rtStatus
// 布局见 native/onecat_comm/onecat_comm.h；仅 sm70 链接。
#[cfg(feature = "sm70")]
unsafe extern "C" {
    fn h3rt_sdpa_partial_fp16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        m_out: *mut c_void,
        l_out: *mut c_void,
        o_out: *mut c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> H3rtStatus;
    fn h3rt_ring_kv_merge_fp16(
        m_slots: *const c_void,
        l_slots: *const c_void,
        o_slots: *const c_void,
        out: *mut c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        heads_per_rank: i32,
        stream: *mut c_void,
    ) -> H3rtStatus;
    fn h3rt_ring_kv_pack_local_fp16(
        merged_full: *const c_void,
        local_out: *mut c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        heads_per_rank: i32,
        rank: i32,
        stream: *mut c_void,
    ) -> H3rtStatus;
}

/// 每请求一次打包的只读条件，按素材索引存放音频和视频行。
#[cfg(feature = "sm70")]
#[derive(Default)]
pub(crate) struct Prefix {
    pub keys: Vec<crate::dit::layout::KeyframeShape>,
    pub refs: Vec<crate::dit::layout::ReferenceShape>,
    pub tags: Vec<crate::text::Tag>,
    pub rows: Vec<(Vec<f32>, Vec<f32>)>,
}

/// 单 rank TP4 设备请求（每 rank 一个；!Send；生命周期属于该 rank 的工作线程）。
///
/// 形状/布局：内部缓冲形状由 `scratch_alloc_order` 在 build 时固定；
/// latent 为行主序 `[Cv, F, H, W]` / `[Ca, 2, S]` FP16。单位：计时 µs。
/// 所有权：本结构独占其分配的设备 scratch（单个 `Arena`）、latent 缓冲、
/// Fence 与 Timer；`RankContext` 会话必须比本结构活得久（engine 保证
/// drop 顺序：先请求、后 RankContext）。`rendezvous` 以裸指针持有，
/// engine 保证同一 `CommRendezvous` 比所有请求活得久（一次采样一个）。
/// 错误条件：规格/形状/权重缺失或维度不可整除；库返回非 OK（错误带
/// rank 上下文，并先调用 `rendezvous.abort(rank)` 放行其余 rank）。
#[cfg(feature = "sm70")]
pub struct Tp4Request {
    // 设备视图不拥有内存，须持有分卡权重直到最后一次前向完成。
    _weights: DeviceRankWeights,
    rank: usize,
    compute: OnecatStream,
    copy: OnecatStream,
    comm: OnecatStream,

    /// 选项（归约模式、latent 模式）。
    options: Tp4Options,
    temporal_radius: Option<usize>,
    sol_tau: Option<f32>,

    /// 引擎锁步会合（engine 保证生命周期覆盖本请求）。
    rendezvous: *const CommRendezvous,

    spec: ModelSpec,
    layout: PackedLayout,
    projected: Vec<(usize, DeviceBuf)>,
    tags: Vec<crate::text::Tag>,
    text_tokens: usize,
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
    video_elements: usize,
    audio_elements: usize,
    tokens: usize,
    video_rows: usize,
    audio_rows: usize,

    shift_video: f32,
    shift_audio: f32,

    /// 每卡注意力内维 = heads/4 × head_dim（= inner/4）。
    inner_local: usize,
    /// 每卡 FFN 内维 = ffn/4。
    ffn_local: usize,
    /// 旋转半维 = 3 × 频率数。
    rope_half: usize,

    /// adaln_t_table 主机侧 f32 `[grid, rank]`（build 一次性 d2h）。
    t_table: Vec<f32>,
    /// rope.inv_freq 主机侧 f32 `[频率数]`（build 一次性 d2h）。
    inv_freq: Vec<f32>,
    /// 终层 adaln_proj 权重主机侧 f32 `[2·hidden, rank]`（终层调制主机算，
    /// 与 model.rs head 的 f64 内积语义一致）。
    final_adaln_weight: Vec<f32>,
    final_adaln_bias: Vec<f32>,

    arena: Arena,

    /// 主干层权重视图（键按 `ShardPlan::shards` 约定）。
    main_layers: Vec<LayerViews>,
    /// refiner 层权重视图。
    refiner_layers: Vec<RefLayerViews>,
    /// 顶层复制权重视图。
    top: TopViews,

    /// 计算流 → 通信流（归约前，SUM 读分支输出）。
    fence_compute_to_comm: Fence,
    /// 通信流 → 计算流（归约后，add_gated 读归约结果）。
    fence_comm_to_compute: Fence,
    /// 拷贝流 → 计算流（上传/组装后）。
    fence_copy_to_compute: Fence,
    /// 计算流 → 拷贝流（读回 vel 前）。
    fence_compute_to_copy: Fence,
    /// 拷贝流 → CPU（d2h 读回主机数据前）。
    fence_copy_done: Fence,

    /// 计算阶段计时器（跨层复用；每层读一次 elapsed 有少量主机等待，
    /// 可改为步末批量读取）。
    timer_qkv: Timer,
    timer_sdpa: Timer,
    timer_out_proj: Timer,
    timer_ffn: Timer,

    /// 本步每阶段计时（step 后有效；refiner_us 为 build 值）。
    phases: Cell<PhaseTiming>,

    /// 本请求已消费的采样步编号（`step()` 每次调用推进 1；全局归约 id =
    /// `refiner() + step × per_step + within`，见 `ReductionPlan`）。
    step_index: Cell<u64>,

    /// 固定桶 CUDA Graph 缓存（graphs 开关为真时 build 创建；跨步复用）。
    graphs: Option<GraphCache>,
    /// 形状键材料（捕获段键由 tagged 混入层/段号）。
    graph_shape: GraphShape,
}

#[cfg(feature = "sm70")]
struct LayerViews {
    qkv: DeviceSlice,
    q_norm: DeviceSlice,
    k_norm: DeviceSlice,
    out_proj: DeviceSlice,
    fc1: DeviceSlice,
    fc2: DeviceSlice,
    norm1: DeviceSlice,
    norm2: DeviceSlice,
    adaln_weight: DeviceSlice,
    adaln_bias: DeviceSlice,
}

#[cfg(feature = "sm70")]
struct RefLayerViews {
    qkv: DeviceSlice,
    q_norm: DeviceSlice,
    k_norm: DeviceSlice,
    out_proj: DeviceSlice,
    fc1: DeviceSlice,
    fc2: DeviceSlice,
    norm1: DeviceSlice,
    norm2: DeviceSlice,
}

#[cfg(feature = "sm70")]
struct TopViews {
    video_patch_weight: DeviceSlice,
    video_patch_bias: DeviceSlice,
    audio_patch_weight: DeviceSlice,
    audio_patch_bias: DeviceSlice,
    condition_weight: DeviceSlice,
    condition_bias: DeviceSlice,
    final_norm: DeviceSlice,
    refiner_final_norm: DeviceSlice,
    video_out_weight: DeviceSlice,
    video_out_bias: DeviceSlice,
    audio_out_weight: DeviceSlice,
    audio_out_bias: DeviceSlice,
}

/// scratch 尺寸所需的形状汇总。
#[cfg(feature = "sm70")]
struct ScratchDims {
    tokens: usize,
    hidden: usize,
    inner_local: usize,
    heads_local: usize,
    head_dim: usize,
    ffn_local: usize,
    rope_half: usize,
    adaln_rank: usize,
    text_tokens: usize,
    text_dim: usize,
    video_rows: usize,
    video_features: usize,
    audio_rows: usize,
    audio_channels: usize,
    video_elements: usize,
    audio_elements: usize,
}

// 实测 condition_proj 峰值超过 77,800，refiner 残差超过 81,300，不能直接存 FP16。
// 用同一二次幂 s 表示整个残差流：各加数也乘 s；RMSNorm(s·x, s²·ε)
// 等于 RMSNorm(x, ε)，最后一次归一化自然还原。不是 checkpoint 的缩放参数。
#[cfg(feature = "sm70")]
const REFINER_SCALE: f32 = 0.125;

// Ref2VA 720p 整段第 7 步的 FFN 门控残差在 1/256 下溢出。
// 多留两位指数余量，所有残差支路与 RMSNorm 共用同一表示。
#[cfg(any(feature = "sm70", test))]
const MAIN_RESIDUAL_SCALE: f32 = 1.0 / 1024.0;
#[cfg(any(feature = "sm70", test))]
const MAIN_RESIDUAL_EPS: f32 = crate::config::NORM_EPS * MAIN_RESIDUAL_SCALE * MAIN_RESIDUAL_SCALE;

#[cfg(feature = "sm70")]
impl Tp4Request {
    /// 已读回最后一步后，销毁旧窗激活，仅把同一请求、同一代已融合权重移交下一窗。
    pub(crate) fn into_weights(self) -> DeviceRankWeights {
        self._weights
    }

    /// 取本 rank 锁步会合引用（生命周期由 engine 保证）。
    fn rendezvous(&self) -> &CommRendezvous {
        unsafe { &*self.rendezvous }
    }

    /// 按槽位取 arena 视图（条目序 = `scratch_alloc_order` 序）。
    fn entry(&self, slot: ScratchSlot) -> Result<DeviceSlice> {
        self.arena.slice(slot.ordinal())
    }

    /// 取视图前缀（用于 `[L, …]` refiner 前缀与 `[n_t, …]` 前缀复用）。
    fn prefix(view: DeviceSlice, bytes: usize) -> DeviceSlice {
        DeviceSlice::from_raw(view.as_ptr(), bytes, view.session())
    }

    /// 取视图内偏移子区（hidden 段、调制表前缀等）。
    fn offset(view: DeviceSlice, offset_bytes: usize, len_bytes: usize) -> DeviceSlice {
        let ptr = view.as_ptr() as usize + offset_bytes;
        DeviceSlice::from_raw(ptr as *const c_void, len_bytes, view.session())
    }

    /// hidden 中某段的 `[段行数, hidden]` 子视图。
    fn hidden_segment(&self, kind: SegmentKind) -> Result<DeviceSlice> {
        let segment = self.layout.segment(kind);
        let base = segment
            .start
            .checked_mul(self.spec.hidden)
            .and_then(|rows| rows.checked_mul(FP16_BYTES))
            .ok_or_else(|| Error::shape("hidden 段字节偏移溢出"))?;
        let len = segment
            .len()
            .checked_mul(self.spec.hidden)
            .and_then(|rows| rows.checked_mul(FP16_BYTES))
            .ok_or_else(|| Error::shape("hidden 段字节长度溢出"))?;
        Ok(Self::offset(self.entry(ScratchSlot::Hidden)?, base, len))
    }

    /// f32 → FP16 字节（小端）。
    fn f16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * FP16_BYTES);
        for &value in values {
            out.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
        }
        out
    }

    /// FP16 字节（小端）→ f32。
    fn f32_from_f16_bytes(bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(bytes.len() / FP16_BYTES);
        for chunk in bytes.chunks_exact(FP16_BYTES) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(f32::from_bits(f16_to_f32_bits(bits)));
        }
        out
    }

    /// 无调制 RMSNorm（refiner 专用）：`onecat_rms_norm_fp16` 私有校验封装。
    ///
    /// 形状：input/output `[tokens, hidden]` FP16（允许同一缓冲），
    /// weight `[hidden]` FP16。错误条件：字节数不符、不同设备、库非 OK。
    fn rms_norm(
        &self,
        input: &DeviceSlice,
        weight: &DeviceSlice,
        output: &DeviceSlice,
        tokens: usize,
        hidden: usize,
    ) -> Result<()> {
        let expect_io = check_dims("rms_norm.input", &[tokens, hidden], FP16_BYTES)?;
        if input.len() != expect_io || output.len() != expect_io {
            return Err(Error::shape(format!(
                "rms_norm: input/output 应各 {expect_io} 字节，实际 {} / {}",
                input.len(),
                output.len()
            )));
        }
        let expect_w = check_dims("rms_norm.weight", &[hidden], FP16_BYTES)?;
        if weight.len() != expect_w {
            return Err(Error::shape(format!(
                "rms_norm: weight 应 {expect_w} 字节，实际 {}",
                weight.len()
            )));
        }
        same_device(&[*input, *weight, *output])?;
        let desc = OnecatRmsNormDesc {
            input: input.as_ptr(),
            hidden_inout: std::ptr::null_mut(),
            residual_inout: std::ptr::null_mut(),
            gate_z: std::ptr::null(),
            weight: weight.as_ptr(),
            output: output.as_mut_ptr(),
            num_tokens: tokens as i32,
            num_heads: 0,
            hidden_size: hidden as i32,
            eps: NORM_EPS * REFINER_SCALE * REFINER_SCALE,
            gemma_style: false,
        };
        let status = unsafe { c::onecat_rms_norm_fp16(&desc, self.compute) };
        if !status.is_ok() {
            return Err(status_error(status, "rms_norm（refiner）"));
        }
        Ok(())
    }

    /// 普通残差相加 `out += b`（refiner 专用，`onecat_add_fp16` 私有封装；
    /// 不得用 add_gated）。`out` 可与 `a` 同一缓冲。
    ///
    /// 形状：三者均 `numel` 个 FP16 元素。错误条件：字节数不符、不同设备、
    /// 库非 OK。
    fn add_plain(
        &self,
        a: &DeviceSlice,
        b: &DeviceSlice,
        out: &DeviceSlice,
        numel: usize,
    ) -> Result<()> {
        let expect = check_dims("add_plain", &[numel], FP16_BYTES)?;
        if a.len() != expect || b.len() != expect || out.len() != expect {
            return Err(Error::shape(format!(
                "add_plain: a/b/out 应各 {expect} 字节，实际 {} / {} / {}",
                a.len(),
                b.len(),
                out.len()
            )));
        }
        same_device(&[*a, *b, *out])?;
        let status = unsafe {
            c::onecat_add_fp16(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                numel as i64,
                self.compute,
            )
        };
        if !status.is_ok() {
            return Err(status_error(status, "add_plain（refiner 残差）"));
        }
        Ok(())
    }

    /// 一次锁步归约（原地 SUM，FP16）。
    ///
    /// 顺序：计算流打点 → 通信流等待 → `rendezvous.wait` → 通信流打点
    /// → 计算流等待 → 返回（之后可安全 add_gated）。
    ///
    /// SUM 提交：四 rank（含 rank 0）都只调用 `wait`；唯一提交者是引擎
    /// driver 线程（`drive_reduction`，到齐后经 `Group::sum_sessions`
    /// 提交各 rank 通信流上的原地 SUM，并做跨 rank 缓冲形状/会话互核）。
    ///
    /// `buf` 为本 rank 归约缓冲，`count` 为元素数（四 rank 必须一致）。
    fn reduce(
        &self,
        rendezvous: &CommRendezvous,
        reduction: u64,
        buf: DeviceSlice,
        count: usize,
    ) -> Result<()> {
        self.fence_compute_to_comm.record(self.compute)?;
        self.fence_compute_to_comm.wait(self.comm)?;
        rendezvous.wait(self.rank, reduction, buf, count)?;
        self.fence_comm_to_compute.record(self.comm)?;
        self.fence_comm_to_compute.wait(self.compute)?;
        Ok(())
    }

    /// 通用集合提交：compute→comm 跨流排序、rendezvous 登记
    /// 实际负载、comm→compute 排序。本 rank 只登记与等待，唯一提交者仍是
    /// engine driver（drive_reduction 的 drive_payload 闭包）。
    fn reduce_payload(
        &self,
        rendezvous: &CommRendezvous,
        reduction: u64,
        payload: CollectivePayload,
    ) -> Result<()> {
        self.fence_compute_to_comm.record(self.compute)?;
        self.fence_compute_to_comm.wait(self.comm)?;
        rendezvous.wait_payload(self.rank, reduction, payload)?;
        self.fence_comm_to_compute.record(self.comm)?;
        self.fence_comm_to_compute.wait(self.compute)?;
        Ok(())
    }

    /// ring ReduceScatter：把本卡完整 [T,H] 列段部分和按行切 4 段
    /// 3 轮后本卡行段 receiver[r] = Σ_s P_s[G_r]；结果留在 delta 的本卡
    /// 行段视图内（其余行段为未完成中间值，不得消费）。
    fn rs_rows(
        &self,
        rendezvous: &CommRendezvous,
        reduction: u64,
        delta: DeviceSlice,
    ) -> Result<()> {
        if self.tokens % RANKS != 0 {
            return Err(Error::spec(format!(
                "rs_rows: token 数 {} 不能被 4 整除",
                self.tokens
            )));
        }
        let h = self.spec.hidden;
        let seg_bytes = (self.tokens / RANKS)
            .checked_mul(h)
            .and_then(|v| v.checked_mul(FP16_BYTES))
            .ok_or_else(|| Error::shape("rs_rows: 行段字节溢出"))?;
        let local_segs: [DeviceSlice; 4] =
            std::array::from_fn(|i| Self::offset(delta, i * seg_bytes, seg_bytes));
        let scratch = Self::prefix(self.entry(ScratchSlot::CommScratch)?, seg_bytes);
        self.reduce_payload(
            rendezvous,
            reduction,
            CollectivePayload::ReduceScatter {
                local_segs,
                scratch,
                seg_bytes,
            },
        )
    }

    /// AllGather：各 rank 送出 hidden 的自己的行段（[T/4,H]），收到
    /// 四段按 rank 序拼回完整 hidden [T,H]（原位 recv==hidden；native
    /// all_gather 内核跳过自身段复制，不发写-读竞态）。
    fn ag_hidden(
        &self,
        rendezvous: &CommRendezvous,
        reduction: u64,
        hidden: DeviceSlice,
    ) -> Result<()> {
        if self.tokens % RANKS != 0 {
            return Err(Error::spec(format!(
                "ag_hidden: token 数 {} 不能被 4 整除",
                self.tokens
            )));
        }
        let h = self.spec.hidden;
        let seg_bytes = (self.tokens / RANKS) * h * FP16_BYTES;
        let send = Self::offset(hidden, self.rank * seg_bytes, seg_bytes);
        self.reduce_payload(
            rendezvous,
            reduction,
            CollectivePayload::AllGather {
                send,
                recv: hidden,
                send_count: seg_bytes / FP16_BYTES,
            },
        )
    }

    /// 出错统一处理：先放行其余 rank，再附 rank 上下文。
    fn fail(&self, error: Error) -> Error {
        self.rendezvous().abort(self.rank);
        error.with_rank(self.rank)
    }

    /// refiner 文本态（build 阶段执行一次，结果缓存在 TextStates 槽位）。
    ///
    /// 每层 2 次 SUM（out_proj 后、fc2 后）走 rendezvous，归约 id 为
    /// `2·layer` 与 `2·layer + 1`（build 段 `0..refiner()`）。
    fn run_refiner(&self, rendezvous: &CommRendezvous) -> Result<()> {
        let spec = &self.spec;
        let l = self.text_tokens;
        let h = spec.hidden;
        let compute = self.compute;
        let l2 = l * h * FP16_BYTES;

        let text = self.entry(ScratchSlot::TextStates)?;
        let norm = Self::prefix(self.entry(ScratchSlot::Norm)?, l2);
        let qkv = Self::prefix(
            self.entry(ScratchSlot::Qkv)?,
            l * 3 * self.inner_local * FP16_BYTES,
        );
        let q = Self::prefix(
            self.entry(ScratchSlot::Q)?,
            l * self.inner_local * FP16_BYTES,
        );
        let k = Self::prefix(
            self.entry(ScratchSlot::K)?,
            l * self.inner_local * FP16_BYTES,
        );
        let v = Self::prefix(
            self.entry(ScratchSlot::V)?,
            l * self.inner_local * FP16_BYTES,
        );
        let attn_out = Self::prefix(
            self.entry(ScratchSlot::AttnOut)?,
            l * self.inner_local * FP16_BYTES,
        );
        let attn_delta = Self::prefix(self.entry(ScratchSlot::AttnDelta)?, l2);
        let fc1 = Self::prefix(
            self.entry(ScratchSlot::Fc1)?,
            l * 2 * self.ffn_local * FP16_BYTES,
        );
        let sw = Self::prefix(
            self.entry(ScratchSlot::SwigluOut)?,
            l * self.ffn_local * FP16_BYTES,
        );
        let ffn_delta = Self::prefix(self.entry(ScratchSlot::FfnDelta)?, l2);
        // refiner 零角度（前缀 [L, rh]）与 cu_seqlens [0, L] 已在 build 上传。
        let angles = Self::prefix(
            self.entry(ScratchSlot::Angles)?,
            l * self.rope_half * FP32_BYTES,
        );
        let cu = self.entry(ScratchSlot::CuSeqlens)?;

        // condition_proj（带 bias）：文本条件 → 文本态。
        linear::linear_scaled(
            &self.entry(ScratchSlot::Context)?,
            &self.top.condition_weight,
            &text,
            l,
            h,
            spec.text_dim,
            REFINER_SCALE,
            compute,
        )?;
        linear::add_bias_scaled(
            &text,
            &self.top.condition_bias,
            l,
            h,
            REFINER_SCALE,
            compute,
        )?;

        for layer in 0..spec.refiner_layers {
            let lv = &self.refiner_layers[layer];

            // 注意力支路（无调制、无 RoPE：零角度使旋转退化为恒等）。
            self.rms_norm(&text, &lv.norm1, &norm, l, h)?;
            linear::linear(&norm, &lv.qkv, &qkv, l, 3 * self.inner_local, h, compute)?;
            rope::prepare_qkv(
                &qkv,
                &lv.q_norm,
                &lv.k_norm,
                &angles,
                &q,
                &k,
                &v,
                l,
                spec.heads / RANKS,
                spec.head_dim,
                self.rope_half,
                NORM_EPS,
                compute,
            )?;
            attention::dense_sdpa(&q, &k, &v, &cu, &attn_out, l, spec.heads / RANKS, compute)?;
            linear::linear_scaled(
                &attn_out,
                &lv.out_proj,
                &attn_delta,
                l,
                h,
                self.inner_local,
                REFINER_SCALE,
                compute,
            )?;
            self.reduce(rendezvous, 2 * layer as u64, attn_delta, l * h)?;
            self.add_plain(&text, &attn_delta, &text, l * h)?;

            // FFN 支路（普通残差，无门控）。
            self.rms_norm(&text, &lv.norm2, &norm, l, h)?;
            linear::linear(&norm, &lv.fc1, &fc1, l, 2 * self.ffn_local, h, compute)?;
            ffn::swiglu(&fc1, &sw, l, self.ffn_local, compute)?;
            linear::linear_scaled(
                &sw,
                &lv.fc2,
                &ffn_delta,
                l,
                h,
                self.ffn_local,
                REFINER_SCALE,
                compute,
            )?;
            self.reduce(rendezvous, 2 * layer as u64 + 1, ffn_delta, l * h)?;
            self.add_plain(&text, &ffn_delta, &text, l * h)?;
        }

        // final_norm（原地）→ 文本态缓存至请求销毁。
        self.rms_norm(&text, &self.top.refiner_final_norm, &text, l, h)?;
        Ok(())
    }

    fn timesteps(&self, sigma: f32) -> StepTimesteps {
        let mut t = StepTimesteps::build(sigma, self.shift_video, self.shift_audio);
        if self.projected.is_empty() {
            t.values.truncate(1 + t.video.max(t.audio));
        }
        t
    }

    /// 一次采样步：组装 hidden → 逐层主干 → 终层，写本 rank vel 设备缓冲。
    fn step_inner(&self, sigma: f32, profile: bool) -> Result<()> {
        let rendezvous = self.rendezvous();
        let spec = &self.spec;
        let h = spec.hidden;
        let tokens = self.tokens;
        let compute = self.compute;
        let copy = self.copy;
        let gpu_latent = self.options.latent == LatentMode::GpuResident;

        if tokens > i32::MAX as usize {
            return Err(Error::shape(format!(
                "token 总数 {tokens} 超出设备算子 i32 维度上限"
            )));
        }

        let step_index = self.step_index.get();
        self.step_index.set(step_index + 1);
        let reduction_plan = ReductionPlan::new(spec.layers, spec.refiner_layers);
        let reduction_base = reduction_plan.step_reduction(step_index as usize, 0);
        let ring_base = reduction_plan.refiner()
            + (step_index as usize as u64) * reduction_plan.ring_kv_per_step();

        // --- 主机侧步量：时间步、调制行 ---
        let timesteps = self.timesteps(sigma);
        let time_embedding =
            timesteps.time_embedding(&self.t_table, spec.adaln_grid, spec.adaln_rank);
        let n_t = timesteps.values.len();
        let rows_main = layout_rows(&self.layout, &timesteps, &self.tags);
        let rows_head = layout_head_rows(&self.layout, &timesteps);

        let time_emb = Self::prefix(
            self.entry(ScratchSlot::TimeEmb)?,
            n_t * spec.adaln_rank * FP16_BYTES,
        );
        copy_h2d(&time_emb, &Self::f16_bytes(&time_embedding), copy)?;
        let rows = self.entry(ScratchSlot::Rows)?;
        copy_h2d(&rows, &i32_bytes(&rows_main), copy)?;
        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        copy_h2d(&rows_head_buf, &i32_bytes(&rows_head), copy)?;

        let [c, f, h_lat, w_lat] = self.video_shape;
        let [audio_c, sides, s_frames] = self.audio_shape;
        if !gpu_latent {
            // HostPack 对照路径：latent D2H，主机 pack，再 H2D 到 Pack 槽。
            let mut latent_v = vec![0u8; self.video_elements * FP16_BYTES];
            copy_d2h(&mut latent_v, &self.entry(ScratchSlot::LatentVideo)?, copy)?;
            let mut latent_a = vec![0u8; self.audio_elements * FP16_BYTES];
            copy_d2h(&mut latent_a, &self.entry(ScratchSlot::LatentAudio)?, copy)?;
            self.fence_copy_done.record(copy)?;
            self.fence_copy_done.sync()?;
            let packed_v =
                patch::pack_video(&Self::f32_from_f16_bytes(&latent_v), c, f, h_lat, w_lat);
            let packed_a = patch::pack_audio(
                &Self::f32_from_f16_bytes(&latent_a),
                audio_c,
                sides,
                s_frames,
            );
            copy_h2d(
                &self.entry(ScratchSlot::PackVideo)?,
                &Self::f16_bytes(&packed_v),
                copy,
            )?;
            copy_h2d(
                &self.entry(ScratchSlot::PackAudio)?,
                &Self::f16_bytes(&packed_a),
                copy,
            )?;
        }

        // --- 文本段 d2d（refiner 缓存 -> hidden 前段） ---
        copy_d2d(
            &Self::prefix(
                self.entry(ScratchSlot::Hidden)?,
                self.text_tokens * h * FP16_BYTES,
            ),
            &self.entry(ScratchSlot::TextStates)?,
            copy,
        )?;
        for (start, buf) in &self.projected {
            let dst = Self::offset(
                self.entry(ScratchSlot::Hidden)?,
                start * h * FP16_BYTES,
                buf.view().len(),
            );
            copy_d2d(&dst, &buf.view(), copy)?;
        }
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        // --- hidden 组装：音频/视频 patch 投影 ---
        // GpuResident：LatentVideo/LatentAudio 已是 patch-packed 序，直接
        // 作为 patch GEMM 输入（零 D2H/H2D/主机 pack）；HostPack 读 Pack 槽。
        let audio_segment = self.hidden_segment(SegmentKind::Audio)?;
        let audio_input = if gpu_latent {
            self.entry(ScratchSlot::LatentAudio)?
        } else {
            self.entry(ScratchSlot::PackAudio)?
        };
        linear::linear(
            &audio_input,
            &self.top.audio_patch_weight,
            &audio_segment,
            self.audio_rows,
            h,
            audio_c,
            compute,
        )?;
        linear::add_bias(
            &audio_segment,
            &self.top.audio_patch_bias,
            self.audio_rows,
            h,
            compute,
        )?;
        let video_segment = self.hidden_segment(SegmentKind::Video)?;
        let video_input = if gpu_latent {
            self.entry(ScratchSlot::LatentVideo)?
        } else {
            self.entry(ScratchSlot::PackVideo)?
        };
        linear::linear(
            &video_input,
            &self.top.video_patch_weight,
            &video_segment,
            self.video_rows,
            h,
            spec.video_patch_features(),
            compute,
        )?;
        linear::add_bias(
            &video_segment,
            &self.top.video_patch_bias,
            self.video_rows,
            h,
            compute,
        )?;

        // --- 主干逐层 ---
        let mut acc = PhaseTiming::default();
        acc.refiner_us = self.phases.get().refiner_us;
        let mod_rows = n_t * 3;
        let hidden = self.entry(ScratchSlot::Hidden)?;
        // 主干存在超过 65504 的残差离群值。表示为 s·hidden，后续每个残差
        // 投影使用同一 s，RMSNorm 的 ε 相应乘 s²，终层归一化后恢复原尺度。
        const S: f32 = MAIN_RESIDUAL_SCALE;
        const SW: f32 = 1.0 / 16.0;
        const EPS: f32 = MAIN_RESIDUAL_EPS;
        let status = unsafe {
            c::h3rt_scale_fp16(
                hidden.as_mut_ptr(),
                (hidden.len() / FP16_BYTES) as i64,
                S,
                compute,
            )
        };
        if !status.is_ok() {
            return Err(status_error(status, "DiT 残差缩放"));
        }

        let norm_out = self.entry(ScratchSlot::Norm)?;
        let qkv = self.entry(ScratchSlot::Qkv)?;
        let q = self.entry(ScratchSlot::Q)?;
        let k = self.entry(ScratchSlot::K)?;
        let v = self.entry(ScratchSlot::V)?;
        let attn_out = self.entry(ScratchSlot::AttnOut)?;
        let attn_delta = self.entry(ScratchSlot::AttnDelta)?;
        let fc1 = self.entry(ScratchSlot::Fc1)?;
        let sw = self.entry(ScratchSlot::SwigluOut)?;
        let ffn_delta = self.entry(ScratchSlot::FfnDelta)?;
        let rows_buf = self.entry(ScratchSlot::Rows)?;
        let angles = self.entry(ScratchSlot::Angles)?;
        let cu = self.entry(ScratchSlot::CuSeqlens)?;
        let mod_table = Self::prefix(
            self.entry(ScratchSlot::ModTable)?,
            mod_rows * 6 * h * FP16_BYTES,
        );
        // 整段基线可将下一层 norm1 融合进上一层 FFN 残差更新；临时 AdaLN
        // 表放在已消费的 fc1 前缀，容量不足的小规格自动走原两段路径。
        let prefuse_next_norm1 = fc1.len() >= mod_table.len();

        for layer in 0..spec.layers {
            let lv = &self.main_layers[layer];

            if self.options.graphs {
                // 无通信计算段 A = mod_table GEMM+bias、norm1、qkv GEMM
                // prepare_qkv、dense_sdpa、out_proj GEMM；段 B = gated_attn、
                // norm2、fc1、swiglu、fc2。首步 capture+launch，后续 launch；
                // 图形段内绕过 Timer（图重放无法在同一流内插事件计时）。
                let cache = self.graphs.as_ref().expect("graphs 开启时必有 GraphCache");
                let plan_a =
                    GraphPlan::new(&self.graph_shape, "layer_seg_a").tagged((layer as u64) * 2);
                let seg_a_start = Instant::now();
                if !cache.has(&plan_a) {
                    cache.capture(compute, &plan_a, || {
                        linear::linear(
                            &time_emb,
                            &lv.adaln_weight,
                            &mod_table,
                            n_t,
                            18 * h,
                            spec.adaln_rank,
                            compute,
                        )?;
                        linear::add_bias(&mod_table, &lv.adaln_bias, n_t, 18 * h, compute)?;
                        norm::modulated_rms(
                            &hidden, &lv.norm1, &mod_table, &rows_buf, &norm_out, tokens, h,
                            mod_rows, 1, 0, EPS, compute,
                        )?;
                        linear::linear(
                            &norm_out,
                            &lv.qkv,
                            &qkv,
                            tokens,
                            3 * self.inner_local,
                            h,
                            compute,
                        )?;
                        rope::prepare_qkv(
                            &qkv,
                            &lv.q_norm,
                            &lv.k_norm,
                            &angles,
                            &q,
                            &k,
                            &v,
                            tokens,
                            spec.heads / RANKS,
                            spec.head_dim,
                            self.rope_half,
                            NORM_EPS,
                            compute,
                        )?;
                        attention::dense_sdpa(
                            &q,
                            &k,
                            &v,
                            &cu,
                            &attn_out,
                            tokens,
                            spec.heads / RANKS,
                            compute,
                        )?;
                        linear::linear_scaled(
                            &attn_out,
                            &lv.out_proj,
                            &attn_delta,
                            tokens,
                            h,
                            self.inner_local,
                            S,
                            compute,
                        )?;
                        Ok(())
                    })?;
                }
                cache.launch(&plan_a, compute)?;
                acc.qkv_us += seg_a_start.elapsed().as_secs_f32() * 1e6;

                let comm_start = Instant::now();
                self.reduce(
                    rendezvous,
                    reduction_base + 2 * layer as u64,
                    attn_delta,
                    tokens * h,
                )?;
                acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

                let plan_b =
                    GraphPlan::new(&self.graph_shape, "layer_seg_b").tagged((layer as u64) * 2 + 1);
                let seg_b_start = Instant::now();
                if !cache.has(&plan_b) {
                    cache.capture(compute, &plan_b, || {
                        residual::add_gated(
                            &hidden,
                            &attn_delta,
                            &mod_table,
                            &rows_buf,
                            tokens,
                            h,
                            mod_rows,
                            2,
                            compute,
                        )?;
                        norm::modulated_rms(
                            &hidden, &lv.norm2, &mod_table, &rows_buf, &norm_out, tokens, h,
                            mod_rows, 4, 3, EPS, compute,
                        )?;
                        linear::linear(
                            &norm_out,
                            &lv.fc1,
                            &fc1,
                            tokens,
                            2 * self.ffn_local,
                            h,
                            compute,
                        )?;
                        ffn::swiglu_scaled(&fc1, &sw, tokens, self.ffn_local, SW, compute)?;
                        linear::linear_scaled(
                            &sw,
                            &lv.fc2,
                            &ffn_delta,
                            tokens,
                            h,
                            self.ffn_local,
                            S / SW,
                            compute,
                        )?;
                        Ok(())
                    })?;
                }
                cache.launch(&plan_b, compute)?;
                acc.ffn_us += seg_b_start.elapsed().as_secs_f32() * 1e6;

                let comm_start = Instant::now();
                self.reduce(
                    rendezvous,
                    reduction_base + 2 * layer as u64 + 1,
                    ffn_delta,
                    tokens * h,
                )?;
                acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;
                residual::add_gated(
                    &hidden, &ffn_delta, &mod_table, &rows_buf, tokens, h, mod_rows, 5, compute,
                )?;
                continue;
            }

            if self.options.ring_kv {
                // 局部 heads partial (m/l/o) -> 3 跳 ring 交换 -> 属主布局
                // 在线归并全头输出 -> pack 本 rank 属主头 -> out_proj。
                linear::linear(
                    &time_emb,
                    &lv.adaln_weight,
                    &mod_table,
                    n_t,
                    18 * h,
                    spec.adaln_rank,
                    compute,
                )?;
                linear::add_bias(&mod_table, &lv.adaln_bias, n_t, 18 * h, compute)?;

                self.timer_qkv.start(compute)?;
                norm::modulated_rms(
                    &hidden, &lv.norm1, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 1,
                    0, EPS, compute,
                )?;
                linear::linear(
                    &norm_out,
                    &lv.qkv,
                    &qkv,
                    tokens,
                    3 * self.inner_local,
                    h,
                    compute,
                )?;
                self.timer_qkv.stop(compute)?;
                acc.qkv_us += self.timer_qkv.elapsed_us()?;

                self.timer_sdpa.start(compute)?;
                let heads_local = spec.heads / RANKS;
                rope::prepare_qkv(
                    &qkv,
                    &lv.q_norm,
                    &lv.k_norm,
                    &angles,
                    &q,
                    &k,
                    &v,
                    tokens,
                    heads_local,
                    spec.head_dim,
                    self.rope_half,
                    NORM_EPS,
                    compute,
                )?;
                let ring_m = self.entry(ScratchSlot::RingM)?;
                let ring_l = self.entry(ScratchSlot::RingL)?;
                let ring_o = self.entry(ScratchSlot::RingO)?;
                let merge_out = self.entry(ScratchSlot::RingMergeOut)?;
                let m_slot_elems = tokens * heads_local;
                let m_slot_bytes = m_slot_elems * FP32_BYTES;
                let o_slot_bytes = m_slot_elems * spec.head_dim * FP16_BYTES;
                let m_own = Self::offset(ring_m, self.rank * m_slot_bytes, m_slot_bytes);
                let l_own = Self::offset(ring_l, self.rank * m_slot_bytes, m_slot_bytes);
                let o_own = Self::offset(ring_o, self.rank * o_slot_bytes, o_slot_bytes);
                let scale = 1.0f32 / (spec.head_dim as f32).sqrt();
                let status = unsafe {
                    h3rt_sdpa_partial_fp16(
                        q.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        m_own.as_mut_ptr(),
                        l_own.as_mut_ptr(),
                        o_own.as_mut_ptr(),
                        tokens as i32,
                        heads_local as i32,
                        spec.head_dim as i32,
                        scale,
                        compute.as_raw(),
                    )
                };
                if status != H3rtStatus::H3RT_OK {
                    return Err(crate::runtime::ffi::h3rt_status_error(
                        status,
                        "h3rt_sdpa_partial_fp16",
                    ));
                }
                let slot_view = |buf: DeviceSlice, slot: usize, bytes: usize| {
                    Self::offset(buf, slot * bytes, bytes)
                };
                let m_slots: [DeviceSlice; 4] =
                    std::array::from_fn(|slot| slot_view(ring_m, slot, m_slot_bytes));
                let l_slots: [DeviceSlice; 4] =
                    std::array::from_fn(|slot| slot_view(ring_l, slot, m_slot_bytes));
                let o_slots: [DeviceSlice; 4] =
                    std::array::from_fn(|slot| slot_view(ring_o, slot, o_slot_bytes));
                let ring_reduction = ring_base + (layer as u64) * 3;
                let comm_start = Instant::now();
                self.reduce_payload(
                    rendezvous,
                    ring_reduction,
                    CollectivePayload::RingExchange {
                        m: m_slots,
                        l: l_slots,
                        o: o_slots,
                        m_bytes: m_slot_bytes,
                        l_bytes: m_slot_bytes,
                        o_bytes: o_slot_bytes,
                    },
                )?;
                acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

                let status = unsafe {
                    h3rt_ring_kv_merge_fp16(
                        ring_m.as_ptr(),
                        ring_l.as_ptr(),
                        ring_o.as_ptr(),
                        merge_out.as_mut_ptr(),
                        tokens as i32,
                        spec.heads as i32,
                        spec.head_dim as i32,
                        heads_local as i32,
                        compute.as_raw(),
                    )
                };
                if status != H3rtStatus::H3RT_OK {
                    return Err(crate::runtime::ffi::h3rt_status_error(
                        status,
                        "h3rt_ring_kv_merge_fp16",
                    ));
                }
                let status = unsafe {
                    h3rt_ring_kv_pack_local_fp16(
                        merge_out.as_ptr(),
                        attn_out.as_mut_ptr(),
                        tokens as i32,
                        spec.heads as i32,
                        spec.head_dim as i32,
                        heads_local as i32,
                        self.rank as i32,
                        compute.as_raw(),
                    )
                };
                if status != H3rtStatus::H3RT_OK {
                    return Err(crate::runtime::ffi::h3rt_status_error(
                        status,
                        "h3rt_ring_kv_pack_local_fp16",
                    ));
                }
                linear::linear_scaled(
                    &attn_out,
                    &lv.out_proj,
                    &attn_delta,
                    tokens,
                    h,
                    self.inner_local,
                    S,
                    compute,
                )?;
                self.timer_sdpa.stop(compute)?;
                acc.sdpa_us += self.timer_sdpa.elapsed_us()?;

                let comm_start = Instant::now();
                self.reduce(rendezvous, ring_reduction + 1, attn_delta, tokens * h)?;
                acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;
                residual::add_gated(
                    &hidden,
                    &attn_delta,
                    &mod_table,
                    &rows_buf,
                    tokens,
                    h,
                    mod_rows,
                    2,
                    compute,
                )?;

                self.timer_ffn.start(compute)?;
                norm::modulated_rms(
                    &hidden, &lv.norm2, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 4,
                    3, EPS, compute,
                )?;
                linear::linear(
                    &norm_out,
                    &lv.fc1,
                    &fc1,
                    tokens,
                    2 * self.ffn_local,
                    h,
                    compute,
                )?;
                ffn::swiglu_scaled(&fc1, &sw, tokens, self.ffn_local, SW, compute)?;
                linear::linear_scaled(
                    &sw,
                    &lv.fc2,
                    &ffn_delta,
                    tokens,
                    h,
                    self.ffn_local,
                    S / SW,
                    compute,
                )?;
                self.timer_ffn.stop(compute)?;
                acc.ffn_us += self.timer_ffn.elapsed_us()?;

                let comm_start = Instant::now();
                self.reduce(rendezvous, ring_reduction + 2, ffn_delta, tokens * h)?;
                acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;
                residual::add_gated(
                    &hidden, &ffn_delta, &mod_table, &rows_buf, tokens, h, mod_rows, 5, compute,
                )?;
                continue;
            }

            // 整段基线：mod_table = linear(time_embedding, adaln_proj) + bias。
            // 第 0 层在此计算 AdaLN 与 norm1；后续层的 FFN 残差门控与 norm1
            // 已在上层末尾融合成一次内核，这里只消费已写好的 norm_out。
            let norm1_already = prefuse_next_norm1 && layer > 0;
            if !norm1_already {
                linear::linear(
                    &time_emb,
                    &lv.adaln_weight,
                    &mod_table,
                    n_t,
                    18 * h,
                    spec.adaln_rank,
                    compute,
                )?;
                linear::add_bias(&mod_table, &lv.adaln_bias, n_t, 18 * h, compute)?;
                if profile {
                    self.timer_qkv.start(compute)?;
                }
                norm::modulated_rms(
                    &hidden, &lv.norm1, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 1,
                    0, EPS, compute,
                )?;
            } else if profile {
                self.timer_qkv.start(compute)?;
            }
            linear::linear(
                &norm_out,
                &lv.qkv,
                &qkv,
                tokens,
                3 * self.inner_local,
                h,
                compute,
            )?;
            if profile {
                self.timer_qkv.stop(compute)?;
                acc.qkv_us += self.timer_qkv.elapsed_us()?;
            }

            if profile {
                self.timer_sdpa.start(compute)?;
            }
            rope::prepare_qkv(
                &qkv,
                &lv.q_norm,
                &lv.k_norm,
                &angles,
                &q,
                &k,
                &v,
                tokens,
                spec.heads / RANKS,
                spec.head_dim,
                self.rope_half,
                NORM_EPS,
                compute,
            )?;
            if let Some(tau) = self.sol_tau {
                // 整段模式的 AttnOut 可能复用 Qkv 前 1/3。路由表在输出写回
                // 期间仍会被其他 CTA 读取，只能复用 prepare_qkv 消费后的尾部。
                let offset = attn_out.len();
                let scratch = Self::offset(qkv, offset, qkv.len() - offset);
                crate::ops::flash::sol_attention(
                    &q,
                    &k,
                    &v,
                    &attn_out,
                    tokens,
                    spec.heads / RANKS,
                    compute,
                    tokens - self.video_rows,
                    tau,
                    &scratch,
                )?;
            } else {
                crate::ops::flash::temporal_attention(
                    &q,
                    &k,
                    &v,
                    &attn_out,
                    tokens,
                    spec.heads / RANKS,
                    compute,
                    self.temporal_radius
                        .map(|r| (tokens - self.video_rows, self.video_rows / f, r)),
                )?;
            }
            if profile {
                self.timer_sdpa.stop(compute)?;
                acc.sdpa_us += self.timer_sdpa.elapsed_us()?;
            }

            if profile {
                self.timer_out_proj.start(compute)?;
            }
            linear::linear_scaled(
                &attn_out,
                &lv.out_proj,
                &attn_delta,
                tokens,
                h,
                self.inner_local,
                S,
                compute,
            )?;
            if profile {
                self.timer_out_proj.stop(compute)?;
                acc.out_proj_us += self.timer_out_proj.elapsed_us()?;
            }

            let comm_start = Instant::now();
            self.reduce(
                rendezvous,
                reduction_base + 2 * layer as u64,
                attn_delta,
                tokens * h,
            )?;
            acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

            if profile {
                self.timer_ffn.start(compute)?;
            }
            // AttnDelta 可能与 Norm 同址。QKV 已消费，取其前缀作为独立 FFN 输入。
            let ffn_input = if qkv.len() >= norm_out.len() {
                let dst = Self::prefix(qkv, norm_out.len());
                residual::fused_gated_add_rms(
                    &hidden,
                    &attn_delta,
                    &mod_table,
                    &rows_buf,
                    &lv.norm2,
                    &dst,
                    tokens,
                    h,
                    mod_rows,
                    2,
                    4,
                    3,
                    EPS,
                    compute,
                )?;
                dst
            } else {
                residual::add_gated(
                    &hidden,
                    &attn_delta,
                    &mod_table,
                    &rows_buf,
                    tokens,
                    h,
                    mod_rows,
                    2,
                    compute,
                )?;
                norm::modulated_rms(
                    &hidden, &lv.norm2, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 4,
                    3, EPS, compute,
                )?;
                norm_out
            };
            linear::linear(
                &ffn_input,
                &lv.fc1,
                &fc1,
                tokens,
                2 * self.ffn_local,
                h,
                compute,
            )?;
            ffn::swiglu_scaled(&fc1, &sw, tokens, self.ffn_local, SW, compute)?;
            linear::linear_scaled(
                &sw,
                &lv.fc2,
                &ffn_delta,
                tokens,
                h,
                self.ffn_local,
                S / SW,
                compute,
            )?;
            if profile {
                self.timer_ffn.stop(compute)?;
                acc.ffn_us += self.timer_ffn.elapsed_us()?;
            }

            // 将 FFN 残差门控与下一层 norm1 融合：先把下一层 AdaLN
            // 表算入临时前缀（fc1 已消费），归约后同时读取旧表 gate5 与
            // 新表 scale1/shift0，最后把新表复制回 ModTable 供下一层使用。
            let fuse_next_norm1 = prefuse_next_norm1 && layer + 1 < spec.layers;
            if fuse_next_norm1 {
                let next_lv = &self.main_layers[layer + 1];
                let next_mod_table = Self::prefix(fc1, mod_table.len());
                linear::linear(
                    &time_emb,
                    &next_lv.adaln_weight,
                    &next_mod_table,
                    n_t,
                    18 * h,
                    spec.adaln_rank,
                    compute,
                )?;
                linear::add_bias(&next_mod_table, &next_lv.adaln_bias, n_t, 18 * h, compute)?;
            }

            let comm_start = Instant::now();
            self.reduce(
                rendezvous,
                reduction_base + 2 * layer as u64 + 1,
                ffn_delta,
                tokens * h,
            )?;
            acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;

            if fuse_next_norm1 {
                let next_lv = &self.main_layers[layer + 1];
                let next_mod_table = Self::prefix(fc1, mod_table.len());
                if profile {
                    self.timer_qkv.start(compute)?;
                }
                residual::fused_gated_add_rms_split(
                    &hidden,
                    &ffn_delta,
                    &next_mod_table,
                    &mod_table,
                    &rows_buf,
                    &next_lv.norm1,
                    &norm_out,
                    tokens,
                    h,
                    mod_rows,
                    5,
                    1,
                    0,
                    EPS,
                    compute,
                )?;
                copy_d2d(&mod_table, &next_mod_table, compute)?;
                if profile {
                    self.timer_qkv.stop(compute)?;
                    acc.qkv_us += self.timer_qkv.elapsed_us()?;
                }
            } else {
                residual::add_gated(
                    &hidden, &ffn_delta, &mod_table, &rows_buf, tokens, h, mod_rows, 5, compute,
                )?;
            }
        }

        // --- 终层：主机算终层调制（f64 内积，与 head.rs 一致） ---
        let modulation = host_linear(
            &time_embedding,
            &self.final_adaln_weight,
            Some(&self.final_adaln_bias),
            spec.adaln_rank,
            2 * h,
        );
        let head_mod = expand_head_modulation(&modulation, n_t, h);
        let head_mod_table = Self::prefix(
            self.entry(ScratchSlot::HeadModTable)?,
            n_t * 6 * h * FP16_BYTES,
        );
        copy_h2d(&head_mod_table, &f16_bytes_from_bits(&head_mod), copy)?;
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        norm::modulated_rms(
            &hidden,
            &self.top.final_norm,
            &head_mod_table,
            &rows_head_buf,
            &norm_out,
            tokens,
            h,
            n_t,
            1,
            0,
            EPS,
            compute,
        )?;

        let video_out_rows = spec.video_patch_features() * spec.video_out_heads;
        let video_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Video).start * h * FP16_BYTES,
            self.video_rows * h * FP16_BYTES,
        );
        linear::linear(
            &video_modulated,
            &self.top.video_out_weight,
            &self.entry(ScratchSlot::VelVideo)?,
            self.video_rows,
            video_out_rows,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelVideo)?,
            &self.top.video_out_bias,
            self.video_rows,
            video_out_rows,
            compute,
        )?;
        let audio_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Audio).start * h * FP16_BYTES,
            self.audio_rows * h * FP16_BYTES,
        );
        linear::linear(
            &audio_modulated,
            &self.top.audio_out_weight,
            &self.entry(ScratchSlot::VelAudio)?,
            self.audio_rows,
            spec.audio_channels,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelAudio)?,
            &self.top.audio_out_bias,
            self.audio_rows,
            spec.audio_channels,
            compute,
        )?;

        self.phases.set(acc);
        Ok(())
    }

    /// 一次采样步。
    ///
    /// 与 `step_inner` 的差异只在主干逐层段：qkv/sdpa 仍整段（全序列
    /// KV 不切，注意力语义不变），out_proj 与 ffn 支路按 `plan.chunks`
    /// 的行段分块——局部列段部分和写入完整缓冲的对应行段 → 该段一次
    /// 原地 SUM（一个 reduction id，`ReductionPlan::chunked_id`）→ fence
    /// → 行段门控残差 → 下一段。mod_table 与终层仍整段。
    ///
    /// 锁步安全：每段一个 id，四 rank 到齐序与 driver 提交序一致
    ///（层序 × [attn 支路全段, ffn 支路全段] × 段序），id 全局严格
    /// 单调；本函数不 drive，只 wait。
    ///
    /// 重叠说明（如实标注）：`PipelinePlan::OVERLAP = 1` 是目标事件序
    ///（`chunk_event_order`）；单 worker 主机线程下，段 c+1 的入队发生
    /// 在段 c 的 rendezvous 返回之后（到齐登记必须严格按 id 顺序，
    /// 协议不允许预留未来 id），设备级“下一块计算 ∥ 上一块通信”未在本
    /// 轮物化——分段收益是单消息变小与更细的同步粒度，实测收益属。
    ///
    /// 错误条件：同 `step_inner`（并先调用 `rendezvous.abort(rank)` 放行
    /// 其余 rank）。
    fn step_inner_chunked(&self, sigma: f32, plan: &PipelinePlan) -> Result<()> {
        let rendezvous = self.rendezvous();
        let spec = &self.spec;
        let h = spec.hidden;
        let tokens = self.tokens;
        let compute = self.compute;
        let copy = self.copy;

        if tokens > i32::MAX as usize {
            return Err(Error::shape(format!(
                "token 总数 {tokens} 超出设备算子 i32 维度上限"
            )));
        }

        // 步编号与分段：段 id = chunked_id(step, layer, branch, chunk, C)。
        let step_index = self.step_index.get();
        self.step_index.set(step_index + 1);
        let reduction_plan = ReductionPlan::new(spec.layers, spec.refiner_layers);
        let chunks = plan.chunks(tokens);
        let per_branch_chunks = chunks.len();

        // --- 前序段与 step_inner 完全一致（时间步/小量上传/pack/hidden 组装） ---
        let timesteps = self.timesteps(sigma);
        let time_embedding =
            timesteps.time_embedding(&self.t_table, spec.adaln_grid, spec.adaln_rank);
        let n_t = timesteps.values.len();
        let rows_main = layout_rows(&self.layout, &timesteps, &self.tags);
        let rows_head = layout_head_rows(&self.layout, &timesteps);

        let time_emb = Self::prefix(
            self.entry(ScratchSlot::TimeEmb)?,
            n_t * spec.adaln_rank * FP16_BYTES,
        );
        copy_h2d(&time_emb, &Self::f16_bytes(&time_embedding), copy)?;
        let rows = self.entry(ScratchSlot::Rows)?;
        copy_h2d(&rows, &i32_bytes(&rows_main), copy)?;
        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        copy_h2d(&rows_head_buf, &i32_bytes(&rows_head), copy)?;

        let [c, f, h_lat, w_lat] = self.video_shape;
        let [audio_c, sides, s_frames] = self.audio_shape;
        let gpu_latent = self.options.latent == LatentMode::GpuResident;
        if !gpu_latent {
            // HostPack 对照路径：latent D2H + 主机 pack + H2D。
            let mut latent_v = vec![0u8; self.video_elements * FP16_BYTES];
            copy_d2h(&mut latent_v, &self.entry(ScratchSlot::LatentVideo)?, copy)?;
            let mut latent_a = vec![0u8; self.audio_elements * FP16_BYTES];
            copy_d2h(&mut latent_a, &self.entry(ScratchSlot::LatentAudio)?, copy)?;
            self.fence_copy_done.record(copy)?;
            self.fence_copy_done.sync()?;
            let packed_v =
                patch::pack_video(&Self::f32_from_f16_bytes(&latent_v), c, f, h_lat, w_lat);
            let packed_a = patch::pack_audio(
                &Self::f32_from_f16_bytes(&latent_a),
                audio_c,
                sides,
                s_frames,
            );
            copy_h2d(
                &self.entry(ScratchSlot::PackVideo)?,
                &Self::f16_bytes(&packed_v),
                copy,
            )?;
            copy_h2d(
                &self.entry(ScratchSlot::PackAudio)?,
                &Self::f16_bytes(&packed_a),
                copy,
            )?;
        }

        copy_d2d(
            &Self::prefix(
                self.entry(ScratchSlot::Hidden)?,
                self.text_tokens * h * FP16_BYTES,
            ),
            &self.entry(ScratchSlot::TextStates)?,
            copy,
        )?;
        for (start, buf) in &self.projected {
            let dst = Self::offset(
                self.entry(ScratchSlot::Hidden)?,
                start * h * FP16_BYTES,
                buf.view().len(),
            );
            copy_d2d(&dst, &buf.view(), copy)?;
        }
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        let audio_segment = self.hidden_segment(SegmentKind::Audio)?;
        let audio_input = if gpu_latent {
            self.entry(ScratchSlot::LatentAudio)?
        } else {
            self.entry(ScratchSlot::PackAudio)?
        };
        linear::linear(
            &audio_input,
            &self.top.audio_patch_weight,
            &audio_segment,
            self.audio_rows,
            h,
            audio_c,
            compute,
        )?;
        linear::add_bias(
            &audio_segment,
            &self.top.audio_patch_bias,
            self.audio_rows,
            h,
            compute,
        )?;
        let video_segment = self.hidden_segment(SegmentKind::Video)?;
        let video_input = if gpu_latent {
            self.entry(ScratchSlot::LatentVideo)?
        } else {
            self.entry(ScratchSlot::PackVideo)?
        };
        linear::linear(
            &video_input,
            &self.top.video_patch_weight,
            &video_segment,
            self.video_rows,
            h,
            spec.video_patch_features(),
            compute,
        )?;
        linear::add_bias(
            &video_segment,
            &self.top.video_patch_bias,
            self.video_rows,
            h,
            compute,
        )?;

        // --- 主干逐层：qkv/sdpa 整段，attn/ffn 支路按行段分块 ---
        let mut acc = PhaseTiming::default();
        acc.refiner_us = self.phases.get().refiner_us;
        let mod_rows = n_t * 3;
        let hidden = self.entry(ScratchSlot::Hidden)?;
        let norm_out = self.entry(ScratchSlot::Norm)?;
        let qkv = self.entry(ScratchSlot::Qkv)?;
        let q = self.entry(ScratchSlot::Q)?;
        let k = self.entry(ScratchSlot::K)?;
        let v = self.entry(ScratchSlot::V)?;
        let attn_out = self.entry(ScratchSlot::AttnOut)?;
        let attn_delta = self.entry(ScratchSlot::AttnDelta)?;
        let fc1 = self.entry(ScratchSlot::Fc1)?;
        let sw = self.entry(ScratchSlot::SwigluOut)?;
        let ffn_delta = self.entry(ScratchSlot::FfnDelta)?;
        let rows = self.entry(ScratchSlot::Rows)?;
        let angles = self.entry(ScratchSlot::Angles)?;
        let cu = self.entry(ScratchSlot::CuSeqlens)?;
        let mod_table = Self::prefix(
            self.entry(ScratchSlot::ModTable)?,
            mod_rows * 6 * h * FP16_BYTES,
        );

        for layer in 0..spec.layers {
            let lv = &self.main_layers[layer];

            // mod_table 整段（n_t 行，复制权重，不归约）。
            linear::linear(
                &time_emb,
                &lv.adaln_weight,
                &mod_table,
                n_t,
                18 * h,
                spec.adaln_rank,
                compute,
            )?;
            linear::add_bias(&mod_table, &lv.adaln_bias, n_t, 18 * h, compute)?;

            // qkv 阶段整段（全序列 KV 不切）。
            self.timer_qkv.start(compute)?;
            norm::modulated_rms(
                &hidden, &lv.norm1, &mod_table, &rows, &norm_out, tokens, h, mod_rows, 1, 0,
                NORM_EPS, compute,
            )?;
            linear::linear(
                &norm_out,
                &lv.qkv,
                &qkv,
                tokens,
                3 * self.inner_local,
                h,
                compute,
            )?;
            self.timer_qkv.stop(compute)?;
            acc.qkv_us += self.timer_qkv.elapsed_us()?;

            // sdpa 阶段整段（每卡 heads/4 完整头，全序列双向）。
            self.timer_sdpa.start(compute)?;
            rope::prepare_qkv(
                &qkv,
                &lv.q_norm,
                &lv.k_norm,
                &angles,
                &q,
                &k,
                &v,
                tokens,
                spec.heads / RANKS,
                spec.head_dim,
                self.rope_half,
                NORM_EPS,
                compute,
            )?;
            attention::dense_sdpa(
                &q,
                &k,
                &v,
                &cu,
                &attn_out,
                tokens,
                spec.heads / RANKS,
                compute,
            )?;
            self.timer_sdpa.stop(compute)?;
            acc.sdpa_us += self.timer_sdpa.elapsed_us()?;

            // attn 支路按行段分块：out_proj 行段 GEMM → 段 SUM → 行段门控。
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                let start = chunk.start;
                let crows = chunk.len();
                let attn_out_seg = Self::offset(
                    attn_out,
                    start * self.inner_local * FP16_BYTES,
                    crows * self.inner_local * FP16_BYTES,
                );
                let attn_delta_seg =
                    Self::offset(attn_delta, start * h * FP16_BYTES, crows * h * FP16_BYTES);
                self.timer_out_proj.start(compute)?;
                linear::linear(
                    &attn_out_seg,
                    &lv.out_proj,
                    &attn_delta_seg,
                    crows,
                    h,
                    self.inner_local,
                    compute,
                )?;
                self.timer_out_proj.stop(compute)?;
                acc.out_proj_us += self.timer_out_proj.elapsed_us()?;

                let reduction = reduction_plan.chunked_id(
                    step_index as usize,
                    layer,
                    0,
                    chunk_index,
                    per_branch_chunks,
                )?;
                let comm_start = Instant::now();
                self.reduce(rendezvous, reduction, attn_delta_seg, crows * h)?;
                acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

                let hidden_seg =
                    Self::offset(hidden, start * h * FP16_BYTES, crows * h * FP16_BYTES);
                let rows_seg = Self::offset(rows, start * I32_BYTES, crows * I32_BYTES);
                residual::add_gated(
                    &hidden_seg,
                    &attn_delta_seg,
                    &mod_table,
                    &rows_seg,
                    crows,
                    h,
                    mod_rows,
                    2,
                    compute,
                )?;
            }

            // ffn 支路按行段分块：norm2 行段 → fc1/swiglu/fc2 行段 → 段 SUM → 行段门控。
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                let start = chunk.start;
                let crows = chunk.len();
                let hidden_seg =
                    Self::offset(hidden, start * h * FP16_BYTES, crows * h * FP16_BYTES);
                let norm_seg =
                    Self::offset(norm_out, start * h * FP16_BYTES, crows * h * FP16_BYTES);
                let fc1_seg = Self::offset(
                    fc1,
                    start * 2 * self.ffn_local * FP16_BYTES,
                    crows * 2 * self.ffn_local * FP16_BYTES,
                );
                let sw_seg = Self::offset(
                    sw,
                    start * self.ffn_local * FP16_BYTES,
                    crows * self.ffn_local * FP16_BYTES,
                );
                let ffn_delta_seg =
                    Self::offset(ffn_delta, start * h * FP16_BYTES, crows * h * FP16_BYTES);
                let rows_seg = Self::offset(rows, start * I32_BYTES, crows * I32_BYTES);

                self.timer_ffn.start(compute)?;
                norm::modulated_rms(
                    &hidden_seg,
                    &lv.norm2,
                    &mod_table,
                    &rows_seg,
                    &norm_seg,
                    crows,
                    h,
                    mod_rows,
                    4,
                    3,
                    NORM_EPS,
                    compute,
                )?;
                linear::linear(
                    &norm_seg,
                    &lv.fc1,
                    &fc1_seg,
                    crows,
                    2 * self.ffn_local,
                    h,
                    compute,
                )?;
                ffn::swiglu(&fc1_seg, &sw_seg, crows, self.ffn_local, compute)?;
                linear::linear(
                    &sw_seg,
                    &lv.fc2,
                    &ffn_delta_seg,
                    crows,
                    h,
                    self.ffn_local,
                    compute,
                )?;
                self.timer_ffn.stop(compute)?;
                acc.ffn_us += self.timer_ffn.elapsed_us()?;

                let reduction = reduction_plan.chunked_id(
                    step_index as usize,
                    layer,
                    1,
                    chunk_index,
                    per_branch_chunks,
                )?;
                let comm_start = Instant::now();
                self.reduce(rendezvous, reduction, ffn_delta_seg, crows * h)?;
                acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;

                residual::add_gated(
                    &hidden_seg,
                    &ffn_delta_seg,
                    &mod_table,
                    &rows_seg,
                    crows,
                    h,
                    mod_rows,
                    5,
                    compute,
                )?;
            }
        }

        // --- 终层：与 step_inner 完全一致（整段） ---
        let modulation = host_linear(
            &time_embedding,
            &self.final_adaln_weight,
            Some(&self.final_adaln_bias),
            spec.adaln_rank,
            2 * h,
        );
        let head_mod = expand_head_modulation(&modulation, n_t, h);
        let head_mod_table = Self::prefix(
            self.entry(ScratchSlot::HeadModTable)?,
            n_t * 6 * h * FP16_BYTES,
        );
        copy_h2d(&head_mod_table, &f16_bytes_from_bits(&head_mod), copy)?;
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        norm::modulated_rms(
            &hidden,
            &self.top.final_norm,
            &head_mod_table,
            &rows_head_buf,
            &norm_out,
            tokens,
            h,
            n_t,
            1,
            0,
            NORM_EPS,
            compute,
        )?;

        let video_out_rows = spec.video_patch_features() * spec.video_out_heads;
        let video_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Video).start * h * FP16_BYTES,
            self.video_rows * h * FP16_BYTES,
        );
        linear::linear(
            &video_modulated,
            &self.top.video_out_weight,
            &self.entry(ScratchSlot::VelVideo)?,
            self.video_rows,
            video_out_rows,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelVideo)?,
            &self.top.video_out_bias,
            self.video_rows,
            video_out_rows,
            compute,
        )?;
        let audio_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Audio).start * h * FP16_BYTES,
            self.audio_rows * h * FP16_BYTES,
        );
        linear::linear(
            &audio_modulated,
            &self.top.audio_out_weight,
            &self.entry(ScratchSlot::VelAudio)?,
            self.audio_rows,
            spec.audio_channels,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelAudio)?,
            &self.top.audio_out_bias,
            self.audio_rows,
            spec.audio_channels,
            compute,
        )?;

        self.phases.set(acc);
        Ok(())
    }

    /// RsAg / SeqParallel 共用执行器：每层全序列 qkv/sdpa/out_proj
    /// out_proj 局部列段部分和按行 ReduceScatter -> 本卡行段 gated 残差 ->
    /// AllGather 重建 full hidden -> 全序列 FFN -> ReduceScatter -> 本卡行段
    /// gated 残差 -> AllGather（RsAg 每层结尾；SeqParallel 下一层开头，并在
    /// 最后一层后补终层 AG）。两种模式数值语义一致且与整段 SUM 基线等价，
    /// 差异在集合顺序与通信/激活布局
    /// AG,RS,AG,RS + 终层 AG，每步 4L+1 个 id）。本函数只登记负载并等待，
    /// 唯一提交者是 engine driver。
    fn step_inner_sharded(&self, sigma: f32, seq_parallel: bool) -> Result<()> {
        let rendezvous = self.rendezvous();
        let spec = &self.spec;
        let h = spec.hidden;
        let tokens = self.tokens;
        let compute = self.compute;
        let copy = self.copy;
        let gpu_latent = self.options.latent == LatentMode::GpuResident;
        if tokens % RANKS != 0 {
            return Err(Error::spec(format!(
                "step_inner_sharded: token 数 {tokens} 不能被 4 整除"
            )));
        }
        if tokens > i32::MAX as usize {
            return Err(Error::shape(format!(
                "token 总数 {tokens} 超出设备算子 i32 维度上限"
            )));
        }
        let step_index = self.step_index.get();
        self.step_index.set(step_index + 1);
        let plan = ReductionPlan::new(spec.layers, spec.refiner_layers);

        let timesteps = self.timesteps(sigma);
        let time_embedding =
            timesteps.time_embedding(&self.t_table, spec.adaln_grid, spec.adaln_rank);
        let n_t = timesteps.values.len();
        let rows_main = layout_rows(&self.layout, &timesteps, &self.tags);
        let rows_head = layout_head_rows(&self.layout, &timesteps);

        let time_emb = Self::prefix(
            self.entry(ScratchSlot::TimeEmb)?,
            n_t * spec.adaln_rank * FP16_BYTES,
        );
        copy_h2d(&time_emb, &Self::f16_bytes(&time_embedding), copy)?;
        let rows_buf = self.entry(ScratchSlot::Rows)?;
        copy_h2d(&rows_buf, &i32_bytes(&rows_main), copy)?;
        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        copy_h2d(&rows_head_buf, &i32_bytes(&rows_head), copy)?;

        let [c, f, h_lat, w_lat] = self.video_shape;
        let [audio_c, sides, s_frames] = self.audio_shape;
        if !gpu_latent {
            let mut latent_v = vec![0u8; self.video_elements * FP16_BYTES];
            copy_d2h(&mut latent_v, &self.entry(ScratchSlot::LatentVideo)?, copy)?;
            let mut latent_a = vec![0u8; self.audio_elements * FP16_BYTES];
            copy_d2h(&mut latent_a, &self.entry(ScratchSlot::LatentAudio)?, copy)?;
            self.fence_copy_done.record(copy)?;
            self.fence_copy_done.sync()?;
            let packed_v =
                patch::pack_video(&Self::f32_from_f16_bytes(&latent_v), c, f, h_lat, w_lat);
            let packed_a = patch::pack_audio(
                &Self::f32_from_f16_bytes(&latent_a),
                audio_c,
                sides,
                s_frames,
            );
            copy_h2d(
                &self.entry(ScratchSlot::PackVideo)?,
                &Self::f16_bytes(&packed_v),
                copy,
            )?;
            copy_h2d(
                &self.entry(ScratchSlot::PackAudio)?,
                &Self::f16_bytes(&packed_a),
                copy,
            )?;
        }
        copy_d2d(
            &Self::prefix(
                self.entry(ScratchSlot::Hidden)?,
                self.text_tokens * h * FP16_BYTES,
            ),
            &self.entry(ScratchSlot::TextStates)?,
            copy,
        )?;
        for (start, buf) in &self.projected {
            let dst = Self::offset(
                self.entry(ScratchSlot::Hidden)?,
                start * h * FP16_BYTES,
                buf.view().len(),
            );
            copy_d2d(&dst, &buf.view(), copy)?;
        }
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        let audio_segment = self.hidden_segment(SegmentKind::Audio)?;
        let audio_input = if gpu_latent {
            self.entry(ScratchSlot::LatentAudio)?
        } else {
            self.entry(ScratchSlot::PackAudio)?
        };
        linear::linear(
            &audio_input,
            &self.top.audio_patch_weight,
            &audio_segment,
            self.audio_rows,
            h,
            audio_c,
            compute,
        )?;
        linear::add_bias(
            &audio_segment,
            &self.top.audio_patch_bias,
            self.audio_rows,
            h,
            compute,
        )?;
        let video_segment = self.hidden_segment(SegmentKind::Video)?;
        let video_input = if gpu_latent {
            self.entry(ScratchSlot::LatentVideo)?
        } else {
            self.entry(ScratchSlot::PackVideo)?
        };
        linear::linear(
            &video_input,
            &self.top.video_patch_weight,
            &video_segment,
            self.video_rows,
            h,
            spec.video_patch_features(),
            compute,
        )?;
        linear::add_bias(
            &video_segment,
            &self.top.video_patch_bias,
            self.video_rows,
            h,
            compute,
        )?;

        let mut acc = PhaseTiming::default();
        acc.refiner_us = self.phases.get().refiner_us;
        let mod_rows = n_t * 3;
        let hidden = self.entry(ScratchSlot::Hidden)?;
        let norm_out = self.entry(ScratchSlot::Norm)?;
        let qkv = self.entry(ScratchSlot::Qkv)?;
        let q = self.entry(ScratchSlot::Q)?;
        let k = self.entry(ScratchSlot::K)?;
        let v = self.entry(ScratchSlot::V)?;
        let attn_out = self.entry(ScratchSlot::AttnOut)?;
        let attn_delta = self.entry(ScratchSlot::AttnDelta)?;
        let fc1 = self.entry(ScratchSlot::Fc1)?;
        let sw = self.entry(ScratchSlot::SwigluOut)?;
        let ffn_delta = self.entry(ScratchSlot::FfnDelta)?;
        let angles = self.entry(ScratchSlot::Angles)?;
        let cu = self.entry(ScratchSlot::CuSeqlens)?;
        let mod_table = Self::prefix(
            self.entry(ScratchSlot::ModTable)?,
            mod_rows * 6 * h * FP16_BYTES,
        );
        let shard_rows = tokens / RANKS;
        let seg_bytes = shard_rows * h * FP16_BYTES;
        let seg_start = self.rank * shard_rows;

        for layer in 0..spec.layers {
            let lv = &self.main_layers[layer];
            let (ag_before_id, attn_rs_id, ag_mid_id, ffn_rs_id, ag_after_id) = if seq_parallel {
                (
                    Some(plan.seq_id(step_index as usize, layer, 0)?),
                    plan.seq_id(step_index as usize, layer, 1)?,
                    plan.seq_id(step_index as usize, layer, 2)?,
                    plan.seq_id(step_index as usize, layer, 3)?,
                    None,
                )
            } else {
                (
                    None,
                    plan.rsag_id(step_index as usize, layer, 0)?,
                    plan.rsag_id(step_index as usize, layer, 1)?,
                    plan.rsag_id(step_index as usize, layer, 2)?,
                    Some(plan.rsag_id(step_index as usize, layer, 3)?),
                )
            };
            if let Some(id) = ag_before_id {
                let comm_start = Instant::now();
                self.ag_hidden(rendezvous, id, hidden)?;
                acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;
            }

            linear::linear(
                &time_emb,
                &lv.adaln_weight,
                &mod_table,
                n_t,
                18 * h,
                spec.adaln_rank,
                compute,
            )?;
            linear::add_bias(&mod_table, &lv.adaln_bias, n_t, 18 * h, compute)?;

            self.timer_qkv.start(compute)?;
            norm::modulated_rms(
                &hidden, &lv.norm1, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 1, 0,
                NORM_EPS, compute,
            )?;
            linear::linear(
                &norm_out,
                &lv.qkv,
                &qkv,
                tokens,
                3 * self.inner_local,
                h,
                compute,
            )?;
            self.timer_qkv.stop(compute)?;
            acc.qkv_us += self.timer_qkv.elapsed_us()?;

            self.timer_sdpa.start(compute)?;
            rope::prepare_qkv(
                &qkv,
                &lv.q_norm,
                &lv.k_norm,
                &angles,
                &q,
                &k,
                &v,
                tokens,
                spec.heads / RANKS,
                spec.head_dim,
                self.rope_half,
                NORM_EPS,
                compute,
            )?;
            attention::dense_sdpa(
                &q,
                &k,
                &v,
                &cu,
                &attn_out,
                tokens,
                spec.heads / RANKS,
                compute,
            )?;
            self.timer_sdpa.stop(compute)?;
            acc.sdpa_us += self.timer_sdpa.elapsed_us()?;

            self.timer_out_proj.start(compute)?;
            linear::linear(
                &attn_out,
                &lv.out_proj,
                &attn_delta,
                tokens,
                h,
                self.inner_local,
                compute,
            )?;
            self.timer_out_proj.stop(compute)?;
            acc.out_proj_us += self.timer_out_proj.elapsed_us()?;

            let comm_start = Instant::now();
            self.rs_rows(rendezvous, attn_rs_id, attn_delta)?;
            acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

            let hidden_seg = Self::offset(hidden, seg_start * h * FP16_BYTES, seg_bytes);
            let attn_seg = Self::offset(attn_delta, seg_start * h * FP16_BYTES, seg_bytes);
            let rows_seg = Self::offset(rows_buf, seg_start * I32_BYTES, shard_rows * I32_BYTES);
            residual::add_gated(
                &hidden_seg,
                &attn_seg,
                &mod_table,
                &rows_seg,
                shard_rows,
                h,
                mod_rows,
                2,
                compute,
            )?;

            let comm_start = Instant::now();
            self.ag_hidden(rendezvous, ag_mid_id, hidden)?;
            acc.comm_attn_us += comm_start.elapsed().as_secs_f32() * 1e6;

            self.timer_ffn.start(compute)?;
            norm::modulated_rms(
                &hidden, &lv.norm2, &mod_table, &rows_buf, &norm_out, tokens, h, mod_rows, 4, 3,
                NORM_EPS, compute,
            )?;
            linear::linear(
                &norm_out,
                &lv.fc1,
                &fc1,
                tokens,
                2 * self.ffn_local,
                h,
                compute,
            )?;
            ffn::swiglu(&fc1, &sw, tokens, self.ffn_local, compute)?;
            linear::linear(&sw, &lv.fc2, &ffn_delta, tokens, h, self.ffn_local, compute)?;
            self.timer_ffn.stop(compute)?;
            acc.ffn_us += self.timer_ffn.elapsed_us()?;

            let comm_start = Instant::now();
            self.rs_rows(rendezvous, ffn_rs_id, ffn_delta)?;
            acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;

            let ffn_seg = Self::offset(ffn_delta, seg_start * h * FP16_BYTES, seg_bytes);
            residual::add_gated(
                &hidden_seg,
                &ffn_seg,
                &mod_table,
                &rows_seg,
                shard_rows,
                h,
                mod_rows,
                5,
                compute,
            )?;
            if let Some(id) = ag_after_id {
                let comm_start = Instant::now();
                self.ag_hidden(rendezvous, id, hidden)?;
                acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;
            }
        }
        if seq_parallel {
            let comm_start = Instant::now();
            self.ag_hidden(rendezvous, plan.seq_final_id(step_index as usize), hidden)?;
            acc.comm_ffn_us += comm_start.elapsed().as_secs_f32() * 1e6;
        }

        // --- 终层：与基线一致（此时 hidden 已由 AG 恢复为完整 [T,H]） ---
        let modulation = host_linear(
            &time_embedding,
            &self.final_adaln_weight,
            Some(&self.final_adaln_bias),
            spec.adaln_rank,
            2 * h,
        );
        let head_mod = expand_head_modulation(&modulation, n_t, h);
        let head_mod_table = Self::prefix(
            self.entry(ScratchSlot::HeadModTable)?,
            n_t * 6 * h * FP16_BYTES,
        );
        copy_h2d(&head_mod_table, &f16_bytes_from_bits(&head_mod), copy)?;
        self.fence_copy_to_compute.record(copy)?;
        self.fence_copy_to_compute.wait(compute)?;

        let rows_head_buf = self.entry(ScratchSlot::RowsHead)?;
        norm::modulated_rms(
            &hidden,
            &self.top.final_norm,
            &head_mod_table,
            &rows_head_buf,
            &norm_out,
            tokens,
            h,
            n_t,
            1,
            0,
            NORM_EPS,
            compute,
        )?;
        let video_out_rows = spec.video_patch_features() * spec.video_out_heads;
        let video_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Video).start * h * FP16_BYTES,
            self.video_rows * h * FP16_BYTES,
        );
        linear::linear(
            &video_modulated,
            &self.top.video_out_weight,
            &self.entry(ScratchSlot::VelVideo)?,
            self.video_rows,
            video_out_rows,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelVideo)?,
            &self.top.video_out_bias,
            self.video_rows,
            video_out_rows,
            compute,
        )?;
        let audio_modulated = Self::offset(
            norm_out,
            self.layout.segment(SegmentKind::Audio).start * h * FP16_BYTES,
            self.audio_rows * h * FP16_BYTES,
        );
        linear::linear(
            &audio_modulated,
            &self.top.audio_out_weight,
            &self.entry(ScratchSlot::VelAudio)?,
            self.audio_rows,
            spec.audio_channels,
            h,
            compute,
        )?;
        linear::add_bias(
            &self.entry(ScratchSlot::VelAudio)?,
            &self.top.audio_out_bias,
            self.audio_rows,
            spec.audio_channels,
            compute,
        )?;

        self.phases.set(acc);
        Ok(())
    }

    fn step_inner_rsag(&self, sigma: f32) -> Result<()> {
        self.step_inner_sharded(sigma, false)
    }

    fn step_inner_seq(&self, sigma: f32) -> Result<()> {
        self.step_inner_sharded(sigma, true)
    }

    /// 读回一个 `[rows, cols]` 投影输出（compute→copy 排序 + CPU 等待），f32。
    fn read_rows(&self, entry: ScratchSlot, expect_elements: usize) -> Result<Vec<f32>> {
        self.fence_compute_to_copy.record(self.compute)?;
        self.fence_compute_to_copy.wait(self.copy)?;
        let mut bits = vec![0u8; expect_elements * FP16_BYTES];
        copy_d2h(&mut bits, &self.entry(entry)?, self.copy)?;
        self.fence_copy_done.record(self.copy)?;
        self.fence_copy_done.sync()?;
        Ok(Self::f32_from_f16_bytes(&bits))
    }
}

/// 维度积（溢出报 Shape）。
#[cfg(feature = "sm70")]
fn mul_all(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::shape("形状元素数溢出"))
}

/// f32 → 小端字节（设备端 FP32 缓冲上传）。
#[cfg(feature = "sm70")]
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * FP32_BYTES);
    for &value in values {
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    out
}

/// 单个 scratch 槽位的（名称、行主序形状、每元素字节）。
#[cfg(feature = "sm70")]
fn slot_shape(slot: ScratchSlot, d: &ScratchDims) -> (String, Vec<usize>, usize) {
    let h = d.hidden;
    let f16 = FP16_BYTES;
    let (name, shape, bpe) = match slot {
        ScratchSlot::Hidden => ("hidden", vec![d.tokens, h], f16),
        ScratchSlot::Norm => ("norm", vec![d.tokens, h], f16),
        ScratchSlot::Qkv => ("qkv", vec![d.tokens, 3 * d.inner_local], f16),
        ScratchSlot::Q => ("q", vec![d.tokens, d.inner_local], f16),
        ScratchSlot::K => ("k", vec![d.tokens, d.inner_local], f16),
        ScratchSlot::V => ("v", vec![d.tokens, d.inner_local], f16),
        ScratchSlot::AttnOut => ("attn_out", vec![d.tokens, d.inner_local], f16),
        ScratchSlot::AttnDelta => ("attn_delta", vec![d.tokens, h], f16),
        ScratchSlot::Fc1 => ("fc1", vec![d.tokens, 2 * d.ffn_local], f16),
        ScratchSlot::SwigluOut => ("swiglu_out", vec![d.tokens, d.ffn_local], f16),
        ScratchSlot::FfnDelta => ("ffn_delta", vec![d.tokens, h], f16),
        ScratchSlot::Rows => ("rows", vec![d.tokens], I32_BYTES),
        ScratchSlot::RowsHead => ("rows_head", vec![d.tokens], I32_BYTES),
        ScratchSlot::Angles => ("angles", vec![d.tokens, d.rope_half], FP32_BYTES),
        ScratchSlot::CuSeqlens => ("cu_seqlens", vec![2], I32_BYTES),
        ScratchSlot::ModTable => ("mod_table", vec![12, 6, h], f16),
        ScratchSlot::HeadModTable => ("head_mod_table", vec![4, 6, h], f16),
        ScratchSlot::TimeEmb => ("time_emb", vec![4, d.adaln_rank], f16),
        ScratchSlot::TextStates => ("text_states", vec![d.text_tokens, h], f16),
        ScratchSlot::Context => ("context", vec![d.text_tokens, d.text_dim], f16),
        ScratchSlot::PackVideo => ("pack_video", vec![d.video_rows, d.video_features], f16),
        ScratchSlot::PackAudio => ("pack_audio", vec![d.audio_rows, d.audio_channels], f16),
        ScratchSlot::LatentVideo => ("latent_video", vec![d.video_elements], f16),
        ScratchSlot::LatentAudio => ("latent_audio", vec![d.audio_elements], f16),
        ScratchSlot::VelVideo => ("vel_video", vec![d.video_rows, d.video_features], f16),
        ScratchSlot::VelAudio => ("vel_audio", vec![d.audio_rows, d.audio_channels], f16),
        ScratchSlot::CommScratch => ("comm_scratch", vec![d.tokens / 4, h], f16),
        ScratchSlot::RingM => ("ring_m", vec![4, d.tokens, d.heads_local], FP32_BYTES),
        ScratchSlot::RingL => ("ring_l", vec![4, d.tokens, d.heads_local], FP32_BYTES),
        ScratchSlot::RingO => ("ring_o", vec![4, d.tokens, d.heads_local, d.head_dim], f16),
        ScratchSlot::RingMergeOut => ("ring_merge_out", vec![d.tokens, 4 * d.inner_local], f16),
    };
    (name.to_owned(), shape, bpe)
}

// ---------------------------------------------------------------------------
// 冻结公开接口（引擎代理逐字按此调用）。
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
impl Tp4Request {
    /// 构建本 rank 设备状态：权重核对、位置表/cu_seqlens 上传、refiner 文本态
    /// （请求内缓存）、每步可复用 scratch 缓冲（热路径每层迭代禁止新增分配；
    /// 先释放上一阶段临时量再复用）。refiner 在此执行（每层 2 次 SUM，走
    /// rendezvous，归约 id `0..refiner()`）。
    ///
    /// 形状/布局：context `[L, text_dim]`、video `[C,F,H,W]`、audio `[C,2,S]`
    /// 均行主序 f32（去 batch 维），所有 rank 共用同一输入。
    /// 所有权：weights 移入请求；本结构独占其分配的设备 scratch 与
    /// latent 缓冲（以及 Fence/Timer）；会话与 `rendezvous` 必须比本结构
    /// 活得久。
    /// 错误条件：规格/形状/权重缺失或维度不可整除；库返回非 OK（错误带
    /// rank 上下文，并先调用 `rendezvous.abort(rank)` 放行其余 rank）。
    pub fn build(
        rank: usize,
        spec: &ModelSpec,
        plan: &ShardPlan,
        weights: DeviceRankWeights,
        ctx: &RankContext,
        rendezvous: &crate::engine::CommRendezvous,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<Self> {
        Self::build_with_options(
            rank,
            spec,
            plan,
            weights,
            ctx,
            rendezvous,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
            &Tp4Options::default(),
        )
    }

    /// 带选项构建（引擎层开关）。`build` 以 `Tp4Options::default()`
    /// 调用本方法。
    ///
    /// 错误条件：同 `build`（并先 `rendezvous.abort(rank)` 放行其余 rank）。
    pub fn build_with_options(
        rank: usize,
        spec: &ModelSpec,
        plan: &ShardPlan,
        weights: DeviceRankWeights,
        ctx: &RankContext,
        rendezvous: &crate::engine::CommRendezvous,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
        options: &Tp4Options,
    ) -> Result<Self> {
        Self::build_inner(
            rank,
            spec,
            plan,
            weights,
            ctx,
            rendezvous,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
            options,
            None,
        )
        .map_err(|error| {
            rendezvous.abort(rank);
            error.with_rank(rank)
        })
    }

    pub(crate) fn build_inner(
        rank: usize,
        spec: &ModelSpec,
        plan: &ShardPlan,
        weights: DeviceRankWeights,
        ctx: &RankContext,
        rendezvous: &crate::engine::CommRendezvous,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
        options: &Tp4Options,
        prefix: Option<&Prefix>,
    ) -> Result<Self> {
        let temporal_radius = std::env::var_os("H3RT_TEMPORAL_RADIUS")
            .map(|s| {
                s.to_string_lossy()
                    .parse::<usize>()
                    .map_err(|_| Error::spec("H3RT_TEMPORAL_RADIUS 须为非负整数"))
            })
            .transpose()?;
        let sol_tau = std::env::var_os("H3RT_SOL_TAU")
            .map(|s| {
                s.to_string_lossy()
                    .parse::<f32>()
                    .ok()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or_else(|| Error::spec("H3RT_SOL_TAU 须为有限非负数"))
            })
            .transpose()?
            .filter(|t| *t > 0.0);
        if let Some(tau) = sol_tau {
            if temporal_radius.is_some()
                || options.graphs
                || options.ring_kv
                || !matches!(options.reduction, ReductionMode::WholeSegment)
            {
                return Err(Error::spec(
                    "Sol-Attn 仅支持整段 TP4，不能叠加时间窗口/graphs/ring/分段归约",
                ));
            }
            if rank == 0 {
                eprintln!("DiT Sol-Attn：τ={tau}，64 token 块，条件前缀稠密，池化补偿");
            }
        }
        if let Some(r) = temporal_radius {
            if options.graphs
                || options.ring_kv
                || !matches!(options.reduction, ReductionMode::WholeSegment)
            {
                return Err(Error::spec(
                    "时间注意力仅支持整段 TP4，不能叠加 graphs/ring/分段归约",
                ));
            }
            if rank == 0 {
                eprintln!("DiT 时间注意力：视频 ±{r} latent 帧，文本/音频全局");
            }
        }
        // --- rank 与规格兼容性 ---
        if rank >= RANKS {
            return Err(
                Error::spec(format!("rank {rank} 超出 TP4 范围 0..{RANKS}")).with_rank(rank)
            );
        }
        spec.check_sample()?;
        let ps = &plan.spec;
        let spec_matches = spec.prefix == ps.prefix
            && spec.hidden == ps.hidden
            && spec.inner == ps.inner
            && spec.heads == ps.heads
            && spec.head_dim == ps.head_dim
            && spec.ffn == ps.ffn
            && spec.layers == ps.layers
            && spec.refiner_layers == ps.refiner_layers
            && spec.text_dim == ps.text_dim
            && spec.video_channels == ps.video_channels
            && spec.audio_channels == ps.audio_channels
            && spec.adaln_grid == ps.adaln_grid
            && spec.adaln_rank == ps.adaln_rank
            && spec.rope_frequencies == ps.rope_frequencies
            && spec.video_out_heads == ps.video_out_heads;
        if !spec_matches {
            return Err(Error::spec(
                "ShardPlan 规格与 build 传入的 ModelSpec 不一致",
            ));
        }
        if ReductionPlan::heads_of(rank, spec.heads).is_empty() {
            return Err(Error::spec(format!(
                "头数 {} 不能被 4 整除（或 rank 越界），无法做 TP4 分片",
                spec.heads
            )));
        }
        if spec.ffn % RANKS != 0 {
            return Err(Error::spec(format!("FFN 宽度 {} 不能被 4 整除", spec.ffn)));
        }
        if spec.head_dim != attention::HEAD_DIM {
            return Err(Error::spec(format!(
                "TP4 注意力内核只支持头维 {}，规格头维 {}",
                attention::HEAD_DIM,
                spec.head_dim
            )));
        }
        let rope_half = 3 * spec.rope_frequencies;
        if 2 * rope_half > spec.head_dim {
            return Err(Error::spec(format!(
                "旋转前缀 {} 超出头维 {}",
                2 * rope_half,
                spec.head_dim
            )));
        }

        // --- 输入形状 ---
        let [c, f, h_lat, w_lat] = video_shape;
        let [audio_c, sides, s] = audio_shape;
        if c != spec.video_channels {
            return Err(Error::shape(format!(
                "视频通道 {c} 与规格 video_channels {} 不符",
                spec.video_channels
            )));
        }
        if audio_c != spec.audio_channels {
            return Err(Error::shape(format!(
                "音频通道 {audio_c} 与规格 audio_channels {} 不符",
                spec.audio_channels
            )));
        }
        if sides != 2 {
            return Err(Error::shape(format!(
                "音频声道侧维为 {sides}，当前实现只支持立体声 2"
            )));
        }
        if f == 0 || s == 0 || h_lat == 0 || w_lat == 0 || h_lat % 2 != 0 || w_lat % 2 != 0 {
            return Err(Error::shape(format!(
                "video {video_shape:?} 要求 F/H/W 为正且 H/W 偶数（每分支至少 1 token），audio 帧数 {s} 必须为正"
            )));
        }
        if spec.text_dim == 0 || context.len() % spec.text_dim != 0 {
            return Err(Error::shape(format!(
                "context 元素数 {} 不是 text_dim {} 的倍数",
                context.len(),
                spec.text_dim
            )));
        }
        let text_tokens = context.len() / spec.text_dim;
        if text_tokens == 0 {
            return Err(Error::shape(
                "文本条件为空（L 必须为正：注意力/GEMM 要求正 token 数）",
            ));
        }
        let video_elements = mul_all(&[c, f, h_lat, w_lat])?;
        let audio_elements = mul_all(&[audio_c, 2, s])?;
        if video.len() != video_elements {
            return Err(Error::shape(format!(
                "video 元素数 {} 与形状 {video_shape:?}（{video_elements} 元素）不符",
                video.len()
            )));
        }
        if audio.len() != audio_elements {
            return Err(Error::shape(format!(
                "audio 元素数 {} 与形状 {audio_shape:?}（{audio_elements} 元素）不符",
                audio.len()
            )));
        }

        let empty = Prefix::default();
        let prefix = prefix.unwrap_or(&empty);
        if !prefix.tags.is_empty() && prefix.tags.len() != text_tokens {
            return Err(Error::shape("提示词标签数不符"));
        }
        let layout =
            PackedLayout::build(text_tokens, f, h_lat, w_lat, s, &prefix.keys, &prefix.refs)?;
        let tokens = layout.len();
        if tokens > i32::MAX as usize {
            return Err(Error::shape(format!(
                "token 总数 {tokens} 超出设备算子 i32 维度上限"
            )));
        }
        let video_rows = f * (h_lat / 2) * (w_lat / 2);
        let audio_rows = 2 * s;
        if layout.segment(SegmentKind::Video).len() != video_rows {
            return Err(Error::shape(
                "内部核对：布局视频段长度与 F×(H/2)×(W/2) 不符",
            ));
        }
        if layout.segment(SegmentKind::Audio).len() != audio_rows {
            return Err(Error::shape("内部核对：布局音频段长度与 2×S 不符"));
        }

        let inner_local = spec.inner / RANKS;
        let ffn_local = spec.ffn / RANKS;
        if matches!(
            options.reduction,
            ReductionMode::RsAg | ReductionMode::SeqParallel
        ) && tokens % RANKS != 0
        {
            return Err(Error::spec(format!(
                "RsAg/SeqParallel 需要 token 数 {tokens} 能被 4 整除（行段均分给四卡）"
            )));
        }
        if options.graphs && (options.reduction != ReductionMode::WholeSegment || options.ring_kv) {
            return Err(Error::spec(
                "Tp4Options: graphs只与 WholeSegment 基线组合且与 ring_kv 互斥",
            ));
        }
        if options.ring_kv && (options.reduction != ReductionMode::WholeSegment || options.graphs) {
            return Err(Error::spec(
                "Tp4Options: ring_kv只与 WholeSegment 基线组合且与 graphs 互斥",
            ));
        }

        // --- 权重核对：总字节 + 逐键字节 + 所属设备 ---
        if weights.total_bytes() != plan.per_rank_weight_bytes {
            return Err(Error::shape(format!(
                "设备权重总字节 {} 与 plan per_rank_weight_bytes {} 不符",
                weights.total_bytes(),
                plan.per_rank_weight_bytes
            )));
        }
        let wv = |key: &str| -> Result<DeviceSlice> {
            let shard = plan
                .get(key)
                .ok_or_else(|| Error::missing_key(key.to_owned()).with_key(key))?;
            let buf = weights
                .buffer(key)
                .ok_or_else(|| Error::missing_key(key.to_owned()).with_key(key))?;
            if buf.len() != shard.per_rank_bytes {
                return Err(Error::shape(format!(
                    "{key}: 设备缓冲 {} 字节与 plan per_rank_bytes {} 不符",
                    buf.len(),
                    shard.per_rank_bytes
                ))
                .with_key(key));
            }
            if buf.session() != ctx.session() {
                return Err(Error::device(format!("{key} 不在 rank {rank} 的设备上")).with_key(key));
            }
            Ok(buf.view())
        };

        let main_layers: Vec<LayerViews> = (0..spec.layers)
            .map(|layer| {
                let base = format!("{}blocks.{layer}.", spec.prefix);
                Ok(LayerViews {
                    qkv: wv(&format!("{base}attn.qkv_proj.weight"))?,
                    q_norm: wv(&format!("{base}attn.q_norm.weight"))?,
                    k_norm: wv(&format!("{base}attn.k_norm.weight"))?,
                    out_proj: wv(&format!("{base}attn.out_proj.weight"))?,
                    fc1: wv(&format!("{base}mlp.fc1.weight"))?,
                    fc2: wv(&format!("{base}mlp.fc2.weight"))?,
                    norm1: wv(&format!("{base}norm1.weight"))?,
                    norm2: wv(&format!("{base}norm2.weight"))?,
                    adaln_weight: wv(&format!("{base}adaln_proj.linear.weight"))?,
                    adaln_bias: wv(&format!("{base}adaln_proj.linear.bias"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let refiner_layers: Vec<RefLayerViews> = (0..spec.refiner_layers)
            .map(|layer| {
                let base = format!("{}token_refiner.blocks.{layer}.", spec.prefix);
                Ok(RefLayerViews {
                    qkv: wv(&format!("{base}attn.qkv_proj.weight"))?,
                    q_norm: wv(&format!("{base}attn.q_norm.weight"))?,
                    k_norm: wv(&format!("{base}attn.k_norm.weight"))?,
                    out_proj: wv(&format!("{base}attn.out_proj.weight"))?,
                    fc1: wv(&format!("{base}mlp.fc1.weight"))?,
                    fc2: wv(&format!("{base}mlp.fc2.weight"))?,
                    norm1: wv(&format!("{base}norm1.weight"))?,
                    norm2: wv(&format!("{base}norm2.weight"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let top = TopViews {
            video_patch_weight: wv(&format!("{}video_patch_proj.weight", spec.prefix))?,
            video_patch_bias: wv(&format!("{}video_patch_proj.bias", spec.prefix))?,
            audio_patch_weight: wv(&format!("{}audio_patch_proj.weight", spec.prefix))?,
            audio_patch_bias: wv(&format!("{}audio_patch_proj.bias", spec.prefix))?,
            condition_weight: wv(&format!("{}condition_proj.weight", spec.prefix))?,
            condition_bias: wv(&format!("{}condition_proj.bias", spec.prefix))?,
            final_norm: wv(&format!("{}final_layer.norm.weight", spec.prefix))?,
            refiner_final_norm: wv(&format!("{}token_refiner.final_norm.weight", spec.prefix))?,
            video_out_weight: wv(&format!("{}final_layer.video_out.weight", spec.prefix))?,
            video_out_bias: wv(&format!("{}final_layer.video_out.bias", spec.prefix))?,
            audio_out_weight: wv(&format!("{}final_layer.audio_out.weight", spec.prefix))?,
            audio_out_bias: wv(&format!("{}final_layer.audio_out.bias", spec.prefix))?,
        };

        // --- 设备状态：流、事件、计时器 ---
        let session = ctx.session();
        let compute = ctx.compute_stream();
        let copy = ctx.copy_stream();
        let comm = ctx.comm_stream();
        let fence_compute_to_comm = Fence::new(session)?;
        let fence_comm_to_compute = Fence::new(session)?;
        let fence_copy_to_compute = Fence::new(session)?;
        let fence_compute_to_copy = Fence::new(session)?;
        let fence_copy_done = Fence::new(session)?;
        let timer_qkv = Timer::new(session)?;
        let timer_sdpa = Timer::new(session)?;
        let timer_out_proj = Timer::new(session)?;
        let timer_ffn = Timer::new(session)?;

        // --- 主机侧小表（一次性 d2h） ---
        let mut t_table_bits = vec![0u8; spec.adaln_grid * spec.adaln_rank * FP16_BYTES];
        copy_d2h(
            &mut t_table_bits,
            &wv(&format!("{}adaln_t_table", spec.prefix))?,
            copy,
        )?;
        let mut inv_bits = vec![0u8; spec.rope_frequencies * FP16_BYTES];
        copy_d2h(
            &mut inv_bits,
            &wv(&format!("{}rope.inv_freq", spec.prefix))?,
            copy,
        )?;
        let final_elems = 2 * spec.hidden;
        let mut final_w_bits = vec![0u8; final_elems * spec.adaln_rank * FP16_BYTES];
        copy_d2h(
            &mut final_w_bits,
            &wv(&format!(
                "{}final_layer.adaln_proj.linear.weight",
                spec.prefix
            ))?,
            copy,
        )?;
        let mut final_b_bits = vec![0u8; final_elems * FP16_BYTES];
        copy_d2h(
            &mut final_b_bits,
            &wv(&format!(
                "{}final_layer.adaln_proj.linear.bias",
                spec.prefix
            ))?,
            copy,
        )?;
        fence_copy_done.record(copy)?;
        fence_copy_done.sync()?;
        let t_table = Self::f32_from_f16_bytes(&t_table_bits);
        let inv_freq = Self::f32_from_f16_bytes(&inv_bits);
        let final_adaln_weight = Self::f32_from_f16_bytes(&final_w_bits);
        let final_adaln_bias = Self::f32_from_f16_bytes(&final_b_bits);

        // --- arena：按规范序一次性分配（热路径零分配的保证） ---
        let dims = ScratchDims {
            tokens,
            hidden: spec.hidden,
            inner_local,
            heads_local: spec.heads / RANKS,
            head_dim: spec.head_dim,
            ffn_local,
            rope_half,
            adaln_rank: spec.adaln_rank,
            text_tokens,
            text_dim: spec.text_dim,
            video_rows,
            video_features: spec.video_patch_features(),
            audio_rows,
            audio_channels: spec.audio_channels,
            video_elements,
            audio_elements,
        };
        let mut arena_plan = ArenaPlan::new();
        for slot in scratch_alloc_order_for(options) {
            let (name, shape, bpe) = slot_shape(slot, &dims);
            // 整段路径（含 refiner）同一计算流上依次消费 Norm → QKV → Q/K/V →
            // AttnOut → AttnDelta → Norm → Fc1 → SwigluOut → FfnDelta。
            // SUM 结束有跨流事件。只复用已消费的张量，不切时间轴，不搬运权重。
            use ScratchSlot::*;
            let part = tokens * inner_local * FP16_BYTES;
            let reuse = if options.reduction == ReductionMode::WholeSegment
                && !options.ring_kv
                && !options.graphs
                && spec.hidden == 3 * inner_local
                && ffn_local <= spec.hidden
                && part % 16 == 0
            {
                match slot {
                    Q | AttnDelta | SwigluOut => Some((Norm, 0)),
                    K => Some((Norm, part)),
                    V => Some((Norm, 2 * part)),
                    AttnOut | FfnDelta => Some((Qkv, 0)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((parent, offset)) = reuse {
                arena_plan.alias(name, shape, bpe, parent.ordinal(), offset)?;
            } else {
                arena_plan.add(name, shape, bpe)?;
            }
        }
        if rank == 0 {
            eprintln!(
                "DiT 每卡规划：权重 {} 字节，工作区 {} 字节，序列 {tokens}",
                plan.per_rank_weight_bytes,
                arena_plan.total_bytes()
            );
        }
        let arena = Arena::alloc_from(arena_plan, session)?;

        // --- build 上传：latent、context、refiner 零角度、cu [0, L] ---
        let angles_buf = arena.slice(ScratchSlot::Angles.ordinal())?;
        let cu_buf = arena.slice(ScratchSlot::CuSeqlens.ordinal())?;
        // GpuResident 的 latent 设备缓冲保持 patch-packed 序
        // 速度投影输出同序），build 时主机 pack 一次；HostPack 保持 latent
        // 原序作为对照路径。
        let (latent_v_upload, latent_a_upload) = if options.latent == LatentMode::GpuResident {
            (
                patch::pack_video(video, c, f, h_lat, w_lat),
                patch::pack_audio(audio, audio_c, sides, s),
            )
        } else {
            (video.to_vec(), audio.to_vec())
        };
        copy_h2d(
            &arena.slice(ScratchSlot::LatentVideo.ordinal())?,
            &Self::f16_bytes(&latent_v_upload),
            copy,
        )?;
        copy_h2d(
            &arena.slice(ScratchSlot::LatentAudio.ordinal())?,
            &Self::f16_bytes(&latent_a_upload),
            copy,
        )?;
        copy_h2d(
            &arena.slice(ScratchSlot::Context.ordinal())?,
            &Self::f16_bytes(context),
            copy,
        )?;
        let zero_angles = vec![0f32; text_tokens * rope_half];
        copy_h2d(
            &Self::prefix(angles_buf, text_tokens * rope_half * FP32_BYTES),
            &f32_bytes(&zero_angles),
            copy,
        )?;
        copy_h2d(&cu_buf, &i32_bytes(&[0, text_tokens]), copy)?;
        fence_copy_to_compute.record(copy)?;
        fence_copy_to_compute.wait(compute)?;

        let graphs = if options.graphs {
            Some(GraphCache::new(session)?)
        } else {
            None
        };
        let graph_shape = GraphShape {
            tokens,
            heads: spec.heads,
            ffn: spec.ffn,
            grid: [f, h_lat, w_lat],
        };
        let mut request = Self {
            projected: vec![],
            tags: prefix.tags.clone(),
            _weights: weights,
            temporal_radius,
            sol_tau,
            rank,
            compute,
            copy,
            comm,
            options: *options,
            rendezvous: std::ptr::from_ref(rendezvous),
            spec: spec.clone(),
            layout,
            text_tokens,
            video_shape,
            audio_shape,
            video_elements,
            audio_elements,
            tokens,
            video_rows,
            audio_rows,
            shift_video,
            shift_audio,
            inner_local,
            ffn_local,
            rope_half,
            t_table,
            inv_freq,
            final_adaln_weight,
            final_adaln_bias,
            arena,
            main_layers,
            refiner_layers,
            top,
            fence_compute_to_comm,
            fence_comm_to_compute,
            fence_copy_to_compute,
            fence_compute_to_copy,
            fence_copy_done,
            timer_qkv,
            timer_sdpa,
            timer_out_proj,
            timer_ffn,
            phases: Cell::new(PhaseTiming::default()),
            step_index: Cell::new(0),
            graphs,
            graph_shape,
        };

        // --- refiner（build 段主机时钟；每层 2 次 SUM 走 rendezvous） ---
        let refiner_start = Instant::now();
        let refiner_result = request.run_refiner(rendezvous);
        let refiner_us = refiner_start.elapsed().as_secs_f32() * 1e6;
        refiner_result?;
        // 每卡只投影一次。每次前向恢复干净的条件段，目标 latent 的读写范围不变。
        for seg in &request.layout.segments {
            let (idx, audio) = match seg.kind {
                SegmentKind::KeyframeVideo(i) => (i, false),
                SegmentKind::KeyframeAudio(i) => (i, true),
                SegmentKind::ReferenceVideo(i) => (prefix.keys.len() + i, false),
                SegmentKind::ReferenceAudio(i) => (prefix.keys.len() + i, true),
                _ => continue,
            };
            let (a, v) = prefix
                .rows
                .get(idx)
                .ok_or_else(|| Error::shape("条件段缺失"))?;
            let (data, weight, bias, width) = if audio {
                (
                    a,
                    &request.top.audio_patch_weight,
                    &request.top.audio_patch_bias,
                    spec.audio_channels,
                )
            } else {
                (
                    v,
                    &request.top.video_patch_weight,
                    &request.top.video_patch_bias,
                    spec.video_channels * 4,
                )
            };
            if data.len() != seg.len() * width {
                return Err(Error::shape("条件 patch 与布局不符"));
            }
            let input = DeviceBuf::alloc(ctx.session(), data.len() * FP16_BYTES)?;
            let output = DeviceBuf::alloc(ctx.session(), seg.len() * spec.hidden * FP16_BYTES)?;
            copy_h2d(&input.view(), &Self::f16_bytes(data), compute)?;
            linear::linear(
                &input.view(),
                weight,
                &output.view(),
                seg.len(),
                spec.hidden,
                width,
                compute,
            )?;
            linear::add_bias(&output.view(), bias, seg.len(), spec.hidden, compute)?;
            request.projected.push((seg.start, output));
        }

        // --- refiner 后上传：真实角度、主干 cu [0, T]（同一缓冲顺序复用） ---
        request.fence_compute_to_copy.record(compute)?;
        request.fence_compute_to_copy.wait(copy)?;
        let angles_host = request.layout.rope_angles(&request.inv_freq);
        copy_h2d(&angles_buf, &f32_bytes(&angles_host), copy)?;
        copy_h2d(&cu_buf, &i32_bytes(&[0, tokens]), copy)?;
        request.fence_copy_to_compute.record(copy)?;
        request.fence_copy_to_compute.wait(compute)?;

        request.phases.set(PhaseTiming {
            refiner_us,
            ..PhaseTiming::default()
        });
        Ok(request)
    }

    /// 本请求的 latent 模式。
    pub fn latent_mode(&self) -> LatentMode {
        self.options.latent
    }

    /// 一次采样步：从本 rank 设备 latent 缓冲（build/write_latent 后有效）计算本
    /// rank 音视频速度，写回本 rank vel 设备缓冲。
    ///
    /// `sigma` = 本步视频分支 σ（已是传给模型的 σ；内部按 time_shift_sigma 换算
    /// 音频分支）。每层 2 次 SUM 走 rendezvous 锁步（归约 id 按
    /// `ReductionPlan::step_reduction(step, within)`，step 编号由 engine 调用
    /// 顺序决定：0、1、…）。不得平均、归约前不得重复加残差；注意力不交换 KV
    /// （每卡本地 heads/4 个完整头做全序列双向）。
    ///
    /// 归约模式由 `options.reduction` 决定（`build_with_options` 传入）：
    /// 整段
    /// 行分片流水/ RsAg/ SeqParallel。
    ///
    /// 错误条件：token 数超出设备算子 i32 上限；库返回非 OK（错误带 rank 上下文，
    /// 并先调用 `rendezvous.abort(rank)` 放行其余 rank）。
    pub fn step(&self, sigma: f32) -> Result<()> {
        self.step_with_profile(sigma, true)
    }

    /// 生成入口不使用逐层耗时，跳过整段基线每层四次计时事件主机同步。
    /// 计算与通信仍由跨流 fence 排序；基准入口保留完整阶段计时。
    pub(crate) fn step_with_profile(&self, sigma: f32, profile: bool) -> Result<()> {
        match self.options.reduction {
            // 整段归约：每支路一次 SUM。
            ReductionMode::WholeSegment => self
                .step_inner(sigma, profile)
                .map_err(|error| self.fail(error)),
            // 行分片流水：每 chunk 一次 SUM
            // `ReductionPlan::chunked_id`；driver 按同序逐段提交）。
            ReductionMode::Chunked(plan) => self
                .step_inner_chunked(sigma, &plan)
                .map_err(|error| self.fail(error)),
            // ReduceScatter + 本地行段门控 + AllGather 真实执行。
            ReductionMode::RsAg => self
                .step_inner_rsag(sigma)
                .map_err(|error| self.fail(error)),
            // 序列并行：AG→attn→RS→行段门控→AG→ffn→RS→行段门控 + 终层 AG。
            ReductionMode::SeqParallel => {
                self.step_inner_seq(sigma).map_err(|error| self.fail(error))
            }
        }
    }

    /// 本 rank 视频速度读回（host f32，行主序 latent 布局，已取负一次，
    /// 与 model.rs 语义一致）。
    ///
    /// 形状：`out` 元素数必须等于 build 的视频 latent 元素数。
    /// 错误条件：长度不符（Shape）；库返回非 OK（Device，带 rank 上下文）。
    pub fn read_velocity_video(&self, out: &mut [f32]) -> Result<()> {
        if out.len() != self.video_elements {
            return Err(self.fail(Error::shape(format!(
                "read_velocity_video: 期望 {} 元素（视频形状 {:?}），实际 {}",
                self.video_elements,
                self.video_shape,
                out.len()
            ))));
        }
        self.read_velocity_video_inner(out)
            .map_err(|error| self.fail(error))
    }

    /// 本 rank 音频速度读回（host f32，行主序 latent 布局，已取负一次）。
    pub fn read_velocity_audio(&self, out: &mut [f32]) -> Result<()> {
        if out.len() != self.audio_elements {
            return Err(self.fail(Error::shape(format!(
                "read_velocity_audio: 期望 {} 元素（音频形状 {:?}），实际 {}",
                self.audio_elements,
                self.audio_shape,
                out.len()
            ))));
        }
        self.read_velocity_audio_inner(out)
            .map_err(|error| self.fail(error))
    }

    fn read_velocity_video_inner(&self, out: &mut [f32]) -> Result<()> {
        let [c, f, h, w] = self.video_shape;
        let rows = self.read_rows(
            ScratchSlot::VelVideo,
            self.video_rows * self.spec.video_patch_features(),
        )?;
        for (slot, value) in out.iter_mut().zip(patch::unpack_video(&rows, c, f, h, w)) {
            *slot = -value;
        }
        Ok(())
    }

    fn read_velocity_audio_inner(&self, out: &mut [f32]) -> Result<()> {
        let [audio_c, sides, s] = self.audio_shape;
        let rows = self.read_rows(
            ScratchSlot::VelAudio,
            self.audio_rows * self.spec.audio_channels,
        )?;
        for (slot, value) in out
            .iter_mut()
            .zip(patch::unpack_audio(&rows, audio_c, sides, s))
        {
            *slot = -value;
        }
        Ok(())
    }

    /// 写回 Euler 更新后的 latent（host f32 行主序，元素数与 build 形状一致）：
    /// 转 FP16、h2d 到本 rank 设备 latent 缓冲，并用 Fence 保证 compute
    /// 流顺序。
    ///
    /// 错误条件：长度不符（Shape）；库返回非 OK（Device，带 rank 上下文）。
    pub fn write_latent(&self, video: &[f32], audio: &[f32]) -> Result<()> {
        if video.len() != self.video_elements {
            return Err(self.fail(Error::shape(format!(
                "write_latent: 视频期望 {} 元素（形状 {:?}），实际 {}",
                self.video_elements,
                self.video_shape,
                video.len()
            ))));
        }
        if audio.len() != self.audio_elements {
            return Err(self.fail(Error::shape(format!(
                "write_latent: 音频期望 {} 元素（形状 {:?}），实际 {}",
                self.audio_elements,
                self.audio_shape,
                audio.len()
            ))));
        }
        self.write_latent_inner(video, audio)
            .map_err(|error| self.fail(error))
    }

    fn write_latent_inner(&self, video: &[f32], audio: &[f32]) -> Result<()> {
        let (video_upload, audio_upload) = if self.options.latent == LatentMode::GpuResident {
            let [c, f, h_lat, w_lat] = self.video_shape;
            let [audio_c, sides, s_frames] = self.audio_shape;
            (
                patch::pack_video(video, c, f, h_lat, w_lat),
                patch::pack_audio(audio, audio_c, sides, s_frames),
            )
        } else {
            (video.to_vec(), audio.to_vec())
        };
        copy_h2d(
            &self.entry(ScratchSlot::LatentVideo)?,
            &Self::f16_bytes(&video_upload),
            self.copy,
        )?;
        copy_h2d(
            &self.entry(ScratchSlot::LatentAudio)?,
            &Self::f16_bytes(&audio_upload),
            self.copy,
        )?;
        self.fence_copy_to_compute.record(self.copy)?;
        self.fence_copy_to_compute.wait(self.compute)?;
        Ok(())
    }

    /// 设备端 Euler 更新：latent 常驻设备
    /// 缓冲，`latent[i] += (sigma_next − sigma) × velocity[i]` 由设备内核
    /// `h3rt_euler_update_fp16` 完成（FP16 存取、FP32 累加），消除主机
    /// Euler 计算、vel D2H 与更新后 latent H2D。
    ///
    /// 与主机路径的双负号等价：GpuResident 的 latent 与 vel 都是 patch-packed
    /// 序（latent 在 build/read/write 时 pack/unpack；vel 为终层原始投影
    /// 未取负）。主机语义为 latent_latent += (σ_next−σ)·(−v_patch_unpacked)；
    /// 在 patch 序上等价于 latent_patch += (σ−σ_next)·v_patch。因此调用
    /// `h3rt_euler_update_fp16` 时交换 sigma 实参（内核内部计算
    /// sigma_next_arg − sigma_arg = σ − σ_next），与主机 Euler 逐位等价，无需
    /// 单独的 unpatchify/取负内核。
    ///
    /// 流顺序：Euler 与终层投影同 compute 流，天然在步内 vel 写入之后；
    /// 的 patch GEMM 也在 compute 流，顺序保证，无需跨流 Fence。
    ///
    /// 错误条件：非 GpuResident 模式（Spec）；元素数与 build 形状不符
    ///（Shape）；内核返回非 OK（Device，带 rank 上下文，并先
    /// `rendezvous.abort(rank)`）。
    pub fn write_latent_gpu(
        &self,
        sigma_video: f32,
        sigma_next_video: f32,
        sigma_audio: f32,
        sigma_next_audio: f32,
    ) -> Result<()> {
        if self.options.latent != LatentMode::GpuResident {
            return Err(self.fail(Error::spec(
                "write_latent_gpu: 仅 GpuResident 模式可用（HostPack 走 write_latent 主机路径）",
            )));
        }
        let latent_v = self.entry(ScratchSlot::LatentVideo)?;
        let vel_v = self.entry(ScratchSlot::VelVideo)?;
        let latent_a = self.entry(ScratchSlot::LatentAudio)?;
        let vel_a = self.entry(ScratchSlot::VelAudio)?;
        let status = unsafe {
            c::h3rt_euler_update_fp16(
                latent_v.as_mut_ptr(),
                vel_v.as_ptr(),
                sigma_next_video,
                sigma_video,
                self.video_elements as i64,
                self.compute.as_raw(),
            )
        };
        if status != crate::runtime::ffi::bindings::H3rtStatus::H3RT_OK {
            return Err(self.fail(crate::runtime::ffi::h3rt_status_error(
                status,
                "h3rt_euler_update_fp16（视频分支）",
            )));
        }
        let status = unsafe {
            c::h3rt_euler_update_fp16(
                latent_a.as_mut_ptr(),
                vel_a.as_ptr(),
                sigma_next_audio,
                sigma_audio,
                self.audio_elements as i64,
                self.compute.as_raw(),
            )
        };
        if status != crate::runtime::ffi::bindings::H3rtStatus::H3RT_OK {
            return Err(self.fail(crate::runtime::ffi::h3rt_status_error(
                status,
                "h3rt_euler_update_fp16（音频分支）",
            )));
        }
        Ok(())
    }

    /// 读本 rank 当前视频 latent（host f32 行主序，形状同 build）。
    pub fn read_latent_video(&self, out: &mut [f32]) -> Result<()> {
        if out.len() != self.video_elements {
            return Err(self.fail(Error::shape(format!(
                "read_latent_video: 期望 {} 元素（形状 {:?}），实际 {}",
                self.video_elements,
                self.video_shape,
                out.len()
            ))));
        }
        let values = self
            .read_rows(ScratchSlot::LatentVideo, self.video_elements)
            .map_err(|error| self.fail(error))?;
        if self.options.latent == LatentMode::GpuResident {
            let [c, f, h_lat, w_lat] = self.video_shape;
            let unpacked = patch::unpack_video(&values, c, f, h_lat, w_lat);
            out.copy_from_slice(&unpacked);
        } else {
            out.copy_from_slice(&values);
        }
        Ok(())
    }

    /// 读本 rank 当前音频 latent（host f32 行主序，形状同 build）。
    pub fn read_latent_audio(&self, out: &mut [f32]) -> Result<()> {
        if out.len() != self.audio_elements {
            return Err(self.fail(Error::shape(format!(
                "read_latent_audio: 期望 {} 元素（形状 {:?}），实际 {}",
                self.audio_elements,
                self.audio_shape,
                out.len()
            ))));
        }
        let values = self
            .read_rows(ScratchSlot::LatentAudio, self.audio_elements)
            .map_err(|error| self.fail(error))?;
        if self.options.latent == LatentMode::GpuResident {
            let [audio_c, sides, s_frames] = self.audio_shape;
            let unpacked = patch::unpack_audio(&values, audio_c, sides, s_frames);
            out.copy_from_slice(&unpacked);
        } else {
            out.copy_from_slice(&values);
        }
        Ok(())
    }

    /// 读回 refiner 文本态。
    ///
    /// 来源：build 阶段 `run_refiner` 的结果（每层 all-reduce 后各 rank 位同），
    /// 缓存在 `TextStates` 槽位（f16 存储，D2H 时还原 f32），请求存续期间
    /// 稳定（步内主干不覆写本槽位，只读回拷贝到 hidden 前段）。
    ///
    /// 形状：`out` 元素数 = `text_tokens × hidden`。
    /// 错误条件：长度不符（Shape）；库返回非 OK（Device，带 rank 上下文）。
    pub fn read_refiner(&self, out: &mut [f32]) -> Result<()> {
        let expected = self.text_tokens * self.spec.hidden;
        if out.len() != expected {
            return Err(self.fail(Error::shape(format!(
                "read_refiner: 期望 {} 元素（L={} × hidden={}），实际 {}",
                expected,
                self.text_tokens,
                self.spec.hidden,
                out.len()
            ))));
        }
        let values = self
            .read_rows(ScratchSlot::TextStates, expected)
            .map_err(|error| self.fail(error))?;
        out.copy_from_slice(&values);
        Ok(())
    }

    /// 本步（refiner_us 为 build 值）的每阶段计时；首步前为零值。
    pub fn last_step_phases(&self) -> PhaseTiming {
        self.phases.get()
    }

    /// token 总数 T（布局长度 = 文本+2×音频帧+视频帧×(H/2)×(W/2)）。
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// 文本 token 数 L（refiner 文本态 `[L, hidden]` 行数）。
    pub fn text_tokens(&self) -> usize {
        self.text_tokens
    }

    /// 底模规格（driver 侧形状对账用；只读视图）。
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// 视频 latent 元素数（行主序 f32 布局，等于 `video_shape` 四维之积）。
    pub fn video_elements(&self) -> usize {
        self.video_elements
    }

    /// 音频 latent 元素数（行主序 f32 布局，等于 `audio_shape` 三维之积）。
    pub fn audio_elements(&self) -> usize {
        self.audio_elements
    }
}
/// 主机侧调制行号（主干）：每 token 一个 usize（时间步索引×3+模态）。
#[cfg(feature = "sm70")]
fn layout_rows(
    layout: &PackedLayout,
    timesteps: &StepTimesteps,
    tags: &[crate::text::Tag],
) -> Vec<usize> {
    let mut rows = layout.modulation_rows(timesteps);
    for (row, tag) in rows.iter_mut().zip(tags) {
        if *tag == crate::text::Tag::Vision {
            *row = timesteps.modulation_row(timesteps.video, crate::dit::timestep::Modality::Video);
        }
    }
    rows
}

/// 主机侧终层行号：每 token 一个时间步索引（无模态维；文本行随视频，
/// 数值与 head.rs `timesteps.index_of(kind)` 一致，文本行读回时被丢弃）。
#[cfg(feature = "sm70")]
fn layout_head_rows(layout: &PackedLayout, timesteps: &StepTimesteps) -> Vec<usize> {
    layout
        .segments
        .iter()
        .flat_map(|segment| {
            let row = timesteps.index_of(segment.kind);
            (0..segment.len()).map(move |_| row)
        })
        .collect()
}

/// 终层调制 [n_t, 2·H] f32 → [n_t, 6, H] FP16 位模式：
/// chunk 0 = shift、chunk 1 = scale，其余 chunk 清零（供 modulated_rms
/// 的 6-chunk 表布局）。
#[cfg(feature = "sm70")]
fn expand_head_modulation(modulation: &[f32], n_t: usize, hidden: usize) -> Vec<u16> {
    let mut out = vec![0u16; n_t * 6 * hidden];
    for t in 0..n_t {
        let shift = &modulation[t * 2 * hidden..t * 2 * hidden + hidden];
        let scale = &modulation[t * 2 * hidden + hidden..(t + 1) * 2 * hidden];
        let row = &mut out[t * 6 * hidden..(t + 1) * 6 * hidden];
        for (slot, value) in row[..hidden].iter_mut().zip(shift) {
            *slot = f32_to_f16_bits(*value);
        }
        for (slot, value) in row[hidden..2 * hidden].iter_mut().zip(scale) {
            *slot = f32_to_f16_bits(*value);
        }
    }
    out
}

/// FP16 位模式 → 小端字节。
#[cfg(feature = "sm70")]
fn f16_bytes_from_bits(bits: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() * FP16_BYTES);
    for &bits in bits {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// 行号 usize → i32 小端字节（设备端 rows 缓冲）。
#[cfg(feature = "sm70")]
fn i32_bytes(rows: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * I32_BYTES);
    for &row in rows {
        out.extend_from_slice(&(row as i32).to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// 主机可测纯逻辑（非门控，内联单测）。
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use crate::config::ModelSpec;
    use crate::weights::header::Index;
    use crate::weights::shard::{ShardPlan, TensorShard};

    #[test]
    fn main_residual_survives_gated_outlier_and_preserves_rms() {
        use crate::weights::load::{f16_to_f32_bits, f32_to_f16_bits};

        let half = |x| f32::from_bits(f16_to_f32_bits(f32_to_f16_bits(x)));
        // 实测第 6 步存储值 -61824，构造下一次门控更新跨过 FP16 上界。
        let hidden = -61824.0 * 256.0;
        let delta = -2048.0 * 256.0;
        let update = |s: f32| half(half(hidden * s) + half(delta * s) * 2.0);
        assert_eq!(update(1.0 / 256.0), f32::NEG_INFINITY);
        let s = MAIN_RESIDUAL_SCALE;
        assert_eq!(update(s) / s, hidden + delta * 2.0);

        // 小幅值行对 epsilon 敏感，检查与未缩放参考的归一化结果一致。
        let x = 1.0_f32 / 512.0;
        let scaled = half(x * s);
        assert_eq!(
            scaled / (scaled * scaled + MAIN_RESIDUAL_EPS).sqrt(),
            x / (x * x + crate::config::NORM_EPS).sqrt()
        );
    }

    #[cfg(feature = "sm70")]
    #[test]
    fn tp4_fp16_readback_preserves_values() {
        let values = [0., -0., 1., -1.25, 0.00006103515625, 65504.];
        let result = Tp4Request::f32_from_f16_bytes(&Tp4Request::f16_bytes(&values));
        assert_eq!(
            result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            values.map(f32::to_bits)
        );
        assert!(Tp4Request::f32_from_f16_bytes(&0x7e00u16.to_le_bytes())[0].is_nan());
    }

    /// 合成张量（名称、dtype 名、行主序形状）。
    type TestTensor = (String, &'static str, Vec<usize>);

    fn tensor_bytes(dtype: &str, shape: &[usize]) -> usize {
        let per_elem = match dtype {
            "F32" => 4,
            "BF16" | "F16" => 2,
            other => panic!("测试不支持的 dtype {other}"),
        };
        shape.iter().product::<usize>() * per_elem
    }

    /// 生成 8 字节头长布局的 JSON 头与数据区字节数。
    fn emit_header(tensors: &[TestTensor]) -> (String, usize) {
        let mut entries = Vec::new();
        let mut offset = 0usize;
        for (name, dtype, shape) in tensors {
            let bytes = tensor_bytes(dtype, shape);
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{dims}],\"data_offsets\":[{offset},{}]}}",
                offset + bytes
            ));
            offset += bytes;
        }
        (format!("{{{}}}", entries.join(",")), offset)
    }

    /// 写稀疏文件（真实头长 + 未分配零数据区；只测头部/分片，不落盘大规格数据）。
    fn write_sparse(dir: &Path, file: &str, header: &str, data_len: usize) -> PathBuf {
        let path = dir.join(file);
        let mut out = File::create(&path).unwrap();
        out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        out.write_all(header.as_bytes()).unwrap();
        // 文件总长 = 8 字节头长 + JSON 头 + 数据区。
        out.set_len((8 + header.len() + data_len) as u64).unwrap();
        path
    }

    fn test_dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!("v100h3rt-tp4-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// 一个块层的张量表（`prefix` 含尾点；主干层带 adaln，refiner 层不带）。
    fn block_tensors(
        prefix: String,
        head_dim: usize,
        inner: usize,
        hidden: usize,
        ffn: usize,
        adaln_rank: Option<usize>,
    ) -> Vec<TestTensor> {
        let mut tensors = vec![
            (
                format!("{prefix}attn.qkv_proj.weight"),
                "BF16",
                vec![3 * inner, hidden],
            ),
            (
                format!("{prefix}attn.q_norm.weight"),
                "BF16",
                vec![head_dim],
            ),
            (
                format!("{prefix}attn.k_norm.weight"),
                "BF16",
                vec![head_dim],
            ),
            (
                format!("{prefix}attn.out_proj.weight"),
                "BF16",
                vec![hidden, inner],
            ),
            (
                format!("{prefix}mlp.fc1.weight"),
                "BF16",
                vec![2 * ffn, hidden],
            ),
            (format!("{prefix}mlp.fc2.weight"), "BF16", vec![hidden, ffn]),
            (format!("{prefix}norm1.weight"), "BF16", vec![hidden]),
            (format!("{prefix}norm2.weight"), "BF16", vec![hidden]),
        ];
        if let Some(rank) = adaln_rank {
            tensors.push((
                format!("{prefix}adaln_proj.linear.weight"),
                "F16",
                vec![3 * 6 * hidden, rank],
            ));
            tensors.push((
                format!("{prefix}adaln_proj.linear.bias"),
                "F16",
                vec![3 * 6 * hidden],
            ));
        }
        tensors
    }

    /// 真实规格主干维度（TP4 规则）：hidden 5376、56 头 × 128（inner 7168）、
    /// FFN 14336、50 层、1 refiner 层；音视频等合成值只影响复制张量。
    fn real_spec_tensors() -> Vec<TestTensor> {
        let hidden = 5376usize;
        let head_dim = 128usize;
        let inner = 7168usize;
        let ffn = 14336usize;
        let rank = 8usize;
        let mut tensors: Vec<TestTensor> = vec![
            (
                "video_patch_proj.weight".to_owned(),
                "F32",
                vec![hidden, 64],
            ),
            ("video_patch_proj.bias".to_owned(), "F32", vec![hidden]),
            (
                "audio_patch_proj.weight".to_owned(),
                "F32",
                vec![hidden, 32],
            ),
            ("audio_patch_proj.bias".to_owned(), "F32", vec![hidden]),
            (
                "condition_proj.weight".to_owned(),
                "F32",
                vec![hidden, 4096],
            ),
            ("condition_proj.bias".to_owned(), "F32", vec![hidden]),
            ("adaln_t_table".to_owned(), "F32", vec![1025, rank]),
            ("rope.inv_freq".to_owned(), "F32", vec![16]),
            (
                "token_refiner.final_norm.weight".to_owned(),
                "F32",
                vec![hidden],
            ),
            ("final_layer.norm.weight".to_owned(), "F32", vec![hidden]),
            (
                "final_layer.adaln_proj.linear.weight".to_owned(),
                "F32",
                vec![2 * hidden, rank],
            ),
            (
                "final_layer.adaln_proj.linear.bias".to_owned(),
                "F32",
                vec![2 * hidden],
            ),
            (
                "final_layer.video_out.weight".to_owned(),
                "F32",
                vec![64, hidden],
            ),
            ("final_layer.video_out.bias".to_owned(), "F32", vec![64]),
            (
                "final_layer.audio_out.weight".to_owned(),
                "F32",
                vec![32, hidden],
            ),
            ("final_layer.audio_out.bias".to_owned(), "F32", vec![32]),
        ];
        for layer in 0..50 {
            tensors.extend(block_tensors(
                format!("blocks.{layer}."),
                head_dim,
                inner,
                hidden,
                ffn,
                Some(rank),
            ));
        }
        tensors.extend(block_tensors(
            "token_refiner.blocks.0.".to_owned(),
            head_dim,
            inner,
            hidden,
            ffn,
            None,
        ));
        tensors
    }

    /// 小规格且 TP4 兼容（4 头 × 16，FFN 64）：2 主干层 + 1 refiner 层。
    fn small_tp4_tensors() -> Vec<TestTensor> {
        let hidden = 32usize;
        let head_dim = 16usize;
        let inner = 64usize; // 4 头 × 16
        let ffn = 64usize;
        let rank = 4usize;
        let mut tensors: Vec<TestTensor> = vec![
            (
                "video_patch_proj.weight".to_owned(),
                "F32",
                vec![hidden, 16],
            ),
            ("video_patch_proj.bias".to_owned(), "F32", vec![hidden]),
            ("audio_patch_proj.weight".to_owned(), "F32", vec![hidden, 8]),
            ("audio_patch_proj.bias".to_owned(), "F32", vec![hidden]),
            ("condition_proj.weight".to_owned(), "F32", vec![hidden, 8]),
            ("condition_proj.bias".to_owned(), "F32", vec![hidden]),
            ("adaln_t_table".to_owned(), "F32", vec![16, rank]),
            ("rope.inv_freq".to_owned(), "F32", vec![2]),
            (
                "token_refiner.final_norm.weight".to_owned(),
                "F32",
                vec![hidden],
            ),
            ("final_layer.norm.weight".to_owned(), "F32", vec![hidden]),
            (
                "final_layer.adaln_proj.linear.weight".to_owned(),
                "F32",
                vec![2 * hidden, rank],
            ),
            (
                "final_layer.adaln_proj.linear.bias".to_owned(),
                "F32",
                vec![2 * hidden],
            ),
            (
                "final_layer.video_out.weight".to_owned(),
                "F32",
                vec![16, hidden],
            ),
            ("final_layer.video_out.bias".to_owned(), "F32", vec![16]),
            (
                "final_layer.audio_out.weight".to_owned(),
                "F32",
                vec![8, hidden],
            ),
            ("final_layer.audio_out.bias".to_owned(), "F32", vec![8]),
        ];
        for layer in 0..2 {
            tensors.extend(block_tensors(
                format!("blocks.{layer}."),
                head_dim,
                inner,
                hidden,
                ffn,
                Some(rank),
            ));
        }
        tensors.extend(block_tensors(
            "token_refiner.blocks.0.".to_owned(),
            head_dim,
            inner,
            hidden,
            ffn,
            None,
        ));
        tensors
    }

    /// 打开稀疏合成文件并推导规格。
    fn open_spec(dir: &Path, file: &str, tensors: &[TestTensor]) -> (ModelSpec, Index) {
        let (header, data_len) = emit_header(tensors);
        let path = write_sparse(dir, file, &header, data_len);
        let index = Index::open(&path).unwrap();
        (ModelSpec::from_header(&index).unwrap(), index)
    }

    /// src 行区间（按给定列宽折算），四 rank 拼接后应恰好铺满全局行空间。
    fn tile_rows(shard: &TensorShard, cols: usize, global_rows: usize) -> Vec<Range<usize>> {
        let mut rows: Vec<Range<usize>> = shard
            .ops
            .iter()
            .flat_map(|rank_ops| {
                rank_ops
                    .iter()
                    .map(|op| op.src.start / cols..op.src.end / cols)
            })
            .collect();
        rows.sort_by_key(|r| r.start);
        let mut cursor = 0usize;
        for row in &rows {
            assert_eq!(
                row.start, cursor,
                "全局行空间在 {cursor} 处出现缺口/重叠：{rows:?}"
            );
            cursor = row.end;
        }
        assert_eq!(
            cursor, global_rows,
            "四卡 src 区间未铺满全局 {} 行，只到 {cursor}",
            global_rows
        );
        rows
    }

    /// 1. ReductionPlan：次数、build 段在前、每步段接龙、严格单调、头区间。
    #[test]
    fn reduction_plan_counts_and_ordering() {
        let plan = ReductionPlan::new(50, 1);
        assert_eq!(plan.per_step(), 100, "每步应为主干 50 层 × 2");
        assert_eq!(plan.refiner(), 2, "refiner 1 层 × 2");

        // build 段 0..refiner()；第 0 步从 refiner() 起，第 1 步接其后。
        assert_eq!(plan.step_reduction(0, 0), 2);
        assert_eq!(plan.step_reduction(0, 99), 101);
        assert_eq!(plan.step_reduction(1, 0), 102);
        assert_eq!(plan.step_reduction(1, 99), 201);

        // 跨 3 步严格单调递增。
        let mut previous = u64::MIN;
        for step in 0..3u64 {
            for within in 0..plan.per_step() {
                let id = plan.step_reduction(step as usize, within);
                assert!(
                    id > previous,
                    "step {step} within {within}：归约 id {id} 未严格递增（前一个 {previous}）"
                );
                previous = id;
            }
        }
    }

    /// 1b. heads_of：56 头每卡 14 个完整头；2 头（不可整除）全空区间。
    #[test]
    fn reduction_plan_heads_of() {
        assert_eq!(ReductionPlan::heads_of(0, 56), 0..14);
        assert_eq!(ReductionPlan::heads_of(1, 56), 14..28);
        assert_eq!(ReductionPlan::heads_of(2, 56), 28..42);
        assert_eq!(ReductionPlan::heads_of(3, 56), 42..56);
        assert_eq!(
            ReductionPlan::heads_of(4, 56),
            0..0,
            "rank 越界应返回空区间"
        );
        for rank in 0..4 {
            assert_eq!(
                ReductionPlan::heads_of(rank, 2),
                0..0,
                "2 头不能被 4 整除，rank {rank} 应为空区间"
            );
        }
    }

    /// 1c. RsAg 全局 id：每步 4L，层内 RS/AG/RS/AG，步间接龙
    /// 自 refiner() 起），越界层/op 报 Spec，逐 op 严格单调。
    #[test]
    fn reduction_plan_rsag_ids() {
        use crate::error::Kind;
        let plan = ReductionPlan::new(2, 1);
        assert_eq!(plan.rsag_per_step(), 8, "每步 = 2 层 × 4 集合");
        assert_eq!(plan.rsag_id(0, 0, 0).unwrap(), 2, "第 0 步自 refiner() 起");
        assert_eq!(plan.rsag_id(0, 0, 3).unwrap(), 5);
        assert_eq!(plan.rsag_id(0, 1, 3).unwrap(), 9, "第 0 步最后一个 op");
        assert_eq!(plan.rsag_id(1, 0, 0).unwrap(), 10, "第 1 步接第 0 步之后");
        assert_eq!(plan.rsag_id(1, 1, 3).unwrap(), 17);
        assert_eq!(plan.rsag_id(0, 2, 0).unwrap_err().kind(), Kind::Spec);
        assert_eq!(plan.rsag_id(0, 0, 4).unwrap_err().kind(), Kind::Spec);
        let mut previous = u64::MIN;
        for step in 0..2usize {
            for layer in 0..2 {
                for op in 0..4u64 {
                    let id = plan.rsag_id(step, layer, op).unwrap();
                    assert!(
                        id > previous,
                        "step {step} layer {layer} op {op}：id {id} 未严格递增（前一个 {previous}）"
                    );
                    previous = id;
                }
            }
        }
    }

    /// 1d. 序列并行全局 id：每步 4L+1，层内 AG/RS/AG/RS，终层 AG 为步内
    /// 最后一个 id，越界报 Spec，含终层 AG 逐 op 严格单调。
    #[test]
    fn reduction_plan_seq_ids() {
        use crate::error::Kind;
        let plan = ReductionPlan::new(2, 1);
        assert_eq!(plan.seq_per_step(), 9, "每步 = 2 层 × 4 + 终层 AG");
        assert_eq!(plan.seq_id(0, 0, 0).unwrap(), 2);
        assert_eq!(plan.seq_id(0, 0, 3).unwrap(), 5);
        assert_eq!(plan.seq_id(0, 1, 3).unwrap(), 9);
        assert_eq!(plan.seq_final_id(0), 10, "终层 AG = 步内最后 id");
        assert_eq!(plan.seq_id(1, 0, 0).unwrap(), 11, "第 1 步接终层 AG 之后");
        assert_eq!(plan.seq_final_id(1), 19);
        assert_eq!(plan.seq_id(0, 2, 0).unwrap_err().kind(), Kind::Spec);
        assert_eq!(plan.seq_id(0, 0, 4).unwrap_err().kind(), Kind::Spec);
        let mut previous = u64::MIN;
        for step in 0..2usize {
            for layer in 0..2 {
                for op in 0..4u64 {
                    let id = plan.seq_id(step, layer, op).unwrap();
                    assert!(
                        id > previous,
                        "step {step} layer {layer} op {op} 未严格递增"
                    );
                    previous = id;
                }
            }
            let id = plan.seq_final_id(step);
            assert!(id > previous, "step {step} 终层 AG 未严格递增");
            previous = id;
        }
    }

    /// 1e. ring KV 全局 id：每步 3L，层内 ring 交换/attn SUM/ffn SUM
    /// 与 worker 侧 `refiner() + step×3L` 基址一致，op 只取 0..2。
    #[test]
    fn reduction_plan_ring_kv_ids() {
        use crate::error::Kind;
        let plan = ReductionPlan::new(2, 1);
        assert_eq!(plan.ring_kv_per_step(), 6, "每步 = 2 层 × 3 集合");
        assert_eq!(
            plan.ring_kv_id(0, 0, 0).unwrap(),
            2,
            "ring 交换为步内首个集合"
        );
        assert_eq!(plan.ring_kv_id(0, 0, 1).unwrap(), 3, "attn SUM");
        assert_eq!(plan.ring_kv_id(0, 0, 2).unwrap(), 4, "ffn SUM");
        assert_eq!(plan.ring_kv_id(1, 1, 2).unwrap(), 13, "步间按 3L 接龙");
        assert_eq!(plan.ring_kv_id(0, 0, 3).unwrap_err().kind(), Kind::Spec);
        assert_eq!(plan.ring_kv_id(0, 2, 0).unwrap_err().kind(), Kind::Spec);
        let mut previous = u64::MIN;
        for step in 0..2usize {
            for layer in 0..2 {
                for op in 0..3u64 {
                    let id = plan.ring_kv_id(step, layer, op).unwrap();
                    assert!(
                        id > previous,
                        "step {step} layer {layer} op {op} 未严格递增"
                    );
                    previous = id;
                }
            }
        }
    }

    /// 1f. 按选项扩展的 scratch 分配序：默认与旧契约（26 槽）逐项一致；
    /// RsAg/SeqParallel 追加 CommScratch；ring_kv 追加 4 个 ring 槽；
    /// 新槽序数从 26 接续；释放序为分配逆序。
    #[test]
    fn scratch_alloc_order_for_options() {
        let base = scratch_alloc_order();
        assert_eq!(base.len(), 26, "旧契约 26 槽");
        assert_eq!(base[0], ScratchSlot::Hidden);
        assert_eq!(base[25], ScratchSlot::VelAudio);

        let default_opts = Tp4Options::default();
        assert_eq!(
            scratch_alloc_order_for(&default_opts),
            base,
            "默认选项不得新增槽位"
        );

        let rsag = Tp4Options {
            reduction: ReductionMode::RsAg,
            ..default_opts
        };
        let mut expected_sharded = base.clone();
        expected_sharded.push(ScratchSlot::CommScratch);
        assert_eq!(scratch_alloc_order_for(&rsag), expected_sharded);
        let seq = Tp4Options {
            reduction: ReductionMode::SeqParallel,
            ..default_opts
        };
        assert_eq!(scratch_alloc_order_for(&seq), expected_sharded);

        let ring = Tp4Options {
            ring_kv: true,
            ..default_opts
        };
        let mut expected_ring = base.clone();
        expected_ring.push(ScratchSlot::RingM);
        expected_ring.push(ScratchSlot::RingL);
        expected_ring.push(ScratchSlot::RingO);
        expected_ring.push(ScratchSlot::RingMergeOut);
        assert_eq!(scratch_alloc_order_for(&ring), expected_ring);

        assert_eq!(
            scratch_free_order_for(&ring),
            expected_ring.iter().rev().copied().collect::<Vec<_>>(),
            "释放序必须为分配逆序"
        );
        assert_eq!(ScratchSlot::CommScratch.ordinal(), 26);
        assert_eq!(ScratchSlot::RingMergeOut.ordinal(), 30);
    }

    /// 2. 真实规格分片行段账目：rank 1 的 qkv 三段与 TP4 规则 示例一致，
    /// 四卡 src 区间恰好铺满全局一次，out_proj/fc2 列段、fc1 两段、每卡 14 头。
    #[test]
    fn shard_rows_real_spec() {
        let dir = test_dir();
        let tensors = real_spec_tensors();
        let (spec, index) = open_spec(&dir, "tp4-real.safetensors", &tensors);

        assert_eq!(
            (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
            (5376, 7168, 56, 128, 14336)
        );
        assert_eq!(
            (spec.layers, spec.refiner_layers, spec.text_dim),
            (50, 1, 4096)
        );
        assert_eq!((spec.video_channels, spec.audio_channels), (16, 32));
        assert_eq!(
            (spec.adaln_grid, spec.adaln_rank, spec.rope_frequencies),
            (1025, 8, 16)
        );
        assert_eq!(spec.video_out_heads, 1);
        assert!(spec.diagnostics.is_empty());
        assert!(spec.unclassified.is_empty());

        let plan = ShardPlan::build(&index, &spec).unwrap();
        let cols = spec.hidden;

        // qkv：每卡形状 [5376, 5376]。
        let qkv = plan.get("blocks.0.attn.qkv_proj.weight").unwrap();
        assert_eq!(qkv.per_rank_shape, vec![3 * 1792, cols]);
        let rank1_rows: Vec<Range<usize>> = qkv.ops[1]
            .iter()
            .map(|op| op.src.start / cols..op.src.end / cols)
            .collect();
        assert_eq!(
            rank1_rows,
            vec![1792..3584, 8960..10752, 16128..17920],
            "rank 1 qkv 三段行区间应与 TP4 规则 示例一致"
        );
        // 四卡 12 段恰好铺满 21504 行一次。
        assert_eq!(
            tile_rows(qkv, cols, 3 * spec.inner).len(),
            12,
            "qkv 四卡 × 3 段应共 12 个行段"
        );
        // 每段行数 = 每卡头数 × 头维（14 × 128）。
        for op in &qkv.ops[1] {
            assert_eq!(
                op.len() / cols,
                ReductionPlan::heads_of(1, spec.heads).len() * spec.head_dim
            );
        }
        // 卡上 dst 布局：段按 0..3 堆叠，每段 1792 行。
        let dst_rows: Vec<Vec<Range<usize>>> = qkv
            .ops
            .iter()
            .map(|rank_ops| {
                rank_ops
                    .iter()
                    .map(|op| op.dst.start / cols..op.dst.end / cols)
                    .collect()
            })
            .collect();
        for rank in 0..4 {
            assert_eq!(dst_rows[rank], vec![0..1792, 1792..3584, 3584..5376]);
        }

        // out_proj：每卡全行、列段 [rank×1792, (rank+1)×1792)。
        let out_proj = plan.get("blocks.0.attn.out_proj.weight").unwrap();
        assert_eq!(out_proj.per_rank_shape, vec![cols, 1792]);
        for rank in 0..4 {
            let first = &out_proj.ops[rank][0];
            assert_eq!(first.src, rank * 1792..(rank + 1) * 1792);
            assert_eq!(first.dst, 0..1792);
            let last = &out_proj.ops[rank][cols - 1];
            assert_eq!(
                last.src,
                (cols - 1) * spec.inner + rank * 1792..(cols - 1) * spec.inner + (rank + 1) * 1792
            );
            assert_eq!(last.dst, (cols - 1) * 1792..cols * 1792);
        }

        // fc1：两段各 14336 行，每卡各 3584 行；rank 1 取 [3584,7168) 与 [17920,21504)。
        let fc1 = plan.get("blocks.0.mlp.fc1.weight").unwrap();
        assert_eq!(fc1.per_rank_shape, vec![2 * 3584, cols]);
        let fc1_rank1: Vec<Range<usize>> = fc1.ops[1]
            .iter()
            .map(|op| op.src.start / cols..op.src.end / cols)
            .collect();
        assert_eq!(fc1_rank1, vec![3584..7168, 17920..21504]);
        assert_eq!(
            tile_rows(fc1, cols, 2 * spec.ffn).len(),
            8,
            "fc1 四卡 × 2 段应共 8 个行段"
        );

        // fc2：每卡全行、列段 [rank×3584, (rank+1)×3584)。
        let fc2 = plan.get("blocks.0.mlp.fc2.weight").unwrap();
        assert_eq!(fc2.per_rank_shape, vec![cols, 3584]);
        for rank in 0..4 {
            assert_eq!(fc2.ops[rank][0].src, rank * 3584..(rank + 1) * 3584);
            assert_eq!(fc2.ops[rank][0].dst, 0..3584);
        }

        // refiner 同构分片（按实际维度）。
        let ref_qkv = plan
            .get("token_refiner.blocks.0.attn.qkv_proj.weight")
            .unwrap();
        assert_eq!(ref_qkv.per_rank_shape, vec![3 * 1792, cols]);

        // 主干每卡字节数固定值（TP4 规则 公式 9633792000）。
        assert_eq!(plan.per_rank_main_bytes, 9_633_792_000);
    }

    /// 2b. 小规格（4 头 × 16，TP4 兼容）：plan 可建、每卡 1 头、行段铺满。
    #[test]
    fn shard_rows_small_tp4_spec() {
        let dir = test_dir();
        let tensors = small_tp4_tensors();
        let (spec, index) = open_spec(&dir, "tp4-small.safetensors", &tensors);
        assert_eq!(
            (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
            (32, 64, 4, 16, 64)
        );
        assert_eq!(spec.layers, 2);
        assert_eq!(spec.refiner_layers, 1);
        for rank in 0..4 {
            assert_eq!(ReductionPlan::heads_of(rank, spec.heads), rank..rank + 1);
        }

        let plan = ShardPlan::build(&index, &spec).unwrap();
        let cols = spec.hidden;
        let qkv = plan.get("blocks.0.attn.qkv_proj.weight").unwrap();
        assert_eq!(qkv.per_rank_shape, vec![48, cols]);
        let rank1_rows: Vec<Range<usize>> = qkv.ops[1]
            .iter()
            .map(|op| op.src.start / cols..op.src.end / cols)
            .collect();
        assert_eq!(rank1_rows, vec![16..32, 80..96, 144..160]);
        assert_eq!(tile_rows(qkv, cols, 3 * spec.inner).len(), 12);
        assert_eq!(
            qkv.ops[1]
                .iter()
                .map(|op| op.dst.start / cols..op.dst.end / cols)
                .collect::<Vec<_>>(),
            vec![0..16, 16..32, 32..48]
        );

        let out_proj = plan.get("blocks.0.attn.out_proj.weight").unwrap();
        assert_eq!(out_proj.per_rank_shape, vec![cols, 16]);
        assert_eq!(
            out_proj.ops[2][3].src,
            3 * spec.inner + 32..3 * spec.inner + 48
        );
        assert_eq!(out_proj.ops[2][3].dst, 3 * 16..4 * 16);

        let fc1 = plan.get("blocks.0.mlp.fc1.weight").unwrap();
        assert_eq!(fc1.per_rank_shape, vec![32, cols]);
        assert_eq!(
            fc1.ops[3]
                .iter()
                .map(|op| op.src.start / cols..op.src.end / cols)
                .collect::<Vec<_>>(),
            vec![48..64, 112..128]
        );

        // 每卡主干字节：2 层 × (3·16·32 + 32·16 + 2·16·32 + 32·16) × 2 字节。
        assert_eq!(
            plan.per_rank_main_bytes,
            2 * (3 * 16 * 32 + 32 * 16 + 2 * 16 * 32 + 32 * 16) * 2
        );
    }

    /// 3. 单步阶段顺序：qkv→sdpa→out_proj→comm→gated→ffn→comm→gated，
    /// 每个 gated 紧跟对应 comm。
    #[test]
    fn step_phase_order_pinned() {
        assert_eq!(
            step_phase_order(),
            vec![
                Phase::Qkv,
                Phase::Sdpa,
                Phase::OutProj,
                Phase::CommAttn,
                Phase::GatedAttn,
                Phase::Ffn,
                Phase::CommFfn,
                Phase::GatedFfn
            ]
        );
        let order = step_phase_order();
        for (i, phase) in order.iter().enumerate().skip(1) {
            match phase {
                Phase::GatedAttn => assert_eq!(
                    order[i - 1],
                    Phase::CommAttn,
                    "gated_attn 必须紧跟 comm_attn"
                ),
                Phase::GatedFfn => {
                    assert_eq!(order[i - 1], Phase::CommFfn, "gated_ffn 必须紧跟 comm_ffn")
                }
                _ => {}
            }
        }
    }

    /// 3b. scratch 分配顺序固定值 + 序数一致性 + 无重复。
    #[test]
    fn scratch_alloc_order_pinned() {
        let expected = vec![
            ScratchSlot::Hidden,
            ScratchSlot::Norm,
            ScratchSlot::Qkv,
            ScratchSlot::Q,
            ScratchSlot::K,
            ScratchSlot::V,
            ScratchSlot::AttnOut,
            ScratchSlot::AttnDelta,
            ScratchSlot::Fc1,
            ScratchSlot::SwigluOut,
            ScratchSlot::FfnDelta,
            ScratchSlot::Rows,
            ScratchSlot::RowsHead,
            ScratchSlot::Angles,
            ScratchSlot::CuSeqlens,
            ScratchSlot::ModTable,
            ScratchSlot::HeadModTable,
            ScratchSlot::TimeEmb,
            ScratchSlot::TextStates,
            ScratchSlot::Context,
            ScratchSlot::PackVideo,
            ScratchSlot::PackAudio,
            ScratchSlot::LatentVideo,
            ScratchSlot::LatentAudio,
            ScratchSlot::VelVideo,
            ScratchSlot::VelAudio,
        ];
        assert_eq!(scratch_alloc_order(), expected);
        for (i, slot) in scratch_alloc_order().iter().enumerate() {
            assert_eq!(
                slot.ordinal(),
                i,
                "槽位序数必须等于分配顺序下标（build 依赖此契约）"
            );
        }
    }

    /// 3c. scratch 释放顺序 = 分配逆序，且槽位无重复。
    #[test]
    fn scratch_free_is_reverse_of_alloc() {
        let alloc = scratch_alloc_order();
        let free = scratch_free_order();
        assert_eq!(free, alloc.iter().rev().cloned().collect::<Vec<_>>());
        let mut seen = std::collections::HashSet::new();
        for slot in &alloc {
            assert!(seen.insert(*slot), "槽位 {slot:?} 在分配顺序中重复");
        }
        assert_eq!(seen.len(), 26, "应恰好 26 个槽位");
    }
}
