//! TP4 设备与通信验证（全部门控 `sm70`）。
//!
//! 运行前置（v100，单进程，调用方选卡）：
//!
//! ```sh
//! export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
//! # 调用方显式选卡，本项目不检查/不驱逐其他用户进程：
//! export CUDA_VISIBLE_DEVICES="2,3,6,7"   # 或同一 NV2 岛内的任意四卡
//! cargo test --features sm70 --test tp4
//! ```
//!
//! 说明：单进程内四个 rank 各持一个 `RankContext`（device_id 0..3 为当前
//! `CUDA_VISIBLE_DEVICES` 可见集合内的序号），`Group` 用本地 P2P 端点。
//! `Group::sum` 一次提交四个 rank 的原地 SUM（单逻辑 all-reduce）；四线程
//! 部署下等价于四个线程在同一逻辑步各自提交自己的 rank。这些测试会真实
//! 占卡，必须在空闲卡上运行，运行前自行判断显存。

#![cfg(feature = "sm70")]

use v100h3rt::error::Kind;
use v100h3rt::ops::linear;
use v100h3rt::runtime::comm::Group;
use v100h3rt::runtime::device::RankContext;
use v100h3rt::runtime::ffi::FP32_BYTES;
use v100h3rt::runtime::ffi::bindings::OnecatDtype;
use v100h3rt::runtime::memory::{Arena, ArenaPlan, DeviceBuf, DeviceSlice, copy_d2h, copy_h2d};

/// 单卡：会话创建、显存分配/释放、事件、拷贝回读。
#[test]
fn single_card_alloc_free() {
    let ctx = RankContext::new(0, 0).unwrap();
    let session = ctx.session();
    let stream = ctx.compute_stream();

    // 分配 1 MiB，填一个可辨识的模式，回读校验，释放走 Drop。
    let bytes = 1 << 20;
    let buf = DeviceBuf::alloc(session, bytes).unwrap();
    assert_eq!(buf.len(), bytes);

    let host = vec![0x5Au8; bytes];
    copy_h2d(&buf.view(), &host, ctx.copy_stream()).unwrap();
    let mut back = vec![0u8; bytes];
    copy_d2h(&mut back, &buf.view(), ctx.copy_stream()).unwrap();
    ctx.sync().unwrap();
    assert_eq!(back, host, "单卡 h2d/d2h 模式回读不一致");

    // Arena 按计划一次分配、切视图、回读。
    let mut plan = ArenaPlan::new();
    let a = plan.add("a", vec![64, 32], 2).unwrap();
    let b = plan.add("b", vec![8], 4).unwrap();
    assert_eq!(plan.entry(a).offset, 0);
    assert_eq!(plan.entry(b).offset, 4096); // 64*32*2 = 4096，已 16B 对齐
    assert_eq!(plan.total_bytes(), 4096 + 32);
    let arena = Arena::alloc_from(plan, session).unwrap();
    let view_a = arena.slice(a).unwrap();
    assert_eq!(view_a.len(), 4096);
    let host_a = vec![7u8; 4096];
    copy_h2d(&view_a, &host_a, ctx.copy_stream()).unwrap();
    let mut back_a = vec![0u8; 4096];
    copy_d2h(&mut back_a, &view_a, ctx.copy_stream()).unwrap();
    ctx.sync().unwrap();
    assert_eq!(back_a, host_a, "Arena 子视图回读不一致");

    // 事件：记录 -> 同步 -> 查询。
    let fence = v100h3rt::runtime::events::Fence::new(session).unwrap();
    fence.record(stream).unwrap();
    fence.sync().unwrap();
    assert!(fence.is_ready().unwrap(), "同步后事件应为就绪");

    drop(arena);
    drop(buf);
    drop(ctx);
}

/// 四卡：各 rank 填 1/2/3/4，原地 SUM 后每元素为 10。
#[test]
fn four_card_sum_inplace() {
    let (ctxs, group) = setup_group();
    let ranks: Vec<&RankContext> = ctxs.iter().collect();

    let n = 256;
    let mut bufs: Vec<DeviceBuf> = Vec::new();
    for (rank, ctx) in ctxs.iter().enumerate() {
        let buf = DeviceBuf::alloc(ctx.session(), n * FP32_BYTES).unwrap();
        let host = vec![(rank + 1) as f32; n];
        copy_h2d(&buf.view(), &f32_slice_bytes(&host), ctx.copy_stream()).unwrap();
        ctx.sync().unwrap();
        bufs.push(buf);
    }
    let views: Vec<DeviceSlice> = bufs.iter().map(|b| b.view()).collect();

    // 一次提交四个 rank 的原地 SUM（单逻辑 all-reduce）。
    group
        .sum(&ranks, &views, n, OnecatDtype::ONECAT_DTYPE_FP32)
        .unwrap();
    for (rank, view) in views.iter().enumerate() {
        ctxs[rank].sync().unwrap(); // 通信流完成后再在拷贝流回读。
        let mut back = vec![0u8; n * FP32_BYTES];
        copy_d2h(&mut back, view, ctxs[rank].copy_stream()).unwrap();
        ctxs[rank].sync().unwrap();
        let values = f32_from_bytes(&back);
        assert!(
            values.iter().all(|&v| v == 10.0),
            "rank {rank} SUM 结果应为每元素 10（1+2+3+4），实际前 4 个 {values:?}"
        );
    }
}

/// 四卡：行并行（K 段分片）小矩阵，局部 GEMM + 原地 SUM + 归约后加一次 bias。
#[test]
fn row_parallel_gemm_with_bias() {
    let (ctxs, group) = setup_group();
    let ranks: Vec<&RankContext> = ctxs.iter().collect();

    let (m, n, k) = (8usize, 4usize, 16usize);
    let k_shard = k / 4;
    // 全局 W = [n, k]，rank r 持有列段 [r*k_shard, (r+1)*k_shard)。
    // X = [m, k]。元素取小整数，FP16 可精确表示，SUM 无舍入。
    let x: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32).collect();
    let w_full: Vec<f32> = (0..n * k).map(|i| (1 + i % 5) as f32).collect();
    let bias: Vec<f32> = (0..n).map(|i| (i + 1) as f32 * 0.5).collect();

    // 主机参考：Y = X·Wᵀ + bias。
    let mut y_ref = vec![0f64; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += x[row * k + i] as f64 * w_full[col * k + i] as f64;
            }
            y_ref[row * n + col] = acc + bias[col] as f64;
        }
    }

    // 每卡：X 副本 + W 列段 + 局部输出 + bias 副本。
    let mut local: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)> = Vec::new();
    for (rank, ctx) in ctxs.iter().enumerate() {
        let x_buf = DeviceBuf::alloc(ctx.session(), m * k_shard * 2).unwrap();
        let w_buf = DeviceBuf::alloc(ctx.session(), n * k_shard * 2).unwrap();
        let y_buf = DeviceBuf::alloc(ctx.session(), m * n * 2).unwrap();
        let b_buf = DeviceBuf::alloc(ctx.session(), n * 2).unwrap();
        let w_shard: Vec<f32> = w_full
            .chunks_exact(k)
            .map(|row| row[rank * k_shard..(rank + 1) * k_shard].to_vec())
            .flatten()
            .collect();
        let x_shard: Vec<f32> = x
            .chunks_exact(k)
            .flat_map(|row| row[rank * k_shard..(rank + 1) * k_shard].iter().copied())
            .collect();
        copy_h2d(&x_buf.view(), &fp16_bytes(&x_shard), ctx.copy_stream()).unwrap();
        copy_h2d(&w_buf.view(), &fp16_bytes(&w_shard), ctx.copy_stream()).unwrap();
        copy_h2d(&b_buf.view(), &fp16_bytes(&bias), ctx.copy_stream()).unwrap();
        ctx.sync().unwrap();
        local.push((x_buf, w_buf, y_buf, b_buf));
    }
    let views_y: Vec<DeviceSlice> = local.iter().map(|(_, _, y, _)| y.view()).collect();

    // 局部 GEMM（每卡在自己的计算流上，互不依赖）。
    for (rank, ctx) in ctxs.iter().enumerate() {
        let (x_buf, w_buf, y_buf, _) = &local[rank];
        assert!(
            unsafe { v100h3rt::runtime::ffi::c::onecat_session_bind_thread(ctx.session()) }.is_ok()
        );
        linear::linear(
            &x_buf.view(),
            &w_buf.view(),
            &y_buf.view(),
            m,
            n,
            k_shard,
            ctx.compute_stream(),
        )
        .unwrap();
    }
    for ctx in &ctxs {
        ctx.sync().unwrap();
    }
    // 原地 SUM（单逻辑 all-reduce，FP16）。
    group
        .sum(&ranks, &views_y, m * n, OnecatDtype::ONECAT_DTYPE_FP16)
        .unwrap();
    // 归约后加一次 bias：bias 是全局 [n]，每卡输出是完整 [m,n]，
    // 每卡各加一份完整 bias（若在各卡局部 GEMM 里加，则 SUM 后会是 4 倍）。
    for (rank, ctx) in ctxs.iter().enumerate() {
        let (_, _, y_buf, b_buf) = &local[rank];
        assert!(
            unsafe { v100h3rt::runtime::ffi::c::onecat_session_bind_thread(ctx.session()) }.is_ok()
        );
        ctx.sync().unwrap();
        linear::add_bias(&y_buf.view(), &b_buf.view(), m, n, ctx.compute_stream()).unwrap();
        ctx.sync().unwrap();
    }
    // 回读逐卡比对。
    for (rank, ctx) in ctxs.iter().enumerate() {
        let (_, _, y_buf, _) = &local[rank];
        let mut back = vec![0u8; m * n * 2];
        copy_d2h(&mut back, &y_buf.view(), ctx.copy_stream()).unwrap();
        ctx.sync().unwrap();
        let got = f16_to_f32_vec(&back);
        for i in 0..m * n {
            assert!(
                (got[i] as f64 - y_ref[i]).abs() <= 1e-3,
                "rank {rank} 行并行 GEMM 元素 {i}：got {got:?} 参考 {y_ref:?}"
            );
        }
    }
}

/// 失败传播：rank 2 先报错后，整组中止，后续 sum 直接拒绝且带 rank 上下文。
#[test]
fn failure_propagation_aborts_group() {
    let (ctxs, group) = setup_group();
    let ranks: Vec<&RankContext> = ctxs.iter().collect();
    let n = 8;
    let bufs: Vec<DeviceBuf> = ctxs
        .iter()
        .map(|ctx| DeviceBuf::alloc(ctx.session(), n * FP32_BYTES).unwrap())
        .collect();
    let views: Vec<DeviceSlice> = bufs.iter().map(|b| b.view()).collect();

    // rank 2 的某一步失败（engine 在发现线程异常后补记）。
    assert!(group.mark_failed(2), "首个失败上报应成功");
    assert!(!group.mark_failed(2), "重复上报应失败");
    assert_eq!(group.failed_rank(), Some(2));

    // 其余 rank 的后续 sum 必须拒绝，且错误带 rank 上下文。
    let err = group
        .sum(&ranks, &views, n, OnecatDtype::ONECAT_DTYPE_FP32)
        .unwrap_err();
    assert_eq!(err.kind(), Kind::Device, "中止错误应为 Device 类");
    assert!(
        err.detail().contains("失败 rank 2"),
        "错误应指明失败 rank，实际: {err}"
    );
}

/// 组构造校验：rank 数不是 4 时报规格错误。
#[test]
fn group_requires_four_ranks() {
    let ctx0 = RankContext::new(0, 0).unwrap();
    let ctx1 = RankContext::new(1, 1).unwrap();
    let ranks: Vec<&RankContext> = vec![&ctx0, &ctx1];
    let err = Group::create(&ranks).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(
        err.detail().contains("4"),
        "错误应说明需要 4 个 rank，实际: {err}"
    );
}

/// 建四个 RankContext（device_id = rank，依赖调用方的 CUDA_VISIBLE_DEVICES
/// 至少可见 4 张卡）+ 本地 P2P 组。
fn setup_group() -> (Vec<RankContext>, Group) {
    let mut ctxs = Vec::new();
    for rank in 0..4 {
        ctxs.push(RankContext::new(rank, rank as i32).unwrap());
    }
    let ranks: Vec<&RankContext> = ctxs.iter().collect();
    let group = Group::create(&ranks).unwrap();
    (ctxs, group)
}

fn fp16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| v100h3rt::weights::load::f32_to_f16_bits(v).to_le_bytes())
        .collect()
}

/// f32 切片 -> 小端字节。
fn f32_slice_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect()
}

/// 小端字节 -> f32 向量。
fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    (0..bytes.len() / 4)
        .map(|i| {
            f32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        })
        .collect()
}

/// FP16 字节 -> f32 向量（测试用解码）。
fn f16_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    (0..bytes.len() / 2)
        .map(|i| {
            let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
            f16_to_f32(bits)
        })
        .collect()
}

/// 半精度 -> f32（测试参考用，非生产路径）。
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let value = if exp == 0 {
        if mant == 0 {
            0.0f32
        } else {
            (mant as f32) * (2f32).powi(-24)
        }
    } else if exp == 31 {
        f32::NAN
    } else {
        (mant as f32 + 1024.0) * (2f32).powi(exp as i32 - 25)
    };
    let bits = (sign << 31) | (value.to_bits() & 0x7fff_ffff);
    f32::from_bits(bits)
}

/// 短文本 refiner → 较长视频序列 → 短文本；不能依赖上一轮的 tile 数。
#[test]
fn four_card_sum_variable_lengths() {
    let (ctxs, group) = setup_group();
    let ranks: Vec<_> = ctxs.iter().collect();
    for n in [19, 1_048_577, 3, 8193] {
        let buffers: Vec<_> = ctxs
            .iter()
            .enumerate()
            .map(|(r, ctx)| {
                let b = DeviceBuf::alloc(ctx.session(), n * 2).unwrap();
                let data = fp16_bytes(&vec![(r + 1) as f32; n]);
                copy_h2d(&b.view(), &data, ctx.copy_stream()).unwrap();
                ctx.sync().unwrap();
                b
            })
            .collect();
        let views: Vec<_> = buffers.iter().map(DeviceBuf::view).collect();
        group
            .sum(&ranks, &views, n, OnecatDtype::ONECAT_DTYPE_FP16)
            .unwrap();
        for (view, ctx) in views.iter().zip(&ctxs) {
            ctx.sync().unwrap();
            let mut result = vec![0; n * 2];
            copy_d2h(&mut result, view, ctx.copy_stream()).unwrap();
            ctx.sync().unwrap();
            assert!(result.chunks_exact(2).all(|v| v == 0x4900u16.to_le_bytes()));
        }
    }
}

/// 检查调用方给定的四卡，不尝试选择替代卡。六对均须满足本地 NVLink 后端要求。
#[test]
fn nvlink_mesh_has_six_bidirectional_pairs() {
    let ranks: Vec<_> = (0..4)
        .map(|r| RankContext::new(r, r as i32).unwrap())
        .collect();
    for i in 0..4 {
        for j in i..4 {
            // SAFETY: 两个 session 均由本测试在当前线程创建并持有到循环结束。
            let peer = unsafe {
                v100h3rt::runtime::ffi::c::onecat_comm_has_nvlink_p2p(
                    ranks[i].session(),
                    ranks[j].session(),
                )
            };
            assert_eq!(peer, i != j, "NVLink pair ({i}, {j})");
        }
    }
}

/// 720p 整段的单次归约超过旧 tile 表 512 MiB 上限。跨越各分片边界检查所有输出。
#[test]
#[ignore = "需要调用方选择四卡，每卡另需约 688 MiB"]
fn four_card_sum_720p() {
    let (ctxs, group) = setup_group();
    let ranks: Vec<_> = ctxs.iter().collect();
    let n = 67082usize * 5376;
    let chunk = 1 << 22;
    let buffers: Vec<_> = ctxs
        .iter()
        .map(|ctx| DeviceBuf::alloc(ctx.session(), 2 * n).unwrap())
        .collect();
    let views: Vec<_> = buffers.iter().map(DeviceBuf::view).collect();
    let part = |v: DeviceSlice, i: usize| {
        DeviceSlice::from_raw(
            v.as_ptr().wrapping_byte_add(i * 2),
            2 * chunk.min(n - i),
            v.session(),
        )
    };
    for (rank, ctx) in ctxs.iter().enumerate() {
        let data = [0x3c00u16, 0x4000, 0x4200, 0x4400][rank]
            .to_le_bytes()
            .repeat(chunk);
        for i in (0..n).step_by(chunk) {
            let view = part(views[rank], i);
            copy_h2d(&view, &data[..view.len()], ctx.copy_stream()).unwrap();
        }
        ctx.sync().unwrap();
    }
    group
        .sum(&ranks, &views, n, OnecatDtype::ONECAT_DTYPE_FP16)
        .unwrap();
    let expected = 0x4900u16.to_le_bytes().repeat(chunk);
    let mut data = vec![0u8; 2 * chunk];
    for (ctx, &v) in ctxs.iter().zip(&views) {
        ctx.sync().unwrap();
        for i in (0..n).step_by(chunk) {
            let view = part(v, i);
            copy_d2h(&mut data[..view.len()], &view, ctx.copy_stream()).unwrap();
            ctx.sync().unwrap();
            assert!(
                data[..view.len()] == expected[..view.len()],
                "归约错误，起始元素 {i}"
            );
        }
    }
}
