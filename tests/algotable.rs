//! GEMM 算法表与 AdaLN 批量计划测试。
//!
//! 1CatRT 未暴露 cuBLASLt 查询接口：查询端点当前恒返回回退
//! 缺口，如实标注）；本文件测 LRU 语义、键行为、批量计划与 f32 GEMM
//! 参考，不测真实 cuBLASLt 行为。

use v100h3rt::config::ModelSpec;
use v100h3rt::ops::algotable::{
    AlgorithmTable, GemmChoice, GemmKey, GemmLayout, GemmSource, adaln_project_device,
    adaln_project_reference, plan_adaln_batches, query_algorithm,
};
use v100h3rt::runtime::ffi::bindings::OnecatStream;
use v100h3rt::runtime::memory::DeviceSlice;

/// 测试用规格：5 层主干、hidden 64、adaln 网格 8 行、rank 4。
fn test_spec() -> ModelSpec {
    ModelSpec {
        prefix: String::from("weight."),
        hidden: 64,
        heads: 4,
        head_dim: 16,
        inner: 64,
        ffn: 128,
        layers: 5,
        refiner_layers: 0,
        text_dim: 8,
        video_channels: 4,
        audio_channels: 2,
        adaln_grid: 8,
        adaln_rank: 4,
        rope_frequencies: 2,
        video_out_heads: 1,
        vsa_gated: false,
        dtypes_known: true,
        diagnostics: Vec::new(),
        unclassified: Vec::new(),
    }
}

fn make_key(m: usize, n: usize, k: usize) -> GemmKey {
    GemmKey {
        arch: 70,
        lib_version: 1,
        m,
        n,
        k,
        alignment: 16,
        layout: GemmLayout::RowMajor,
        accumulate_fp32: true,
    }
}

/// 键行为：字段任一不同 → 键不等；相等键命中同一表项（Hash/Eq）。
#[test]
fn gemm_key_eq_and_hash() {
    let a = make_key(16, 32, 64);
    let b = make_key(16, 32, 64);
    assert_eq!(a, b, "同字段键应相等");
    assert_ne!(a, make_key(17, 32, 64), "m 不同应不等");
    assert_ne!(a, make_key(16, 33, 64), "n 不同应不等");
    assert_ne!(a, make_key(16, 32, 65), "k 不同应不等");
    let mut diff = a;
    diff.arch = 80;
    assert_ne!(a, diff, "arch 不同应不等");
    let mut diff = a;
    diff.lib_version = 2;
    assert_ne!(a, diff, "库版本不同应不等");
    let mut diff = a;
    diff.alignment = 8;
    assert_ne!(a, diff, "对齐不同应不等");
    let mut diff = a;
    diff.layout = GemmLayout::ColumnMajor;
    assert_ne!(a, diff, "布局不同应不等");
    let mut diff = a;
    diff.accumulate_fp32 = false;
    assert_ne!(a, diff, "精度标志不同应不等");

    // 相等键在表中只占一个槽（Hash/Eq 一致）。
    let mut table = AlgorithmTable::new(4).unwrap();
    table.insert(a, GemmChoice::fallback());
    table.insert(b, GemmChoice::fallback());
    assert_eq!(table.len(), 1, "相等键应只占一个槽");
}

/// LRU 语义：插入/命中刷新/容量淘汰/覆盖刷新/evict_oldest/get 不刷新。
#[test]
fn lru_insert_lookup_evict() {
    let mut table = AlgorithmTable::new(3).unwrap();
    assert!(AlgorithmTable::new(0).is_err(), "容量 0 应报错");
    assert_eq!(table.capacity(), 3);

    let a = make_key(1, 1, 1);
    let b = make_key(2, 2, 2);
    let c = make_key(3, 3, 3);
    let d = make_key(4, 4, 4);
    table.insert(a, GemmChoice::fallback());
    table.insert(b, GemmChoice::fallback());
    table.insert(c, GemmChoice::fallback());
    assert_eq!(table.len(), 3);

    // lookup 命中：hits += 1 且刷新到最新（b、a 依次刷新，c 最旧）。
    assert!(table.lookup(&b).is_some(), "lookup 命中应返回选择");
    assert_eq!(table.hits(), 1, "命中应累计 hits");
    assert!(table.lookup(&a).is_some());
    assert_eq!(table.hits(), 2);
    assert!(table.lookup(&d).is_none(), "未命中应返回 None");
    assert_eq!(table.hits(), 2, "未命中不应累计 hits");

    // 容量满：插入 d 淘汰最旧 c（当前顺序 c,a,b）。
    table.insert(d, GemmChoice::fallback());
    assert_eq!(table.len(), 3, "容量满时插入不应超容量");
    assert!(table.get(&c).is_none(), "c 应被淘汰（最旧）");
    assert!(
        table.get(&a).is_some() && table.get(&b).is_some() && table.get(&d).is_some(),
        "a/b/d 应保留"
    );

    // 覆盖已存在键 b：更新值并刷新到最新，不新增条目（顺序 a,d,b）。
    let mut new_choice = GemmChoice::fallback();
    new_choice.workspace_bytes = 64;
    table.insert(b, new_choice);
    assert_eq!(table.len(), 3, "覆盖不应新增条目");
    assert_eq!(table.get(&b).unwrap().workspace_bytes, 64, "覆盖应更新值");

    // get 不刷新：顺序保持 [a,d,b]；插入 e 淘汰最旧 a。
    assert!(table.get(&a).is_some(), "get 只读，不变更 LRU 顺序");
    let e = make_key(5, 5, 5);
    table.insert(e, GemmChoice::fallback());
    assert!(table.get(&a).is_none(), "a 应被淘汰（最旧，get 不刷新）");
    assert!(
        table.get(&b).is_some() && table.get(&d).is_some() && table.get(&e).is_some(),
        "b/d/e 应保留"
    );

    // b 最新 → 淘汰候选 d（顺序 d,b,e）；插入 f 淘汰 d。
    let f = make_key(6, 6, 6);
    table.insert(f, GemmChoice::fallback());
    assert!(table.get(&d).is_none(), "d 应被淘汰（b 已刷新）");

    // evict_oldest：顺序现为 [b,e,f]。
    assert_eq!(table.evict_oldest().unwrap().0, b, "最旧应为 b");
    assert_eq!(table.evict_oldest().unwrap().0, e, "次旧应为 e");
    assert_eq!(table.evict_oldest().unwrap().0, f, "最后应为 f");
    assert!(table.evict_oldest().is_none(), "空表 evict 应返回 None");
    assert!(table.is_empty());
}

/// 查询端点：缺口——1CatRT 未暴露 cuBLASLt 查询接口
/// 当前恒返回回退（不编造算法/收益）。
#[test]
fn query_endpoint_returns_fallback() {
    let key = make_key(32768, 21504, 5376);
    let choice = query_algorithm(&key);
    assert_eq!(
        choice.source,
        GemmSource::Fallback,
        "查询端点当前必须恒返回回退"
    );
    assert_eq!(choice.algo_id, 0, "回退算法句柄应为 0（默认 cuBLAS 路径）");
    assert_eq!(choice.workspace_bytes, 0, "回退无额外工作区");
}

/// 批量计划：grid=8、rows={0,1,5} → 每层一个 batch、总计算行数 =
/// 3×层数（不是 8×层数）；紧凑表形状 [rows, 3, 6, hidden]。
#[test]
fn plan_adaln_batches_only_used_rows() {
    let spec = test_spec();
    let batches = plan_adaln_batches(&spec, &[5, 0, 1, 0, 5]); // 含重复
    assert_eq!(batches.len(), spec.layers, "每主干层一个 batch");
    for (i, batch) in batches.iter().enumerate() {
        assert_eq!(batch.layers, vec![i], "层组应为单元素 [layer]");
        assert_eq!(batch.rows, vec![0usize, 1, 5], "时间行应去重升序");
        assert_eq!(
            batch.out_shape,
            [3usize, 3, 6, spec.hidden],
            "紧凑表形状 [rows, 3, 6, hidden]"
        );
    }
    let total_rows: usize = batches.iter().map(|b| b.rows.len()).sum();
    assert_eq!(
        total_rows,
        3 * spec.layers,
        "总计算行数 = 3×层数（只算实际用到的时间行）"
    );

    // 未使用任何时间行：各 batch 零行（调用方跳过），不扩展到网格行数。
    let empty = plan_adaln_batches(&spec, &[]);
    assert_eq!(empty.len(), spec.layers);
    assert!(
        empty
            .iter()
            .all(|b| b.rows.is_empty() && b.out_shape[0] == 0),
        "零行批应可识别"
    );

    // 单行。
    let one = plan_adaln_batches(&spec, &[4]);
    assert_eq!(one[0].rows, vec![4]);
    assert_eq!(one.iter().map(|b| b.rows.len()).sum::<usize>(), spec.layers);
}

/// f32 GEMM 参考：紧凑表形状 [rows, 18, hidden] 与逐值对照
/// （独立 f64 手算）。
#[test]
fn adaln_project_reference_compact_table() {
    let (grid, rank, hidden) = (8usize, 4usize, 2usize);
    let out_cols = 18 * hidden;
    // 小整数/半整数：f32 精确、f64 手算逐位可对照。
    let table: Vec<f32> = (0..grid * rank).map(|i| (i % 5) as f32 - 1.0).collect();
    let weight: Vec<f32> = (0..out_cols * rank)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
        .collect();
    let bias: Vec<f32> = (0..out_cols).map(|i| (i % 3) as f32 - 1.0).collect();
    let rows = vec![0usize, 1, 5];

    let got = adaln_project_reference(&table, &weight, &bias, &rows, grid, rank, hidden);
    assert_eq!(
        got.len(),
        rows.len() * out_cols,
        "紧凑表形状 [rows, 18, hidden]"
    );
    for (r, &row) in rows.iter().enumerate() {
        for n in 0..out_cols {
            let mut acc = 0.0f64;
            for kk in 0..rank {
                acc += table[row * rank + kk] as f64 * weight[n * rank + kk] as f64;
            }
            acc += bias[n] as f64;
            assert!(
                ((got[r * out_cols + n] as f64) - acc).abs() <= 1e-6,
                "adaln_project: 行 {row} 列 {n} got {} 期望 {acc}",
                got[r * out_cols + n]
            );
        }
    }

    // 空行：输出为空。
    assert!(adaln_project_reference(&table, &weight, &bias, &[], grid, rank, hidden).is_empty());
}

/// 16 字节对齐的合成设备缓冲（默认构建只做参数校验，不解引用）。
#[repr(align(16))]
struct AlignedBuf<const N: usize>([u8; N]);

impl<const N: usize> AlignedBuf<N> {
    fn new() -> Self {
        Self([0u8; N])
    }

    fn slice(&self, len: usize) -> DeviceSlice {
        DeviceSlice::from_raw(
            self.0.as_ptr() as *const std::ffi::c_void,
            len,
            std::ptr::null_mut(),
        )
    }
}

/// 设备端 AdaLN 投影封装（新内核 `h3rt_adaln_project_fp16`）的
/// 参数校验与默认构建门控；合法形状在默认构建必须报“无 GPU 后端”。
#[test]
fn a10_device_wrapper_validation_and_default_gate() {
    let (grid, rank, hidden, nrows) = (8usize, 4usize, 2usize, 2usize);
    let out_cols = 18 * hidden;
    let table_bytes = grid * rank * 2;
    let rows_bytes = nrows * 4;
    let weight_bytes = out_cols * rank * 2;
    let bias_bytes = out_cols * 2;
    let out_bytes = nrows * out_cols * 2;
    let stream = OnecatStream::null();
    let table = AlignedBuf::<512>::new();
    let rows = AlignedBuf::<64>::new();
    let weight = AlignedBuf::<1024>::new();
    let bias = AlignedBuf::<256>::new();
    let out = AlignedBuf::<1024>::new();

    let call = |t: DeviceSlice,
                r: DeviceSlice,
                w: DeviceSlice,
                b: DeviceSlice,
                o: DeviceSlice|
     -> Result<(), v100h3rt::error::Error> {
        adaln_project_device(&t, &r, &w, &b, &o, grid, rank, hidden, stream)
    };

    // 零行：合法地跳过（不进入设备路径）。
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(0),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            out.slice(0),
        )
        .is_ok()
    );

    // rows 字节数不是 4 的倍数。
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(rows_bytes - 2),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            out.slice(out_bytes),
        )
        .is_err()
    );
    // table 字节数不符。
    assert!(
        call(
            table.slice(table_bytes + 2),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            out.slice(out_bytes),
        )
        .is_err()
    );
    // weight 字节数不符。
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes - 2),
            bias.slice(bias_bytes),
            out.slice(out_bytes),
        )
        .is_err()
    );
    // out 字节数不符（应为 nrows×18·hidden）。
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            out.slice((nrows - 1) * out_cols * 2),
        )
        .is_err()
    );
    // 未对齐输出指针。
    let misaligned = unsafe {
        DeviceSlice::from_raw(
            out.0.as_ptr().add(1) as *const std::ffi::c_void,
            out_bytes,
            std::ptr::null_mut(),
        )
    };
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            misaligned,
        )
        .is_err()
    );
    // out 与 bias 重叠。
    assert!(
        call(
            table.slice(table_bytes),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes),
            out.slice(bias_bytes),
            out.slice(out_bytes),
        )
        .is_err()
    );
    // 18·hidden 超过 i32 上界。
    assert!(
        adaln_project_device(
            &table.slice(table_bytes),
            &rows.slice(rows_bytes),
            &weight.slice(weight_bytes),
            &bias.slice(bias_bytes),
            &out.slice(out_bytes),
            grid,
            rank,
            (i32::MAX as usize / 18) + 1,
            stream,
        )
        .is_err()
    );

    #[cfg(not(feature = "sm70"))]
    {
        let err = call(
            table.slice(table_bytes),
            rows.slice(rows_bytes),
            weight.slice(weight_bytes),
            bias.slice(bias_bytes),
            out.slice(out_bytes),
        )
        .expect_err("默认构建必须报后端缺失");
        assert!(
            err.to_string().contains("默认构建无 GPU 后端"),
            "默认构建错误应说明无 GPU 后端：{err}"
        );
    }
}

/// 紧凑表只含实际用到的行，逐层独立投影
/// GEMM）；f32 参考与 f64 手算逐值一致。
#[test]
fn a10_layers_independent_and_only_used_rows() {
    let (grid, rank, hidden) = (6usize, 4usize, 2usize);
    let out_cols = 18 * hidden;
    let rows = [4usize, 1];
    let table: Vec<f32> = (0..grid * rank)
        .map(|i| (i % 7) as f32 * 0.25 - 0.5)
        .collect();
    let weight_layer0: Vec<f32> = (0..out_cols * rank).map(|i| (i % 5) as f32 - 2.0).collect();
    let weight_layer1: Vec<f32> = (0..out_cols * rank).map(|i| 1.5 - (i % 3) as f32).collect();
    let bias: Vec<f32> = (0..out_cols).map(|i| (i % 4) as f32 * 0.5 - 0.25).collect();
    let out0 = adaln_project_reference(&table, &weight_layer0, &bias, &rows, grid, rank, hidden);
    let out1 = adaln_project_reference(&table, &weight_layer1, &bias, &rows, grid, rank, hidden);
    assert_eq!(out0.len(), rows.len() * out_cols);
    assert_ne!(out0, out1, "不同层权重应产生不同紧凑表");
    for (r, &row) in rows.iter().enumerate() {
        for n in 0..out_cols {
            let mut acc = 0.0f64;
            for k in 0..rank {
                acc += table[row * rank + k] as f64 * weight_layer0[n * rank + k] as f64;
            }
            acc += bias[n] as f64;
            assert!(
                (out0[r * out_cols + n] as f64 - acc).abs() <= 1e-6,
                "层 0 行 {row} 列 {n} 不符"
            );
        }
    }
    // 计划与参考形状一致：[rows.len(), 3, 6, hidden]。
    let spec = test_spec();
    let batches = plan_adaln_batches(&spec, &[4, 1]);
    // 计划去重并升序排列，与参考的函数入参顺序无关。
    assert_eq!(batches[0].rows, vec![1usize, 4]);
    assert_eq!(
        batches[0].out_shape,
        [rows.len(), 3, 6, spec.hidden],
        "紧凑表布局 [rows, 3, 6, hidden]"
    );
}
