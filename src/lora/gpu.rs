//! 8 步 Turbo 加载期融合。四个 worker 共享只读元数据，各自逐目标读取并只上传本卡切片。
//! 只在新建请求、refiner 首次执行前修改独占的设备权重；失败由 worker 丢弃整代。
use super::{
    execute::dual_gemm_slice,
    fuse::ShardSpec,
    parse::{AdapterMeta, Reader, Target},
};
use crate::{
    error::{Error, Result},
    runtime::{
        ffi::{
            bindings::{OnecatSession, OnecatStream},
            c, status_error,
        },
        memory::DeviceBuf,
    },
    weights::header::Index,
};

pub(crate) struct Mount {
    pub meta: AdapterMeta,
    pub dims: ShardSpec,
    pub strength: f32,
}
impl Mount {
    pub fn open(&self) -> Result<Reader> {
        Reader::new(&Index::open(&self.meta.path)?)
    }
    /// 行主序 W[N,K] += g B[N,r] A[r,K]；逐矩阵同步，形状、溢出或 CUDA 错误立即退出。
    pub fn fuse(
        &self,
        reader: &mut Reader,
        rank: usize,
        target: &Target,
        w: &DeviceBuf,
        session: OnecatSession,
        stream: OnecatStream,
    ) -> Result<()> {
        let (n, k) = self.dims.per_rank_shape(target);
        let (a, b) = reader.load_matrices(&self.meta, target)?;
        let slice = dual_gemm_slice(&self.dims, &a, &b, target, rank)?;
        let gain = self
            .meta
            .scaling_for(target)
            .factor(slice.rank, self.strength)?;
        fuse_matrix(session, stream, w, &slice, n, k, gain)
    }
}
fn fuse_matrix(
    session: OnecatSession,
    stream: OnecatStream,
    w: &DeviceBuf,
    slice: &super::execute::DualGemmSlice,
    n: usize,
    k: usize,
    gain: f32,
) -> Result<()> {
    let r = slice.rank;
    if [n, k, r].iter().any(|&v| v == 0 || v > i32::MAX as usize)
        || slice.a.len() != r * k
        || slice.b.len() != n * r
        || w.len() != n * k * 2
        || !gain.is_finite()
    {
        return Err(Error::shape("LoRA GEMM 维度或倍率非法"));
    }
    let scratch = DeviceBuf::alloc(session, (slice.a.len() + slice.b.len()) * 2 + 16)?;
    // SAFETY: 上述长度覆盖两片和一个错误标志；同步 ABI 返回前不再借用主机切片。
    let st = unsafe {
        c::onecat_lora_merge(
            session,
            stream,
            w.view().as_mut_ptr(),
            scratch.view().as_mut_ptr(),
            slice.a.as_ptr(),
            slice.b.as_ptr(),
            n as i32,
            k as i32,
            r as i32,
            gain,
        )
    };
    if !st.is_ok() {
        return Err(status_error(st, "Turbo 融合失败或 FP16 非有限"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{Scaling, fuse::fuse_rank, parse::Proj};
    use crate::runtime::{
        device::RankContext,
        memory::{copy_d2h, copy_h2d},
    };
    use crate::weights::load::f32_to_f16_bits;

    #[test]
    #[ignore = "显式指定四卡，检验非整齐秩及分片顺序"]
    fn tp4_merge_exact_and_overflow() {
        assert_eq!(
            std::env::var("CUDA_VISIBLE_DEVICES")
                .unwrap()
                .split(',')
                .count(),
            4
        );
        let spec = ShardSpec::new(16, 32, 48).unwrap();
        for rank in 0..4 {
            let ctx = RankContext::new(rank, rank as i32).unwrap();
            let stream = ctx.compute_stream();
            for proj in [Proj::QkvProj, Proj::OutProj, Proj::Fc1, Proj::Fc2] {
                let target = Target::refiner(1, proj).unwrap();
                let (rows, cols) = spec.global(&target);
                let (n, k) = spec.per_rank_shape(&target);
                let a: Vec<_> = (0..3 * cols).map(|i| (i as f32 % 7. - 3.) / 8.).collect();
                let b: Vec<_> = (0..rows * 3).map(|i| (i as f32 % 13. - 5.) / 4.).collect();
                let base = vec![f32_to_f16_bits(0.25); n * k];
                let expected = fuse_rank(
                    &spec,
                    &base,
                    &a,
                    &b,
                    &target,
                    rank,
                    0.75,
                    Scaling::Alpha(6.),
                )
                .unwrap();
                let slice = dual_gemm_slice(&spec, &a, &b, &target, rank).unwrap();
                let w = DeviceBuf::alloc(ctx.session(), n * k * 2).unwrap();
                let mut data: Vec<_> = base.iter().flat_map(|x| x.to_le_bytes()).collect();
                copy_h2d(&w.view(), &data, stream).unwrap();
                fuse_matrix(ctx.session(), stream, &w, &slice, n, k, 1.5).unwrap();
                copy_d2h(&mut data, &w.view(), stream).unwrap();
                ctx.sync().unwrap();
                assert_eq!(
                    data,
                    expected
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>()
                );
                assert!(fuse_matrix(ctx.session(), stream, &w, &slice, n, k, 1e12).is_err());
            }
        }
    }
}
