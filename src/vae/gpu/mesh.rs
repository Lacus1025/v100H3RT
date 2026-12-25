//! 视频 VAE 的四卡 NVLink 会话。rank 0 持有拼接结果，peer 仅在同一代内借用根卡张量。
use super::device::VaeDevice;
use crate::{
    error::{Error, Result},
    runtime::{
        comm::Group,
        ffi::{c, status_error},
    },
};

pub(super) struct Mesh {
    _group: Group,
    peers: Vec<VaeDevice>,
}
impl Mesh {
    pub fn new(root: &VaeDevice) -> Result<Self> {
        if unsafe { c::onecat_session_device_id(root.session()) } != 0 {
            return Err(Error::spec("VAE TP4 根设备须为逻辑卡 0"));
        }
        let peers = (1..4).map(VaeDevice::new).collect::<Result<Vec<_>>>()?;
        let sessions: Vec<_> = std::iter::once(root)
            .chain(&peers)
            .map(VaeDevice::session)
            .collect();
        let group = Group::create_sessions(&sessions)?;
        root.bind()?;
        Ok(Self {
            _group: group,
            peers,
        })
    }
    pub fn devices<'a>(&'a self, root: &'a VaeDevice) -> [&'a VaeDevice; 4] {
        [root, &self.peers[0], &self.peers[1], &self.peers[2]]
    }
    /// 错误路径也要等所有 peer 结束对根卡缓冲的访问，保留首个错误并恢复根设备。
    pub fn drain(&self, root: &VaeDevice) -> Result<()> {
        let mut result = Ok(());
        for d in self.peers.iter().chain(std::iter::once(root)) {
            result = result.and(d.bind().and_then(|_| d.sync_compute()));
        }
        result
    }
}
impl VaeDevice {
    pub(super) fn bind(&self) -> Result<()> {
        let s = unsafe { c::onecat_session_bind_thread(self.session()) };
        if !s.is_ok() {
            return Err(status_error(s, "VAE 绑定设备"));
        }
        Ok(())
    }
}
