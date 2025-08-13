
use super::{WgpuBackend};
use crate::backends::{ComputeBackend, DeviceProperties, wgpu_backend::WgpuBackend};
use crate::boxed_error::BoxedError;
use std::error::Error as StdError;
use std::fmt::{Debug, Formatter};

/// Type-erased wrapper for WgpuBackend to match ComputeBackend<Context=(), Error=Box<dyn Error + Send + Sync>>
pub struct WgpuBackendErased {
    inner: WgpuBackend,
}

impl WgpuBackendErased {
    pub fn new(inner: WgpuBackend) -> Self {
        Self { inner }
    }
}

impl Debug for WgpuBackendErased {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "WgpuBackendErased")
    }
}

impl ComputeBackend for WgpuBackendErased {
    type Error = BoxedError;
    type Context = ();

    fn init(&self) -> Result<Self::Context, Self::Error> {
        // Ignore context
        Ok(())
    }

    fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn device_properties(&self) -> Result<DeviceProperties, Self::Error> {
        self.inner.device_properties().map_err(|e| BoxedError(Box::new(e)))
    }
}
