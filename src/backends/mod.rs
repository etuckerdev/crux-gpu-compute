/// Shared trait for all GPU compute backends
pub trait ComputeBackend {
    type Error;
    type Context;

    fn init(&self) -> Result<Self::Context, Self::Error>;
    fn is_available(&self) -> bool;
    fn name(&self) -> &'static str;
    fn device_properties(&self) -> Result<crate::sparse::DeviceProperties, Self::Error>;
}
pub mod cpu;
pub mod gpu;
#[cfg(feature = "wgpu")]
pub mod wgpu_backend;

pub use cpu::*;
pub use gpu::*;
#[cfg(feature = "wgpu")]
pub use wgpu_backend::*;
