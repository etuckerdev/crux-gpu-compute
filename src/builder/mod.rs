use crate::backends::*;
use crate::compute::ComputeEngine;

/// Builder pattern for creating GPU compute engines with different configurations
pub struct GpuComputeBuilder {
    backend_type: BackendType,
    enable_profiling: bool,
    memory_pool_size: Option<usize>,
    max_streams: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum BackendType {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "hip")]
    Hip,
    #[cfg(feature = "wgpu")]
    Wgpu,
    Auto,
}

impl GpuComputeBuilder {
    /// Create new builder
    pub fn new() -> Self {
        Self {
            backend_type: BackendType::Auto,
            enable_profiling: false,
            memory_pool_size: None,
            max_streams: None,
        }
    }

    /// Set backend type
    pub fn backend(mut self, backend: BackendType) -> Self {
        self.backend_type = backend;
        self
    }

    /// Enable profiling
    pub fn enable_profiling(mut self, enable: bool) -> Self {
        self.enable_profiling = enable;
        self
    }

    /// Set memory pool size
    pub fn memory_pool_size(mut self, size: usize) -> Self {
        self.memory_pool_size = Some(size);
        self
    }

    /// Set maximum number of streams
    pub fn max_streams(mut self, streams: u32) -> Self {
        self.max_streams = Some(streams);
        self
    }

    /// Build compute engine
    pub fn build(self) -> Result<Box<dyn std::any::Any>, Box<dyn std::error::Error + Send + Sync>> {
        match self.backend_type {
            BackendType::Cpu => {
                let backend = CpuBackend::new();
                let engine = ComputeEngine::try_new(backend)?;
                Ok(Box::new(engine))
            }
            BackendType::Auto => {
                // Try GPU backends first, fall back to CPU
                match BackendFactory::auto_gpu() {
                    Ok(_gpu_backend) => {
                        // For now, fall back to CPU since GPU backends are stubs
                        let backend = CpuBackend::new();
                        let engine = ComputeEngine::try_new(backend)?;
                        Ok(Box::new(engine))
                    }
                    Err(_) => {
                        let backend = CpuBackend::new();
                        let engine = ComputeEngine::try_new(backend)?;
                        Ok(Box::new(engine))
                    }
                }
            }
            #[cfg(feature = "cuda")]
            BackendType::Cuda => {
                let backend = BackendFactory::cuda()?;
                let engine = ComputeEngine::try_new(backend)?;
                Ok(Box::new(engine))
            }
            #[cfg(feature = "hip")]
            BackendType::Hip => {
                let backend = BackendFactory::hip()?;
                let engine = ComputeEngine::try_new(backend)?;
                Ok(Box::new(engine))
            }
            #[cfg(feature = "wgpu")]
            BackendType::Wgpu => {
                let backend = BackendFactory::wgpu()?;
                let engine = ComputeEngine::try_new(backend)?;
                Ok(Box::new(engine))
            }
        }
    }
}

impl Default for GpuComputeBuilder {
    fn default() -> Self {
        Self::new()
    }
}
