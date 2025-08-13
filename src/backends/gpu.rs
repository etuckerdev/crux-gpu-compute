// Removed unused import: super::*
use crate::sparse::SparseMatrixData;
use num_traits::Float;

/// Common GPU operations trait
pub trait GpuOperations<T: Float> {
    type Error: std::error::Error + Send + Sync + 'static;
    type Context: Send + Sync + 'static;

    /// Sparse matrix-vector multiplication on GPU
    fn spmv<M: SparseMatrixData<Scalar = T>>(
        &self,
        matrix: &M,
        vector: &[T],
        result: &mut [T],
        context: &Self::Context,
    ) -> Result<(), Self::Error>;

    /// Sparse matrix-matrix multiplication on GPU
    fn spmm<
        A: SparseMatrixData<Scalar = T>,
        B: SparseMatrixData<Scalar = T>,
        R: SparseMatrixData<Scalar = T>,
    >(
        &self,
        a: &A,
        b: &B,
        context: &Self::Context,
    ) -> Result<R, Self::Error>;

    /// Sparse triangular solve on GPU
    fn sptrsv<M: SparseMatrixData<Scalar = T>>(
        &self,
        matrix: &M,
        rhs: &[T],
        result: &mut [T],
        context: &Self::Context,
    ) -> Result<(), Self::Error>;

    /// Sparse Cholesky factorization on GPU
    fn spchol<M: SparseMatrixData<Scalar = T>, R: SparseMatrixData<Scalar = T>>(
        &self,
        matrix: &M,
        context: &Self::Context,
    ) -> Result<R, Self::Error>;

    /// Sparse LU factorization on GPU
    fn splu<
        M: SparseMatrixData<Scalar = T>,
        L: SparseMatrixData<Scalar = T>,
        U: SparseMatrixData<Scalar = T>,
    >(
        &self,
        matrix: &M,
        context: &Self::Context,
    ) -> Result<(L, U), Self::Error>;
}

/// GPU memory management
pub trait GpuMemory<T> {
    type Error: std::error::Error + Send + Sync + 'static;
    type Context: Send + Sync + 'static;
    type Buffer: Send + Sync + 'static;

    /// Allocate GPU memory
    fn allocate(&self, size: usize, context: &Self::Context) -> Result<Self::Buffer, Self::Error>;

    /// Copy data from host to device
    fn copy_to_device(
        &self,
        host_data: &[T],
        device_buffer: &mut Self::Buffer,
        context: &Self::Context,
    ) -> Result<(), Self::Error>;

    /// Copy data from device to host
    fn copy_to_host(
        &self,
        device_buffer: &Self::Buffer,
        host_data: &mut [T],
        context: &Self::Context,
    ) -> Result<(), Self::Error>;

    /// Free GPU memory
    fn free(&self, buffer: Self::Buffer, context: &Self::Context) -> Result<(), Self::Error>;
}

/// GPU kernel launcher
pub trait GpuKernel {
    type Error: std::error::Error + Send + Sync + 'static;
    type Context: Send + Sync + 'static;

    /// Launch kernel with given parameters
    fn launch(
        &self,
        kernel_name: &str,
        grid_size: (u32, u32, u32),
        block_size: (u32, u32, u32),
        params: &[*const std::ffi::c_void],
        context: &Self::Context,
    ) -> Result<(), Self::Error>;
}

/// GPU stream management
pub trait GpuStream {
    type Error: std::error::Error + Send + Sync + 'static;
    type Context: Send + Sync + 'static;
    type Stream: Send + Sync + 'static;

    /// Create new GPU stream
    fn create_stream(&self, context: &Self::Context) -> Result<Self::Stream, Self::Error>;

    /// Destroy GPU stream
    fn destroy_stream(&self, stream: Self::Stream) -> Result<(), Self::Error>;

    /// Synchronize stream
    fn synchronize_stream(&self, stream: &Self::Stream) -> Result<(), Self::Error>;
}
