pub mod factory;

use nalgebra::{DMatrix, DVector};
use num_traits::Float;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;

/// Represents sparse matrix storage format
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SparseFormat {
    /// Compressed Sparse Row (CSR) format
    CSR,
    /// Compressed Sparse Column (CSC) format  
    CSC,
    /// Coordinate (COO) format
    COO,
    /// Block Sparse Row (BSR) format
    BSR { block_size: usize },
    /// Diagonal format
    DIA,
    /// ELLPACK format
    ELL,
}

/// Core trait for sparse matrix data structures
pub trait SparseMatrixData: Clone + Debug + Send + Sync + 'static {
    type Scalar: Float + Send + Sync + 'static;
    type Index: Copy + Debug + Send + Sync + 'static;

    /// Get matrix dimensions
    fn shape(&self) -> (usize, usize);

    /// Get number of non-zero elements
    fn nnz(&self) -> usize;

    /// Get storage format
    fn format(&self) -> SparseFormat;

    /// Convert to dense matrix representation
    fn to_dense(&self) -> DMatrix<Self::Scalar>;

    /// Matrix-vector multiplication
    fn matvec(&self, x: &DVector<Self::Scalar>) -> DVector<Self::Scalar>;

    /// Transpose the matrix
    fn transpose(&self) -> Self;

    /// Get sparsity pattern (row, col) pairs
    fn sparsity_pattern(&self) -> Vec<(Self::Index, Self::Index)>;
}

/// Trait for GPU compute backends
pub trait GpuBackend: Send + Sync + 'static {
    type Context: Send + Sync + 'static;
    type Error: std::error::Error + Send + Sync + 'static;

    /// Initialize GPU context
    fn init_context(&self) -> Result<Self::Context, Self::Error>;

    /// Check if backend is available
    fn is_available(&self) -> bool;

    /// Get device properties
    fn device_properties(&self) -> Result<DeviceProperties, Self::Error>;

    /// Synchronize device
    fn synchronize(&self, context: &Self::Context) -> Result<(), Self::Error>;
}

/// Device properties for GPU backends
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceProperties {
    pub name: String,
    pub memory_total: u64,
    pub memory_available: u64,
    pub compute_capability: (u32, u32),
    pub max_threads_per_block: u32,
    pub max_blocks_per_grid: u32,
    pub warp_size: u32,
}

/// Trait for GPU sparse matrix operations
pub trait GpuSparseMatrix<B: GpuBackend>: SparseMatrixData {
    /// Upload matrix to GPU
    fn upload_to_gpu(&self, context: &B::Context) -> Result<GpuMatrix<B>, B::Error>;

    /// Download matrix from GPU
    fn download_from_gpu(gpu_matrix: &GpuMatrix<B>) -> Result<Self, B::Error>
    where
        Self: Sized;

    /// Perform matrix-vector multiplication on GPU
    fn gpu_matvec(
        &self,
        x: &DVector<Self::Scalar>,
        context: &B::Context,
    ) -> Result<DVector<Self::Scalar>, B::Error>;

    /// Perform matrix-matrix multiplication on GPU
    fn gpu_matmul(&self, other: &Self, context: &B::Context) -> Result<Self, B::Error>;
}

/// GPU matrix handle
pub struct GpuMatrix<B: GpuBackend> {
    pub(crate) _handle: B::Context,
    pub(crate) _format: SparseFormat,
    pub(crate) _shape: (usize, usize),
    pub(crate) _nnz: usize,
}

/// Trait for sparse matrix algorithms
pub trait SparseAlgorithm<M: SparseMatrixData> {
    type Parameters: Clone + Debug + Send + Sync + 'static;
    type Output: Clone + Debug + Send + Sync + 'static;
    type Error: std::error::Error + Send + Sync + 'static;

    /// Execute algorithm
    fn execute(&self, matrix: &M, params: &Self::Parameters) -> Result<Self::Output, Self::Error>;

    /// Get algorithm name
    fn name(&self) -> &'static str;

    /// Check if algorithm supports the given matrix format
    fn supports_format(&self, format: &SparseFormat) -> bool;
}

/// Sparse matrix builder trait
pub trait SparseMatrixBuilder {
    type Matrix: SparseMatrixData;
    type Scalar: Float + Send + Sync + 'static;
    type Index: Copy + Debug + Send + Sync + 'static;

    /// Create new builder
    fn new(rows: usize, cols: usize) -> Self;

    /// Set matrix format
    fn format(self, format: SparseFormat) -> Self;

    /// Add non-zero element
    fn add_element(self, row: Self::Index, col: Self::Index, value: Self::Scalar) -> Self;

    /// Add multiple elements
    fn add_elements(
        self,
        rows: &[Self::Index],
        cols: &[Self::Index],
        values: &[Self::Scalar],
    ) -> Self;

    /// Build the sparse matrix
    fn build(self) -> Result<Self::Matrix, anyhow::Error>;
}

/// Sparse matrix factory
pub trait SparseMatrixFactory {
    type Matrix: SparseMatrixData;
    type Builder: SparseMatrixBuilder<Matrix = Self::Matrix>;

    /// Create identity matrix
    fn identity(size: usize) -> Self::Matrix;

    /// Create diagonal matrix
    fn diagonal(values: &[<Self::Matrix as SparseMatrixData>::Scalar]) -> Self::Matrix;

    /// Create tridiagonal matrix
    fn tridiagonal(
        lower: &[<Self::Matrix as SparseMatrixData>::Scalar],
        diagonal: &[<Self::Matrix as SparseMatrixData>::Scalar],
        upper: &[<Self::Matrix as SparseMatrixData>::Scalar],
    ) -> Self::Matrix;

    /// Create random sparse matrix
    fn random(rows: usize, cols: usize, density: f64) -> Self::Matrix;

    /// Create builder
    fn builder(rows: usize, cols: usize) -> Self::Builder;
}
