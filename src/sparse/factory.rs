use super::*;
use crate::backends::*;

use nalgebra::DVector;
use rand::Rng;
use std::marker::PhantomData;

/// Factory for creating sparse matrices with different backends
pub struct SparseFactory<B: crate::GpuBackend> {
    backend: B,
    _phantom: PhantomData<B>,
}

impl<B: crate::GpuBackend> SparseFactory<B> {
    /// Create new factory with backend
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            _phantom: PhantomData,
        }
    }

    /// Create CPU sparse matrix factory
    pub fn cpu() -> SparseFactory<CpuBackend> {
        SparseFactory::new(CpuBackend::new())
    }

    /// Create CUDA sparse matrix factory
    #[cfg(feature = "cuda")]
    pub fn cuda() -> Result<SparseFactory<CudaBackend>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(SparseFactory::new(CudaBackend::new()?))
    }

    /// Create HIP sparse matrix factory
    #[cfg(feature = "hip")]
    pub fn hip() -> Result<SparseFactory<HipBackend>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(SparseFactory::new(HipBackend::new()?))
    }

    /// Create WebGPU sparse matrix factory
    #[cfg(feature = "wgpu")]
    pub fn wgpu() -> Result<SparseFactory<WgpuBackend>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(SparseFactory::new(WgpuBackend::new()?))
    }

    /// Get backend reference
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

/// Default sparse matrix implementation using CSR format
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsrMatrix<T: Float> {
    pub rows: usize,
    pub cols: usize,
    pub row_offsets: Vec<usize>,
    pub col_indices: Vec<usize>,
    pub values: Vec<T>,
}

impl<T: Float + Send + Sync + std::fmt::Debug + 'static> SparseMatrixData for CsrMatrix<T> {
    type Scalar = T;
    type Index = usize;

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn nnz(&self) -> usize {
        self.values.len()
    }

    fn format(&self) -> SparseFormat {
        SparseFormat::CSR
    }

    fn to_dense(&self) -> DMatrix<Self::Scalar> {
        let mut dense = DMatrix::zeros(self.rows, self.cols);

        for row in 0..self.rows {
            let start = self.row_offsets[row];
            let end = self.row_offsets[row + 1];

            for idx in start..end {
                let col = self.col_indices[idx];
                let val = self.values[idx];
                dense[(row, col)] = val;
            }
        }

        dense
    }

    fn matvec(&self, x: &DVector<Self::Scalar>) -> DVector<Self::Scalar> {
        let mut result = DVector::zeros(self.rows);

        for row in 0..self.rows {
            let start = self.row_offsets[row];
            let end = self.row_offsets[row + 1];

            let mut sum = T::zero();
            for idx in start..end {
                let col = self.col_indices[idx];
                let val = self.values[idx];
                sum = sum + val * x[col];
            }
            result[row] = sum;
        }

        result
    }

    fn transpose(&self) -> Self {
        // Simple transpose implementation - can be optimized
        let mut csc_row_indices = Vec::new();
        let mut csc_col_offsets = vec![0; self.cols + 1];
        let mut csc_values = Vec::new();

        // Count entries per column
        for &col in &self.col_indices {
            csc_col_offsets[col + 1] += 1;
        }

        // Convert counts to offsets
        for i in 1..=self.cols {
            csc_col_offsets[i] += csc_col_offsets[i - 1];
        }

        // Fill CSC arrays
        let mut col_offsets_copy = csc_col_offsets.clone();
        for row in 0..self.rows {
            let start = self.row_offsets[row];
            let end = self.row_offsets[row + 1];

            for idx in start..end {
                let col = self.col_indices[idx];
                let val = self.values[idx];
                let _dest_idx = col_offsets_copy[col];
                csc_row_indices.push(row);
                csc_values.push(val);
                col_offsets_copy[col] += 1;
            }
        }

        Self {
            rows: self.cols,
            cols: self.rows,
            row_offsets: csc_col_offsets,
            col_indices: csc_row_indices,
            values: csc_values,
        }
    }

    fn sparsity_pattern(&self) -> Vec<(Self::Index, Self::Index)> {
        let mut pattern = Vec::new();

        for row in 0..self.rows {
            let start = self.row_offsets[row];
            let end = self.row_offsets[row + 1];

            for idx in start..end {
                let col = self.col_indices[idx];
                pattern.push((row, col));
            }
        }

        pattern
    }
}

/// Builder for CSR matrices
pub struct CsrMatrixBuilder<T: Float> {
    rows: usize,
    cols: usize,
    triplets: Vec<(usize, usize, T)>,
}

impl<T: Float + Send + Sync + std::fmt::Debug + 'static> SparseMatrixBuilder
    for CsrMatrixBuilder<T>
{
    type Matrix = CsrMatrix<T>;
    type Scalar = T;
    type Index = usize;

    fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            triplets: Vec::new(),
        }
    }

    fn format(self, _format: SparseFormat) -> Self {
        // CSR builder always creates CSR format
        self
    }

    fn add_element(mut self, row: Self::Index, col: Self::Index, value: Self::Scalar) -> Self {
        self.triplets.push((row, col, value));
        self
    }

    fn add_elements(
        mut self,
        rows: &[Self::Index],
        cols: &[Self::Index],
        values: &[Self::Scalar],
    ) -> Self {
        for ((&row, &col), &value) in rows.iter().zip(cols.iter()).zip(values.iter()) {
            self.triplets.push((row, col, value));
        }
        self
    }

    fn build(mut self) -> Result<Self::Matrix, anyhow::Error> {
        // Sort triplets by row, then column
        self.triplets
            .sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        // Remove duplicates by summing values
        let mut unique_triplets = Vec::new();
        let mut i = 0;
        while i < self.triplets.len() {
            let (row, col, mut value) = self.triplets[i];
            i += 1;

            // Sum up duplicate entries
            while i < self.triplets.len() && self.triplets[i].0 == row && self.triplets[i].1 == col
            {
                value = value + self.triplets[i].2;
                i += 1;
            }

            if value != T::zero() {
                unique_triplets.push((row, col, value));
            }
        }

        // Convert to CSR format
        let mut row_offsets = vec![0; self.rows + 1];
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        for (row, col, value) in unique_triplets {
            row_offsets[row + 1] += 1;
            col_indices.push(col);
            values.push(value);
        }

        // Convert counts to offsets
        for i in 1..=self.rows {
            row_offsets[i] += row_offsets[i - 1];
        }

        Ok(CsrMatrix {
            rows: self.rows,
            cols: self.cols,
            row_offsets,
            col_indices,
            values,
        })
    }
}

impl SparseMatrixFactory for SparseFactory<CpuBackend> {
    type Matrix = CsrMatrix<f64>;
    type Builder = CsrMatrixBuilder<f64>;

    fn identity(size: usize) -> Self::Matrix {
        let mut builder = CsrMatrixBuilder::new(size, size);
        for i in 0..size {
            builder = builder.add_element(i, i, 1.0);
        }
        builder.build().unwrap()
    }

    fn diagonal(values: &[f64]) -> Self::Matrix {
        let size = values.len();
        let mut builder = CsrMatrixBuilder::new(size, size);
        for (i, &val) in values.iter().enumerate() {
            builder = builder.add_element(i, i, val);
        }
        builder.build().unwrap()
    }

    fn tridiagonal(lower: &[f64], diagonal: &[f64], upper: &[f64]) -> Self::Matrix {
        let size = diagonal.len();
        let mut builder = CsrMatrixBuilder::new(size, size);

        // Main diagonal
        for (i, &val) in diagonal.iter().enumerate() {
            builder = builder.add_element(i, i, val);
        }

        // Lower diagonal
        for (i, &val) in lower.iter().enumerate() {
            builder = builder.add_element(i + 1, i, val);
        }

        // Upper diagonal
        for (i, &val) in upper.iter().enumerate() {
            builder = builder.add_element(i, i + 1, val);
        }

        builder.build().unwrap()
    }

    fn random(rows: usize, cols: usize, density: f64) -> Self::Matrix {
        let mut rng = rand::thread_rng();
        let mut builder = CsrMatrixBuilder::new(rows, cols);

        let total_elements = rows * cols;
        let nnz = (total_elements as f64 * density) as usize;

        for _ in 0..nnz {
            let row = rng.gen_range(0..rows);
            let col = rng.gen_range(0..cols);
            let value = rng.gen_range(-10.0..10.0);
            builder = builder.add_element(row, col, value);
        }

        builder.build().unwrap()
    }

    fn builder(rows: usize, cols: usize) -> Self::Builder {
        CsrMatrixBuilder::new(rows, cols)
    }
}
