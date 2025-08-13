pub mod eigensolvers;
pub mod factorization;
pub mod solvers;

pub use eigensolvers::*;
pub use factorization::*;
pub use solvers::*;

use crate::sparse::*;
use nalgebra::DVector;
use num_traits::Float;
use std::fmt::Debug;

/// Common algorithm parameters
#[derive(Debug, Clone)]
pub struct AlgorithmParameters {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub verbose: bool,
}

impl Default for AlgorithmParameters {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: 1e-12,
            verbose: false,
        }
    }
}

/// Algorithm execution result
#[derive(Debug, Clone)]
pub struct AlgorithmResult<T> {
    pub solution: T,
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
    pub execution_time: std::time::Duration,
}

/// Trait for iterative algorithms
pub trait IterativeAlgorithm<T: Float + Send + Sync + 'static> {
    type Matrix: SparseMatrixData<Scalar = T>;
    type Error: std::error::Error + Send + Sync + 'static;

    /// Execute algorithm
    fn solve(
        &self,
        matrix: &Self::Matrix,
        rhs: &DVector<T>,
        initial_guess: Option<&DVector<T>>,
        params: &AlgorithmParameters,
    ) -> Result<AlgorithmResult<DVector<T>>, Self::Error>;

    /// Get algorithm name
    fn name(&self) -> &'static str;
}

/// Trait for direct algorithms
pub trait DirectAlgorithm<T: Float + Send + Sync + 'static> {
    type Matrix: SparseMatrixData<Scalar = T>;
    type Error: std::error::Error + Send + Sync + 'static;

    /// Execute algorithm
    fn solve(&self, matrix: &Self::Matrix, rhs: &DVector<T>) -> Result<DVector<T>, Self::Error>;

    /// Get algorithm name
    fn name(&self) -> &'static str;
}
