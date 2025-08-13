pub mod backends;
pub mod sparse;
pub mod tensor_ops;
pub mod compute;

// Re-export key compute types
pub use compute::{ComputeEngine, ManifoldCompute};

use anyhow::Result;
use async_trait::async_trait;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum GpuError {
    #[error("GPU operation failed: {0}")]
    ComputationError(String),
    #[error("Configuration error: {0}")]
    ConfigurationError(String),
    #[error("I/O error: {0}")]
    IoError(String),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum ManifoldType {
    Euclidean,
    Hyperbolic,
    Spherical,
    Torus,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Manifold {
    pub manifold_type: ManifoldType,
    pub points: DMatrix<f32>,
}

#[async_trait]
pub trait GpuBackend: Send + Sync {
    async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError>;

    async fn find_nearest_neighbors(
        &self,
        manifold: &Manifold,
        point: &[f32],
        n: usize,
    ) -> Result<Vec<(String, f64)>, GpuError>;

    async fn calculate_geodesic_distance(
        &self,
        manifold: &Manifold,
        point_a: &[f32],
        point_b: &[f32],
    ) -> Result<f64, GpuError>;
}
