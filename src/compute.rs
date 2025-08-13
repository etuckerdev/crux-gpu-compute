//! Public API for the Manifold Compute Fabric
//!
//! This module defines the high-level trait and data structures for interacting with the GPU-powered manifold kernels.

use async_trait::async_trait;

use uuid::Uuid;

/// Enum for supported manifold types (matches lib.rs)
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ManifoldType {
    Torus,
    Mobius,
    Sphere,
    // Add more as needed
}

/// Error type for GPU/Manifold operations (matches lib.rs)
#[derive(thiserror::Error, Debug)]
pub enum GpuError {
    #[error("GPU backend error: {0}")]
    Backend(String),
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    #[error("Other error: {0}")]
    Other(String),
}

/// Handle to manifold data on the GPU (matches lib.rs)
#[cfg(feature = "wgpu")]
pub struct Manifold {
    pub id: Uuid,
    pub manifold_type: ManifoldType,
    pub n_points: usize,
    pub output_dim: usize,
    pub buffer: std::sync::Arc<wgpu::Buffer>,
    pub device: std::sync::Arc<wgpu::Device>,
    pub queue: std::sync::Arc<wgpu::Queue>,
}

#[cfg(not(feature = "wgpu"))]
pub struct Manifold {
    pub id: Uuid,
    pub manifold_type: ManifoldType,
}

/// The orchestrator struct for compute operations.
/// Compute engine that coordinates backend operations (generic over backend)
pub struct ComputeEngine<B = ()> {
    #[allow(dead_code)]
    pub(crate) backend: B,
}

impl<B> ComputeEngine<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: crate::backends::ComputeBackend> ComputeEngine<B> {
    pub fn try_new(backend: B) -> Result<Self, B::Error> {
        // For backends that require initialization and may fail
        // (e.g., CPU, CUDA, etc.)
        backend.init()?;
        Ok(Self { backend })
    }
}

#[cfg(feature = "wgpu")]
impl ComputeEngine<crate::backends::WgpuBackend> {
    pub async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError> {
        <Self as ManifoldCompute>::create_manifold_from_embeddings(self, embeddings, manifold_type).await
    }

    pub async fn find_nearest_neighbors(
        &self,
        manifold: &Manifold,
        node_id: &str,
        n: usize,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        <Self as ManifoldCompute>::find_nearest_neighbors(self, manifold, node_id, n).await
    }

    pub async fn calculate_geodesic_path(
        &self,
        manifold: &Manifold,
        start_node_id: &str,
        end_node_id: &str,
    ) -> Result<Vec<String>, GpuError> {
        <Self as ManifoldCompute>::calculate_geodesic_path(self, manifold, start_node_id, end_node_id).await
    }
}
// (removed unmatched closing brace and legacy code)

/// High-level trait for manifold compute operations.
#[async_trait]
pub trait ManifoldCompute {
    /// Create a manifold from high-dimensional embeddings.
    async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError>;

    /// Find nearest neighbors for a node in the manifold.
    async fn find_nearest_neighbors(
        &self,
        manifold: &Manifold,
        node_id: &str,
        n: usize,
    ) -> Result<Vec<(String, f64)>, GpuError>;

    /// Calculate the geodesic path between two nodes.
    async fn calculate_geodesic_path(
        &self,
        manifold: &Manifold,
        start_node_id: &str,
        end_node_id: &str,
    ) -> Result<Vec<String>, GpuError>;
}

// The actual implementation for ComputeEngine will be provided in a separate file/module.
// This file defines the public API and core types only.
