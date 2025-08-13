// Removed unused import
use crate::{GpuBackend, GpuError, Manifold, ManifoldType};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

#[derive(Debug, Clone, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl GpuBackend for CpuBackend {
    async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError> {
        let rows = embeddings.len();
        if rows == 0 {
            return Err(GpuError::ConfigurationError(
                "No embeddings provided".to_string(),
            ));
        }
        let cols = embeddings[0].len();
        let data = embeddings.iter().flatten().cloned().collect::<Vec<f32>>();
        let points = DMatrix::from_vec(rows, cols, data);
        Ok(Manifold {
            manifold_type,
            points,
        })
    }

    async fn find_nearest_neighbors(
        &self,
        manifold: &Manifold,
        point: &[f32],
        n: usize,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        let point_vec = DVector::from_vec(point.to_vec());
        let mut distances = manifold
            .points
            .row_iter()
            .enumerate()
            .map(|(i, row)| {
                let row_vec: Vec<f32> = row.iter().copied().collect();
                let distance = point_vec
                    .iter()
                    .zip(row_vec.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt() as f64;
                (i.to_string(), distance)
            })
            .collect::<Vec<_>>();
        distances.par_sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        Ok(distances.into_iter().take(n).collect())
    }

    async fn calculate_geodesic_distance(
        &self,
        _manifold: &Manifold,
        point_a: &[f32],
        point_b: &[f32],
    ) -> Result<f64, GpuError> {
        let point_a_vec = DVector::from_vec(point_a.to_vec());
        let point_b_vec = DVector::from_vec(point_b.to_vec());
        let a: Vec<f32> = point_a_vec.iter().copied().collect();
        let b: Vec<f32> = point_b_vec.iter().copied().collect();
        let distance = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt() as f64;
        Ok(distance)
    }
}
