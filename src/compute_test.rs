//! Basic test for ManifoldCompute API

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{ComputeEngine, ManifoldCompute, ManifoldType};

    #[tokio::test]
    async fn test_create_manifold_from_embeddings() {
        let engine = ComputeEngine::new();
        let embeddings = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let manifold_type = ManifoldType::Torus;
        let result = engine.create_manifold_from_embeddings(&embeddings, manifold_type).await;
        match result {
            Ok(manifold) => {
                assert_eq!(manifold.manifold_type, manifold_type);
                assert_eq!(manifold.n_points, embeddings.len());
                assert_eq!(manifold.output_dim, 2); // As per implementation
            }
            Err(e) => panic!("Failed to create manifold: {e:?}"),
        }
    }
}
