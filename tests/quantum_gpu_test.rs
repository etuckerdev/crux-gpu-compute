//! Test quantum GPU operations with manifold engine integration

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
mod quantum_tests {
    use crux_gpu_compute::backends::wgpu_backend::{QuantumWorkgroupConfig, WgpuBackend};
    use crux_manifold_engine::torus::TorusCoordinates;

    #[test]
    fn test_quantum_gpu_optimization_flow() {
        // Create backend (might fail if WGPU not available, but that's ok)
        if let Ok(mut backend) = WgpuBackend::new() {
            // Enable quantum optimization
            let enable_result = backend.enable_quantum_optimization(768);
            assert!(enable_result.is_ok());

            // Create test embeddings for quantum workgroup optimization
            let test_embeddings: Vec<Vec<f32>> = (0..5)
                .map(|i| (0..768).map(|j| (i + j) as f32 / 768.0).collect())
                .collect();

            // Test quantum workgroup optimization
            let optimization_result = backend.optimize_workgroup_quantum(&test_embeddings, 2.5);
            assert!(optimization_result.is_ok());

            let config = optimization_result.unwrap();
            assert!(config.workgroup_size[0] > 0);
            assert!(config.workgroup_size[1] > 0);
            assert!(config.quantum_coherence >= 0.0);
            assert!(config.estimated_performance >= 0.0);

            // Test insights
            let insights = backend.get_quantum_insights().unwrap();
            assert!(insights.manifold_optimization_active);
            assert_eq!(insights.total_quantum_workloads, 1);

            println!("✅ Quantum GPU optimization test passed!");
            println!("   Workgroup size: {:?}", config.workgroup_size);
            println!("   Quantum coherence: {:.4}", config.quantum_coherence);
            println!(
                "   Performance estimate: {:.4}",
                config.estimated_performance
            );
        } else {
            println!("⚠️  WGPU not available, skipping quantum GPU test");
        }
    }

    #[test]
    fn test_quantum_cluster_analysis_direct() {
        if let Ok(backend) = WgpuBackend::new() {
            // Create test torus coordinates
            let projections = vec![
                TorusCoordinates::new(0.1, 0.2),
                TorusCoordinates::new(0.15, 0.25),
                TorusCoordinates::new(0.12, 0.22),
                TorusCoordinates::new(0.8, 0.9), // Far outlier
            ];

            let analysis = backend.analyze_quantum_clusters(&projections, 1.5).unwrap();

            assert!(analysis.quantum_coherence > 0.0);
            assert!(analysis.quantum_coherence <= 1.0);
            assert!(analysis.cluster_density > 0.0);
            assert_eq!(analysis.data_points, 4);

            println!("✅ Quantum cluster analysis test passed!");
            println!(
                "   Centroid: u={:.3}, v={:.3}",
                analysis.centroid_coordinates.u, analysis.centroid_coordinates.v
            );
            println!("   Quantum coherence: {:.4}", analysis.quantum_coherence);
            println!("   Cluster density: {:.4}", analysis.cluster_density);
        } else {
            println!("⚠️  WGPU not available, skipping cluster analysis test");
        }
    }

    #[test]
    fn test_memory_bandwidth_estimation() {
        if let Ok(backend) = WgpuBackend::new() {
            // Test with tightly clustered coordinates (should have good bandwidth)
            let tight_projections = vec![
                TorusCoordinates::new(0.5, 0.5),
                TorusCoordinates::new(0.51, 0.51),
                TorusCoordinates::new(0.49, 0.49),
            ];

            let tight_bandwidth = backend
                .estimate_memory_bandwidth(&tight_projections)
                .unwrap();

            // Test with scattered coordinates (should have poor bandwidth)
            let scattered_projections = vec![
                TorusCoordinates::new(0.1, 0.1),
                TorusCoordinates::new(0.9, 0.9),
                TorusCoordinates::new(0.3, 0.7),
            ];

            let scattered_bandwidth = backend
                .estimate_memory_bandwidth(&scattered_projections)
                .unwrap();

            // Tight clustering should have better bandwidth efficiency
            assert!(tight_bandwidth > scattered_bandwidth);

            println!("✅ Memory bandwidth estimation test passed!");
            println!("   Tight clustering bandwidth: {:.4}", tight_bandwidth);
            println!("   Scattered bandwidth: {:.4}", scattered_bandwidth);
        } else {
            println!("⚠️  WGPU not available, skipping bandwidth test");
        }
    }
}

#[cfg(not(all(feature = "wgpu", feature = "manifold-engine")))]
mod disabled_tests {
    #[test]
    fn test_quantum_features_disabled() {
        println!("ℹ️  Quantum GPU features not enabled (requires wgpu + manifold-engine features)");
    }
}
