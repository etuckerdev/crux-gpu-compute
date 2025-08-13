//! Implementation of the ManifoldCompute trait for ComputeEngine

use crate::backends::{WgpuBackend, WgpuContext};
use crate::compute::{ComputeEngine, GpuError, Manifold, ManifoldCompute, ManifoldType};
use async_trait::async_trait;
use std::sync::Arc;

#[async_trait]
impl ManifoldCompute for ComputeEngine<WgpuBackend> {
    async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError> {
        // For now, use a dummy projection matrix (identity)
        let d = embeddings.get(0).map_or(0, |v| v.len());
        let output_dim = 2; // e.g., Torus is 2D
        let projection_matrix: Vec<f32> = (0..d * output_dim)
            .map(|i| if i % (d + 1) == 0 { 1.0 } else { 0.0 })
            .collect();

        // Initialize context from backend
        let (backend, context) = WgpuBackend::new_with_device()
            .await
            .map_err(|e| GpuError::Backend(format!("{e}")))?;

        // Run the projection kernel using self.backend
        let output_buffer = self.backend
            .run_project_embeddings_kernel(
                &context.device,
                &context.queue,
                embeddings,
                &projection_matrix,
                output_dim,
            )
            .await
            .map_err(|e| GpuError::Other(format!("{e:?}")))?;

        use uuid::Uuid;
        use std::sync::Arc;
        #[cfg(feature = "wgpu")]
        {
            Ok(Manifold {
                id: Uuid::new_v4(),
                manifold_type,
                n_points: embeddings.len(),
                output_dim,
                buffer: Arc::new(output_buffer),
                device: Arc::clone(&context.device),
                queue: Arc::clone(&context.queue),
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            Ok(Manifold {
                id: Uuid::new_v4(),
                manifold_type,
            })
        }
    }

    async fn find_nearest_neighbors(
        &self,
        manifold: &Manifold,
        node_id: &str,
        n: usize,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        #[cfg(not(feature = "wgpu"))]
        {
            return Err(GpuError::Other("WGPU backend not enabled".into()));
        }
        #[cfg(feature = "wgpu")]
        {
            use std::sync::Arc;
            use wgpu::util::DeviceExt;
            println!("[DEBUG] Starting find_nearest_neighbors");
            let device = Arc::clone(&manifold.device);
            let queue = Arc::clone(&manifold.queue);
            let num_coords = manifold.n_points as u32;
            let coords_buffer = &manifold.buffer;
            println!("[DEBUG] Buffers and device/queue cloned");
            let distance_matrix_size = (num_coords * num_coords * std::mem::size_of::<f32>() as u32) as wgpu::BufferAddress;
            let distance_matrix_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Distance Matrix Buffer"),
                size: distance_matrix_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            #[repr(C)]
            #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
            struct Params { num_coords: u32, _pad: [u32; 3] }
            let params = Params { num_coords, _pad: [0; 3] };
            let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Params Buffer"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            println!("[DEBUG] Buffers created");
            let shader_code = include_str!("shaders/calculate_geodesic_distances.wgsl");
            let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Distance Shader"),
                source: wgpu::ShaderSource::Wgsl(shader_code.into()),
            });
            let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Distance Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Distance Bind Group"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: coords_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: distance_matrix_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params_buffer.as_entire_binding(),
                    },
                ],
            });
            println!("[DEBUG] Bind group and layout created");
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Distance Pipeline Layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Distance Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: "main",
            });
            println!("[DEBUG] Pipeline created");
            let workgroup_x = (num_coords + 15) / 16;
            let workgroup_y = (num_coords + 15) / 16;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Distance Command Encoder"),
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Distance Compute Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
            }
            println!("[DEBUG] Dispatched compute pass");
            let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Distance Staging Buffer"),
                size: distance_matrix_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&distance_matrix_buffer, 0, &staging_buffer, 0, distance_matrix_size);
            println!("[DEBUG] Copy buffer to staging");
            queue.submit(Some(encoder.finish()));
            println!("[DEBUG] Queue submitted");

            let buffer_slice = staging_buffer.slice(..);
            let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
            println!("[DEBUG] Awaiting buffer map");

            device.poll(wgpu::Maintain::Wait);
            println!("[DEBUG] Device polled");

            if let Some(Ok(())) = rx.receive().await {
                println!("[DEBUG] Buffer mapped");
                let data = buffer_slice.get_mapped_range().to_vec();
                drop(buffer_slice);
                staging_buffer.unmap();
                println!("[DEBUG] Buffer unmapped and data read");

                let idx = node_id.parse::<usize>().map_err(|_| GpuError::Other("Invalid node_id".into()))?;
                if idx >= num_coords as usize {
                    return Err(GpuError::Other("node_id out of bounds".into()));
                }

                let distances: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
                let row_start = idx * num_coords as usize;
                let row_end = (idx + 1) * num_coords as usize;

                if row_end > distances.len() {
                    return Err(GpuError::Other("Calculated row indices are out of bounds".into()));
                }

                let row = &distances[row_start..row_end];

                let mut neighbors: Vec<(usize, f32)> = row.iter().enumerate()
                    .filter(|&(i, _)| i != idx)
                    .map(|(i, &d)| (i, d))
                    .collect();

                neighbors.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

                let result = neighbors.into_iter().take(n)
                    .map(|(i, d)| (i.to_string(), d as f64)).collect();

                println!("[DEBUG] Nearest neighbors computed");
                Ok(result)
            } else {
                Err(GpuError::Other("Failed to map buffer".into()))
            }
        }
    }

    async fn calculate_geodesic_path(
        &self,
        _manifold: &Manifold,
        _start_node_id: &str,
        _end_node_id: &str,
    ) -> Result<Vec<String>, GpuError> {
        // TODO: Implement using geodesic distance kernel and pathfinding
        Err(GpuError::Other("Not yet implemented".into()))
    }
}
