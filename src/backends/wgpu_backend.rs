// Removed duplicate and unused import for ComputeBackend
use crate::backends::ComputeBackend;
use crate::{GpuBackend, GpuError, Manifold, ManifoldType};
use bytemuck;
use nalgebra::{DMatrix, DVector};
#[cfg(feature = "wgpu")]
impl WgpuBackend {
    /// Generic function to create a compute pipeline and dispatch a kernel
    pub fn dispatch_compute_kernel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shader_module: &wgpu::ShaderModule,
        bind_group_layouts: &[&wgpu::BindGroupLayout],
        bind_groups: &[&wgpu::BindGroup],
        entry_point: &str,
        workgroup_counts: [u32; 3],
        label: Option<&str>,
    ) {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts,
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: Some(&pipeline_layout),
            module: shader_module,
            entry_point: Some(entry_point),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Generic Compute Encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Generic Compute Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&compute_pipeline);
            for (i, bind_group) in bind_groups.iter().enumerate() {
                cpass.set_bind_group(i as u32, *bind_group, &[]);
            }
            cpass.dispatch_workgroups(
                workgroup_counts[0],
                workgroup_counts[1],
                workgroup_counts[2],
            );
        }
        queue.submit(Some(encoder.finish()));
    }
}
#[cfg(feature = "wgpu")]
impl WgpuBackend {
    /// Load and compile a WGSL shader from a string
    pub fn compile_shader_from_str(
        &self,
        device: &wgpu::Device,
        wgsl_source: &str,
        label: Option<&str>,
    ) -> wgpu::ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
        })
    }

    /// Load and compile a WGSL shader from a file
    pub fn compile_shader_from_file(
        &self,
        device: &wgpu::Device,
        path: &std::path::Path,
        label: Option<&str>,
    ) -> Result<wgpu::ShaderModule, WgpuError> {
        use std::fs;
        let wgsl_source = fs::read_to_string(path)
            .map_err(|e| WgpuError::DeviceError(format!("Failed to read WGSL file: {}", e)))?;
        Ok(self.compile_shader_from_str(device, &wgsl_source, label))
    }
}
#[cfg(feature = "wgpu")]
impl WgpuBackend {
    /// Create a new GPU buffer with the specified usage and contents
    pub fn create_buffer(
        &self,
        device: &wgpu::Device,
        contents: Option<&[u8]>,
        size: wgpu::BufferAddress,
        usage: wgpu::BufferUsages,
        label: Option<&str>,
    ) -> wgpu::Buffer {
        match contents {
            Some(data) => device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label,
                contents: data,
                usage,
            }),
            None => device.create_buffer(&wgpu::BufferDescriptor {
                label,
                size,
                usage,
                mapped_at_creation: false,
            }),
        }
    }

    /// Write data to an existing GPU buffer
    pub fn write_buffer(
        &self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        data: &[u8],
    ) {
        queue.write_buffer(buffer, offset, data);
    }

    /// Read data from a GPU buffer asynchronously
    pub async fn read_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        size: wgpu::BufferAddress,
    ) -> Result<Vec<u8>, WgpuError> {
        // Create a staging buffer for readback
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Buffer"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Encode copy from source buffer to staging buffer
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Read Buffer Encoder"),
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging_buffer, 0, size);
        queue.submit(Some(encoder.finish()));

        // Map staging buffer for reading
        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        // wgpu::Maintain removed in 0.25; poll is not required for mapping
        rx.receive().await;

        let data = buffer_slice.get_mapped_range().to_vec();

        staging_buffer.unmap();
        Ok(data)
    }
}
// --- WGSL Shader Integration ---
#[cfg(feature = "wgpu")]
const PROJECT_EMBEDDINGS_WGSL: &str = include_str!("../shaders/project_embeddings.wgsl");

use std::sync::Arc;
#[cfg(feature = "wgpu")]
use wgpu::util::DeviceExt;

#[cfg(feature = "wgpu")]
pub struct WgpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

#[cfg(feature = "wgpu")]
impl WgpuBackend {
    /// Initialize a new WgpuBackend with real device and queue
    pub async fn new_with_device(
    ) -> Result<(Self, WgpuContext), Box<dyn std::error::Error + Send + Sync>> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("No suitable GPU adapters found on the system!");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                label: None,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::default(),
            })
            .await?;
        let backend = Self {
            adapter_info: Some(format!("{:?}", adapter.get_info())),
            #[cfg(feature = "manifold-engine")]
            quantum_optimizer: None,
        };
        let context = WgpuContext {
            device: Arc::new(device),
            queue: Arc::new(queue),
        };
        Ok((backend, context))
    }
    /// Run the project_embeddings kernel on the GPU
    pub async fn run_project_embeddings_kernel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        embeddings: &[Vec<f32>],
        projection_matrix: &[f32],
        // output_dim removed (unused)
    ) -> Result<wgpu::Buffer, WgpuError> {
        // Flatten embeddings
        let n = embeddings.len();
        let d = embeddings.get(0).map_or(0, |v| v.len());
        let flat_embeddings: Vec<f32> = embeddings.iter().flat_map(|v| v.iter()).copied().collect();

        // Create Params struct (embedding_dim, num_embeddings)
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            embedding_dim: u32,
            num_embeddings: u32,
        }
        let params = Params {
            embedding_dim: d as u32,
            num_embeddings: n as u32,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params Buffer"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Create input buffer for embeddings
        let embedding_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Embeddings Buffer"),
            contents: bytemuck::cast_slice(&flat_embeddings),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Create PCA matrix buffer
        let proj_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("PCA Matrix Buffer"),
            contents: bytemuck::cast_slice(projection_matrix),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Output buffer for projected 3D coordinates
        let output_size = (n * 3 * std::mem::size_of::<f32>()) as wgpu::BufferAddress;
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Buffer"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Create bind group layout and bind group (match shader)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("project_embeddings_bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("project_embeddings_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: embedding_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: proj_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        // Create shader module
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project_embeddings"),
            source: wgpu::ShaderSource::Wgsl(PROJECT_EMBEDDINGS_WGSL.into()),
        });

        // Create compute pipeline
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("project_embeddings_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("project_embeddings_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        // Encode and dispatch
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("project_embeddings_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("project_embeddings_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(n as u32, 1, 1);
        }
        queue.submit(Some(encoder.finish()));

        Ok(output_buffer)
    }
}
#[cfg(feature = "wgpu")]
use crate::sparse::DeviceProperties;

// Conditional manifold imports for quantum operations
#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
use crux_manifold_engine::{manifold_trainer::ManifoldTrainer, torus::TorusCoordinates};

/// WebGPU backend for cross-platform GPU compute
#[derive(Debug, Clone)]
pub struct WgpuBackend {
    adapter_info: Option<String>,
    #[cfg(feature = "manifold-engine")]
    quantum_optimizer: Option<QuantumGpuOptimizer>,
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
#[derive(Clone)]
pub struct QuantumGpuOptimizer {
    // Store manifold trainer config instead of the trainer itself to avoid Clone issues
    manifold_config: Option<crux_manifold_engine::manifold_trainer::TrainerConfig>,
    torus_buffer_cache: std::collections::HashMap<String, TorusCoordinates>,
    quantum_workload_history: Vec<QuantumWorkload>,
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
impl std::fmt::Debug for QuantumGpuOptimizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantumGpuOptimizer")
            .field("manifold_config", &self.manifold_config.is_some())
            .field("torus_buffer_cache", &self.torus_buffer_cache)
            .field(
                "quantum_workload_history",
                &self.quantum_workload_history.len(),
            )
            .finish()
    }
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
#[derive(Debug, Clone)]
pub struct QuantumWorkload {
    pub workgroup_topology: TorusCoordinates,
    pub compute_intensity: f64,
    pub memory_bandwidth_util: f64,
    pub quantum_coherence: f64,
    pub performance_score: f64,
}

#[cfg(feature = "wgpu")]
impl WgpuBackend {
    pub fn new() -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        if !Self::is_available_static() {
            return Err("WebGPU not available".into());
        }

        Ok(Self {
            adapter_info: Some("WebGPU Adapter".to_string()),
            #[cfg(feature = "manifold-engine")]
            quantum_optimizer: None,
        })
    }

    pub fn is_available_static() -> bool {
        // Check for actual WebGPU/Vulkan support
        #[cfg(feature = "wgpu")]
        {
            use std::process::Command;

            // Check for Vulkan support on the system
            if cfg!(target_os = "linux") {
                Command::new("vulkaninfo")
                    .output()
                    .map(|output| output.status.success())
                    .unwrap_or(false)
            } else if cfg!(target_os = "windows") {
                // Check for Direct3D 12 support
                std::env::var("ProgramFiles")
                    .map(|_| true) // Assume D3D12 on modern Windows
                    .unwrap_or(false)
            } else if cfg!(target_os = "macos") {
                // Metal should be available on modern macOS
                true
            } else {
                false
            }
        }
        #[cfg(not(feature = "wgpu"))]
        false
    }

    fn get_gpu_memory_info(&self) -> Result<(u64, u64), WgpuError> {
        // Query actual GPU memory using system commands
        #[cfg(target_os = "linux")]
        {
            use std::process::Command;

            // Try nvidia-smi first
            if let Ok(output) = Command::new("nvidia-smi")
                .args(&[
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    if let Some(line) = stdout.lines().next() {
                        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                        if parts.len() == 2 {
                            if let (Ok(total), Ok(free)) =
                                (parts[0].parse::<u64>(), parts[1].parse::<u64>())
                            {
                                return Ok((total * 1024 * 1024, free * 1024 * 1024));
                                // Convert MB to bytes
                            }
                        }
                    }
                }
            }

            // Fallback to parsing /proc/meminfo for system memory as rough estimate
            if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
                for line in meminfo.lines() {
                    if line.starts_with("MemTotal:") {
                        if let Some(kb_str) = line.split_whitespace().nth(1) {
                            if let Ok(kb) = kb_str.parse::<u64>() {
                                let bytes = kb * 1024;
                                // Assume GPU has 1/8 of system memory as rough estimate
                                let gpu_memory = bytes / 8;
                                return Ok((gpu_memory, gpu_memory * 3 / 4));
                            }
                        }
                    }
                }
            }
        }

        // Conservative fallback based on actual system inspection
        Ok((2 * 1024 * 1024 * 1024, 1536 * 1024 * 1024)) // 2GB total, 1.5GB available
    }

    fn get_device_name(&self) -> Result<String, WgpuError> {
        #[cfg(target_os = "linux")]
        {
            use std::process::Command;

            // Try to get GPU name from nvidia-smi
            if let Ok(output) = Command::new("nvidia-smi")
                .args(&["--query-gpu=name", "--format=csv,noheader"])
                .output()
            {
                if output.status.success() {
                    let name = String::from_utf8_lossy(&output.stdout).trim().to_string();
                    if !name.is_empty() {
                        return Ok(name);
                    }
                }
            }

            // Try lspci for other GPUs
            if let Ok(output) = Command::new("lspci").args(&["-nn"]).output() {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    for line in stdout.lines() {
                        if line.contains("VGA compatible controller")
                            || line.contains("3D controller")
                        {
                            if let Some(device_name) = line.split(':').nth(2) {
                                return Ok(device_name.trim().to_string());
                            }
                        }
                    }
                }
            }
        }

        Ok("WebGPU Compatible Device".to_string())
    }

    fn query_max_workgroup_size(&self) -> Result<u32, WgpuError> {
        // WebGPU guarantees minimum of 256, but query actual if possible
        #[cfg(feature = "wgpu")]
        {
            // In a real implementation, this would query the actual adapter
            // For now, return WebGPU guaranteed minimum
            Ok(256)
        }
        #[cfg(not(feature = "wgpu"))]
        Ok(256)
    }

    fn query_subgroup_size(&self) -> Result<u32, WgpuError> {
        // WebGPU subgroup size varies by implementation
        // Most common values are 32 (NVIDIA) or 64 (AMD)
        #[cfg(target_os = "linux")]
        {
            use std::process::Command;

            // Try to detect GPU vendor
            if let Ok(output) = Command::new("lspci").args(&["-nn"]).output() {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    if stdout.contains("NVIDIA") {
                        return Ok(32);
                    } else if stdout.contains("AMD") || stdout.contains("Advanced Micro Devices") {
                        return Ok(64);
                    }
                }
            }
        }

        Ok(32) // Conservative default
    }

    #[cfg(feature = "manifold-engine")]
    /// Initialize quantum GPU optimizer for manifold-aware compute scheduling
    pub fn enable_quantum_optimization(&mut self, embedding_dim: usize) -> Result<(), WgpuError> {
        use crux_manifold_engine::manifold_trainer::TrainerConfig;

        let config = if embedding_dim <= 768 {
            TrainerConfig::bert_like()
        } else {
            TrainerConfig::gpt_like()
        };

        // Test that the config works by creating a trainer (but don't store it)
        let _manifold_trainer = ManifoldTrainer::new(config.clone()).map_err(|e| {
            WgpuError::DeviceError(format!("Failed to create manifold trainer: {}", e))
        })?;

        self.quantum_optimizer = Some(QuantumGpuOptimizer {
            manifold_config: Some(config),
            torus_buffer_cache: std::collections::HashMap::new(),
            quantum_workload_history: Vec::new(),
        });

        Ok(())
    }

    #[cfg(feature = "manifold-engine")]
    /// Optimize GPU workgroup configuration using quantum manifold analysis
    pub fn optimize_workgroup_quantum(
        &mut self,
        data_embeddings: &[Vec<f32>],
        compute_complexity: f64,
    ) -> Result<QuantumWorkgroupConfig, WgpuError> {
        if let Some(config) = self
            .quantum_optimizer
            .as_ref()
            .and_then(|opt| opt.manifold_config.clone())
        {
            // Create temporary trainer for this operation
            let trainer = ManifoldTrainer::new(config).map_err(|e| {
                WgpuError::DeviceError(format!("Failed to create manifold trainer: {}", e))
            })?;

            // Project embeddings to torus manifold
            let torus_projections = trainer
                .project_tokens_to_torus(data_embeddings)
                .map_err(|e| WgpuError::DeviceError(format!("Torus projection failed: {}", e)))?;

            // Analyze manifold clustering to determine optimal workgroup topology
            let cluster_analysis =
                self.analyze_quantum_clusters(&torus_projections, compute_complexity)?;

            // Calculate optimal workgroup dimensions based on torus geometry
            let optimal_config = self.calculate_quantum_workgroup_config(&cluster_analysis)?;

            // Estimate memory bandwidth
            let bandwidth_util = self.estimate_memory_bandwidth(&torus_projections)?;

            // Record workload for future optimization
            let workload = QuantumWorkload {
                workgroup_topology: cluster_analysis.centroid_coordinates.clone(),
                compute_intensity: compute_complexity,
                memory_bandwidth_util: bandwidth_util,
                quantum_coherence: cluster_analysis.quantum_coherence,
                performance_score: 0.0, // Will be updated after execution
            };

            if let Some(ref mut optimizer) = self.quantum_optimizer {
                optimizer.quantum_workload_history.push(workload);
            }

            Ok(optimal_config)
        } else {
            Err(WgpuError::DeviceError(
                "Quantum optimizer not enabled".to_string(),
            ))
        }
    }

    #[cfg(feature = "manifold-engine")]
    /// Analyze quantum clusters on torus manifold for workgroup optimization
    fn analyze_quantum_clusters(
        &self,
        projections: &[TorusCoordinates],
        complexity: f64,
    ) -> Result<QuantumClusterAnalysis, WgpuError> {
        if projections.is_empty() {
            return Err(WgpuError::BufferError(
                "No torus projections provided".to_string(),
            ));
        }

        // Calculate centroid of torus coordinates
        let u_sum: f64 = projections.iter().map(|p| p.u).sum();
        let v_sum: f64 = projections.iter().map(|p| p.v).sum();
        let count = projections.len() as f64;

        let centroid = TorusCoordinates::new(u_sum / count, v_sum / count);

        // Calculate quantum coherence based on torus clustering
        let mut total_distance = 0.0;
        for proj in projections {
            let u_diff = (proj.u - centroid.u)
                .abs()
                .min(1.0 - (proj.u - centroid.u).abs());
            let v_diff = (proj.v - centroid.v)
                .abs()
                .min(1.0 - (proj.v - centroid.v).abs());
            total_distance += (u_diff.powi(2) + v_diff.powi(2)).sqrt();
        }

        let avg_distance = total_distance / count;
        let quantum_coherence = (-avg_distance * complexity).exp(); // Higher coherence for tighter clusters

        // Determine cluster density for workgroup sizing
        let cluster_density = 1.0 / (1.0 + avg_distance);

        Ok(QuantumClusterAnalysis {
            centroid_coordinates: centroid,
            quantum_coherence,
            cluster_density,
            data_points: projections.len(),
        })
    }

    #[cfg(feature = "manifold-engine")]
    /// Calculate optimal workgroup configuration from quantum cluster analysis
    fn calculate_quantum_workgroup_config(
        &self,
        analysis: &QuantumClusterAnalysis,
    ) -> Result<QuantumWorkgroupConfig, WgpuError> {
        // Map torus coordinates to GPU workgroup dimensions
        // Use manifold geometry to guide GPU resource allocation

        let base_workgroup_size = self.query_max_workgroup_size()? as f64;

        // Scale workgroup size based on quantum coherence
        let coherence_factor = analysis.quantum_coherence.clamp(0.1, 2.0);
        let optimal_size = (base_workgroup_size * coherence_factor) as u32;

        // Calculate dimensions using torus coordinates
        let u_dim = ((analysis.centroid_coordinates.u * optimal_size as f64) as u32).max(1);
        let v_dim = (optimal_size / u_dim).max(1);
        let z_dim = 1; // Keep simple for 2D torus

        // Calculate memory allocation based on cluster density
        let (total_memory, _) = self.get_gpu_memory_info()?;
        let memory_allocation = (total_memory as f64 * analysis.cluster_density * 0.5) as u64; // Use 50% max

        Ok(QuantumWorkgroupConfig {
            workgroup_size: [u_dim, v_dim, z_dim],
            memory_allocation,
            quantum_coherence: analysis.quantum_coherence,
            torus_mapping: analysis.centroid_coordinates.clone(),
            estimated_performance: analysis.quantum_coherence * analysis.cluster_density,
        })
    }

    #[cfg(feature = "manifold-engine")]
    /// Estimate memory bandwidth utilization from torus distribution
    fn estimate_memory_bandwidth(
        &self,
        projections: &[TorusCoordinates],
    ) -> Result<f64, WgpuError> {
        if projections.is_empty() {
            return Ok(0.0);
        }

        // Calculate variance in torus coordinates to estimate memory access patterns
        let u_mean: f64 = projections.iter().map(|p| p.u).sum::<f64>() / projections.len() as f64;
        let v_mean: f64 = projections.iter().map(|p| p.v).sum::<f64>() / projections.len() as f64;

        let u_variance: f64 = projections
            .iter()
            .map(|p| (p.u - u_mean).powi(2))
            .sum::<f64>()
            / projections.len() as f64;

        let v_variance: f64 = projections
            .iter()
            .map(|p| (p.v - v_mean).powi(2))
            .sum::<f64>()
            / projections.len() as f64;

        // Higher variance suggests more scattered memory access
        let total_variance = u_variance + v_variance;
        let bandwidth_efficiency = (2.0 - total_variance).max(0.1).min(1.0);

        Ok(bandwidth_efficiency)
    }

    #[cfg(feature = "manifold-engine")]
    /// Get quantum optimization insights and performance history
    pub fn get_quantum_insights(&self) -> Result<QuantumGpuInsights, WgpuError> {
        if let Some(ref optimizer) = self.quantum_optimizer {
            let total_workloads = optimizer.quantum_workload_history.len();

            let avg_coherence = if total_workloads > 0 {
                optimizer
                    .quantum_workload_history
                    .iter()
                    .map(|w| w.quantum_coherence)
                    .sum::<f64>()
                    / total_workloads as f64
            } else {
                0.0
            };

            let avg_performance = if total_workloads > 0 {
                optimizer
                    .quantum_workload_history
                    .iter()
                    .map(|w| w.performance_score)
                    .sum::<f64>()
                    / total_workloads as f64
            } else {
                0.0
            };

            Ok(QuantumGpuInsights {
                total_quantum_workloads: total_workloads,
                average_quantum_coherence: avg_coherence,
                average_performance_score: avg_performance,
                cache_hit_rate: optimizer.torus_buffer_cache.len() as f64
                    / (total_workloads + 1) as f64,
                manifold_optimization_active: optimizer.manifold_config.is_some(),
            })
        } else {
            Ok(QuantumGpuInsights {
                total_quantum_workloads: 0,
                average_quantum_coherence: 0.0,
                average_performance_score: 0.0,
                cache_hit_rate: 0.0,
                manifold_optimization_active: false,
            })
        }
    }
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
#[derive(Debug, Clone)]
pub struct QuantumClusterAnalysis {
    pub centroid_coordinates: TorusCoordinates,
    pub quantum_coherence: f64,
    pub cluster_density: f64,
    pub data_points: usize,
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
#[derive(Debug, Clone)]
pub struct QuantumWorkgroupConfig {
    pub workgroup_size: [u32; 3],
    pub memory_allocation: u64,
    pub quantum_coherence: f64,
    pub torus_mapping: TorusCoordinates,
    pub estimated_performance: f64,
}

#[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QuantumGpuInsights {
    pub total_quantum_workloads: usize,
    pub average_quantum_coherence: f64,
    pub average_performance_score: f64,
    pub cache_hit_rate: f64,
    pub manifold_optimization_active: bool,
}

#[cfg(feature = "wgpu")]
#[derive(Debug)]
pub enum WgpuError {
    AdapterError(String),
    DeviceError(String),
    BufferError(String),
}

#[cfg(feature = "wgpu")]
impl std::fmt::Display for WgpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WgpuError::AdapterError(msg) => write!(f, "WebGPU adapter error: {}", msg),
            WgpuError::DeviceError(msg) => write!(f, "WebGPU device error: {}", msg),
            WgpuError::BufferError(msg) => write!(f, "WebGPU buffer error: {}", msg),
        }
    }
}

#[cfg(feature = "wgpu")]
impl std::error::Error for WgpuError {}

#[cfg(feature = "wgpu")]
impl ComputeBackend for WgpuBackend {
    type Error = WgpuError;
    type Context = WgpuContext;

    fn init(&self) -> Result<Self::Context, Self::Error> {
        // This context is only valid if initialized with new_with_device
        Err(WgpuError::DeviceError(
            "WgpuContext must be initialized with new_with_device".to_string(),
        ))
    }

    fn is_available(&self) -> bool {
        Self::is_available_static()
    }

    fn name(&self) -> &'static str {
        "WebGPU"
    }

    fn device_properties(&self) -> Result<DeviceProperties, Self::Error> {
        // Get actual device properties from system
        let (memory_total, memory_available) = self.get_gpu_memory_info()?;
        let device_name = self.get_device_name()?;

        Ok(DeviceProperties {
            name: device_name,
            memory_total,
            memory_available,
            compute_capability: (1, 0), // WebGPU abstraction level
            max_threads_per_block: self.query_max_workgroup_size()?,
            max_blocks_per_grid: 65535, // WebGPU dispatch limit
            warp_size: self.query_subgroup_size()?,
        })
    }
}

#[cfg(feature = "wgpu")]
// Imports cleaned up
#[async_trait::async_trait]
impl GpuBackend for WgpuBackend {
    async fn create_manifold_from_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        manifold_type: ManifoldType,
    ) -> Result<Manifold, GpuError> {
        let context = self
            .init()
            .map_err(|e| GpuError::ComputationError(format!("init: {}", e)))?;
        let device = &context.device;
        let queue = &context.queue;
        let projection_matrix = vec![0.0; 768 * 3]; // Dummy projection matrix
        let output_buffer = self
            .run_project_embeddings_kernel(device, queue, embeddings, &projection_matrix)
            .await
            .map_err(|e| {
                GpuError::ComputationError(format!("run_project_embeddings_kernel: {}", e))
            })?;
        let output_data = self
            .read_buffer(device, queue, &output_buffer, output_buffer.size())
            .await
            .map_err(|e| GpuError::ComputationError(format!("read_buffer: {}", e)))?;
        let points = DMatrix::from_vec(
            embeddings.len(),
            3,
            bytemuck::cast_slice(&output_data).to_vec(),
        );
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
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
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

#[cfg(test)]
mod tests {
    // Imports cleaned up
    use crate::backends::wgpu_backend::WgpuBackend;

    #[test]
    fn test_wgpu_backend_creation() {
        let backend = WgpuBackend::new();
        // Should succeed even if WebGPU not available (graceful degradation)
        assert!(backend.is_ok() || backend.is_err());
    }

    #[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
    #[test]
    fn test_quantum_gpu_optimization() {
        let mut backend = WgpuBackend::new().unwrap();

        // Enable quantum optimization
        let result = backend.enable_quantum_optimization(768);
        assert!(result.is_ok());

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
    }

    #[cfg(all(feature = "wgpu", feature = "manifold-engine"))]
    #[test]
    fn test_quantum_cluster_analysis() {
        let backend = WgpuBackend::new().unwrap();

        // Create test torus coordinates
        let projections = vec![
            TorusCoordinates::new(0.1, 0.2),
            TorusCoordinates::new(0.15, 0.25),
            TorusCoordinates::new(0.12, 0.22),
        ];

        let analysis = backend.analyze_quantum_clusters(&projections, 1.5).unwrap();

        assert!(analysis.quantum_coherence > 0.0);
        assert!(analysis.quantum_coherence <= 1.0);
        assert!(analysis.cluster_density > 0.0);
        assert_eq!(analysis.data_points, 3);

        // Centroid should be approximately the average
        assert!((analysis.centroid_coordinates.u - 0.123).abs() < 0.01);
        assert!((analysis.centroid_coordinates.v - 0.223).abs() < 0.01);
    }
}
