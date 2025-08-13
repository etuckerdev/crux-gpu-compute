# ROADMAP: The Manifold Compute Fabric

This document outlines the plan to build a high-performance, GPU-agnostic compute fabric tailored for the CRUX Manifold Engine. The goal is to create a powerful, semantic layer that makes complex manifold operations a first-class citizen, enabling our AI agents to leverage them effectively.

This is not a simple wrapper around an existing GPU library. It is a purpose-built system using `wgpu` for true hardware abstraction.

---

## Phase 1: The `WgpuBackend` - The Foundation

**Objective:** Create a robust, hardware-agnostic backend using `wgpu`. This will be the only component that deals with low-level GPU APIs.

-   **File:** `crux-gpu-compute/src/backends/wgpu_backend.rs`
-   **Tasks:**
    1.  **Device Initialization:** Implement logic to automatically select the best available GPU (NVIDIA, AMD, Intel) and initialize a `wgpu` device and queue.
    2.  **Buffer Management:** Implement functions within `WgpuBackend` for creating and managing GPU buffers (`wgpu::Buffer`). This includes allocation, writing data from the host (e.g., embeddings), and reading data back.
    3.  **Shader Compilation:** Create a mechanism to load and compile WGSL compute shaders from strings or files.
    4.  **Kernel Dispatch:** Implement a generic function to create a `wgpu::ComputePipeline` from a compiled shader and dispatch it with the specified workgroup counts.
    5.  **Implement `GpuBackend` Trait:** Ensure `WgpuBackend` fully implements the `GpuBackend` trait defined in `crux-gpu-compute/src/backends/mod.rs`.

---

## Phase 2: The Semantic Kernel Layer - The Core Power

**Objective:** Develop a library of highly optimized compute shaders written in WGSL for our specific manifold operations.

-   **New Module:** `crux-gpu-compute/src/manifold_kernels.rs`
-   **New Directory:** `crux-gpu-compute/src/shaders/` (for `.wgsl` files)
-   **Tasks:**
    1.  **`project_embeddings.wgsl`:**
        -   **Input:** A storage buffer of high-dimensional embeddings and a uniform buffer with the PCA projection matrix.
        -   **Output:** A storage buffer of projected manifold coordinates (e.g., `vec2<f32>` for Torus).
        -   **Logic:** Massively parallel matrix-vector multiplication.
    2.  **`calculate_geodesic_distances.wgsl`:**
        -   **Input:** A storage buffer of manifold coordinates.
        -   **Output:** A square matrix (storage buffer) of pairwise geodesic distances.
        -   **Logic:** Implement the distance formulas for each manifold type (Torus, Mobius, etc.), respecting their unique topologies. This will require specialized versions or dynamic logic within the shader.
    3.  **`find_semantic_clusters.wgsl`:**
        -   **Input:** A storage buffer of manifold coordinates.
        -   **Output:** An array of cluster assignments for each coordinate.
        -   **Logic:** Implement a parallel clustering algorithm like K-Means or DBSCAN that operates directly on the manifold's geometry.

---

## Phase 3: The `ManifoldCompute` Trait - The Agnostic API

**Objective:** Define a clean, high-level, and intuitive Rust trait that exposes the power of the semantic kernels without leaking low-level GPU details.

-   **File:** `crux-gpu-compute/src/lib.rs` (or a new `compute.rs` module)
-   **Tasks:**
    1.  **Define the `Manifold` struct:** This struct will act as a handle to the manifold data residing on the GPU.
    2.  **Define the `ManifoldCompute` trait:**
        ```rust
        pub trait ManifoldCompute {
            async fn create_manifold_from_embeddings(&self, embeddings: &[Vec<f32>], manifold_type: ManifoldType) -> Result<Manifold, GpuError>;
            async fn find_nearest_neighbors(&self, manifold: &Manifold, node_id: &str, n: usize) -> Result<Vec<(String, f64)>, GpuError>;
            async fn calculate_geodesic_path(&self, manifold: &Manifold, start_node_id: &str, end_node_id: &str) -> Result<Vec<String>, GpuError>;
        }
        ```
    3.  **Implement the Trait:** Implement `ManifoldCompute` for the `ComputeEngine` struct, which will orchestrate calls to the `WgpuBackend` and its kernels.

---

## Phase 4: Integration with the Software Engineer Agent

**Objective:** Refactor the `crux-software-engineer` agent to use the new, high-level `ManifoldCompute` API, making it easy for the LLM to reason about and utilize.

-   **Target Crates:** `crux-manifold-engine`, `crux_agent_implementations/crux-software-engineer`
-   **Tasks:**
    1.  **Refactor `crux-manifold-engine`:** Update `TokenEmbeddingProjector`, `cluster_embeddings`, and `ManifoldGraph` to use the `ManifoldCompute` trait for their heavy lifting.
    2.  **Update `AnalysisAgent`:** Modify the `AnalysisAgent` to use the GPU-accelerated manifold generation. The agent should now be able to build a semantic graph of the entire codebase almost instantly.
    3.  **Update `PlanningAgent`:** The `PlanningAgent` can now use `calculate_geodesic_path` to find the most efficient refactoring paths and `find_nearest_neighbors` to identify highly-coupled code that should be addressed together.
    4.  **Update LLM Prompts:** Simplify the prompts sent to the LLM. Instead of exposing complex low-level functions, expose the high-level, intuitive `ManifoldCompute` API. This is the key to making the LLM leverage the system effectively.
