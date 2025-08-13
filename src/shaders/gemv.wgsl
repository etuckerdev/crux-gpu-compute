
// gemv.wgsl - General Matrix-Vector Multiplication (GEMV) Compute Shader
// Supports both dense and sparse (CSR) matrix formats for LLM inference
//
// TODO: Parameterize for f16/f32, quantization, batched GEMM
//
// Buffers:
//   @group(0) @binding(0) var<storage, read> matrix: array<f32>;         // Dense: row-major, Sparse: values
//   @group(0) @binding(1) var<storage, read> vector: array<f32>;         // Input vector x
//   @group(0) @binding(2) var<storage, read_write> output: array<f32>;   // Output vector y
//   @group(0) @binding(3) var<storage, read> row_offsets: array<u32>;    // CSR: row offsets (sparse only)
//   @group(0) @binding(4) var<storage, read> col_indices: array<u32>;    // CSR: column indices (sparse only)
//   @group(0) @binding(5) var<uniform> params: Params;                   // Shape, alpha, beta, flags

struct Params {
    rows: u32,
    cols: u32,
    alpha: f32,
    beta: f32,
    is_sparse: u32, // 0 = dense, 1 = CSR
};

@group(0) @binding(0) var<storage, read> matrix: array<f32>;
@group(0) @binding(1) var<storage, read> vector: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> row_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> col_indices: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    if (row >= params.rows) {
        return;
    }

    var acc: f32 = 0.0;
    if (params.is_sparse == 0u) {
        // Dense GEMV: y[row] = alpha * dot(A[row, :], x) + beta * y[row]
        for (var col: u32 = 0u; col < params.cols; col = col + 1u) {
            let idx = row * params.cols + col;
            acc = acc + matrix[idx] * vector[col];
        }
    } else {
        // Sparse GEMV (CSR): y[row] = alpha * dot(A[row, :], x) + beta * y[row]
        let start = row_offsets[row];
        let end = row_offsets[row + 1u];
        for (var idx = start; idx < end; idx = idx + 1u) {
            let col = col_indices[idx];
            acc = acc + matrix[idx] * vector[col];
        }
    }
    output[row] = params.alpha * acc + params.beta * output[row];
}

// TODO: Optimize for memory coalescing, shared memory, f16, quantization
// TODO: Add batched GEMM, support for block-sparse, etc.
