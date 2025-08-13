// manifold_reconstruct.wgsl - Dedicated kernel for manifold weight reconstruction
// Buffers:
//   @group(0) @binding(0) var<storage, read> projection_matrix: array<f32>; // [out_dim, manifold_dim]
//   @group(0) @binding(1) var<storage, read> quantized_coords: array<f32>;   // [manifold_dim]
//   @group(0) @binding(2) var<storage, read_write> output: array<f32>;       // [out_dim]
//   @group(0) @binding(3) var<uniform> params: Params;

struct Params {
    out_dim: u32,
    manifold_dim: u32,
};

@group(0) @binding(0) var<storage, read> projection_matrix: array<f32>;
@group(0) @binding(1) var<storage, read> quantized_coords: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    if (row >= params.out_dim) {
        return;
    }
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < params.manifold_dim; j = j + 1u) {
        let idx = row * params.manifold_dim + j;
        acc = acc + projection_matrix[idx] * quantized_coords[j];
    }
    output[row] = acc;
}
