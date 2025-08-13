// attention.wgsl - Simple dense attention kernel for LLM inference
// Buffers:
//   @group(0) @binding(0) var<storage, read> weights: array<f32>; // [d_model, d_model]
//   @group(0) @binding(1) var<storage, read> input: array<f32>;   // [d_model]
//   @group(0) @binding(2) var<storage, read_write> output: array<f32>; // [d_model]
//
// Computes: output = weights * input

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    let d_model = arrayLength(&input);
    if (row >= d_model) {
        return;
    }
    var acc: f32 = 0.0;
    for (var col: u32 = 0u; col < d_model; col = col + 1u) {
        let idx = row * d_model + col;
        acc = acc + weights[idx] * input[col];
    }
    output[row] = acc;
}
