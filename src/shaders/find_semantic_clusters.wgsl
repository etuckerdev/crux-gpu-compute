// find_semantic_clusters.wgsl
// Parallel K-Means clustering for manifold coordinates

struct Params {
    num_points: u32,
    num_centroids: u32,
};

@group(0) @binding(0) var<storage, read> coords: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> assignments: array<u32>;
@group(0) @binding(2) var<storage, read> centroids: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let n = params.num_points;
    let k = params.num_centroids;
    let idx = global_id.x;
    if (idx >= n) { return; }
    let point = coords[idx];
    var min_dist = 1e20;
    var min_j: u32 = 0u;
    for (var j: u32 = 0u; j < k; j = j + 1u) {
        let c = centroids[j];
        let diff = point - c;
        let d = sqrt(dot(diff, diff));
        if (d < min_dist) {
            min_dist = d;
            min_j = j;
        }
    }
    assignments[idx] = min_j;
}
