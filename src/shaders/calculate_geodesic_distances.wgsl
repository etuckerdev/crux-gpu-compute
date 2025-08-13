/*
 * WGSL Compute Shader: calculate_geodesic_distances.wgsl
 * 
 * Objective: Calculate the pairwise geodesic distance between all nodes on a Torus manifold.
 * This kernel is designed for massive parallelism on the GPU.
 */

// Struct to hold the 2D coordinates of a point on the Torus
struct TorusCoord {
    u: f32,
    v: f32,
};

// Binding for the input array of coordinates
@group(0) @binding(0)
var<storage, read> coordinates: array<TorusCoord>;

// Binding for the output distance matrix
@group(0) @binding(1)
var<storage, read_write> distance_matrix: array<f32>;

// Uniforms for configuration
struct Params {
    num_coords: u32,
};

@group(0) @binding(2)
var<uniform> params: Params;

// The main compute shader function
@compute @workgroup_size(16, 16, 1) // 256 threads per workgroup, a common optimal size
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx_i = global_id.x;
    let idx_j = global_id.y;

    // Ensure we don't go out of bounds
    if (idx_i >= params.num_coords || idx_j >= params.num_coords) {
        return;
    }

    // If we are calculating the distance from a node to itself, it's zero.
    if (idx_i == idx_j) {
        distance_matrix[idx_i * params.num_coords + idx_j] = 0.0;
        return;
    }

    // Get the two coordinates to compare
    let coord_i = coordinates[idx_i];
    let coord_j = coordinates[idx_j];

    // --- Geodesic Distance Calculation for a 2-Torus ---
    // The distance on a torus needs to account for the "wrap-around" nature of the space.
    // For each dimension (u and v), we calculate the direct distance and the wrapped distance,
    // and take the shorter of the two.

    // Calculate the absolute difference in the u-coordinate
    let du_abs = abs(coord_i.u - coord_j.u);
    // The wrapped distance is 2*PI minus the direct distance (assuming u is in [0, 2*PI])
    // We'll assume coordinates are normalized to [0, 1] for simplicity here, so the wrap is 1.0.
    let du = min(du_abs, 1.0 - du_abs);

    // Calculate the absolute difference in the v-coordinate
    let dv_abs = abs(coord_i.v - coord_j.v);
    // The wrapped distance for v
    let dv = min(dv_abs, 1.0 - dv_abs);

    // The geodesic distance is the hypotenuse of the shortest paths in each dimension.
    let distance = sqrt(du * du + dv * dv);

    // Write the calculated distance to the output matrix
    // The matrix is flattened, so we calculate the linear index.
    distance_matrix[idx_i * params.num_coords + idx_j] = distance;
}