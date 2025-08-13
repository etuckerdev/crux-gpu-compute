/*
 * WGSL Compute Shader: project_embeddings.wgsl
 * 
 * Objective: Project a batch of high-dimensional embeddings to 3D coordinates using a PCA matrix.
 */



// The resulting 3D coordinate
struct Coord3D {
    x: f32,
    y: f32,
    z: f32,
};

// Uniforms holding the configuration
struct Params {
    embedding_dim: u32,
    num_embeddings: u32,
};

@group(0) @binding(0)
var<uniform> params: Params;

// Input buffer of high-dimensional embeddings (flattened)
@group(0) @binding(1)
var<storage, read> embeddings_in: array<f32>;

// Input buffer for the PCA projection matrix (3xN)
@group(0) @binding(2)
var<storage, read> pca_matrix: array<f32>;

// Output buffer for the projected 3D coordinates
@group(0) @binding(3)
var<storage, read_write> coords_out: array<Coord3D>;

// Main compute function
@compute @workgroup_size(256, 1, 1) // A common workgroup size
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;

    // Exit if we're out of bounds
    if (idx >= params.num_embeddings) {
        return;
    }

    // Calculate the offset for this embedding in the flat array
    let embedding_offset = idx * params.embedding_dim;

    // Perform matrix-vector multiplication: projected_coord = pca_matrix * embedding
    // The pca_matrix is 3xN, where N is the embedding dimension.

    // Row 0 of PCA matrix for the x-coordinate
    var x: f32 = 0.0;
    for (var i: u32 = 0u; i < params.embedding_dim; i = i + 1u) {
        x = x + pca_matrix[i] * embeddings_in[embedding_offset + i];
    }

    // Row 1 of PCA matrix for the y-coordinate
    var y: f32 = 0.0;
    for (var i: u32 = 0u; i < params.embedding_dim; i = i + 1u) {
        y = y + pca_matrix[params.embedding_dim + i] * embeddings_in[embedding_offset + i];
    }

    // Row 2 of PCA matrix for the z-coordinate
    var z: f32 = 0.0;
    for (var i: u32 = 0u; i < params.embedding_dim; i = i + 1u) {
        z = z + pca_matrix[2u * params.embedding_dim + i] * embeddings_in[embedding_offset + i];
    }

    coords_out[idx] = Coord3D(x, y, z);
}