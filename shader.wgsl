// Voxel shader. Vertex layout (8 bytes, matches mesh::Vertex):
//   location 0: x, y, z (chunk-local, 0..=16) and face (0..6 = -X, +X, -Y, +Y, -Z, +Z)
//   location 1: block id, quad size u, quad size v, padding

struct Camera {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    fog: vec4<f32>,   // x = fog start, y = fog end (world units)
    sky: vec4<f32>,   // rgb = sky color (linear), w = 1.0 when the target is sRGB, 0.0 otherwise
}

struct Chunk {
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> chunk: Chunk;

struct VertexIn {
    @location(0) a: vec4<u32>,
    @location(1) b: vec4<u32>,
}

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) face: u32,
    @location(2) @interpolate(flat) block: u32,
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let local = vec3<f32>(f32(v.a.x), f32(v.a.y), f32(v.a.z));
    let world = chunk.origin.xyz + local;
    var out: VertexOut;
    out.clip = camera.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.face = v.a.w;
    out.block = v.b.x;
    return out;
}

fn face_normal(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, -1.0); }
        default: { return vec3<f32>(0.0, 0.0, 1.0); }
    }
}

fn face_shade(face: u32) -> f32 {
    switch face {
        case 3u: { return 1.0; }
        case 2u: { return 0.5; }
        case 0u, 1u: { return 0.8; }
        default: { return 0.65; }
    }
}

fn hash_cell(p: vec3<i32>) -> f32 {
    var h = bitcast<u32>(p.x) * 374761393u + bitcast<u32>(p.y) * 668265263u + bitcast<u32>(p.z) * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 255u) / 255.0;
}

fn block_color(block: u32, face: u32, world_y: f32) -> vec3<f32> {
    let stone = vec3<f32>(0.50, 0.50, 0.52);
    let dirt = vec3<f32>(0.45, 0.30, 0.18);
    let grass = vec3<f32>(0.30, 0.62, 0.25);
    switch block {
        case 1u: { return stone; }
        case 2u: { return dirt; }
        case 3u: {
            if face == 3u || fract(world_y) > 0.75 { return grass; }
            return dirt;
        }
        default: { return vec3<f32>(1.0, 0.0, 1.0); }
    }
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = face_normal(in.face);
    // the block that owns this face lies on the opposite side of the face plane
    let cell = vec3<i32>(floor(in.world - n * 0.5));
    let variation = 0.92 + 0.16 * hash_cell(cell);

    var color = block_color(in.block, in.face, in.world.y) * face_shade(in.face) * variation;
    color = pow(color, vec3<f32>(2.2)); // authored in sRGB, shaded in linear

    let dist = length(in.world - camera.cam_pos.xyz);
    let t = clamp((dist - camera.fog.x) / max(camera.fog.y - camera.fog.x, 0.001), 0.0, 1.0);
    color = mix(color, camera.sky.rgb, t * t);

    if camera.sky.w < 0.5 {
        color = pow(color, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(color, 1.0);
}
