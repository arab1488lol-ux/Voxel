// v2 greedy mesher. Right-handed, Y up, CCW front faces, 1 unit = 1 block, chunk-local positions 0..=16.
// Reads blocks from an 18^3 padded copy so the hot loops have no bounds logic and no closure calls.
use crate::block::Block;
use crate::chunk::{Chunk, CS};

const PS: usize = CS + 2;
/// Index step along x, y, z in the padded array (index = x + PS * z + PS * PS * y, all +1 offset).
const STRIDE: [usize; 3] = [1, PS * PS, PS];
const PAD_ORIGIN: usize = 1 + PS + PS * PS;

/// 8 bytes. `face`: 0..6 = -X, +X, -Y, +Y, -Z, +Z. `uv` is the quad size in blocks (tiles the texture).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [u8; 3],
    pub face: u8,
    pub block: u8,
    pub uv: [u8; 2],
    pub pad: u8,
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    /// u16 is enough: a 16^3 chunk cannot exceed 52224 vertices (worst case is a 3D checkerboard).
    pub indices: Vec<u16>,
}

impl Mesh {
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }
}

fn pidx(x: i32, y: i32, z: i32) -> usize {
    ((x + 1) as usize) + PS * ((z + 1) as usize) + PS * PS * ((y + 1) as usize)
}

fn build_padded<F>(chunk: &Chunk, sample: &F) -> [u8; PS * PS * PS]
where
    F: Fn(i32, i32, i32) -> Block,
{
    let mut pad = [0u8; PS * PS * PS];
    let raw = chunk.raw();
    for y in 0..CS {
        for z in 0..CS {
            let src = &raw[(y * CS + z) * CS..][..CS];
            let dst = pidx(0, y as i32, z as i32);
            for x in 0..CS {
                pad[dst + x] = src[x] as u8;
            }
        }
    }
    // Only face-adjacent padding cells are ever read; edges and corners stay 0.
    let n = CS as i32;
    for a in 0..n {
        for b in 0..n {
            pad[pidx(-1, a, b)] = sample(-1, a, b) as u8;
            pad[pidx(n, a, b)] = sample(n, a, b) as u8;
            pad[pidx(a, -1, b)] = sample(a, -1, b) as u8;
            pad[pidx(a, n, b)] = sample(a, n, b) as u8;
            pad[pidx(a, b, -1)] = sample(a, b, -1) as u8;
            pad[pidx(a, b, n)] = sample(a, b, n) as u8;
        }
    }
    pad
}

/// `sample` is asked for blocks one step outside the chunk (local coords, -1 or CS on one axis).
/// Pass `|x, y, z| chunk.get(x, y, z)` when neighbors are not loaded: border faces get drawn.
pub fn mesh_chunk<F>(chunk: &Chunk, sample: F) -> Mesh
where
    F: Fn(i32, i32, i32) -> Block,
{
    let mut mesh = Mesh::default();
    mesh_chunk_into(chunk, sample, &mut mesh);
    mesh
}

/// Clears `mesh` and refills it, reusing its allocations.
pub fn mesh_chunk_into<F>(chunk: &Chunk, sample: F, mesh: &mut Mesh)
where
    F: Fn(i32, i32, i32) -> Block,
{
    mesh.clear();
    if chunk.is_empty() {
        return;
    }
    let pad = build_padded(chunk, &sample);

    for d in 0..3usize {
        let u = (d + 1) % 3;
        let v = (d + 2) % 3;
        let (sd, su, sv) = (STRIDE[d], STRIDE[u], STRIDE[v]);
        for front in [false, true] {
            for slice in 0..CS {
                let mut mask = [0u8; CS * CS];
                let mut any = false;
                for j in 0..CS {
                    let row = PAD_ORIGIN + slice * sd + j * sv;
                    for i in 0..CS {
                        let idx = row + i * su;
                        let b = pad[idx];
                        if b == 0 {
                            continue;
                        }
                        let nb = if front { pad[idx + sd] } else { pad[idx - sd] };
                        if nb == 0 {
                            mask[j * CS + i] = b;
                            any = true;
                        }
                    }
                }
                if !any {
                    continue;
                }

                for j in 0..CS {
                    let mut i = 0;
                    while i < CS {
                        let b = mask[j * CS + i];
                        if b == 0 {
                            i += 1;
                            continue;
                        }
                        let mut w = 1;
                        while i + w < CS && mask[j * CS + i + w] == b {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow: while j + h < CS {
                            for k in 0..w {
                                if mask[(j + h) * CS + i + k] != b {
                                    break 'grow;
                                }
                            }
                            h += 1;
                        }
                        for dj in 0..h {
                            for di in 0..w {
                                mask[(j + dj) * CS + i + di] = 0;
                            }
                        }
                        emit_quad(mesh, d, u, v, front, slice, i, j, w, h, b);
                        i += w;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_quad(
    mesh: &mut Mesh,
    d: usize,
    u: usize,
    v: usize,
    front: bool,
    slice: usize,
    i: usize,
    j: usize,
    w: usize,
    h: usize,
    block: u8,
) {
    let mut origin = [0u8; 3];
    origin[d] = (slice + front as usize) as u8;
    origin[u] = i as u8;
    origin[v] = j as u8;
    let mut du = [0u8; 3];
    du[u] = w as u8;
    let mut dv = [0u8; 3];
    dv[v] = h as u8;

    let add = |a: [u8; 3], b: [u8; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let corners = [origin, add(origin, du), add(add(origin, du), dv), add(origin, dv)];
    let uvs = [[0u8, 0], [w as u8, 0], [w as u8, h as u8], [0, h as u8]];
    let face = (d * 2 + front as usize) as u8;

    debug_assert!(mesh.vertices.len() + 4 <= u16::MAX as usize + 1);
    let base = mesh.vertices.len() as u16;
    for k in 0..4 {
        mesh.vertices.push(Vertex { pos: corners[k], face, block, uv: uvs[k], pad: 0 });
    }
    // u x v = +d (cyclic axes), so u-then-v is CCW seen from +d; reverse for the back face.
    let order: [u16; 6] = if front { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
    mesh.indices.extend(order.iter().map(|o| base + o));
}
