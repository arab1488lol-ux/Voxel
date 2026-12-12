use crate::block::Block;
use crate::chunk::{Chunk, CS};
use crate::noise::fbm;

const BASE_HEIGHT: f32 = 8.0;
const HEIGHT_RANGE: f32 = 40.0;
const NOISE_SCALE: f32 = 0.01;
const OCTAVES: u32 = 4;
const DIRT_DEPTH: i32 = 3;

/// v1 reference: recomputes noise for every chunk of a column. Chunk coords (cx, cy, cz); world Y is up.
pub fn generate_chunk(seed: u32, cx: i32, cy: i32, cz: i32) -> Chunk {
    let mut chunk = Chunk::empty();
    let size = CS as i32;
    for z in 0..size {
        for x in 0..size {
            let wx = cx * size + x;
            let wz = cz * size + z;
            let n = fbm(seed, wx as f32 * NOISE_SCALE, wz as f32 * NOISE_SCALE, OCTAVES);
            let height = (BASE_HEIGHT + n * HEIGHT_RANGE) as i32;
            for y in 0..size {
                let wy = cy * size + y;
                let block = if wy > height {
                    Block::Air
                } else if wy == height {
                    Block::Grass
                } else if wy > height - DIRT_DEPTH - 1 {
                    Block::Dirt
                } else {
                    Block::Stone
                };
                chunk.set(x, y, z, block);
            }
        }
    }
    chunk
}

/// Surface height per column, index = z * CS + x. Compute once per (cx, cz), reuse for every cy.
pub fn column_heights(seed: u32, cx: i32, cz: i32) -> [i32; CS * CS] {
    let size = CS as i32;
    let mut heights = [0i32; CS * CS];
    for z in 0..CS {
        for x in 0..CS {
            let wx = cx * size + x as i32;
            let wz = cz * size + z as i32;
            let n = fbm(seed, wx as f32 * NOISE_SCALE, wz as f32 * NOISE_SCALE, OCTAVES);
            heights[z * CS + x] = (BASE_HEIGHT + n * HEIGHT_RANGE) as i32;
        }
    }
    heights
}

/// Same blocks as `generate_chunk`, with fast paths for chunks fully above or fully inside the stone.
pub fn generate_chunk_from_heights(heights: &[i32; CS * CS], cy: i32) -> Chunk {
    let size = CS as i32;
    let base = cy * size;
    let top = base + size - 1;
    let min_h = heights.iter().copied().min().unwrap_or(0);
    let max_h = heights.iter().copied().max().unwrap_or(0);

    if base > max_h {
        return Chunk::empty();
    }
    if top <= min_h - DIRT_DEPTH - 1 {
        return Chunk::filled(Block::Stone);
    }

    let mut chunk = Chunk::empty();
    for z in 0..CS {
        for x in 0..CS {
            let height = heights[z * CS + x];
            for y in 0..size {
                let wy = base + y;
                let block = if wy > height {
                    continue;
                } else if wy == height {
                    Block::Grass
                } else if wy > height - DIRT_DEPTH - 1 {
                    Block::Dirt
                } else {
                    Block::Stone
                };
                chunk.set(x as i32, y, z as i32, block);
            }
        }
    }
    chunk
}
