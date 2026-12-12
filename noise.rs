// Value noise, 2D. Deterministic for a given seed on every platform.

fn hash2(seed: u32, x: i32, z: i32) -> u32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x27d4_eb2d) ^ (z as u32).wrapping_mul(0x1656_67b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

fn lattice(seed: u32, x: i32, z: i32) -> f32 {
    hash2(seed, x, z) as f32 / u32::MAX as f32
}

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Result in 0.0..=1.0.
pub fn value_noise(seed: u32, x: f32, z: f32) -> f32 {
    let x0 = x.floor();
    let z0 = z.floor();
    let (xi, zi) = (x0 as i32, z0 as i32);
    let (fx, fz) = (smooth(x - x0), smooth(z - z0));

    let a = lattice(seed, xi, zi);
    let b = lattice(seed, xi + 1, zi);
    let c = lattice(seed, xi, zi + 1);
    let d = lattice(seed, xi + 1, zi + 1);

    let top = a + (b - a) * fx;
    let bottom = c + (d - c) * fx;
    top + (bottom - top) * fz
}

/// Fractal sum of octaves, normalized to 0.0..=1.0.
pub fn fbm(seed: u32, x: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut total = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    for o in 0..octaves {
        sum += amp * value_noise(seed.wrapping_add(o), x * freq, z * freq);
        total += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if total > 0.0 { sum / total } else { 0.0 }
}
