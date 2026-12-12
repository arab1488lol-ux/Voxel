// Rust 2021: small camera math. Right-handed, Y up, camera looks along +X at yaw = 0.
// Matrices are column-major: m[col][row], so they can be uploaded to WGSL mat4x4<f32> as they are.
// Clip space is wgpu's: x, y in -1..1, z in 0..1.

pub type Vec3 = [f32; 3];
pub type Mat4 = [[f32; 4]; 4];

pub const UP: Vec3 = [0.0, 1.0, 0.0];

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn normalize(a: Vec3) -> Vec3 {
    let len = dot(a, a).sqrt();
    if len > 1e-8 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Unit forward vector. yaw 0 = +X, yaw pi/2 = +Z; pitch > 0 looks up.
pub fn forward(yaw: f32, pitch: f32) -> Vec3 {
    [pitch.cos() * yaw.cos(), pitch.sin(), pitch.cos() * yaw.sin()]
}

pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

pub fn transform_point(m: &Mat4, p: Vec3) -> [f32; 4] {
    let v = [p[0], p[1], p[2], 1.0];
    let mut out = [0.0f32; 4];
    for r in 0..4 {
        out[r] = (0..4).map(|c| m[c][r] * v[c]).sum();
    }
    out
}

/// Perspective with vertical field of view `fov_y` (radians), depth mapped to 0..1.
pub fn perspective_rh_zo(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let h = 1.0 / (fov_y * 0.5).tan();
    let w = h / aspect;
    let r = far / (near - far);
    [[w, 0.0, 0.0, 0.0], [0.0, h, 0.0, 0.0], [0.0, 0.0, r, -1.0], [0.0, 0.0, r * near, 0.0]]
}

pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let f = normalize(dir);
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

pub const MAX_PITCH: f32 = 1.5;

impl Camera {
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = look_to_rh(self.pos, forward(self.yaw, self.pitch), UP);
        let proj = perspective_rh_zo(self.fov_y, aspect.max(0.01), self.near, self.far);
        mul(&proj, &view)
    }

    /// Turn by screen drag amounts (radians). Pitch is clamped, non-finite input is ignored.
    pub fn look_by(&mut self, d_yaw: f32, d_pitch: f32) {
        if !d_yaw.is_finite() || !d_pitch.is_finite() {
            return;
        }
        self.yaw = (self.yaw + d_yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + d_pitch).clamp(-MAX_PITCH, MAX_PITCH);
    }
}

/// Six planes, normals pointing inside: a point is inside when dot(n, p) + d >= 0 for all planes.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    /// Gribb-Hartmann extraction for a column-major view-projection with 0..1 depth.
    pub fn from_view_proj(m: &Mat4) -> Frustum {
        let row = |i: usize| [m[0][i], m[1][i], m[2][i], m[3][i]];
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        Frustum { planes: [add(r3, r0), sub(r3, r0), add(r3, r1), sub(r3, r1), r2, sub(r3, r2)] }
    }

    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        for p in &self.planes {
            let far_corner = [
                if p[0] >= 0.0 { max[0] } else { min[0] },
                if p[1] >= 0.0 { max[1] } else { min[1] },
                if p[2] >= 0.0 { max[2] } else { min[2] },
            ];
            if p[0] * far_corner[0] + p[1] * far_corner[1] + p[2] * far_corner[2] + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> Camera {
        Camera { pos: [0.0, 0.0, 0.0], yaw: 0.0, pitch: 0.0, fov_y: 1.0, near: 0.1, far: 100.0 }
    }

    fn ndc(m: &Mat4, p: Vec3) -> [f32; 3] {
        let c = transform_point(m, p);
        [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
    }

    #[test]
    fn forward_axes() {
        let f = forward(0.0, 0.0);
        assert!((f[0] - 1.0).abs() < 1e-6 && f[1].abs() < 1e-6 && f[2].abs() < 1e-6);
        let f = forward(std::f32::consts::FRAC_PI_2, 0.0);
        assert!((f[2] - 1.0).abs() < 1e-5);
        let f = forward(0.0, 0.5);
        assert!(f[1] > 0.4);
    }

    #[test]
    fn point_straight_ahead_is_centered_with_valid_depth() {
        let m = cam().view_proj(2.0);
        let p = ndc(&m, [10.0, 0.0, 0.0]);
        assert!(p[0].abs() < 1e-5 && p[1].abs() < 1e-5);
        assert!(p[2] > 0.0 && p[2] < 1.0);
        let near = ndc(&m, [0.1, 0.0, 0.0]);
        let far = ndc(&m, [100.0, 0.0, 0.0]);
        assert!(near[2].abs() < 1e-4 && (far[2] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn right_and_up_map_to_positive_ndc() {
        // yaw 0 looks along +X, so +Z is to the right and +Y is up
        let m = cam().view_proj(1.0);
        assert!(ndc(&m, [10.0, 0.0, 3.0])[0] > 0.0);
        assert!(ndc(&m, [10.0, 0.0, -3.0])[0] < 0.0);
        assert!(ndc(&m, [10.0, 3.0, 0.0])[1] > 0.0);
        assert!(ndc(&m, [10.0, -3.0, 0.0])[1] < 0.0);
    }

    #[test]
    fn frustum_culls_behind_sides_and_far() {
        let f = Frustum::from_view_proj(&cam().view_proj(1.0));
        let cube = |c: Vec3, r: f32| f.intersects_aabb([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
        assert!(cube([10.0, 0.0, 0.0], 1.0));
        assert!(!cube([-10.0, 0.0, 0.0], 1.0));
        assert!(!cube([10.0, 0.0, 50.0], 1.0));
        assert!(!cube([10.0, 50.0, 0.0], 1.0));
        assert!(!cube([500.0, 0.0, 0.0], 1.0));
        // a big box that contains the camera must not be culled
        assert!(cube([0.0, 0.0, 0.0], 20.0));
    }

    #[test]
    fn look_by_clamps_pitch_and_ignores_nan() {
        let mut c = cam();
        c.look_by(0.1, 10.0);
        assert_eq!(c.pitch, MAX_PITCH);
        c.look_by(f32::NAN, 0.0);
        assert!((c.yaw - 0.1).abs() < 1e-6);
        c.look_by(-1.0, 0.0);
        assert!(c.yaw >= 0.0 && c.yaw < std::f32::consts::TAU);
    }
}
