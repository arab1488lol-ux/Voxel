// Rust 2021: first-person player physics. Fixed timestep, AABB against blocks, axis-by-axis movement.
// Coordinates: right-handed, Y up, blocks are unit cubes with the cell (x, y, z) spanning x..x+1 etc.
// Speeds are in blocks per second. The numbers are close to Minecraft's but NOT calibrated against it.
use crate::math::MAX_PITCH;
use crate::world::World;

/// Physics runs at a fixed rate so the result does not depend on the frame rate.
pub const STEP: f32 = 1.0 / 60.0;
pub const HALF_WIDTH: f32 = 0.3;
pub const HEIGHT: f32 = 1.8;
pub const EYE_HEIGHT: f32 = 1.62;

const WALK_SPEED: f32 = 4.3;
const FLY_SPEED: f32 = 10.0;
const FLY_VERTICAL_SPEED: f32 = 8.0;
const GROUND_ACCEL: f32 = 60.0;
const AIR_ACCEL: f32 = 14.0;
const FLY_ACCEL: f32 = 50.0;
const GRAVITY: f32 = 32.0;
const JUMP_SPEED: f32 = 8.6;
const MAX_FALL_SPEED: f32 = 60.0;
const EDGE_EPS: f32 = 1e-4;
const MAX_MICRO_STEP: f32 = 0.2;
const GROUND_PROBE: f32 = 0.01;
const MAX_STEPS_PER_FRAME: u32 = 10;

/// What the physics asks the world about. Unloaded space must read as solid so the player waits for it.
pub trait Solids {
    fn is_solid(&self, x: i32, y: i32, z: i32) -> bool;
}

impl Solids for World {
    fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        match self.get_block(x, y, z) {
            Some(b) => b.is_solid(),
            // not loaded: solid inside the vertical range of the world, open sky above it
            None => y < (self.config().y_max + 1) * crate::chunk::CS as i32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// -1..1, positive = right
    pub move_right: f32,
    /// -1..1, positive = forward
    pub move_forward: f32,
    pub jump: bool,
    /// Down while flying.
    pub descend: bool,
    /// One-shot: toggles flight on the next step.
    pub toggle_fly: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Player {
    /// Center of the feet.
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub on_ground: bool,
    pub flying: bool,
}

fn approach(value: f32, target: f32, max_delta: f32) -> f32 {
    if value < target {
        (value + max_delta).min(target)
    } else {
        (value - max_delta).max(target)
    }
}

fn collides(world: &impl Solids, pos: [f32; 3]) -> bool {
    let min = [pos[0] - HALF_WIDTH, pos[1], pos[2] - HALF_WIDTH];
    let max = [pos[0] + HALF_WIDTH, pos[1] + HEIGHT, pos[2] + HALF_WIDTH];
    let lo = [min[0].floor() as i32, min[1].floor() as i32, min[2].floor() as i32];
    let hi = [(max[0] - EDGE_EPS).floor() as i32, (max[1] - EDGE_EPS).floor() as i32, (max[2] - EDGE_EPS).floor() as i32];
    for y in lo[1]..=hi[1] {
        for z in lo[2]..=hi[2] {
            for x in lo[0]..=hi[0] {
                if world.is_solid(x, y, z) {
                    return true;
                }
            }
        }
    }
    false
}

impl Player {
    pub fn new(pos: [f32; 3]) -> Player {
        Player { pos, vel: [0.0; 3], yaw: 0.0, pitch: 0.0, on_ground: false, flying: false }
    }

    pub fn eye(&self) -> [f32; 3] {
        [self.pos[0], self.pos[1] + EYE_HEIGHT, self.pos[2]]
    }

    /// Turn by drag amounts (radians). Pitch is clamped, non-finite input is ignored.
    pub fn look_by(&mut self, d_yaw: f32, d_pitch: f32) {
        if !d_yaw.is_finite() || !d_pitch.is_finite() {
            return;
        }
        self.yaw = (self.yaw + d_yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + d_pitch).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Advance by exactly `STEP` seconds.
    pub fn step(&mut self, world: &impl Solids, input: &Input) {
        if !self.pos.iter().chain(self.vel.iter()).all(|v| v.is_finite()) {
            self.vel = [0.0; 3];
            if !self.pos.iter().all(|v| v.is_finite()) {
                return;
            }
        }
        let dt = STEP;
        if input.toggle_fly {
            self.flying = !self.flying;
            self.vel[1] = 0.0;
        }

        // wish direction on the ground plane; diagonals are not faster than straight lines
        let mut mf = if input.move_forward.is_finite() { input.move_forward } else { 0.0 };
        let mut mr = if input.move_right.is_finite() { input.move_right } else { 0.0 };
        let len = (mf * mf + mr * mr).sqrt();
        if len > 1.0 {
            mf /= len;
            mr /= len;
        }
        let (sin, cos) = self.yaw.sin_cos();
        let speed = if self.flying { FLY_SPEED } else { WALK_SPEED };
        let target = [(cos * mf - sin * mr) * speed, (sin * mf + cos * mr) * speed];
        let accel = if self.flying {
            FLY_ACCEL
        } else if self.on_ground {
            GROUND_ACCEL
        } else {
            AIR_ACCEL
        };
        self.vel[0] = approach(self.vel[0], target[0], accel * dt);
        self.vel[2] = approach(self.vel[2], target[1], accel * dt);

        if self.flying {
            let up = (input.jump as i32 - input.descend as i32) as f32 * FLY_VERTICAL_SPEED;
            self.vel[1] = approach(self.vel[1], up, FLY_ACCEL * dt);
        } else {
            if self.on_ground && input.jump {
                self.vel[1] = JUMP_SPEED;
                self.on_ground = false;
            }
            self.vel[1] = (self.vel[1] - GRAVITY * dt).max(-MAX_FALL_SPEED);
        }

        self.move_axis(world, 1, self.vel[1] * dt);
        self.move_axis(world, 0, self.vel[0] * dt);
        self.move_axis(world, 2, self.vel[2] * dt);

        let probe = [self.pos[0], self.pos[1] - GROUND_PROBE, self.pos[2]];
        self.on_ground = self.vel[1] <= 0.001 && collides(world, probe);
        if self.flying && self.on_ground && input.descend {
            self.flying = false;
        }
    }

    /// Moves along one axis in small pieces; on contact it stops just before the block.
    fn move_axis(&mut self, world: &impl Solids, axis: usize, delta: f32) {
        if delta == 0.0 {
            return;
        }
        let pieces = ((delta.abs() / MAX_MICRO_STEP).ceil() as usize).max(1);
        let d = delta / pieces as f32;
        for _ in 0..pieces {
            let mut next = self.pos;
            next[axis] += d;
            if !collides(world, next) {
                self.pos = next;
                continue;
            }
            // bisect between the free position and the colliding one
            let (mut free, mut hit) = (self.pos[axis], next[axis]);
            for _ in 0..12 {
                let mid = 0.5 * (free + hit);
                let mut probe = self.pos;
                probe[axis] = mid;
                if collides(world, probe) {
                    hit = mid;
                } else {
                    free = mid;
                }
            }
            self.pos[axis] = free;
            self.vel[axis] = 0.0;
            return;
        }
    }
}

/// Turns variable frame times into a whole number of fixed physics steps.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stepper {
    acc: f32,
}

impl Stepper {
    pub fn new() -> Stepper {
        Stepper { acc: 0.0 }
    }

    pub fn advance(&mut self, frame_dt: f32) -> u32 {
        if frame_dt.is_finite() {
            self.acc += frame_dt.clamp(0.0, 0.25);
        }
        let mut steps = 0;
        while self.acc >= STEP && steps < MAX_STEPS_PER_FRAME {
            self.acc -= STEP;
            steps += 1;
        }
        if steps == MAX_STEPS_PER_FRAME {
            self.acc = self.acc.min(STEP); // far behind: drop the backlog instead of spiraling
        }
        steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Grid(fn(i32, i32, i32) -> bool);
    impl Solids for Grid {
        fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
            (self.0)(x, y, z)
        }
    }

    fn flat(_x: i32, y: i32, _z: i32) -> bool {
        y < 0
    }
    fn ledge(x: i32, y: i32, _z: i32) -> bool {
        y < 0 || (x >= 3 && y == 0)
    }
    fn wall(x: i32, y: i32, _z: i32) -> bool {
        y < 0 || x >= 5
    }

    fn run(p: &mut Player, w: &Grid, input: Input, steps: usize) {
        for _ in 0..steps {
            p.step(w, &input);
        }
    }

    #[test]
    fn falls_and_lands_on_the_ground() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 10.0, 0.5]);
        run(&mut p, &w, Input::default(), 120);
        assert!(p.on_ground);
        assert!(p.pos[1].abs() < 0.01, "y = {}", p.pos[1]);
        assert_eq!(p.vel[1], 0.0);
    }

    #[test]
    fn jump_height_is_about_one_and_a_bit_blocks() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        run(&mut p, &w, Input::default(), 5);
        assert!(p.on_ground);
        p.step(&w, &Input { jump: true, ..Default::default() });
        let mut apex = p.pos[1];
        for _ in 0..90 {
            p.step(&w, &Input::default());
            apex = apex.max(p.pos[1]);
        }
        assert!(apex > 1.05 && apex < 1.3, "apex = {apex}");
        assert!(p.on_ground);
    }

    #[test]
    fn jumping_forward_climbs_a_one_block_ledge() {
        let w = Grid(ledge);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        run(&mut p, &w, Input { move_forward: 1.0, jump: true, ..Default::default() }, 120);
        run(&mut p, &w, Input { move_forward: 1.0, ..Default::default() }, 60); // stop jumping, settle
        assert!(p.pos[0] > 3.0, "x = {}", p.pos[0]);
        assert!(p.on_ground && (p.pos[1] - 1.0).abs() < 0.01, "y = {}", p.pos[1]);
    }

    #[test]
    fn walls_stop_the_player_without_overlap() {
        let w = Grid(wall);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        run(&mut p, &w, Input { move_forward: 1.0, ..Default::default() }, 240);
        let limit = 5.0 - HALF_WIDTH;
        assert!(p.pos[0] <= limit + 1e-3 && p.pos[0] > limit - 0.05, "x = {}", p.pos[0]);
        assert!(!collides(&w, p.pos));
        assert_eq!(p.vel[0], 0.0);
    }

    #[test]
    fn walking_speed_and_diagonals() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        run(&mut p, &w, Input { move_forward: 1.0, ..Default::default() }, 60);
        let straight = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
        assert!((straight - WALK_SPEED).abs() < 0.05, "straight = {straight}");

        let mut q = Player::new([0.5, 0.0, 0.5]);
        run(&mut q, &w, Input { move_forward: 1.0, move_right: 1.0, ..Default::default() }, 60);
        let diagonal = (q.vel[0].powi(2) + q.vel[2].powi(2)).sqrt();
        assert!((diagonal - WALK_SPEED).abs() < 0.05, "diagonal = {diagonal}");
    }

    #[test]
    fn yaw_turns_the_walking_direction() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        p.yaw = std::f32::consts::FRAC_PI_2; // facing +Z
        run(&mut p, &w, Input { move_forward: 1.0, ..Default::default() }, 30);
        assert!(p.pos[2] > 1.5 && (p.pos[0] - 0.5).abs() < 0.01);
        let mut q = Player::new([0.5, 0.0, 0.5]);
        run(&mut q, &w, Input { move_right: 1.0, ..Default::default() }, 30);
        assert!(q.pos[2] > 1.5, "right of +X is +Z, z = {}", q.pos[2]); // yaw 0: right is +Z
    }

    #[test]
    fn flying_has_no_gravity_and_landing_ends_it() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        run(&mut p, &w, Input::default(), 5);
        p.step(&w, &Input { toggle_fly: true, ..Default::default() });
        assert!(p.flying);
        run(&mut p, &w, Input { jump: true, ..Default::default() }, 60);
        assert!(p.pos[1] > 4.0, "y = {}", p.pos[1]);
        run(&mut p, &w, Input::default(), 30); // vertical speed fades out with inertia
        let hover = p.pos[1];
        run(&mut p, &w, Input::default(), 60);
        assert!((p.pos[1] - hover).abs() < 0.01, "hovering drifted from {hover} to {}", p.pos[1]);
        run(&mut p, &w, Input { descend: true, ..Default::default() }, 240);
        assert!(p.on_ground && !p.flying);
    }

    #[test]
    fn non_finite_state_is_repaired() {
        let w = Grid(flat);
        let mut p = Player::new([0.5, 0.0, 0.5]);
        p.vel = [f32::NAN, f32::INFINITY, 0.0];
        p.step(&w, &Input { move_forward: f32::NAN, ..Default::default() });
        assert!(p.vel.iter().all(|v| v.is_finite()) && p.pos.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stepper_gives_the_same_step_count_at_any_frame_rate() {
        for frame_dt in [1.0 / 144.0, 1.0 / 90.0, 1.0 / 60.0, 1.0 / 30.0, 1.0 / 20.0] {
            let mut s = Stepper::new();
            let frames = (2.0 / frame_dt) as usize;
            let steps: u32 = (0..frames).map(|_| s.advance(frame_dt)).sum();
            let expected = (frames as f32 * frame_dt / STEP) as i64;
            assert!((steps as i64 - expected).abs() <= 1, "dt {frame_dt}: {steps} steps, expected about {expected}");
        }
    }

    #[test]
    fn stepper_drops_a_huge_backlog() {
        let mut s = Stepper::new();
        assert_eq!(s.advance(10.0), MAX_STEPS_PER_FRAME);
        assert!(s.advance(0.0) <= 1);
        assert_eq!(s.advance(f32::NAN), 0);
    }
}
