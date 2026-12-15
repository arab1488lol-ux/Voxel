use crate::block::Block;
use crate::chunk::{Chunk, CS};
use crate::world::*;
use std::sync::Arc;
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(120);

fn cfg(radius: i32) -> WorldConfig {
    WorldConfig { seed: 1234, mesh_radius: radius, y_min: 0, y_max: 3, workers: 2, max_gen_in_flight: 8, max_mesh_in_flight: 8 }
}

/// Value of a world cell, with the same boundary rule the mesher uses for unloaded space.
fn block_or_boundary(w: &World, wx: i32, wy: i32, wz: i32) -> Block {
    match w.get_block(wx, wy, wz) {
        Some(b) => b,
        None if wy < w.config().y_min * CS as i32 => Block::Stone,
        None => Block::Air,
    }
}

/// Exposed block faces in all chunks of the mesh square around `center`, counted block by block.
fn expected_faces(w: &World, center: (i32, i32)) -> usize {
    let c = w.config();
    let n = CS as i32;
    let r = c.mesh_radius;
    let mut count = 0;
    for cz in center.1 - r..=center.1 + r {
        for cx in center.0 - r..=center.0 + r {
            for cy in c.y_min..=c.y_max {
                for y in 0..n {
                    for z in 0..n {
                        for x in 0..n {
                            let (wx, wy, wz) = (cx * n + x, cy * n + y, cz * n + z);
                            if !block_or_boundary(w, wx, wy, wz).is_solid() {
                                continue;
                            }
                            for (dx, dy, dz) in DIRS {
                                if !block_or_boundary(w, wx + dx, wy + dy, wz + dz).is_solid() {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    count
}

/// Sum of quad areas (w * h, from the uv of the opposite corner) in the mesh square around `center`.
fn meshed_faces(w: &World, center: (i32, i32)) -> usize {
    let r = w.config().mesh_radius;
    let mut area = 0;
    for ((cx, _, cz), m) in w.iter_meshes() {
        if (cx - center.0).abs() > r || (cz - center.1).abs() > r {
            continue;
        }
        for q in m.vertices.chunks(4) {
            area += q[2].uv[0] as usize * q[2].uv[1] as usize;
        }
    }
    area
}

#[test]
fn split_world_handles_negatives() {
    assert_eq!(split_world(0), (0, 0));
    assert_eq!(split_world(15), (0, 15));
    assert_eq!(split_world(16), (1, 0));
    assert_eq!(split_world(-1), (-1, 15));
    assert_eq!(split_world(-16), (-1, 0));
    assert_eq!(split_world(-17), (-2, 15));
    assert_eq!(world_to_chunk(-1, 17, -16), ((-1, 1, -1), [15, 1, 0]));
}

#[test]
fn neighbor_sample_picks_the_right_side() {
    let mut minus_x = Chunk::empty();
    minus_x.set(15, 3, 4, Block::Dirt);
    let mut plus_z = Chunk::empty();
    plus_z.set(7, 8, 0, Block::Grass);
    let nb: [Neighbor; 6] = [
        Neighbor::Loaded(Arc::new(minus_x)),
        Neighbor::Open,
        Neighbor::Solid,
        Neighbor::Open,
        Neighbor::Open,
        Neighbor::Loaded(Arc::new(plus_z)),
    ];
    assert_eq!(neighbor_sample(&nb, -1, 3, 4), Block::Dirt);
    assert_eq!(neighbor_sample(&nb, -1, 3, 5), Block::Air);
    assert_eq!(neighbor_sample(&nb, 16, 3, 4), Block::Air);
    assert_eq!(neighbor_sample(&nb, 5, -1, 5), Block::Stone);
    assert_eq!(neighbor_sample(&nb, 5, 16, 5), Block::Air);
    assert_eq!(neighbor_sample(&nb, 7, 8, 16), Block::Grass);
    assert_eq!(neighbor_sample(&nb, 7, 8, -1), Block::Air);
}

#[test]
fn config_is_normalized() {
    let mut c = cfg(-3);
    c.y_min = 2;
    c.y_max = 0;
    c.workers = 0;
    let w = World::new(c);
    assert_eq!(w.config().mesh_radius, 0);
    assert_eq!(w.config().y_max, 2);
    assert_eq!(w.config().workers, 1);
}

#[test]
fn world_streams_and_matches_brute_force_faces() {
    let mut w = World::new(cfg(1));
    assert!(w.run_until_settled(0, 0, LIMIT), "did not settle: {:?}", w.stats());
    let s = w.stats();
    assert_eq!(s.loaded, 5 * 5 * 4);
    assert_eq!(s.meshed, 3 * 3 * 4);
    assert_eq!(s.stale, 0);
    assert_eq!(meshed_faces(&w, (0, 0)), expected_faces(&w, (0, 0)));
}

#[test]
fn edits_across_a_chunk_border_keep_seams_correct() {
    let mut w = World::new(cfg(1));
    assert!(w.run_until_settled(0, 0, LIMIT));
    let top = (0..64).rev().find(|&y| w.get_block(0, y, 0).map_or(false, |b| b.is_solid())).expect("no terrain at 0,0");

    // two touching blocks on both sides of the x = 0 chunk border, floating above the terrain
    assert!(w.set_block(-1, top + 6, 0, Block::Stone));
    w.update(0, 0); // remesh jobs for the old version may now be in flight
    assert!(w.set_block(0, top + 6, 0, Block::Stone));
    assert!(w.set_block(0, top, 0, Block::Air));
    assert!(w.run_until_settled(0, 0, LIMIT), "did not settle: {:?}", w.stats());

    assert_eq!(w.get_block(-1, top + 6, 0), Some(Block::Stone));
    assert_eq!(w.get_block(0, top + 6, 0), Some(Block::Stone));
    assert_eq!(w.get_block(0, top, 0), Some(Block::Air));
    assert_eq!(meshed_faces(&w, (0, 0)), expected_faces(&w, (0, 0)));

    assert!(!w.set_block(100_000, 0, 0, Block::Stone));
    assert_eq!(w.get_block(100_000, 0, 0), None);
}

#[test]
fn moving_the_center_unloads_far_chunks() {
    let mut w = World::new(cfg(1));
    assert!(w.run_until_settled(0, 0, LIMIT));
    assert!(w.get_block(0, 0, 0).is_some());
    assert!(w.run_until_settled(50, 50, LIMIT), "did not settle: {:?}", w.stats());
    assert_eq!(w.get_block(0, 0, 0), None);
    let s = w.stats();
    assert_eq!(s.loaded, 5 * 5 * 4);
    assert_eq!(s.meshed, 3 * 3 * 4);
    assert_eq!(meshed_faces(&w, (50, 50)), expected_faces(&w, (50, 50)));
}

#[test]
fn dropping_a_busy_world_does_not_hang() {
    let mut w = World::new(cfg(3));
    w.update(0, 0);
    drop(w);
}

#[test]
fn surface_height_finds_the_top_block_and_none_when_unloaded() {
    let mut w = World::new(cfg(1));
    assert!(w.run_until_settled(0, 0, LIMIT));
    let h = w.surface_height(5, 7).expect("column is loaded");
    assert!(w.get_block(5, h, 7).unwrap().is_solid());
    assert!(!w.get_block(5, h + 1, 7).unwrap().is_solid());
    assert_eq!(w.surface_height(100_000, 0), None);
}

#[test]
fn player_lands_and_walks_on_the_streamed_terrain() {
    use crate::player::{Input, Player, STEP};
    let mut w = World::new(cfg(1));
    assert!(w.run_until_settled(0, 0, LIMIT));
    let h = w.surface_height(8, 8).expect("ground at the spawn column") as f32;

    // dropped from the sky it ends up standing exactly on the surface block
    let mut p = Player::new([8.5, h + 20.0, 8.5]);
    for _ in 0..300 {
        p.step(&w, &Input::default());
    }
    assert!(p.on_ground, "player did not land");
    assert!((p.pos[1] - (h + 1.0)).abs() < 0.02, "y = {}, surface = {h}", p.pos[1]);

    // walking for a while over real terrain never ends up inside a block and never falls through
    p.yaw = 0.7;
    for i in 0..600 {
        let jump = i % 40 == 0; // hop over small steps
        p.step(&w, &Input { move_forward: 1.0, jump, ..Default::default() });
        assert!(p.pos[1] > 0.0 && p.pos.iter().all(|v| v.is_finite()));
    }
    let ground = w.surface_height(p.pos[0].floor() as i32, p.pos[2].floor() as i32).expect("loaded") as f32;
    assert!(p.pos[1] >= ground + 1.0 - 0.02, "inside the terrain: y = {}, ground = {ground}", p.pos[1]);
    assert!(((p.pos[0] - 8.5).powi(2) + (p.pos[2] - 8.5).powi(2)).sqrt() > 5.0, "player barely moved");
    let _ = STEP;
}

#[test]
fn unloaded_chunks_hold_the_player_in_place() {
    use crate::player::{Input, Player};
    let w = World::new(cfg(1)); // nothing loaded yet: no update() call
    let mut p = Player::new([8.5, 30.0, 8.5]);
    p.pos[1] = 120.0; // above the world top (y_max = 3 -> 64): free fall is allowed
    p.step(&w, &Input::default());
    assert!(p.pos[1] < 120.0);
    let mut q = Player::new([8.5, 30.0, 8.5]); // inside the unloaded world range: counts as solid, so it cannot move
    for _ in 0..30 {
        q.step(&w, &Input::default());
    }
    assert_eq!(q.pos[1], 30.0);
}
