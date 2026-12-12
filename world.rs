// Rust 2021: chunk storage, streaming around a center column, background generation and meshing.
// Chunk coords (cx, cy, cz), world Y up. Block coords in world space are i32.
// Meshing rule: a chunk is meshed only when all 6 neighbors are loaded, or lie outside the vertical
// range (below y_min counts as solid, above y_max as open), so seams never see "unloaded" air.
use crate::block::Block;
use crate::chunk::{Chunk, CS};
use crate::mesh::{self, Mesh};
use crate::terrain;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub type ChunkPos = (i32, i32, i32);
const N: i32 = CS as i32;

/// -X, +X, -Y, +Y, -Z, +Z; same order as `Vertex::face`.
pub const DIRS: [(i32, i32, i32); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];

#[derive(Clone, Copy, Debug)]
pub struct WorldConfig {
    pub seed: u32,
    /// Chunks are meshed inside a square of this radius (in chunks) around the center column.
    /// Terrain is generated one ring further, and unloaded two rings further.
    pub mesh_radius: i32,
    /// Inclusive range of vertical chunk indices that exist.
    pub y_min: i32,
    pub y_max: i32,
    pub workers: usize,
    pub max_gen_in_flight: usize,
    pub max_mesh_in_flight: usize,
}

pub fn default_workers() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(2).saturating_sub(1).clamp(1, 8)
}

/// World coordinate -> (chunk coordinate, local coordinate), correct for negatives.
pub fn split_world(w: i32) -> (i32, i32) {
    (w.div_euclid(N), w.rem_euclid(N))
}

pub fn world_to_chunk(wx: i32, wy: i32, wz: i32) -> (ChunkPos, [i32; 3]) {
    let (cx, lx) = split_world(wx);
    let (cy, ly) = split_world(wy);
    let (cz, lz) = split_world(wz);
    ((cx, cy, cz), [lx, ly, lz])
}

#[derive(Clone)]
pub enum Neighbor {
    Loaded(Arc<Chunk>),
    Solid,
    Open,
}

/// Block one step outside a chunk (local coords, exactly one axis is -1 or CS), as the mesher asks for it.
pub fn neighbor_sample(nb: &[Neighbor; 6], x: i32, y: i32, z: i32) -> Block {
    let dir = if x < 0 {
        0
    } else if x >= N {
        1
    } else if y < 0 {
        2
    } else if y >= N {
        3
    } else if z < 0 {
        4
    } else if z >= N {
        5
    } else {
        return Block::Air;
    };
    match &nb[dir] {
        Neighbor::Loaded(c) => c.get(x.rem_euclid(N), y.rem_euclid(N), z.rem_euclid(N)),
        Neighbor::Solid => Block::Stone,
        Neighbor::Open => Block::Air,
    }
}

fn copy_chunk(c: &Chunk) -> Chunk {
    let mut n = Chunk::empty();
    for (i, &b) in c.raw().iter().enumerate() {
        if b.is_solid() {
            n.set((i % CS) as i32, (i / (CS * CS)) as i32, ((i / CS) % CS) as i32, b);
        }
    }
    n
}

enum Job {
    Generate { cx: i32, cz: i32 },
    Mesh { pos: ChunkPos, version: u64, chunk: Arc<Chunk>, neighbors: [Neighbor; 6] },
}

enum Done {
    Generated { cx: i32, cz: i32, chunks: Vec<Chunk> },
    Meshed { pos: ChunkPos, version: u64, mesh: Mesh },
}

fn worker_loop(cfg: WorldConfig, rx: Arc<Mutex<Receiver<Job>>>, tx: Sender<Done>) {
    loop {
        let job = match rx.lock() {
            Ok(guard) => guard.recv(),
            Err(_) => return,
        };
        let Ok(job) = job else { return };
        let done = match job {
            Job::Generate { cx, cz } => {
                let heights = terrain::column_heights(cfg.seed, cx, cz);
                let chunks = (cfg.y_min..=cfg.y_max)
                    .map(|cy| terrain::generate_chunk_from_heights(&heights, cy))
                    .collect();
                Done::Generated { cx, cz, chunks }
            }
            Job::Mesh { pos, version, chunk, neighbors } => {
                let mesh = mesh::mesh_chunk(&chunk, |x, y, z| neighbor_sample(&neighbors, x, y, z));
                Done::Meshed { pos, version, mesh }
            }
        };
        if tx.send(done).is_err() {
            return;
        }
    }
}

struct Entry {
    chunk: Arc<Chunk>,
    /// Unique per change of this chunk or of a border neighbor; stale mesh results are dropped by it.
    version: u64,
    mesh: Option<Mesh>,
    /// Changes every time `mesh` is replaced; the renderer re-uploads when it differs from what it holds.
    mesh_serial: u64,
    meshed_version: Option<u64>,
    in_flight: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub loaded: usize,
    /// Chunks inside the mesh radius whose mesh is up to date.
    pub meshed: usize,
    /// Chunks inside the mesh radius that still need a (new) mesh.
    pub stale: usize,
    pub pending_gen: usize,
    pub mesh_in_flight: usize,
}

pub struct World {
    cfg: WorldConfig,
    entries: HashMap<ChunkPos, Entry>,
    pending_gen: HashSet<(i32, i32)>,
    mesh_in_flight: usize,
    center: (i32, i32),
    next_version: u64,
    job_tx: Option<Sender<Job>>,
    done_rx: Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
}

impl World {
    pub fn new(mut cfg: WorldConfig) -> World {
        cfg.mesh_radius = cfg.mesh_radius.max(0);
        cfg.y_max = cfg.y_max.max(cfg.y_min);
        cfg.workers = cfg.workers.max(1);
        cfg.max_gen_in_flight = cfg.max_gen_in_flight.max(1);
        cfg.max_mesh_in_flight = cfg.max_mesh_in_flight.max(1);

        let (job_tx, job_rx) = channel::<Job>();
        let (done_tx, done_rx) = channel::<Done>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let workers = (0..cfg.workers)
            .map(|_| {
                let rx = Arc::clone(&job_rx);
                let tx = done_tx.clone();
                thread::spawn(move || worker_loop(cfg, rx, tx))
            })
            .collect();
        World {
            cfg,
            entries: HashMap::new(),
            pending_gen: HashSet::new(),
            mesh_in_flight: 0,
            center: (0, 0),
            next_version: 0,
            job_tx: Some(job_tx),
            done_rx,
            workers,
        }
    }

    pub fn config(&self) -> WorldConfig {
        self.cfg
    }

    fn bump(&mut self) -> u64 {
        self.next_version += 1;
        self.next_version
    }

    fn submit(&self, job: Job) -> bool {
        self.job_tx.as_ref().map_or(false, |tx| tx.send(job).is_ok())
    }

    /// Call once per frame (or tick) with the chunk column the player stands in.
    pub fn update(&mut self, center_cx: i32, center_cz: i32) {
        self.center = (center_cx, center_cz);
        self.poll();
        self.unload_far();
        self.request_columns();
        self.request_meshes();
    }

    /// Takes finished background work. Results for unloaded or changed chunks are dropped.
    pub fn poll(&mut self) {
        let unload_r = self.cfg.mesh_radius + 2;
        while let Ok(done) = self.done_rx.try_recv() {
            match done {
                Done::Generated { cx, cz, chunks } => {
                    self.pending_gen.remove(&(cx, cz));
                    if (cx - self.center.0).abs() > unload_r || (cz - self.center.1).abs() > unload_r {
                        continue;
                    }
                    for (i, chunk) in chunks.into_iter().enumerate() {
                        let cy = self.cfg.y_min + i as i32;
                        let version = self.bump();
                        self.entries.entry((cx, cy, cz)).or_insert(Entry {
                            chunk: Arc::new(chunk),
                            version,
                            mesh: None,
                            mesh_serial: 0,
                            meshed_version: None,
                            in_flight: None,
                        });
                    }
                }
                Done::Meshed { pos, version, mesh } => {
                    self.mesh_in_flight = self.mesh_in_flight.saturating_sub(1);
                    let serial = self.bump();
                    if let Some(e) = self.entries.get_mut(&pos) {
                        if e.version == version {
                            e.mesh = Some(mesh);
                            e.mesh_serial = serial;
                            e.meshed_version = Some(version);
                        }
                        if e.in_flight == Some(version) {
                            e.in_flight = None;
                        }
                    }
                }
            }
        }
    }

    fn unload_far(&mut self) {
        let (ccx, ccz) = self.center;
        let r = self.cfg.mesh_radius + 2;
        self.entries.retain(|&(cx, _, cz), _| (cx - ccx).abs() <= r && (cz - ccz).abs() <= r);
    }

    fn request_columns(&mut self) {
        let (ccx, ccz) = self.center;
        let r = self.cfg.mesh_radius + 1;
        let mut want: Vec<(i32, i32, i32)> = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let (cx, cz) = (ccx.saturating_add(dx), ccz.saturating_add(dz));
                if self.entries.contains_key(&(cx, self.cfg.y_min, cz)) || self.pending_gen.contains(&(cx, cz)) {
                    continue;
                }
                want.push((dx * dx + dz * dz, cx, cz));
            }
        }
        want.sort_unstable();
        for (_, cx, cz) in want {
            if self.pending_gen.len() >= self.cfg.max_gen_in_flight {
                break;
            }
            if !self.submit(Job::Generate { cx, cz }) {
                break;
            }
            self.pending_gen.insert((cx, cz));
        }
    }

    fn gather_neighbors(&self, pos: ChunkPos) -> Option<[Neighbor; 6]> {
        let mut out: [Neighbor; 6] = std::array::from_fn(|_| Neighbor::Open);
        for (i, &(dx, dy, dz)) in DIRS.iter().enumerate() {
            let p = (pos.0 + dx, pos.1 + dy, pos.2 + dz);
            out[i] = if let Some(e) = self.entries.get(&p) {
                Neighbor::Loaded(Arc::clone(&e.chunk))
            } else if p.1 < self.cfg.y_min {
                Neighbor::Solid
            } else if p.1 > self.cfg.y_max {
                Neighbor::Open
            } else {
                return None;
            };
        }
        Some(out)
    }

    fn request_meshes(&mut self) {
        let (ccx, ccz) = self.center;
        let r = self.cfg.mesh_radius;
        let mut want: Vec<(i32, ChunkPos)> = Vec::new();
        for (&pos, e) in &self.entries {
            let (dx, dz) = (pos.0 - ccx, pos.2 - ccz);
            if dx.abs() > r || dz.abs() > r {
                continue;
            }
            if e.meshed_version == Some(e.version) || e.in_flight == Some(e.version) {
                continue;
            }
            want.push((dx * dx + dz * dz, pos));
        }
        want.sort_unstable();
        for (_, pos) in want {
            if self.mesh_in_flight >= self.cfg.max_mesh_in_flight {
                break;
            }
            let Some(neighbors) = self.gather_neighbors(pos) else { continue };
            let Some(e) = self.entries.get(&pos) else { continue };
            let (chunk, version) = (Arc::clone(&e.chunk), e.version);
            if !self.submit(Job::Mesh { pos, version, chunk, neighbors }) {
                break;
            }
            self.mesh_in_flight += 1;
            if let Some(e) = self.entries.get_mut(&pos) {
                e.in_flight = Some(version);
            }
        }
    }

    pub fn stats(&self) -> Stats {
        let (ccx, ccz) = self.center;
        let r = self.cfg.mesh_radius;
        let (mut meshed, mut stale) = (0, 0);
        for (&(cx, _, cz), e) in &self.entries {
            if (cx - ccx).abs() > r || (cz - ccz).abs() > r {
                continue;
            }
            if e.meshed_version == Some(e.version) {
                meshed += 1;
            } else {
                stale += 1;
            }
        }
        Stats {
            loaded: self.entries.len(),
            meshed,
            stale,
            pending_gen: self.pending_gen.len(),
            mesh_in_flight: self.mesh_in_flight,
        }
    }

    /// Nothing left to generate or mesh around the current center.
    pub fn is_settled(&self) -> bool {
        let s = self.stats();
        s.pending_gen == 0 && s.mesh_in_flight == 0 && s.stale == 0
    }

    /// Blocking helper for tools and tests; a game calls `update` once per frame instead.
    pub fn run_until_settled(&mut self, cx: i32, cz: i32, timeout: Duration) -> bool {
        let start = Instant::now();
        loop {
            self.update(cx, cz);
            if self.is_settled() {
                return true;
            }
            if start.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// None when the chunk is not loaded.
    pub fn get_block(&self, wx: i32, wy: i32, wz: i32) -> Option<Block> {
        let (pos, l) = world_to_chunk(wx, wy, wz);
        self.entries.get(&pos).map(|e| e.chunk.get(l[0], l[1], l[2]))
    }

    /// False when the chunk is not loaded. Marks the chunk, and neighbors touching the edited cell, for remeshing.
    pub fn set_block(&mut self, wx: i32, wy: i32, wz: i32, block: Block) -> bool {
        let (pos, l) = world_to_chunk(wx, wy, wz);
        let version = self.bump();
        let Some(e) = self.entries.get_mut(&pos) else { return false };
        if e.chunk.get(l[0], l[1], l[2]) == block {
            return true;
        }
        match Arc::get_mut(&mut e.chunk) {
            Some(c) => {
                c.set(l[0], l[1], l[2], block);
            }
            None => {
                let mut c = copy_chunk(&e.chunk);
                c.set(l[0], l[1], l[2], block);
                e.chunk = Arc::new(c);
            }
        }
        e.version = version;
        for (axis, &local) in l.iter().enumerate() {
            for (side, edge) in [(0usize, 0i32), (1usize, N - 1)] {
                if local != edge {
                    continue;
                }
                let (dx, dy, dz) = DIRS[axis * 2 + side];
                let np = (pos.0 + dx, pos.1 + dy, pos.2 + dz);
                let nv = self.bump();
                if let Some(ne) = self.entries.get_mut(&np) {
                    ne.version = nv;
                }
            }
        }
        true
    }

    /// World Y of the highest solid block in a column, or None when the column is not loaded or all air.
    pub fn surface_height(&self, wx: i32, wz: i32) -> Option<i32> {
        let top = (self.cfg.y_max + 1) * N - 1;
        let bottom = self.cfg.y_min * N;
        (bottom..=top).rev().find(|&y| self.get_block(wx, y, wz).map_or(false, |b| b.is_solid()))
    }

    /// Serial of the mesh held for `pos`; None when the chunk is unloaded or has no mesh yet.
    pub fn mesh_serial(&self, pos: ChunkPos) -> Option<u64> {
        self.entries.get(&pos).filter(|e| e.mesh.is_some()).map(|e| e.mesh_serial)
    }

    /// Like `iter_meshes`, with a serial that changes whenever a mesh is replaced.
    pub fn iter_mesh_serials(&self) -> impl Iterator<Item = (ChunkPos, u64, &Mesh)> + '_ {
        self.entries.iter().filter_map(|(&p, e)| e.mesh.as_ref().map(|m| (p, e.mesh_serial, m)))
    }

    /// Every mesh currently held, including ones that are being rebuilt. Positions are chunk-local; offset by chunk * 16.
    pub fn iter_meshes(&self) -> impl Iterator<Item = (ChunkPos, &Mesh)> + '_ {
        self.entries.iter().filter_map(|(&p, e)| e.mesh.as_ref().map(|m| (p, m)))
    }
}

impl Drop for World {
    fn drop(&mut self) {
        self.job_tx = None;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
