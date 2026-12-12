use crate::block::Block;

pub const CS: usize = 16;
pub const VOLUME: usize = CS * CS * CS;

pub struct Chunk {
    blocks: Box<[Block; VOLUME]>,
    solid: u32,
}

fn index(x: usize, y: usize, z: usize) -> usize {
    (y * CS + z) * CS + x
}

impl Chunk {
    pub fn filled(block: Block) -> Self {
        let solid = if block.is_solid() { VOLUME as u32 } else { 0 };
        Self { blocks: Box::new([block; VOLUME]), solid }
    }

    pub fn empty() -> Self {
        Self::filled(Block::Air)
    }

    /// Local coordinates; anything outside 0..CS reads as Air.
    pub fn get(&self, x: i32, y: i32, z: i32) -> Block {
        let r = 0..CS as i32;
        if !r.contains(&x) || !r.contains(&y) || !r.contains(&z) {
            return Block::Air;
        }
        self.blocks[index(x as usize, y as usize, z as usize)]
    }

    /// Returns false and writes nothing when out of range.
    pub fn set(&mut self, x: i32, y: i32, z: i32, block: Block) -> bool {
        let r = 0..CS as i32;
        if !r.contains(&x) || !r.contains(&y) || !r.contains(&z) {
            return false;
        }
        let i = index(x as usize, y as usize, z as usize);
        let old = self.blocks[i];
        self.blocks[i] = block;
        match (old.is_solid(), block.is_solid()) {
            (false, true) => self.solid += 1,
            (true, false) => self.solid -= 1,
            _ => {}
        }
        true
    }

    /// Layout: index = (y * CS + z) * CS + x.
    pub fn raw(&self) -> &[Block] {
        &self.blocks[..]
    }

    pub fn solid_count(&self) -> usize {
        self.solid as usize
    }

    pub fn is_empty(&self) -> bool {
        self.solid == 0
    }
}
