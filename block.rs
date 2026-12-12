#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    Air = 0,
    Stone = 1,
    Dirt = 2,
    Grass = 3,
}

impl Block {
    pub fn is_solid(self) -> bool {
        self != Block::Air
    }
}
