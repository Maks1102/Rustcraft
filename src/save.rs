//! World persistence. **Versioned** binary format + **atomic writes** (write temp + rename).
//! No `serde`/`bincode`/compression deps — a small explicit little-endian format.
//!
//! ```text
//!   magic   8 bytes  b"RUSTCRFT"
//!   version u32      SAVE_FORMAT_VERSION
//!   seed    u64
//!   n_chunks u32
//!   per chunk:
//!     cx i32, cy i32, cz i32
//!     CHUNK_VOLUME * u16  (block ids, LocalPos::index order)
//!     CHUNK_VOLUME * u8   (liquid levels, version >= 2)
//! ```
//!
//! Version 1 saves (no liquid array) still load; liquid blocks get their levels normalized to
//! sources by `ChunkManager::load_saved`. Block ids reference `BlockRegistry` order; construct
//! the registry the same way (`BlockRegistry::with_defaults`) when loading. Unmodified chunks
//! aren't saved — regenerate them from `seed` (see `worldgen`); `ChunkManager::save_modified`
//! uses this.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::world::{CHUNK_VOLUME, Chunk, ChunkPos, World};

pub const MAGIC: &[u8; 8] = b"RUSTCRFT";
/// Current format. Version 2 added the per-cell liquid-level array.
pub const SAVE_FORMAT_VERSION: u32 = 2;
/// Oldest format we can still read (no liquid levels).
pub const MIN_SAVE_FORMAT_VERSION: u32 = 1;

/// A loaded save.
#[derive(Clone, Debug)]
pub struct LoadedWorld {
    pub world: World,
    pub seed: u64,
    pub version: u32,
}

/// Save `world` + `seed` atomically to `path`.
pub fn save_world(world: &World, seed: u64, path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&SAVE_FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&seed.to_le_bytes());

    let chunks: Vec<(ChunkPos, &Chunk)> = world.loaded_chunks().collect();
    buf.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for (pos, chunk) in chunks {
        buf.extend_from_slice(&pos.x.to_le_bytes());
        buf.extend_from_slice(&pos.y.to_le_bytes());
        buf.extend_from_slice(&pos.z.to_le_bytes());
        for &b in chunk.blocks() {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf.extend_from_slice(chunk.liquids());
    }

    atomic_write(path, &buf)
}

/// Load a world saved by [`save_world`]. Validates magic + version; rejects truncation.
pub fn load_world(path: impl AsRef<Path>) -> io::Result<LoadedWorld> {
    let mut bytes = Vec::new();
    fs::File::open(path)?.read_to_end(&mut bytes)?;
    parse(&bytes)
}

fn parse(bytes: &[u8]) -> io::Result<LoadedWorld> {
    let mut r = Reader { bytes, pos: 0 };

    let magic = r.take(MAGIC.len())?;
    if magic != MAGIC {
        return Err(bad("not a Rustcraft save (bad magic)"));
    }
    let version = r.u32()?;
    if !(MIN_SAVE_FORMAT_VERSION..=SAVE_FORMAT_VERSION).contains(&version) {
        return Err(bad(format!(
            "unsupported save version {version} (supported {MIN_SAVE_FORMAT_VERSION}..={SAVE_FORMAT_VERSION})"
        )));
    }
    let seed = r.u64()?;
    let n_chunks = r.u32()? as usize;

    let mut world = World::new();
    for _ in 0..n_chunks {
        let pos = ChunkPos::new(r.i32()?, r.i32()?, r.i32()?);
        let mut blocks = [0u16; CHUNK_VOLUME];
        for b in &mut blocks {
            *b = r.u16()?;
        }
        let mut liquids = [0u8; CHUNK_VOLUME];
        if version >= 2 {
            for l in &mut liquids {
                *l = r.u8()?;
            }
        }
        world.insert_chunk(pos, Chunk::from_blocks_and_liquids(blocks, liquids));
    }

    Ok(LoadedWorld {
        world,
        seed,
        version,
    })
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Write to a sibling temp file, then rename over `path`. Never leaves a half-written target.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = temp_path(path);
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?; // flush to disk before rename
    }
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(_e) => {
            // Some platforms won't rename over an existing file; remove target and retry.
            let _ = fs::remove_file(path);
            match fs::rename(&tmp, path) {
                Ok(()) => Ok(()),
                Err(e2) => {
                    let _ = fs::remove_file(&tmp);
                    Err(e2)
                }
            }
        }
    }
}

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    path.with_file_name(name)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.pos + n > self.bytes.len() {
            return Err(bad("unexpected end of save file"));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(self.u32()? as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "rustcraft_save_test_{name}_{}.dat",
            std::process::id()
        ))
    }

    fn sample_world() -> (World, u64) {
        let mut w = World::new();
        w.insert_chunk(ChunkPos::ZERO, Chunk::filled(3));
        let mut c = Chunk::new();
        c.set_block(1, 2, 3, 9);
        c.set_block(15, 15, 15, 7);
        c.set_liquid(1, 2, 3, 6);
        c.set_liquid(15, 15, 15, 8);
        w.insert_chunk(ChunkPos::new(-1, 0, 2), c);
        (w, 0xDEADBEEF)
    }

    #[test]
    fn roundtrip_world_and_seed() {
        let (world, seed) = sample_world();
        let path = tmp("roundtrip");
        save_world(&world, seed, &path).unwrap();
        let loaded = load_world(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.seed, seed);
        assert_eq!(loaded.version, SAVE_FORMAT_VERSION);
        assert_eq!(loaded.world.chunk_count(), world.chunk_count());
        assert_eq!(
            loaded
                .world
                .chunk(ChunkPos::ZERO)
                .unwrap()
                .get_block(0, 0, 0),
            3
        );
        let c = loaded.world.chunk(ChunkPos::new(-1, 0, 2)).unwrap();
        assert_eq!(c.get_block(1, 2, 3), 9);
        assert_eq!(c.get_block(15, 15, 15), 7);
        assert_eq!(c.get_liquid(1, 2, 3), 6);
        assert_eq!(c.get_liquid(15, 15, 15), 8);
    }

    #[test]
    fn version_1_saves_still_load_without_liquid_data() {
        // Build a minimal v1 file by hand: magic, version, seed, one chunk.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&77u64.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        for i in 0..CHUNK_VOLUME {
            let b: u16 = if i == 0 { 5 } else { 0 };
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        let loaded = parse(&bytes).unwrap();
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.seed, 77);
        let c = loaded.world.chunk(ChunkPos::ZERO).unwrap();
        assert_eq!(c.get_block(0, 0, 0), 5);
        assert_eq!(c.get_liquid(0, 0, 0), 0);
    }

    #[test]
    fn atomic_write_overwrites_existing() {
        let path = tmp("overwrite");
        save_world(&World::new(), 1, &path).unwrap();
        let (w, _) = sample_world();
        save_world(&w, 2, &path).unwrap(); // second save overwrites
        let loaded = load_world(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.seed, 2);
        assert_eq!(loaded.world.chunk_count(), 2);
        // no leftover temp file
        assert!(!temp_path(&path).exists());
    }

    #[test]
    fn rejects_bad_magic() {
        let path = tmp("magic");
        fs::write(&path, b"NOTMAGIC............").unwrap();
        assert!(load_world(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_bad_version() {
        let (w, _) = sample_world();
        let path = tmp("version");
        save_world(&w, 0, &path).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        // version field at offset 8..12
        bytes[8..12].copy_from_slice(&999u32.to_le_bytes());
        fs::write(&path, &bytes).unwrap();
        assert!(load_world(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_truncated() {
        let (w, _) = sample_world();
        let path = tmp("trunc");
        save_world(&w, 0, &path).unwrap();
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(load_world(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn empty_world_roundtrip() {
        let path = tmp("empty");
        save_world(&World::new(), 42, &path).unwrap();
        let loaded = load_world(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.world.chunk_count(), 0);
        assert_eq!(loaded.seed, 42);
    }

    #[test]
    fn missing_file_is_err() {
        assert!(load_world(tmp("definitely_missing")).is_err());
    }
}
