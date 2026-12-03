//! Rustcraft library: the game's systems, decoupled from the binary entry point.
//!
//! Stage 2 adds [`world`], the pure voxel model. Rendering (`renderer`, `app`) lives in the
//! `rustcraft` binary for now.

#![forbid(unsafe_code)]

pub mod world;
