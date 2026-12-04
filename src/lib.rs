//! Rustcraft library: the game's systems, decoupled from the binary entry point.
//!
//! [`world`] is the pure voxel model; [`mesh`] turns chunks into triangles; [`camera`] projects.
//! GPU rendering (`renderer`, `app`) lives in the `rustcraft` binary for now.

#![forbid(unsafe_code)]

pub mod camera;
pub mod mesh;
pub mod player;
pub mod world;
pub mod worldgen;
