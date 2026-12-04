//! Rustcraft — a Minecraft-like voxel game in Rust.
//!
//! See `ROADMAP.md` for the staged plan.

#![forbid(unsafe_code)]

mod app;
mod renderer;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    // Continuous rendering: we render every frame as fast as the window allows.
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = app::App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}
