//! The winit application: window lifecycle + input routing.
//!
//! Kept deliberately thin. Game state and rendering live in `renderer` (and, in later stages,
//! `world`, `player`, ...). This layer only translates OS events into calls on those systems.

use std::sync::Arc;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowId};

use crate::renderer::Renderer;

const WINDOW_TITLE: &str = "Rustcraft";
const INITIAL_WIDTH: u32 = 1280;
const INITIAL_HEIGHT: u32 = 720;

/// World seed.
pub const WORLD_SEED: u64 = 0xC0FFEE;
/// Chunk render/stream distance (radius, in chunks).
pub const RENDER_DISTANCE: i32 = 4;

#[derive(Default)]
pub struct App {
    renderer: Option<Renderer>,
    chunks: Option<rustcraft::world::ChunkManager>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // On most platforms this is called once; be defensive against repeat calls.
        if self.renderer.is_some() {
            return;
        }

        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title(WINDOW_TITLE)
                    .with_inner_size(PhysicalSize::new(INITIAL_WIDTH, INITIAL_HEIGHT)),
            )
            .expect("failed to create window");
        let window = Arc::new(window);

        match pollster::block_on(Renderer::new(event_loop, window)) {
            Ok(mut renderer) => {
                // Stage 4: stream a procedural world around the camera.
                let height = rustcraft::worldgen::terrain_height(0, 0, WORLD_SEED) as f32;
                renderer.camera_mut().eye = glam::Vec3::new(24.0, height + 24.0, 24.0);
                renderer.camera_mut().target = glam::Vec3::new(0.0, height, 0.0);

                let registry = rustcraft::world::BlockRegistry::with_defaults();
                let manager =
                    rustcraft::world::ChunkManager::new(registry, WORLD_SEED, RENDER_DISTANCE);

                self.chunks = Some(manager);
                self.renderer = Some(renderer);
            }
            Err(err) => {
                eprintln!("failed to initialize renderer: {err}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.render();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Stream chunks around the viewer and upload any new/changed meshes.
        if let (Some(renderer), Some(chunks)) = (self.renderer.as_mut(), self.chunks.as_mut()) {
            let eye = renderer.camera().eye;
            let viewer = rustcraft::world::BlockPos::new(
                eye.x.floor() as i32,
                eye.y.floor() as i32,
                eye.z.floor() as i32,
            );
            chunks.update(viewer);
            // upload only what changed this frame
            let (changed, removed) = chunks.drain_changed();
            for (pos, mesh) in changed {
                renderer.upload_chunk(pos, &mesh);
            }
            if removed {
                renderer.retain_chunks(|pos| chunks.meshes().contains_key(pos));
            }
        }

        // Drive continuous rendering: ask for a redraw every frame.
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.window().request_redraw();
        }
    }
}
