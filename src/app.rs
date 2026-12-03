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

#[derive(Default)]
pub struct App {
    renderer: Option<Renderer>,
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
                // Stage 3 demo: render a solid stone chunk.
                let registry = rustcraft::world::BlockRegistry::with_defaults();
                let stone = registry.id_of("stone").expect("default registry has stone");
                let chunk = rustcraft::world::Chunk::filled(stone);
                let mesh = rustcraft::mesh::mesh_chunk(&chunk, &registry);
                renderer.set_mesh(&mesh);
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
        // Drive continuous rendering: ask for a redraw every frame.
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.window().request_redraw();
        }
    }
}
