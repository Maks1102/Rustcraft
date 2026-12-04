//! The winit application: window lifecycle + input routing + frame tick.
//!
//! Kept deliberately thin. Game logic lives in `rustcraft` (world, mesh, player, ...); GPU in
//! `renderer`. This layer translates OS events into input and drives one update + render per
//! frame.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use rustcraft::player::{Input, Player};
use rustcraft::world::{BlockPos, BlockRegistry, ChunkManager};

use crate::renderer::Renderer;

const WINDOW_TITLE: &str = "Rustcraft";
const INITIAL_WIDTH: u32 = 1280;
const INITIAL_HEIGHT: u32 = 720;

/// World seed.
pub const WORLD_SEED: u64 = 0xC0FFEE;
/// Chunk render/stream distance (radius, in chunks).
pub const RENDER_DISTANCE: i32 = 4;

/// Clamp frame `dt` to avoid huge steps after a stall.
const MAX_DT: f32 = 0.1;

pub struct App {
    renderer: Option<Renderer>,
    chunks: Option<ChunkManager>,
    player: Player,
    keys: HashSet<KeyCode>,
    last_frame: Instant,
    cursor_grabbed: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            renderer: None,
            chunks: None,
            player: Player::default(),
            keys: HashSet::new(),
            last_frame: Instant::now(),
            cursor_grabbed: false,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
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

        match pollster::block_on(Renderer::new(event_loop, Arc::clone(&window))) {
            Ok(renderer) => {
                let registry = BlockRegistry::with_defaults();
                let manager = ChunkManager::new(registry, WORLD_SEED, RENDER_DISTANCE);

                // Spawn the player standing on the generated terrain.
                let ground = rustcraft::worldgen::terrain_height(0, 0, WORLD_SEED) as f32;
                self.player = Player::new(glam::Vec3::new(0.5, ground + 2.0, 0.5));

                self.chunks = Some(manager);
                self.renderer = Some(renderer);
                self.set_cursor_grab(true);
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
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            self.keys.insert(code);
                            self.on_key_press(code);
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event
            && self.cursor_grabbed
        {
            self.player.add_mouse(delta.0, delta.1);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // --- frame timing (frame-rate independent; clamp huge steps) ---
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(MAX_DT);
        self.last_frame = now;

        // compute input before borrowing renderer/chunks mutably
        let input = self.current_input();

        if let (Some(renderer), Some(chunks)) = (self.renderer.as_mut(), self.chunks.as_mut()) {
            // --- stream chunks around the player FIRST, so collision sees loaded terrain ---
            let pre = self.player.eye();
            let viewer = BlockPos::new(
                pre.x.floor() as i32,
                pre.y.floor() as i32,
                pre.z.floor() as i32,
            );
            chunks.update(viewer);

            // --- player update (collision + sneaking read the loaded world) ---
            let is_solid = |p: BlockPos| chunks.registry().is_solid(chunks.world().get_block(p));
            self.player.update(dt, &input, &is_solid);

            // --- camera follows player ---
            let eye = self.player.eye();
            let forward = self.player.forward();
            let cam = renderer.camera_mut();
            cam.eye = eye;
            cam.target = eye + forward;
            cam.up = glam::Vec3::Y;

            // --- upload changed meshes ---
            let (changed, removed) = chunks.drain_changed();
            for (pos, mesh) in changed {
                renderer.upload_chunk(pos, &mesh);
            }
            if removed {
                renderer.retain_chunks(|pos| chunks.meshes().contains_key(pos));
            }

            renderer.window().request_redraw();
        } else if let Some(renderer) = self.renderer.as_ref() {
            renderer.window().request_redraw();
        }
    }
}

impl App {
    fn current_input(&self) -> Input {
        let has = |c: KeyCode| self.keys.contains(&c);
        Input {
            forward: has(KeyCode::KeyW) || has(KeyCode::ArrowUp),
            backward: has(KeyCode::KeyS) || has(KeyCode::ArrowDown),
            left: has(KeyCode::KeyA) || has(KeyCode::ArrowLeft),
            right: has(KeyCode::KeyD) || has(KeyCode::ArrowRight),
            jump: has(KeyCode::Space),
            sneak: has(KeyCode::ShiftLeft) || has(KeyCode::ShiftRight),
            sprint: has(KeyCode::ControlLeft) || has(KeyCode::ControlRight),
        }
    }

    fn on_key_press(&mut self, code: KeyCode) {
        match code {
            KeyCode::KeyF => self.player.toggle_fly(),
            KeyCode::Escape => self.set_cursor_grab(!self.cursor_grabbed),
            _ => {}
        }
    }

    fn set_cursor_grab(&mut self, grab: bool) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let window = renderer.window();
        let mode = if grab {
            CursorGrabMode::Locked
        } else {
            CursorGrabMode::None
        };
        // Some platforms only support Confined; fall back.
        if window.set_cursor_grab(mode).is_err() {
            let _ = window.set_cursor_grab(if grab {
                CursorGrabMode::Confined
            } else {
                CursorGrabMode::None
            });
        }
        window.set_cursor_visible(!grab);
        self.cursor_grabbed = grab;
    }
}
