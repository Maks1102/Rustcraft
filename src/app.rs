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
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use rustcraft::hotbar::Hotbar;
use rustcraft::player::{Input, Player};
use rustcraft::raycast::raycast;
use rustcraft::world::{AIR, BlockPos, BlockRegistry, ChunkManager};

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
/// Day/night: seconds for a full day cycle (optional; **T** toggles).
const DAY_LENGTH_SECS: f32 = 600.0;
/// Block reach distance (raycast range), blocks.
const REACH: f32 = 5.0;
/// World save location.
const SAVE_FILE: &str = "saves/world.dat";

pub struct App {
    renderer: Option<Renderer>,
    chunks: Option<ChunkManager>,
    player: Player,
    keys: HashSet<KeyCode>,
    last_frame: Instant,
    cursor_grabbed: bool,
    hotbar: Hotbar,
    day_night: bool,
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
            hotbar: Hotbar::new(vec![AIR]),
            day_night: false,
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
                self.hotbar = Hotbar::from_registry(&registry);

                // Stage 8: load saved world if present, else generate from seed.
                let manager = if std::path::Path::new(SAVE_FILE).exists() {
                    match ChunkManager::load_saved(SAVE_FILE, registry, RENDER_DISTANCE) {
                        Ok(m) => m,
                        Err(err) => {
                            eprintln!("failed to load save ({err}); starting new world");
                            ChunkManager::new(
                                BlockRegistry::with_defaults(),
                                WORLD_SEED,
                                RENDER_DISTANCE,
                            )
                        }
                    }
                } else {
                    ChunkManager::new(registry, WORLD_SEED, RENDER_DISTANCE)
                };

                // Spawn the player standing on the generated terrain.
                let seed = manager.seed();
                let ground = rustcraft::worldgen::terrain_height(0, 0, seed) as f32;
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
            WindowEvent::CloseRequested => {
                self.save();
                event_loop.exit();
            }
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
            // block interaction
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
                self.on_click(button);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                if scroll != 0.0 {
                    self.hotbar.scroll(-scroll.signum() as i32);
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

            // --- day/night (optional) ---
            if self.day_night {
                renderer.advance_time(dt, DAY_LENGTH_SECS);
            } else {
                renderer.set_time_of_day(0.5); // noon
            }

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
        // number keys 1-9 select hotbar slots
        let digit = match code {
            KeyCode::Digit1 => Some(0),
            KeyCode::Digit2 => Some(1),
            KeyCode::Digit3 => Some(2),
            KeyCode::Digit4 => Some(3),
            KeyCode::Digit5 => Some(4),
            KeyCode::Digit6 => Some(5),
            KeyCode::Digit7 => Some(6),
            KeyCode::Digit8 => Some(7),
            KeyCode::Digit9 => Some(8),
            _ => None,
        };
        if let Some(index) = digit {
            self.hotbar.select(index);
        }

        match code {
            KeyCode::KeyF => self.player.toggle_fly(),
            KeyCode::KeyT => self.day_night = !self.day_night,
            KeyCode::F5 => self.save(),
            KeyCode::F9 => self.load(),
            KeyCode::Escape => self.set_cursor_grab(!self.cursor_grabbed),
            _ => {}
        }
    }

    /// Save modified chunks + seed to disk (atomic). `saves/` is created if needed.
    fn save(&self) {
        let Some(chunks) = self.chunks.as_ref() else {
            return;
        };
        if let Some(parent) = std::path::Path::new(SAVE_FILE).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(err) = chunks.save_modified(SAVE_FILE) {
            eprintln!("failed to save world: {err}");
        }
    }

    /// Reload world from disk.
    fn load(&mut self) {
        if !std::path::Path::new(SAVE_FILE).exists() {
            return;
        }
        let registry = BlockRegistry::with_defaults();
        match ChunkManager::load_saved(SAVE_FILE, registry, RENDER_DISTANCE) {
            Ok(mut mgr) => {
                // upload remeshed chunks next frame
                mgr.update(self.player_eye_block());
                self.chunks = Some(mgr);
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.retain_chunks(|_| false); // clear GPU meshes; re-uploaded from drained changes
                }
            }
            Err(err) => eprintln!("failed to load world: {err}"),
        }
    }

    fn player_eye_block(&self) -> BlockPos {
        let e = self.player.eye();
        BlockPos::new(e.x.floor() as i32, e.y.floor() as i32, e.z.floor() as i32)
    }

    /// Left-click break, right-click place aimed block.
    fn on_click(&mut self, button: MouseButton) {
        let Some(chunks) = self.chunks.as_mut() else {
            return;
        };

        let eye = self.player.eye();
        let dir = self.player.forward();
        let hit = {
            let registry = chunks.registry();
            let world = chunks.world();
            raycast(eye, dir, REACH, |p| registry.is_solid(world.get_block(p)))
        };
        let Some(hit) = hit else { return };

        match button {
            MouseButton::Left => {
                chunks.set_block(hit.block_pos, AIR);
            }
            MouseButton::Right => {
                let place = hit.prev_pos;
                let block = self.hotbar.selected_block();
                // don't place air, don't place inside the player
                if block != AIR && !self.player.occupies(place) {
                    chunks.set_block(place, block);
                }
            }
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
