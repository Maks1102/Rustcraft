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

use rustcraft::crafting::{CraftingGrid, RecipeBook};
use rustcraft::hotbar::Hotbar;
use rustcraft::inventory::{Inventory, InventoryScreen};
use rustcraft::player::{Input, Player};
use rustcraft::raycast::raycast;
use rustcraft::survival::Survival;
use rustcraft::world::{AIR, BlockPos, BlockRegistry, ChunkManager};

use crate::renderer::{Renderer, UiVertex};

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
    /// Stage 11 survival.
    survival: Survival,
    /// highest y while airborne, for fall damage.
    fall_peak: Option<f32>,
    /// Stage 10 inventory + screen.
    inventory: Inventory,
    screen: InventoryScreen,
    crafting: CraftingGrid,
    recipes: RecipeBook,
    /// A `block.color` lookup source; cloned registry for rendering + ids.
    registry: BlockRegistry,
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
            survival: Survival::default(),
            fall_peak: None,
            inventory: Inventory::new(36),
            screen: InventoryScreen::default(),
            crafting: CraftingGrid::new(2),
            recipes: RecipeBook::new(),
            registry: BlockRegistry::with_defaults(),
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
                self.registry = registry.clone();
                self.recipes = RecipeBook::for_registry(&self.registry);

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
                let spawn = glam::Vec3::new(0.5, ground + 2.0, 0.5);
                self.player = Player::new(spawn);
                self.survival = Survival::new(spawn);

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
        let ui_verts = self.build_ui();

        if let (Some(renderer), Some(chunks)) = (self.renderer.as_mut(), self.chunks.as_mut()) {
            renderer.set_ui(ui_verts);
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

            // --- stage 11: fall damage + hunger/regen/starvation + respawn ---
            if !self.player.flying {
                if self.player.on_ground {
                    if let Some(peak) = self.fall_peak.take() {
                        let fall = peak - self.player.position.y;
                        if fall > 0.0 {
                            self.survival.apply_fall(fall);
                        }
                    }
                } else {
                    let y = self.player.position.y;
                    self.fall_peak = Some(self.fall_peak.map_or(y, |p| p.max(y)));
                }
            }
            self.survival.update(dt);
            if self.survival.is_dead() {
                // inline respawn (can't call &mut self method inside the borrow)
                self.survival.respawn();
                self.player.position = self.survival.spawn_pos();
                self.player.velocity = glam::Vec3::ZERO;
                self.fall_peak = None;
            }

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

/// Build screen-space UI vertices for the inventory screen (empty when closed).
fn rect(x: f32, y: f32, w: f32, h: f32, color: [f32; 3]) -> [UiVertex; 6] {
    let (x0, x1) = (x, x + w);
    let (y0, y1) = (y, y + h);
    [
        UiVertex {
            pos: [x0, y0],
            color,
        },
        UiVertex {
            pos: [x1, y0],
            color,
        },
        UiVertex {
            pos: [x1, y1],
            color,
        },
        UiVertex {
            pos: [x0, y0],
            color,
        },
        UiVertex {
            pos: [x1, y1],
            color,
        },
        UiVertex {
            pos: [x0, y1],
            color,
        },
    ]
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
            KeyCode::KeyE => {
                self.screen.toggle();
                // release the cursor while inventory is open
                self.set_cursor_grab(!self.screen.open);
            }
            KeyCode::KeyC => self.craft(),
            KeyCode::KeyR => self.respawn(),
            KeyCode::KeyG => self.survival.eat(4.0), // eat (no food item yet)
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
                // break -> drop (stage 11) -> collect into inventory (stage 10)
                let broken = chunks.get_block(hit.block_pos);
                if broken != AIR
                    && let Some(drop) = chunks.registry().drop_of(broken)
                {
                    self.inventory.add(drop, 1);
                }
                chunks.set_block(hit.block_pos, AIR);
            }
            MouseButton::Right => {
                let place = hit.prev_pos;
                let block = self.hotbar.selected_block();
                // don't place air, don't place inside the player, and require an item in inventory
                if block != AIR
                    && !self.player.occupies(place)
                    && self.inventory.remove(block, 1) == 1
                {
                    chunks.set_block(place, block);
                }
            }
            _ => {}
        }
    }

    /// Build screen-space inventory UI (empty when closed).
    /// Craft one recipe from the crafting grid into inventory.
    /// Respawn at spawn point.
    fn respawn(&mut self) {
        self.survival.respawn();
        self.player.position = self.survival.spawn_pos();
        self.player.velocity = glam::Vec3::ZERO;
        self.fall_peak = None;
    }

    fn craft(&mut self) {
        if let Some(recipe) = self.recipes.find_match(&self.crafting).cloned()
            && let Some(out) = self.crafting.craft(&recipe)
        {
            self.inventory.add(out.block, out.count);
        }
    }

    fn build_ui(&self) -> Vec<UiVertex> {
        let mut v = Vec::new();

        // --- stage 11: health + hunger HUD (top-left) ---
        let surv = &self.survival;
        // health bar (red) + hunger bar (orange), each 20 -> width 0.4
        v.extend(rect(
            -0.98,
            0.96,
            0.4 * (surv.health / surv.max_health).clamp(0.0, 1.0),
            0.02,
            [0.85, 0.15, 0.15],
        ));
        v.extend(rect(-0.98, 0.93, 0.4, 0.02, [0.25, 0.1, 0.1])); // bg
        v.extend(rect(
            -0.98,
            0.90,
            0.4 * (surv.hunger / surv.max_hunger).clamp(0.0, 1.0),
            0.02,
            [0.9, 0.55, 0.1],
        ));
        v.extend(rect(-0.98, 0.875, 0.4, 0.02, [0.25, 0.15, 0.05])); // bg

        // --- always-visible hotbar (bottom centre, 9 slots, selected highlighted) ---
        let n = self.hotbar.len().min(9);
        let slot = 0.08f32;
        let start_x = -(n as f32 * slot) / 2.0;
        let hy = -0.95;
        for i in 0..n {
            let x = start_x + i as f32 * slot;
            let selected = i == self.hotbar.selected_index();
            let bg = if selected {
                [0.9, 0.9, 0.95]
            } else {
                [0.25, 0.25, 0.28]
            };
            v.extend(rect(x, hy, slot * 0.9, slot * 0.9, bg));
            // block swatch
            let block = self.hotbar.slots().get(i).copied().unwrap_or(AIR);
            if block != AIR {
                let color = self
                    .registry
                    .get(block)
                    .map(|b| b.color)
                    .unwrap_or([1.0, 1.0, 1.0]);
                v.extend(rect(
                    x + slot * 0.08,
                    hy + slot * 0.08,
                    slot * 0.74,
                    slot * 0.74,
                    color,
                ));
            }
        }

        if !self.screen.open {
            return v;
        }

        // --- inventory screen (E) ---
        // dim background
        v.extend(rect(-1.0, -1.0, 2.0, 2.0, [0.0, 0.0, 0.0]));
        // 36-slot grid (9 cols x 4 rows)
        let slots = self.inventory.slots();
        let cols = 9;
        let slot = 0.09f32;
        let start_x = -0.45;
        let start_y = 0.30;
        for (i, s) in slots.iter().enumerate() {
            let col = (i % cols) as f32;
            let row = (i / cols) as f32;
            let x = start_x + col * slot;
            let y = start_y - row * slot;
            v.extend(rect(x, y, slot * 0.9, slot * 0.9, [0.25, 0.25, 0.28]));
            if let Some(stack) = s {
                let color = self
                    .registry
                    .get(stack.block)
                    .map(|b| b.color)
                    .unwrap_or([1.0, 1.0, 1.0]);
                let fill = slot * 0.9 * (stack.count as f32 / 64.0).clamp(0.15, 1.0);
                v.extend(rect(x, y, fill, fill, color));
            }
        }
        v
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
