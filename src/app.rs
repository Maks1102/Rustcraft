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
use rustcraft::text;
use rustcraft::texture;
use rustcraft::ui::{self, Click, Rect, SlotId, UiLayout};
use rustcraft::world::{AIR, BlockId, BlockPos, BlockRegistry, ChunkManager};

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
    /// pause menu (Esc).
    paused: bool,
    /// highest y while airborne, for fall damage.
    fall_peak: Option<f32>,
    /// Stage 10 inventory + screen.
    inventory: Inventory,
    screen: InventoryScreen,
    crafting: CraftingGrid,
    recipes: RecipeBook,
    /// A `block.color` lookup source; cloned registry for rendering + ids.
    registry: BlockRegistry,
    /// Cursor position in physical pixels (top-left origin).
    cursor_px: [f32; 2],
    /// Window size in physical pixels, for UI layout/hit-testing.
    screen_size: [f32; 2],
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
            hotbar: Hotbar::new(),
            day_night: false,
            survival: Survival::default(),
            paused: false,
            fall_peak: None,
            inventory: Inventory::new(36),
            screen: InventoryScreen::default(),
            crafting: CraftingGrid::new(2),
            recipes: RecipeBook::new(),
            registry: BlockRegistry::with_defaults(),
            cursor_px: [0.0, 0.0],
            screen_size: [INITIAL_WIDTH as f32, INITIAL_HEIGHT as f32],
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
                self.registry = registry.clone();
                let size = window.inner_size();
                self.screen_size = [size.width.max(1) as f32, size.height.max(1) as f32];
                self.recipes = RecipeBook::for_registry(&self.registry);
                self.give_starter_kit();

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

                // Spawn the player standing on the generated terrain (or above the sea).
                let seed = manager.seed();
                let ground = rustcraft::worldgen::terrain_height(0, 0, seed) as f32;
                let spawn_y = ground.max(rustcraft::worldgen::SEA_LEVEL as f32) + 2.0;
                let spawn = glam::Vec3::new(0.5, spawn_y, 0.5);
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
                self.screen_size = [size.width.max(1) as f32, size.height.max(1) as f32];
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_px = [position.x as f32, position.y as f32];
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
                if scroll != 0.0 && !self.screen.open && !self.paused {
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
            // --- advance liquid flow (waterfalls, spreading water) ---
            chunks.update_fluids(dt);

            // --- player update (collision + sneaking + swimming read the loaded world);
            // frozen while a menu/screen is open ---
            let ui_open = self.paused || self.screen.open;
            let mut in_liquid = false;
            if !ui_open {
                let is_solid =
                    |p: BlockPos| chunks.registry().is_solid(chunks.world().get_block(p));
                let is_liquid =
                    |p: BlockPos| chunks.registry().is_liquid(chunks.world().get_block(p));
                self.player
                    .update_with_liquid(dt, &input, &is_solid, &is_liquid);
                in_liquid = self.player.overlaps_liquid(&is_liquid);
            }

            // --- stage 11: fall damage + hunger/regen/starvation + respawn (frozen when a
            // screen is open) ---
            if !ui_open && !self.player.flying {
                if in_liquid {
                    // Entering water cancels an in-progress fall.
                    self.fall_peak = None;
                } else if self.player.on_ground {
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
            if !ui_open {
                self.survival.update(dt);
            }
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
            // Clouds/stars keep animating even while the day clock is paused.
            renderer.advance_sky(dt);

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

// --- screen-space UI helpers (pixel coords -> NDC) ---

/// One vertex from a pixel-space position (top-left origin).
fn ui_vertex(
    layout: &UiLayout,
    x: f32,
    y: f32,
    color: [f32; 3],
    alpha: f32,
    uv: [f32; 2],
    tex: f32,
) -> UiVertex {
    let w = layout.screen[0].max(1.0);
    let h = layout.screen[1].max(1.0);
    UiVertex {
        pos: [x / w * 2.0 - 1.0, 1.0 - y / h * 2.0],
        color,
        uv,
        tex,
        alpha,
    }
}

/// Emit a quad from four pixel-space corners (TL, TR, BR, BL).
fn push_quad(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    pts: [[f32; 2]; 4],
    uvs: [[f32; 2]; 4],
    color: [f32; 3],
    alpha: f32,
    tex: f32,
) {
    let a = ui_vertex(layout, pts[0][0], pts[0][1], color, alpha, uvs[0], tex);
    let b = ui_vertex(layout, pts[1][0], pts[1][1], color, alpha, uvs[1], tex);
    let c = ui_vertex(layout, pts[2][0], pts[2][1], color, alpha, uvs[2], tex);
    let d = ui_vertex(layout, pts[3][0], pts[3][1], color, alpha, uvs[3], tex);
    v.extend_from_slice(&[a, b, c, a, c, d]);
}

/// Solid-colour rectangle.
fn push_rect(v: &mut Vec<UiVertex>, layout: &UiLayout, r: Rect, color: [f32; 3], alpha: f32) {
    let pts = [
        [r.x, r.y],
        [r.right(), r.y],
        [r.right(), r.bottom()],
        [r.x, r.bottom()],
    ];
    push_quad(v, layout, pts, [[0.0, 0.0]; 4], color, alpha, 0.0);
}

/// Push text as rects (3x5 bitmap font) at a pixel size.
#[allow(clippy::too_many_arguments)]
fn push_text_px(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    s: &str,
    x: f32,
    y: f32,
    px: f32,
    color: [f32; 3],
    alpha: f32,
) {
    text::emit_text(s, x, y, px, color, &mut |rx, ry, rw, rh, rc| {
        push_rect(v, layout, Rect::new(rx, ry, rw, rh), rc, alpha);
    });
}

/// Text with a 1-pixel-ish drop shadow.
#[allow(clippy::too_many_arguments)]
fn push_text_shadow(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    s: &str,
    x: f32,
    y: f32,
    px: f32,
    color: [f32; 3],
    alpha: f32,
) {
    let off = (px * 0.18).max(0.5);
    push_text_px(v, layout, s, x + off, y + off, px, [0.0, 0.0, 0.0], alpha);
    push_text_px(v, layout, s, x, y, px, color, alpha);
}

/// Centre text horizontally around `cx`.
#[allow(clippy::too_many_arguments)]
fn push_text_centered(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    s: &str,
    cx: f32,
    y: f32,
    px: f32,
    color: [f32; 3],
    alpha: f32,
) {
    let w = text::text_width(s, px);
    push_text_shadow(v, layout, s, cx - w * 0.5, y, px, color, alpha);
}

/// Minecraft-ish inset slot background.
fn draw_slot_bg(v: &mut Vec<UiVertex>, layout: &UiLayout, r: Rect, selected: bool, hovered: bool) {
    let border = if selected {
        [0.98, 0.98, 1.0]
    } else if hovered {
        [0.82, 0.82, 0.88]
    } else {
        [0.08, 0.08, 0.10]
    };
    push_rect(v, layout, r, border, 1.0);

    let b = (r.w * 0.07).max(1.0);
    let bg = if hovered {
        [0.46, 0.46, 0.50]
    } else {
        [0.31, 0.31, 0.34]
    };
    push_rect(v, layout, r.inset(b), bg, 1.0);
    // soft inner bevel
    let bevel = (r.w * 0.035).max(1.0);
    push_rect(
        v,
        layout,
        Rect::new(r.x + b, r.y + b, r.w - 2.0 * b, bevel),
        [0.20, 0.20, 0.23],
        0.65,
    );
}

/// Draw a block as a textured isometric cube inside `r`.
fn draw_block_icon(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    registry: &BlockRegistry,
    r: Rect,
    block: BlockId,
    alpha: f32,
) {
    let Some(b) = registry.get(block) else {
        return;
    };
    let s = r.w.min(r.h);
    let ix = r.x + (r.w - s) * 0.5 + s * 0.12;
    let iy = r.y + (r.h - s) * 0.5 + s * 0.10;
    let iw = s * 0.76;
    let ih = s * 0.80;

    let cx = ix + iw * 0.5;
    let top = [cx, iy];
    let right = [ix + iw, iy + ih * 0.25];
    let mid = [cx, iy + ih * 0.50];
    let left = [ix, iy + ih * 0.25];
    let left_bottom = [ix, iy + ih * 0.75];
    let bottom = [cx, iy + ih];
    let right_bottom = [ix + iw, iy + ih * 0.75];

    let top_tile = texture::tile_uv(b.tiles.top);
    let side_tile = texture::tile_uv(b.tiles.side);
    let map = |tile: [f32; 4], u: f32, w: f32| {
        [
            tile[0] + (tile[2] - tile[0]) * u,
            tile[1] + (tile[3] - tile[1]) * w,
        ]
    };

    // top face (rhombus)
    push_quad(
        v,
        layout,
        [top, right, mid, left],
        [
            map(top_tile, 0.5, 0.0),
            map(top_tile, 1.0, 0.5),
            map(top_tile, 0.5, 1.0),
            map(top_tile, 0.0, 0.5),
        ],
        [1.0, 1.0, 1.0],
        alpha,
        1.0,
    );
    // left face
    push_quad(
        v,
        layout,
        [left, mid, bottom, left_bottom],
        [
            map(side_tile, 0.0, 0.0),
            map(side_tile, 1.0, 0.0),
            map(side_tile, 1.0, 1.0),
            map(side_tile, 0.0, 1.0),
        ],
        [0.74, 0.74, 0.77],
        alpha,
        1.0,
    );
    // right face (darker)
    push_quad(
        v,
        layout,
        [mid, right, right_bottom, bottom],
        [
            map(side_tile, 0.0, 0.0),
            map(side_tile, 1.0, 0.0),
            map(side_tile, 1.0, 1.0),
            map(side_tile, 0.0, 1.0),
        ],
        [0.52, 0.52, 0.57],
        alpha,
        1.0,
    );
}

/// Stack count in the bottom-right of a slot (white with shadow).
fn draw_count(v: &mut Vec<UiVertex>, layout: &UiLayout, r: Rect, count: u32) {
    if count <= 1 {
        return;
    }
    let txt = count.to_string();
    let px = (r.w * 0.062).max(1.5);
    let tw = text::text_width(&txt, px);
    let x = r.right() - tw - px * 0.8;
    let y = r.bottom() - px * 5.0 - px * 0.8;
    let off = (px * 0.15).max(0.5);
    push_text_px(v, layout, &txt, x + off, y + off, px, [0.0, 0.0, 0.0], 1.0);
    push_text_px(v, layout, &txt, x, y, px, [1.0, 1.0, 1.0], 1.0);
}

/// Slot background + textured block icon + count.
#[allow(clippy::too_many_arguments)]
fn draw_stack(
    v: &mut Vec<UiVertex>,
    layout: &UiLayout,
    registry: &BlockRegistry,
    r: Rect,
    stack: Option<(BlockId, u32)>,
    selected: bool,
    hovered: bool,
    alpha: f32,
) {
    draw_slot_bg(v, layout, r, selected, hovered);
    if let Some((block, count)) = stack
        && block != AIR
    {
        draw_block_icon(v, layout, registry, r, block, alpha);
        draw_count(v, layout, r, count);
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
        // E toggles the inventory screen. Closing returns held/crafting items.
        if code == KeyCode::KeyE {
            // From the pause menu, E goes straight to the inventory.
            self.paused = false;
            self.screen.toggle();
            if !self.screen.open {
                ui::return_cursor(&mut self.inventory, &mut self.screen);
                ui::return_crafting(&mut self.inventory, &mut self.crafting);
            }
            self.set_cursor_grab(!self.screen.open);
            return;
        }

        // Esc closes the inventory first, otherwise toggles pause.
        if code == KeyCode::Escape {
            if self.screen.open {
                self.screen.open = false;
                ui::return_cursor(&mut self.inventory, &mut self.screen);
                ui::return_crafting(&mut self.inventory, &mut self.crafting);
                self.set_cursor_grab(true);
            } else {
                self.toggle_pause();
            }
            return;
        }

        if self.paused {
            // Save/load are still available from the pause menu.
            match code {
                KeyCode::F5 => self.save(),
                KeyCode::F9 => self.load(),
                _ => {}
            }
            return;
        }

        // number keys 1-9 select hotbar slots while playing
        if !self.screen.open {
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
                return;
            }
        }

        if self.screen.open {
            // C is a shortcut for the result slot (clicking it works too).
            if code == KeyCode::KeyC {
                self.craft();
            }
            return;
        }

        match code {
            KeyCode::KeyF => self.player.toggle_fly(),
            KeyCode::KeyT => self.day_night = !self.day_night,
            KeyCode::KeyC => self.craft(),
            KeyCode::KeyR => self.respawn(),
            KeyCode::KeyG => self.survival.eat(4.0), // eat (no food item yet)
            KeyCode::F5 => self.save(),
            KeyCode::F9 => self.load(),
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

    /// Route a click to the inventory screen, or to the world when it is closed.
    fn on_click(&mut self, button: MouseButton) {
        if self.paused {
            return;
        }
        if self.screen.open {
            self.inventory_click(button);
            return;
        }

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
                let broken = chunks.get_block(hit.block_pos);
                // break first, only award the drop if the block was actually removed
                if broken != AIR
                    && chunks.set_block(hit.block_pos, AIR)
                    && let Some(drop) = chunks.registry().drop_of(broken)
                {
                    self.inventory.add(drop, 1);
                }
            }
            MouseButton::Right => {
                let place = hit.prev_pos;
                let slot = self.hotbar.selected_index();
                let Some(stack) = self.inventory.get(slot) else {
                    return;
                };
                let block = stack.block;
                // don't place air, don't place inside the player; only consume the item if
                // placement actually succeeds (chunk is loaded).
                if block != AIR && !self.player.occupies(place) && chunks.set_block(place, block) {
                    self.inventory.take_from(slot, 1);
                }
            }
            _ => {}
        }
    }

    /// Handle a click while the inventory screen is open (pick up / place / craft).
    fn inventory_click(&mut self, button: MouseButton) {
        let layout = UiLayout::new(self.screen_size[0], self.screen_size[1]);
        let Some(slot) = layout.hit_test(self.cursor_px) else {
            return;
        };
        let click = match button {
            MouseButton::Left => Click::Primary,
            MouseButton::Right => Click::Secondary,
            _ => return,
        };
        let shift =
            self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
        ui::click_slot(
            &mut self.inventory,
            &mut self.screen,
            &mut self.crafting,
            &self.recipes,
            slot,
            click,
            shift,
        );
    }

    /// Toggle pause menu (Esc). Releases cursor when paused.
    fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.set_cursor_grab(!self.paused && !self.screen.open);
    }

    /// A few blocks so the inventory-driven hotbar is immediately usable on a fresh launch.
    /// (The inventory isn't persisted yet, so this runs every time.)
    fn give_starter_kit(&mut self) {
        if !self.inventory.is_empty() {
            return;
        }
        const KIT: &[(&str, u8)] = &[
            ("dirt", 32),
            ("wood", 16),
            ("stone", 16),
            ("sand", 8),
            ("gravel", 8),
            ("leaves", 8),
            ("glass", 4),
            ("water", 8),
        ];
        for &(name, count) in KIT {
            if let Some(id) = self.registry.id_of(name) {
                self.inventory.add(id, count);
            }
        }
    }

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
        let layout = UiLayout::new(self.screen_size[0], self.screen_size[1]);
        let s = layout.scale;
        let sw = layout.screen[0];
        let sh = layout.screen[1];

        // --- pause menu (Esc) ---
        if self.paused {
            push_rect(
                &mut v,
                &layout,
                Rect::new(0.0, 0.0, sw, sh),
                [0.0, 0.0, 0.0],
                0.72,
            );
            let panel = Rect::new(
                (sw - 620.0 * s) * 0.5,
                (sh - 430.0 * s) * 0.5,
                620.0 * s,
                430.0 * s,
            );
            push_rect(
                &mut v,
                &layout,
                Rect::new(panel.x + 5.0 * s, panel.y + 5.0 * s, panel.w, panel.h),
                [0.0, 0.0, 0.0],
                0.45,
            );
            push_rect(&mut v, &layout, panel, [0.10, 0.10, 0.12], 1.0);
            push_rect(
                &mut v,
                &layout,
                panel.inset(2.0 * s),
                [0.22, 0.22, 0.26],
                1.0,
            );
            push_text_centered(
                &mut v,
                &layout,
                "PAUSED",
                sw * 0.5,
                panel.y + 28.0 * s,
                5.0 * s,
                [1.0, 1.0, 1.0],
                1.0,
            );

            let lines = [
                "ESC RESUME",
                "E INVENTORY",
                "",
                "WASD MOVE   MOUSE LOOK   SPACE JUMP",
                "SHIFT SNEAK   CTRL SPRINT   F FLY",
                "IN WATER: SPACE SWIM UP / SHIFT DIVE",
                "LMB BREAK   RMB PLACE   1-9 HOTBAR",
                "E INVENTORY   C CRAFT",
                "R RESPAWN   G EAT   T DAY-NIGHT",
                "F5 SAVE   F9 LOAD",
            ];
            let lx = panel.x + 34.0 * s;
            let mut y = panel.y + 92.0 * s;
            for line in lines {
                if !line.is_empty() {
                    push_text_shadow(
                        &mut v,
                        &layout,
                        line,
                        lx,
                        y,
                        2.0 * s,
                        [0.88, 0.88, 0.94],
                        1.0,
                    );
                }
                y += 21.0 * s;
            }

            // world info
            let seed = format!(
                "SEED {}",
                self.chunks.as_ref().map(|c| c.seed()).unwrap_or(0)
            );
            let pos = self.player.position;
            let info = format!(
                "{}   XYZ {} {} {}   HP {}   FOOD {}",
                seed,
                pos.x as i32,
                pos.y as i32,
                pos.z as i32,
                self.survival.health as i32,
                self.survival.hunger as i32
            );
            push_text_shadow(
                &mut v,
                &layout,
                &info,
                lx,
                panel.y + panel.h - 34.0 * s,
                1.8 * s,
                [0.60, 0.60, 0.70],
                1.0,
            );
            return v;
        }

        // --- survival HUD (top-left bars) ---
        let surv = &self.survival;
        let hp = (surv.health / surv.max_health).clamp(0.0, 1.0);
        let food = (surv.hunger / surv.max_hunger).clamp(0.0, 1.0);
        let lx = 14.0 * s;
        let bx = 50.0 * s;
        let bar_w = 150.0 * s;
        let bar_h = 8.0 * s;
        push_text_shadow(
            &mut v,
            &layout,
            "HP",
            lx,
            13.0 * s,
            2.0 * s,
            [1.0, 1.0, 1.0],
            1.0,
        );
        push_rect(
            &mut v,
            &layout,
            Rect::new(bx, 14.0 * s, bar_w, bar_h),
            [0.10, 0.05, 0.06],
            0.85,
        );
        push_rect(
            &mut v,
            &layout,
            Rect::new(bx, 14.0 * s, bar_w * hp, bar_h),
            [0.85, 0.15, 0.15],
            1.0,
        );
        push_text_shadow(
            &mut v,
            &layout,
            "FOOD",
            lx,
            31.0 * s,
            2.0 * s,
            [1.0, 1.0, 1.0],
            1.0,
        );
        push_rect(
            &mut v,
            &layout,
            Rect::new(bx, 32.0 * s, bar_w, bar_h),
            [0.10, 0.07, 0.03],
            0.85,
        );
        push_rect(
            &mut v,
            &layout,
            Rect::new(bx, 32.0 * s, bar_w * food, bar_h),
            [0.90, 0.55, 0.10],
            1.0,
        );

        // --- hotbar HUD (actual inventory slots 0..9); the inventory panel has its own row ---
        if !self.screen.open {
            let pad = 5.0 * s;
            let first = layout.hotbar[0];
            let last = layout.hotbar[layout.hotbar.len() - 1];
            let bar = Rect::new(
                first.x - pad,
                first.y - pad,
                last.right() - first.x + 2.0 * pad,
                first.h + 2.0 * pad,
            );
            push_rect(&mut v, &layout, bar, [0.0, 0.0, 0.0], 0.42);
            push_rect(
                &mut v,
                &layout,
                Rect::new(bar.x, bar.y, bar.w, (1.5 * s).max(1.0)),
                [0.90, 0.90, 0.95],
                0.22,
            );

            // While playing the cursor is grabbed, so hovering the HUD isn't meaningful.
            let hover_hotbar = if self.cursor_grabbed {
                None
            } else {
                layout.hotbar_hit(self.cursor_px)
            };
            for i in 0..layout.hotbar.len() {
                let stack = self.inventory.get(i).map(|st| (st.block, st.count as u32));
                draw_stack(
                    &mut v,
                    &layout,
                    &self.registry,
                    layout.hotbar[i],
                    stack,
                    i == self.hotbar.selected_index(),
                    hover_hotbar == Some(i),
                    1.0,
                );
            }

            // selected item name above the bar
            if let Some(st) = self.inventory.get(self.hotbar.selected_index()) {
                let name = self.registry.block(st.block).name.to_uppercase();
                let cx = (first.x + last.right()) * 0.5;
                push_text_centered(
                    &mut v,
                    &layout,
                    &name,
                    cx,
                    bar.y - 15.0 * s,
                    2.2 * s,
                    [1.0, 1.0, 1.0],
                    0.92,
                );
            }

            return v;
        }

        // --- inventory screen (E) ---
        push_rect(
            &mut v,
            &layout,
            Rect::new(0.0, 0.0, sw, sh),
            [0.0, 0.0, 0.0],
            0.55,
        );
        let panel = layout.panel;
        push_rect(
            &mut v,
            &layout,
            Rect::new(panel.x + 5.0 * s, panel.y + 5.0 * s, panel.w, panel.h),
            [0.0, 0.0, 0.0],
            0.45,
        );
        push_rect(&mut v, &layout, panel, [0.09, 0.09, 0.11], 1.0);
        push_rect(
            &mut v,
            &layout,
            panel.inset(2.0 * s),
            [0.40, 0.40, 0.43],
            1.0,
        );
        // header strip
        push_rect(
            &mut v,
            &layout,
            Rect::new(
                panel.x + 2.0 * s,
                panel.y + 2.0 * s,
                panel.w - 4.0 * s,
                34.0 * s,
            ),
            [0.31, 0.31, 0.34],
            1.0,
        );
        push_text_shadow(
            &mut v,
            &layout,
            "INVENTORY",
            layout.title[0],
            layout.title[1],
            3.2 * s,
            [1.0, 1.0, 1.0],
            1.0,
        );
        push_text_shadow(
            &mut v,
            &layout,
            "CRAFTING",
            layout.craft_title[0],
            layout.craft_title[1],
            2.0 * s,
            [0.12, 0.12, 0.14],
            1.0,
        );

        let hovered = layout.hit_test(self.cursor_px);
        for i in 0..layout.slots.len() {
            let stack = self.inventory.get(i).map(|st| (st.block, st.count as u32));
            let selected = i < 9 && i == self.hotbar.selected_index();
            draw_stack(
                &mut v,
                &layout,
                &self.registry,
                layout.slots[i],
                stack,
                selected,
                hovered == Some(SlotId::Inv(i)),
                1.0,
            );
        }

        let size = self.crafting.size();
        for i in 0..layout.craft.len() {
            let (x, y) = (i % size, i / size);
            let stack = self.crafting.get(x, y).map(|block| (block, 1u32));
            draw_stack(
                &mut v,
                &layout,
                &self.registry,
                layout.craft[i],
                stack,
                false,
                hovered == Some(SlotId::Craft(i)),
                1.0,
            );
        }

        let result = self.recipes.find_match(&self.crafting).map(|r| r.result());
        let rstack = result.map(|r| (r.block, r.count as u32));
        draw_stack(
            &mut v,
            &layout,
            &self.registry,
            layout.result,
            rstack,
            true,
            hovered == Some(SlotId::Result),
            1.0,
        );

        // arrow from the 2×2 grid to the result
        let ax = layout.craft[1].right() + 7.0 * s;
        let ay = layout.result.center()[1];
        let aw = (layout.result.x - ax - 8.0 * s).max(0.0);
        if aw > 0.0 {
            push_rect(
                &mut v,
                &layout,
                Rect::new(ax, ay - 1.5 * s, aw, 3.0 * s),
                [0.12, 0.12, 0.14],
                0.85,
            );
            push_rect(
                &mut v,
                &layout,
                Rect::new(ax + aw - 3.0 * s, ay - 5.0 * s, 3.0 * s, 10.0 * s),
                [0.12, 0.12, 0.14],
                0.85,
            );
        }

        push_text_centered(
            &mut v,
            &layout,
            "LMB MOVE   RMB SPLIT   SHIFT QUICK MOVE   E CLOSE",
            layout.hint[0],
            layout.hint[1],
            1.7 * s,
            [0.92, 0.92, 0.96],
            0.85,
        );

        // hovered-item tooltip
        if let Some(slot) = hovered {
            let stack: Option<(BlockId, u32)> = match slot {
                SlotId::Inv(i) => self.inventory.get(i).map(|st| (st.block, st.count as u32)),
                SlotId::Craft(i) => self
                    .crafting
                    .get(i % size, i / size)
                    .map(|block| (block, 1)),
                SlotId::Result => rstack,
            };
            if let Some((block, count)) = stack {
                let name = self.registry.block(block).name.to_uppercase();
                let label = if count > 1 {
                    format!("{} X{}", name, count)
                } else {
                    name
                };
                let px = 2.2 * s;
                let tw = text::text_width(&label, px);
                let padding = 6.0 * s;
                let twidth = tw + 2.0 * padding;
                let theight = px * 5.0 + 2.0 * padding;
                let mut tx = self.cursor_px[0] + 14.0 * s;
                let mut ty = self.cursor_px[1] + 10.0 * s;
                if tx + twidth > sw - 4.0 * s {
                    tx = sw - twidth - 4.0 * s;
                }
                if ty + theight > sh - 4.0 * s {
                    ty = self.cursor_px[1] - theight - 8.0 * s;
                }
                push_rect(
                    &mut v,
                    &layout,
                    Rect::new(tx, ty, twidth, theight),
                    [0.02, 0.02, 0.03],
                    0.90,
                );
                push_text_px(
                    &mut v,
                    &layout,
                    &label,
                    tx + padding,
                    ty + padding,
                    px,
                    [1.0, 1.0, 1.0],
                    1.0,
                );
            }
        }

        // item held by the cursor
        if let Some(cursor) = self.screen.cursor_item {
            let sz = layout.slot_size * 0.72;
            let r = Rect::new(
                self.cursor_px[0] - sz * 0.5,
                self.cursor_px[1] - sz * 0.5,
                sz,
                sz,
            );
            draw_block_icon(&mut v, &layout, &self.registry, r, cursor.block, 1.0);
            draw_count(&mut v, &layout, r, cursor.count as u32);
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
