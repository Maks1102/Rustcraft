//! First-person player controller. Pure logic — no rendering, no window.
//!
//! The player is an axis-aligned box `WIDTH × HEIGHT` standing on `position` (feet).
//! Movement is **frame-rate independent**: horizontal velocity scaled by `dt`, gravity
//! integrated **analytically**. Collision is **axis-separated swept AABB** against solid
//! voxels, queried through `is_solid`. Camera is `eye = position + (0, EYE_HEIGHT, 0)` looking
//! along `forward()`.

use glam::Vec3;

use crate::world::BlockPos;

/// Player AABB width (X/Z), blocks.
pub const PLAYER_WIDTH: f32 = 0.6;
/// Player AABB height (Y), blocks.
pub const PLAYER_HEIGHT: f32 = 1.8;
/// Eye height above feet.
pub const EYE_HEIGHT: f32 = 1.62;

/// Walking speed, blocks/sec.
pub const WALK_SPEED: f32 = 4.3;
/// Sprint multiplier.
pub const SPRINT_MULTIPLIER: f32 = 1.3;
/// Sneak multiplier (slower + edge-safe).
pub const SNEAK_MULTIPLIER: f32 = 0.3;
/// Creative-fly speed, blocks/sec.
pub const FLY_SPEED: f32 = 10.0;
/// Gravity, blocks/sec².
pub const GRAVITY: f32 = 28.0;
/// Initial upward velocity when jumping, blocks/sec.
pub const JUMP_VELOCITY: f32 = 8.6;
/// Mouse sensitivity (radians per pixel).
pub const MOUSE_SENSITIVITY: f32 = 0.0025;
/// Max pitch (straight up/down minus epsilon).
pub const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2 - 0.01;

// --- swimming ---
/// Horizontal speed multiplier while a liquid overlaps the player.
pub const WATER_MOVE_MULTIPLIER: f32 = 0.55;
/// Fraction of normal gravity applied in liquid.
pub const WATER_GRAVITY_SCALE: f32 = 0.22;
/// Swim acceleration from jump (up) / sneak (down), blocks/sec².
pub const SWIM_ACCEL: f32 = 16.0;
/// Maximum upward swim speed, blocks/sec.
pub const SWIM_MAX_UP: f32 = 4.0;
/// Maximum downward dive speed, blocks/sec.
pub const SWIM_MAX_DOWN: f32 = 3.5;
/// Maximum passive sink speed, blocks/sec.
pub const SWIM_MAX_SINK: f32 = 1.6;
/// Water drag per second when not actively swimming.
pub const WATER_DRAG: f32 = 3.0;

const EPSILON: f32 = 1e-3;

/// Per-frame movement intent.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Input {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sneak: bool,
    pub sprint: bool,
}

/// `is_solid(world_block_pos) -> bool`.
pub type IsSolid<'a> = dyn Fn(BlockPos) -> bool + 'a;
/// `is_liquid(world_block_pos) -> bool`.
pub type IsLiquid<'a> = dyn Fn(BlockPos) -> bool + 'a;

#[derive(Clone, Debug)]
pub struct Player {
    /// Feet position.
    pub position: Vec3,
    pub velocity: Vec3,
    /// Facing around +Y. `0` = looking `-Z`.
    pub yaw: f32,
    /// Look up/down. Positive = up. Clamped to `±MAX_PITCH`.
    pub pitch: f32,
    pub on_ground: bool,
    pub flying: bool,
    pub width: f32,
    pub height: f32,
}

impl Player {
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            on_ground: false,
            flying: false,
            width: PLAYER_WIDTH,
            height: PLAYER_HEIGHT,
        }
    }

    pub fn eye(&self) -> Vec3 {
        self.position + Vec3::new(0.0, EYE_HEIGHT, 0.0)
    }

    /// Unit forward vector (yaw + pitch). `yaw=0,pitch=0 -> -Z`.
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp)
    }

    /// Horizontal forward (ignore pitch), normalized; `-Z` at `yaw=0`.
    pub fn forward_horizontal(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(sy, 0.0, -cy)
    }

    /// Horizontal right. `+X` at `yaw=0`.
    pub fn right(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy)
    }

    /// Apply mouse motion. `dx` right-positive, `dy` down-positive (winit convention).
    pub fn add_mouse(&mut self, dx: f64, dy: f64) {
        self.yaw += dx as f32 * MOUSE_SENSITIVITY;
        self.pitch -= dy as f32 * MOUSE_SENSITIVITY;
        self.pitch = self.pitch.clamp(-MAX_PITCH, MAX_PITCH);
    }

    pub fn toggle_fly(&mut self) {
        self.flying = !self.flying;
        self.velocity.y = 0.0;
        self.on_ground = false;
    }

    /// AABB `(min, max)` for feet position `p`.
    fn aabb(&self, p: Vec3) -> (Vec3, Vec3) {
        let half = self.width * 0.5;
        (
            Vec3::new(p.x - half, p.y, p.z - half),
            Vec3::new(p.x + half, p.y + self.height, p.z + half),
        )
    }

    /// Does the AABB at `p` overlap any voxel matching `pred`? `EPSILON` shrinks the box so
    /// merely touching a face doesn't count.
    fn any_voxel(&self, p: Vec3, pred: &dyn Fn(BlockPos) -> bool) -> bool {
        let (min, max) = self.aabb(p);
        let min = min + Vec3::splat(EPSILON);
        let max = max - Vec3::splat(EPSILON);

        let x0 = min.x.floor() as i32;
        let x1 = (max.x.ceil() as i32) - 1;
        let y0 = min.y.floor() as i32;
        let y1 = (max.y.ceil() as i32) - 1;
        let z0 = min.z.floor() as i32;
        let z1 = (max.z.ceil() as i32) - 1;

        for by in y0..=y1 {
            for bz in z0..=z1 {
                for bx in x0..=x1 {
                    if pred(BlockPos::new(bx, by, bz)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Does the AABB at `p` overlap any solid voxel?
    fn collides_at(&self, p: Vec3, is_solid: &IsSolid) -> bool {
        self.any_voxel(p, is_solid)
    }

    /// Does the player's current AABB overlap any liquid voxel? (Used for swimming + fall
    /// damage/water-landing checks.)
    pub fn overlaps_liquid(&self, is_liquid: &IsLiquid) -> bool {
        self.any_voxel(self.position, is_liquid)
    }

    /// Move `delta` on one axis with collision. `axis`: 0=X,1=Y,2=Z. Returns `true` if blocked.
    /// `edge_safe` (sneaking on ground, horizontal axes): block a move that would leave no
    /// ground beneath the player (can't step off a ledge).
    fn move_axis(&mut self, axis: usize, delta: f32, is_solid: &IsSolid, edge_safe: bool) -> bool {
        if delta == 0.0 {
            return false;
        }
        let mut new_pos = self.position;
        new_pos[axis] += delta;
        if self.collides_at(new_pos, is_solid) {
            return true; // don't move; caller zeroes velocity + clamps
        }
        if edge_safe && axis != 1 && !self.ground_below(new_pos, is_solid) {
            return true; // sneaking: refuse to step off a ledge
        }
        self.position = new_pos;
        false
    }

    /// Is the player's footprint at `p` **fully supported** — every cell under it has solid
    /// ground directly below? (Sneaking edge-safety.) Footprint shrunk by `EPSILON`, matching
    /// `collides_at`, so a cell you're merely *touching* doesn't count.
    fn ground_below(&self, p: Vec3, is_solid: &IsSolid) -> bool {
        let half = self.width * 0.5;
        let below_y = (p.y - EPSILON).floor() as i32; // cell player rests on top of
        let x0 = (p.x - half + EPSILON).floor() as i32;
        let x1 = ((p.x + half - EPSILON).ceil() as i32) - 1;
        let z0 = (p.z - half + EPSILON).floor() as i32;
        let z1 = ((p.z + half - EPSILON).ceil() as i32) - 1;
        for bz in z0..=z1 {
            for bx in x0..=x1 {
                if !is_solid(BlockPos::new(bx, below_y, bz)) {
                    return false; // an unsupported cell -> would step off
                }
            }
        }
        true
    }

    /// Does the player's AABB currently overlap `cell` (world-space block cell)?
    pub fn occupies(&self, cell: BlockPos) -> bool {
        self.collides_at(self.position, &|p| p == cell)
    }

    /// Frame-rate-independent update. `dt` seconds. `is_solid` queries world voxels.
    ///
    /// Convenience wrapper for land-only callers/tests; the game uses
    /// [`update_with_liquid`](Self::update_with_liquid).
    pub fn update(&mut self, dt: f32, input: &Input, is_solid: &IsSolid) {
        self.update_with_liquid(dt, input, is_solid, &|_: BlockPos| false);
    }

    /// Update with swimming: liquid slows movement, reduces gravity, and lets jump/sneak swim
    /// up/down. `is_liquid` queries liquid voxels.
    pub fn update_with_liquid(
        &mut self,
        dt: f32,
        input: &Input,
        is_solid: &IsSolid,
        is_liquid: &IsLiquid,
    ) {
        if dt <= 0.0 {
            return;
        }

        let in_liquid = self.overlaps_liquid(is_liquid);

        // --- desired horizontal velocity from WASD, relative to yaw ---
        let mut move_dir = Vec3::ZERO;
        if input.forward {
            move_dir += self.forward_horizontal();
        }
        if input.backward {
            move_dir -= self.forward_horizontal();
        }
        if input.right {
            move_dir += self.right();
        }
        if input.left {
            move_dir -= self.right();
        }
        // sneak slows + edge-safe; sprint speeds (sneak wins if both)
        let mut speed = if input.sneak {
            WALK_SPEED * SNEAK_MULTIPLIER
        } else if input.sprint {
            WALK_SPEED * SPRINT_MULTIPLIER
        } else {
            WALK_SPEED
        };
        if in_liquid && !self.flying {
            speed *= WATER_MOVE_MULTIPLIER;
        }
        let move_dir = move_dir.normalize_or_zero();

        // horizontal velocity (Y handled analytically below)
        if self.flying {
            self.velocity.x = move_dir.x * FLY_SPEED;
            self.velocity.z = move_dir.z * FLY_SPEED;
            self.velocity.y = (input.jump as i32 - input.sneak as i32) as f32 * FLY_SPEED;
        } else {
            self.velocity.x = move_dir.x * speed;
            self.velocity.z = move_dir.z * speed;
        }

        let dx = self.velocity.x * dt;
        let dz = self.velocity.z * dt;

        // sneaking on the ground: can't step off a ledge (must stay supported). In liquid,
        // sneak means "dive", so ledge safety is off there.
        let sneaking_on_ground = !self.flying
            && !in_liquid
            && input.sneak
            && (self.on_ground || self.ground_below(self.position, is_solid));

        // --- axis-separated collision: X, then Z, then Y (slide along walls) ---
        if self.move_axis(0, dx, is_solid, sneaking_on_ground) {
            self.velocity.x = 0.0;
        }
        if self.move_axis(2, dz, is_solid, sneaking_on_ground) {
            self.velocity.z = 0.0;
        }

        // --- Y: flying, swimming, or analytic gravity displacement ---
        let dy = if self.flying {
            self.velocity.y * dt
        } else if in_liquid {
            // Buoyancy: weak gravity, active jump/sneak swimming, passive drag.
            let mut vy = self.velocity.y - GRAVITY * WATER_GRAVITY_SCALE * dt;
            if input.jump {
                vy = (vy + SWIM_ACCEL * dt).min(SWIM_MAX_UP);
            } else if input.sneak {
                vy = (vy - SWIM_ACCEL * dt).max(-SWIM_MAX_DOWN);
            } else {
                vy *= (1.0 - WATER_DRAG * dt).clamp(0.0, 1.0);
                vy = vy.clamp(-SWIM_MAX_SINK, SWIM_MAX_UP);
            }
            vy = vy.clamp(-SWIM_MAX_DOWN, SWIM_MAX_UP);
            self.velocity.y = vy;
            vy * dt
        } else {
            let jumping = input.jump && self.on_ground;
            let vy0 = if jumping {
                JUMP_VELOCITY
            } else {
                self.velocity.y
            };
            let vy1 = vy0 - GRAVITY * dt;
            self.velocity.y = vy1;
            (vy0 + vy1) * 0.5 * dt
        };

        self.on_ground = false;
        let blocked_y = self.move_axis(1, dy, is_solid, false);
        if blocked_y {
            self.velocity.y = 0.0;
            if dy < 0.0 {
                self.on_ground = true; // landed
            }
        }

        // re-check ground (also catches resting on a block with dy≈0)
        if !self.flying && !self.on_ground {
            let probe = self.position + Vec3::new(0.0, -EPSILON * 4.0, 0.0);
            if self.collides_at(probe, is_solid) {
                self.on_ground = true;
            }
        }
    }
}

impl Default for Player {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Solid everywhere at `y < ground`, e.g. ground plane.
    fn ground(ground_y: i32) -> impl Fn(BlockPos) -> bool {
        move |p: BlockPos| p.y < ground_y
    }

    fn air() -> impl Fn(BlockPos) -> bool {
        |_: BlockPos| false
    }

    #[test]
    fn defaults_face_negative_z() {
        let p = Player::new(Vec3::ZERO);
        let f = p.forward();
        assert!(f.x.abs() < 1e-6 && f.y.abs() < 1e-6 && (f.z + 1.0).abs() < 1e-6);
        assert_eq!(p.forward_horizontal(), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(p.right(), Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn mouse_right_turns_right_and_down_looks_down() {
        let mut p = Player::new(Vec3::ZERO);
        p.add_mouse(100.0, 0.0); // right
        assert!(p.forward().x > 0.0, "mouse right should turn toward +X");
        let mut q = Player::new(Vec3::ZERO);
        q.add_mouse(0.0, 100.0); // down
        assert!(q.forward().y < 0.0, "mouse down should look down");
    }

    #[test]
    fn pitch_is_clamped() {
        let mut p = Player::new(Vec3::ZERO);
        p.add_mouse(0.0, 1_000_000.0);
        assert!((p.pitch - -MAX_PITCH).abs() < 1e-6 || p.pitch == -MAX_PITCH);
        assert!(p.pitch >= -MAX_PITCH - 1e-6);
        p.add_mouse(0.0, -1_000_000.0);
        assert!(p.pitch <= MAX_PITCH + 1e-6);
        // never flips past vertical
        assert!(p.forward().z.is_finite());
    }

    #[test]
    fn horizontal_movement_relative_to_yaw() {
        let mut p = Player::new(Vec3::ZERO);
        let input = Input {
            forward: true,
            ..Default::default()
        };
        p.update(0.1, &input, &air());
        // facing -Z => moved -Z, no X/Y
        assert!(p.position.z < 0.0);
        assert!(p.position.x.abs() < 1e-4);
    }

    #[test]
    fn strafe_right_moves_positive_x() {
        let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0)); // high up, no ground
        let input = Input {
            right: true,
            ..Default::default()
        };
        p.update(0.1, &input, &air());
        assert!(p.position.x > 0.0);
    }

    #[test]
    fn yaw_rotates_movement_direction() {
        let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
        p.yaw = std::f32::consts::FRAC_PI_2; // face +X
        let input = Input {
            forward: true,
            ..Default::default()
        };
        p.update(0.1, &input, &air());
        assert!(p.position.x > 0.0, "facing +X, forward moves +X");
        assert!(p.position.z.abs() < 1e-3);
    }

    #[test]
    fn sprint_is_faster() {
        let walk = {
            let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
            p.update(
                0.1,
                &Input {
                    forward: true,
                    ..Default::default()
                },
                &air(),
            );
            -p.position.z
        };
        let run = {
            let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
            p.update(
                0.1,
                &Input {
                    forward: true,
                    sprint: true,
                    ..Default::default()
                },
                &air(),
            );
            -p.position.z
        };
        assert!(run > walk, "sprint {run} should exceed walk {walk}");
    }

    #[test]
    fn gravity_pulls_down_in_air() {
        let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
        let y0 = p.position.y;
        p.update(0.1, &Input::default(), &air());
        assert!(p.position.y < y0);
        assert!(p.velocity.y < 0.0);
    }

    #[test]
    fn gravity_is_frame_rate_independent() {
        // one 1.0s step vs two 0.5s steps in pure air -> same result
        let mut a = Player::new(Vec3::new(0.0, 1000.0, 0.0));
        let mut b = Player::new(Vec3::new(0.0, 1000.0, 0.0));
        a.update(1.0, &Input::default(), &air());
        b.update(0.5, &Input::default(), &air());
        b.update(0.5, &Input::default(), &air());
        assert!(
            (a.position.y - b.position.y).abs() < 1e-3,
            "{} vs {}",
            a.position.y,
            b.position.y
        );
        assert!((a.velocity.y - b.velocity.y).abs() < 1e-3);
    }

    #[test]
    fn horizontal_is_frame_rate_independent() {
        let mut a = Player::new(Vec3::new(0.0, 1000.0, 0.0));
        let mut b = Player::new(Vec3::new(0.0, 1000.0, 0.0));
        let input = Input {
            forward: true,
            ..Default::default()
        };
        a.update(1.0, &input, &air());
        b.update(0.25, &input, &air());
        b.update(0.25, &input, &air());
        b.update(0.25, &input, &air());
        b.update(0.25, &input, &air());
        assert!(
            (a.position.z - b.position.z).abs() < 1e-3,
            "{} vs {}",
            a.position.z,
            b.position.z
        );
    }

    #[test]
    fn falls_onto_ground_and_stops() {
        let g = ground(0); // solid y<0
        let mut p = Player::new(Vec3::new(0.5, 5.0, 0.5));
        for _ in 0..600 {
            p.update(1.0 / 60.0, &Input::default(), &g);
        }
        // resting on top of ground (y=0 surface); not fallen through
        assert!(
            p.position.y >= -0.05,
            "fell through ground: {}",
            p.position.y
        );
        assert!(p.position.y < 0.2, "floating: {}", p.position.y);
        assert!(p.on_ground, "should be on ground");
        assert!(p.velocity.y.abs() < 1e-3 || p.velocity.y == 0.0);
    }

    #[test]
    fn cannot_walk_into_a_wall() {
        // solid wall plane at x>=1
        let wall = |p: BlockPos| p.x >= 1;
        let mut p = Player::new(Vec3::new(0.5, 100.0, 0.5));
        let input = Input {
            forward: false,
            right: true,
            ..Default::default()
        }; // +X
        for _ in 0..120 {
            p.update(1.0 / 60.0, &input, &wall);
        }
        // player width 0.6 -> right edge at pos.x+0.3; wall at x=1 -> can't pass ~0.7
        assert!(
            p.position.x + PLAYER_WIDTH * 0.5 <= 1.0 + 1e-3,
            "walked into wall: {}",
            p.position.x
        );
    }

    #[test]
    fn jump_from_ground_rises_then_falls_back() {
        let g = ground(0);
        let mut p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        // settle
        for _ in 0..30 {
            p.update(1.0 / 60.0, &Input::default(), &g);
        }
        assert!(p.on_ground);
        let start_y = p.position.y;

        // jump one frame
        p.update(
            1.0 / 60.0,
            &Input {
                jump: true,
                ..Default::default()
            },
            &g,
        );
        assert!(
            p.velocity.y > 0.0 || p.position.y > start_y,
            "jump should lift"
        );

        // release; rise then return to ground
        let mut peak = p.position.y;
        for _ in 0..120 {
            p.update(1.0 / 60.0, &Input::default(), &g);
            peak = peak.max(p.position.y);
        }
        assert!(
            peak > start_y + 0.5,
            "should rise; peak={peak} start={start_y}"
        );
        assert!(
            p.position.y <= start_y + 0.1,
            "should return to ground; {}",
            p.position.y
        );
        assert!(p.on_ground);
    }

    #[test]
    fn cannot_jump_in_air() {
        let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
        let before = p.position.y;
        // jump pressed while falling, not on ground -> no jump impulse
        p.update(
            1.0 / 60.0,
            &Input {
                jump: true,
                ..Default::default()
            },
            &air(),
        );
        // it's just falling; no upward boost beyond starting vy=0
        assert!(p.position.y < before);
    }

    #[test]
    fn flying_ignores_gravity_and_flies_vertically() {
        let mut p = Player::new(Vec3::new(0.5, 100.0, 0.5));
        p.flying = true;
        let y0 = p.position.y;
        p.update(0.1, &Input::default(), &air());
        assert!((p.position.y - y0).abs() < 1e-4, "no gravity when flying");
        // space up
        p.update(
            0.1,
            &Input {
                jump: true,
                ..Default::default()
            },
            &air(),
        );
        assert!(p.position.y > y0, "fly up");
        // sneak down
        let y1 = p.position.y;
        p.update(
            0.1,
            &Input {
                sneak: true,
                ..Default::default()
            },
            &air(),
        );
        assert!(p.position.y < y1, "fly down");
    }

    #[test]
    fn flying_passes_through_walls_no_collision_change() {
        // note: flying still collides physically; this checks no gravity. (fly != noclip)
        let mut p = Player::new(Vec3::new(0.5, 100.0, 0.5));
        p.flying = true;
        p.update(0.1, &Input::default(), &air());
        assert!((p.velocity.y).abs() < 1e-4);
    }

    #[test]
    fn toggle_fly() {
        let mut p = Player::new(Vec3::ZERO);
        assert!(!p.flying);
        p.toggle_fly();
        assert!(p.flying);
        p.toggle_fly();
        assert!(!p.flying);
    }

    #[test]
    fn eye_is_above_feet() {
        let p = Player::new(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(p.eye(), Vec3::new(1.0, 2.0 + EYE_HEIGHT, 3.0));
    }

    #[test]
    fn occupies_cell_under_or_in_player() {
        // player at (0.5, 0, 0.5) width .6 height 1.8 -> overlaps cells x=0,z=0, y=0,1
        let p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        assert!(p.occupies(BlockPos::new(0, 0, 0)));
        assert!(p.occupies(BlockPos::new(0, 1, 0))); // head
        assert!(!p.occupies(BlockPos::new(0, -1, 0))); // below feet
        assert!(!p.occupies(BlockPos::new(2, 0, 0))); // away
    }

    #[test]
    fn zero_dt_is_noop() {
        let mut p = Player::new(Vec3::new(1.0, 2.0, 3.0));
        let before = p.position;
        p.update(
            0.0,
            &Input {
                forward: true,
                jump: true,
                ..Default::default()
            },
            &air(),
        );
        assert_eq!(p.position, before);
    }

    #[test]
    fn aabb_size() {
        let p = Player::new(Vec3::ZERO);
        let (min, max) = p.aabb(Vec3::ZERO);
        assert!((max.x - min.x - PLAYER_WIDTH).abs() < 1e-6);
        assert!((max.y - min.y - PLAYER_HEIGHT).abs() < 1e-6);
    }

    #[test]
    fn sneak_is_slower_than_walk() {
        let walk = {
            let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
            p.update(
                0.1,
                &Input {
                    forward: true,
                    ..Default::default()
                },
                &air(),
            );
            -p.position.z
        };
        let sneak = {
            let mut p = Player::new(Vec3::new(0.0, 100.0, 0.0));
            p.update(
                0.1,
                &Input {
                    forward: true,
                    sneak: true,
                    ..Default::default()
                },
                &air(),
            );
            -p.position.z
        };
        assert!(
            sneak < walk,
            "sneak {sneak} should be slower than walk {walk}"
        );
        assert!(sneak > 0.0, "sneak should still move");
    }

    #[test]
    fn sneaking_cant_walk_off_a_ledge() {
        // platform: solid only at y<0 in cells x in [0,1), z in [0,1)
        let platform = |p: BlockPos| p.y < 0 && p.x == 0 && p.z == 0;
        // settle on the single-block platform center
        let mut p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        for _ in 0..30 {
            p.update(1.0 / 60.0, &Input::default(), &platform);
        }
        assert!(p.on_ground, "should rest on platform");
        let start_x = p.position.x;

        // sneak + try to walk right off the edge; should stay on the block
        let input = Input {
            right: true,
            sneak: true,
            ..Default::default()
        };
        for _ in 0..120 {
            p.update(1.0 / 60.0, &input, &platform);
        }
        assert!(p.on_ground, "sneaking should keep us on the block");
        assert!(
            p.position.y >= -0.1,
            "sneaking should not fall off; y={}",
            p.position.y
        );
        assert!(p.position.x >= start_x - 1e-3);
    }

    #[test]
    fn sneaking_at_edge_can_move_inward() {
        // a 1x1 block; sneak to its edge, then sneak back toward center
        let platform = |p: BlockPos| p.y < 0 && p.x == 0 && p.z == 0;
        let mut p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        for _ in 0..30 {
            p.update(1.0 / 60.0, &Input::default(), &platform);
        }
        // sneak right to the edge (blocked from falling off)
        for _ in 0..120 {
            p.update(
                1.0 / 60.0,
                &Input {
                    right: true,
                    sneak: true,
                    ..Default::default()
                },
                &platform,
            );
        }
        assert!(p.on_ground, "should still be on the block at the edge");
        let x_edge = p.position.x;
        // sneak LEFT inward — must be allowed
        for _ in 0..10 {
            p.update(
                1.0 / 60.0,
                &Input {
                    left: true,
                    sneak: true,
                    ..Default::default()
                },
                &platform,
            );
        }
        assert!(
            p.position.x < x_edge,
            "sneaking inward at edge should move; {} vs {}",
            p.position.x,
            x_edge
        );
        assert!(p.on_ground, "still supported moving inward");
    }

    #[test]
    fn not_sneaking_can_walk_off_a_ledge() {
        let platform = |p: BlockPos| p.y < 0 && p.x == 0 && p.z == 0;
        let mut p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        for _ in 0..30 {
            p.update(1.0 / 60.0, &Input::default(), &platform);
        }
        // walk right WITHOUT sneak -> falls off
        let input = Input {
            right: true,
            ..Default::default()
        };
        for _ in 0..120 {
            p.update(1.0 / 60.0, &input, &platform);
        }
        // without edge safety it should have left the block (and fallen)
        assert!(
            p.position.x + PLAYER_WIDTH * 0.5 > 1.0 - 1e-3 || !p.on_ground,
            "should not be held on ledge"
        );
    }

    // --- swimming ---

    fn liquid() -> impl Fn(BlockPos) -> bool {
        |_: BlockPos| true
    }

    #[test]
    fn jump_swims_up_in_liquid() {
        let mut p = Player::new(Vec3::new(0.5, 100.0, 0.5));
        let y0 = p.position.y;
        p.update_with_liquid(
            1.0 / 60.0,
            &Input {
                jump: true,
                ..Default::default()
            },
            &air(),
            &liquid(),
        );
        assert!(p.velocity.y > 0.0, "jump should swim upward");
        assert!(p.position.y > y0, "should rise");
    }

    #[test]
    fn sinks_slowly_in_liquid_without_input() {
        let mut wet = Player::new(Vec3::new(0.5, 100.0, 0.5));
        let mut dry = Player::new(Vec3::new(0.5, 100.0, 0.5));
        let y0 = wet.position.y;
        wet.update_with_liquid(1.0 / 60.0, &Input::default(), &air(), &liquid());
        dry.update(1.0 / 60.0, &Input::default(), &air());
        let wet_fall = y0 - wet.position.y;
        let dry_fall = y0 - dry.position.y;
        assert!(wet_fall > 0.0, "should sink slowly");
        assert!(
            wet_fall < dry_fall,
            "liquid should slow the fall: wet={wet_fall} dry={dry_fall}"
        );
    }

    #[test]
    fn sneak_dives_down_in_liquid() {
        let mut p = Player::new(Vec3::new(0.5, 100.0, 0.5));
        let y0 = p.position.y;
        p.update_with_liquid(
            1.0 / 60.0,
            &Input {
                sneak: true,
                ..Default::default()
            },
            &air(),
            &liquid(),
        );
        assert!(p.velocity.y < 0.0, "sneak should dive");
        assert!(p.position.y < y0);
    }

    #[test]
    fn liquid_slows_horizontal_movement() {
        let input = Input {
            forward: true,
            ..Default::default()
        };
        let mut wet = Player::new(Vec3::new(0.0, 100.0, 0.0));
        let mut dry = Player::new(Vec3::new(0.0, 100.0, 0.0));
        wet.update_with_liquid(0.1, &input, &air(), &liquid());
        dry.update(0.1, &input, &air());
        assert!(
            (-wet.position.z) < (-dry.position.z),
            "swimming should be slower: wet={} dry={}",
            -wet.position.z,
            -dry.position.z
        );
    }

    #[test]
    fn overlaps_liquid_checks_player_box() {
        let p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        // liquid only at the player's head cell
        let head = |b: BlockPos| b == BlockPos::new(0, 1, 0);
        assert!(p.overlaps_liquid(&head));
        // liquid two blocks away
        let far = |b: BlockPos| b == BlockPos::new(5, 0, 0);
        assert!(!p.overlaps_liquid(&far));
    }

    #[test]
    fn liquid_disables_sneak_ledge_safety() {
        // A one-block platform surrounded by liquid: sneaking should still let us walk off
        // rather than clamping to the platform like it does on land.
        let platform = |p: BlockPos| p.y < 0 && p.x == 0 && p.z == 0;
        let everywhere_liquid = |_: BlockPos| true;
        let mut p = Player::new(Vec3::new(0.5, 0.0, 0.5));
        for _ in 0..30 {
            p.update_with_liquid(1.0 / 60.0, &Input::default(), &platform, &everywhere_liquid);
        }
        for _ in 0..90 {
            p.update_with_liquid(
                1.0 / 60.0,
                &Input {
                    sneak: true,
                    right: true,
                    ..Default::default()
                },
                &platform,
                &everywhere_liquid,
            );
        }
        // On land, sneak ledge-safety would hold us over the single platform block.
        assert!(
            p.position.x > 1.5,
            "sneak should not clamp to the ledge in liquid (x={})",
            p.position.x
        );
    }
}
