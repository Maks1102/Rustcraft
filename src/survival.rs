//! Survival basics. Pure logic + a renderable readout.
//!
//! Health + hunger (Minecraft-ish ranges `0..=20`), damage/heal, hunger drain, regen when fed,
//! starvation when starving, respawn at a spawn point. Block drops are handled by callers
//! reading [`crate::world::Block::drop`]. Fall damage is applied via `apply_fall`.

use glam::Vec3;

pub const MAX_HEALTH: f32 = 20.0;
pub const MAX_HUNGER: f32 = 20.0;

/// Falls up to this distance are safe.
pub const SAFE_FALL_DISTANCE: f32 = 3.0;
/// Blocks per point of fall damage beyond `SAFE_FALL_DISTANCE`.
pub const FALL_DAMAGE_PER_BLOCK: f32 = 1.0;

/// Hunger drain per second while active.
pub const HUNGER_DRAIN_PER_SEC: f32 = 0.01;
/// Health regen per second when hunger is high.
pub const REGEN_PER_SEC: f32 = 1.0;
/// Starvation damage per second when hunger is empty.
pub const STARVATION_PER_SEC: f32 = 1.0;
/// Hunger threshold above which health regenerates.
pub const REGEN_HUNGER_THRESHOLD: f32 = 18.0;

#[derive(Clone, Debug)]
pub struct Survival {
    pub health: f32,
    pub max_health: f32,
    pub hunger: f32,
    pub max_hunger: f32,
    pub spawn: Vec3,
    /// accumulator for slow hunger/regen timing
    time: f32,
}

impl Default for Survival {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl Survival {
    pub fn new(spawn: Vec3) -> Self {
        Self {
            health: MAX_HEALTH,
            max_health: MAX_HEALTH,
            hunger: MAX_HUNGER,
            max_hunger: MAX_HUNGER,
            spawn,
            time: 0.0,
        }
    }

    pub fn is_alive(&self) -> bool {
        self.health > 0.0
    }
    pub fn is_dead(&self) -> bool {
        self.health <= 0.0
    }

    /// Apply `amount` damage. Clamps at 0. Returns true if it killed you.
    pub fn damage(&mut self, amount: f32) -> bool {
        if amount <= 0.0 {
            return false;
        }
        self.health = (self.health - amount).max(0.0);
        self.is_dead()
    }

    /// Heal `amount`, clamped to `max_health`. No-op when dead.
    pub fn heal(&mut self, amount: f32) {
        if self.is_alive() && amount > 0.0 {
            self.health = (self.health + amount).min(self.max_health);
        }
    }

    /// Restore hunger `amount`, clamped.
    pub fn eat(&mut self, amount: f32) {
        self.hunger = (self.hunger + amount).clamp(0.0, self.max_hunger);
    }

    /// Drain hunger `amount`, clamped at 0.
    pub fn exhaust(&mut self, amount: f32) {
        self.hunger = (self.hunger - amount).max(0.0);
    }

    /// Fall damage from `fall_distance`. `safe` distance free; beyond, `FALL_DAMAGE_PER_BLOCK`.
    pub fn apply_fall(&mut self, fall_distance: f32) -> bool {
        let dmg = (fall_distance - SAFE_FALL_DISTANCE).max(0.0) * FALL_DAMAGE_PER_BLOCK;
        self.damage(dmg)
    }

    /// Per-frame update: hunger drains; regen when well-fed; starvation when empty. `dt` seconds.
    pub fn update(&mut self, dt: f32) {
        if dt <= 0.0 || self.is_dead() {
            return;
        }
        // hunger slowly drains
        self.hunger = (self.hunger - HUNGER_DRAIN_PER_SEC * dt).max(0.0);

        self.time += dt;
        // discrete once-per-second regen / starvation
        if self.time >= 1.0 {
            let steps = self.time.floor();
            self.time -= steps;
            for _ in 0..steps as u32 {
                if self.hunger >= REGEN_HUNGER_THRESHOLD && self.health < self.max_health {
                    self.heal(REGEN_PER_SEC);
                }
                if self.hunger <= 0.0 {
                    self.damage(STARVATION_PER_SEC);
                }
            }
        }
    }

    /// Respawn at `spawn`: full health + hunger, alive.
    pub fn respawn(&mut self) {
        self.health = self.max_health;
        self.hunger = self.max_hunger;
        self.time = 0.0;
    }

    /// Respawn point for app.
    pub fn spawn_pos(&self) -> Vec3 {
        self.spawn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_full_and_alive() {
        let s = Survival::new(Vec3::ZERO);
        assert_eq!(s.health, MAX_HEALTH);
        assert_eq!(s.hunger, MAX_HUNGER);
        assert!(s.is_alive() && !s.is_dead());
    }

    #[test]
    fn damage_clamps_and_reports_kill() {
        let mut s = Survival::new(Vec3::ZERO);
        assert!(!s.damage(5.0));
        assert_eq!(s.health, MAX_HEALTH - 5.0);
        assert!(s.damage(100.0), "big hit kills");
        assert_eq!(s.health, 0.0);
        assert!(s.is_dead());
        // no-op damage
        assert!(!s.damage(0.0));
    }

    #[test]
    fn heal_clamps_and_not_when_dead() {
        let mut s = Survival::new(Vec3::ZERO);
        s.damage(10.0);
        s.heal(4.0);
        assert_eq!(s.health, MAX_HEALTH - 6.0);
        s.heal(100.0);
        assert_eq!(s.health, MAX_HEALTH);
        s.damage(MAX_HEALTH);
        s.heal(5.0); // can't heal while dead
        assert_eq!(s.health, 0.0);
    }

    #[test]
    fn hunger_eat_exhaust() {
        let mut s = Survival::new(Vec3::ZERO);
        s.exhaust(5.0);
        assert_eq!(s.hunger, MAX_HUNGER - 5.0);
        s.eat(3.0);
        assert_eq!(s.hunger, MAX_HUNGER - 2.0);
        s.exhaust(100.0);
        assert_eq!(s.hunger, 0.0);
    }

    #[test]
    fn fall_damage_safe_then_linear() {
        let mut s = Survival::new(Vec3::ZERO);
        assert!(!s.apply_fall(SAFE_FALL_DISTANCE)); // safe
        assert_eq!(s.health, MAX_HEALTH);
        s.apply_fall(SAFE_FALL_DISTANCE + 4.0); // 4 damage
        assert_eq!(s.health, MAX_HEALTH - 4.0);
    }

    #[test]
    fn hunger_drains_over_time() {
        let mut s = Survival::new(Vec3::ZERO);
        let h0 = s.hunger;
        for _ in 0..1000 {
            s.update(1.0 / 60.0);
        }
        assert!(s.hunger < h0, "hunger should drain");
    }

    #[test]
    fn regen_when_well_fed() {
        let mut s = Survival::new(Vec3::ZERO);
        s.damage(5.0);
        s.hunger = s.max_hunger; // well fed
        let h = s.health;
        for _ in 0..200 {
            s.update(1.0 / 60.0);
        }
        assert!(s.health > h, "regen when well-fed");
    }

    #[test]
    fn starvation_when_empty() {
        let mut s = Survival::new(Vec3::ZERO);
        s.hunger = 0.0;
        let h = s.health;
        for _ in 0..200 {
            s.update(1.0 / 60.0);
        }
        assert!(s.health < h, "starvation damage when hunger empty");
    }

    #[test]
    fn respawn_restores() {
        let mut s = Survival::new(Vec3::new(3.0, 4.0, 5.0));
        s.damage(MAX_HEALTH);
        s.exhaust(MAX_HUNGER);
        assert!(s.is_dead());
        s.respawn();
        assert!(s.is_alive());
        assert_eq!(s.health, s.max_health);
        assert_eq!(s.hunger, s.max_hunger);
        assert_eq!(s.spawn_pos(), Vec3::new(3.0, 4.0, 5.0));
    }

    #[test]
    fn dead_doesnt_regen_or_drain() {
        let mut s = Survival::new(Vec3::ZERO);
        s.damage(MAX_HEALTH);
        s.hunger = s.max_hunger;
        let h = s.hunger;
        s.update(1.0);
        assert_eq!(s.hunger, h); // no drain when dead
        assert_eq!(s.health, 0.0);
    }
}
