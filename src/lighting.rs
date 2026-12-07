//! Lighting math. Pure + testable. The shader mirrors `sunlight`; fog + AO + day/night here.
//!
//! - [`ambient_occlusion`]: classic voxel corner AO `0..=3 -> brightness`.
//! - [`sunlight`]: `ambient + sun_intensity * max(dot(N, sun_dir), 0)`.
//! - [`fog_factor`]: `smoothstep(near, far, distance)`.
//! - [`sun_direction`]: sun arc over a day for day/night.

use glam::Vec3;

/// AO brightness per level `0..=3`. 0 = most occluded (in a corner), 3 = open. (Minecraft-ish.)
pub const AO_LEVELS: [f32; 4] = [0.4, 0.6, 0.8, 1.0];

/// Classic voxel ambient occlusion for one face corner.
/// `side1`,`side2`: opaque cells to the two sides; `corner`: opaque diagonal. Returns `AO_LEVELS[level]`.
pub fn ambient_occlusion(side1: bool, side2: bool, corner: bool) -> f32 {
    let level = if side1 && side2 {
        0 // corner fully enclosed
    } else {
        3 - (side1 as u32 + side2 as u32 + corner as u32)
    };
    AO_LEVELS[level as usize]
}

/// Directional sunlight factor for a unit `normal`. `sun_dir` points *toward* the sun.
/// `ambient` in `[0,1]`, `sun_intensity` scales the diffuse term. Result `>= ambient`.
pub fn sunlight(normal: Vec3, sun_dir: Vec3, ambient: f32, sun_intensity: f32) -> f32 {
    let sun_dir = sun_dir.normalize_or_zero();
    let diffuse = normal.dot(sun_dir).max(0.0);
    ambient + sun_intensity * diffuse
}

/// Fog blend `[0,1]`: 0 near, 1 at/after `far`. `distance` in blocks.
pub fn fog_factor(distance: f32, near: f32, far: f32) -> f32 {
    if far <= near {
        return 1.0;
    }
    let t = ((distance - near) / (far - near)).clamp(0.0, 1.0);
    smoothstep(t)
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Sun direction for `time_of_day` in `[0,1]`. `0`=midnight, `0.5`=noon. Points toward sun.
/// Sun arcs over +X... horizon; at night returns a downward dir (sun set) — caller can dim.
pub fn sun_direction(time_of_day: f32) -> Vec3 {
    let angle = time_of_day * std::f32::consts::TAU; // 0 at midnight
    // sun on a circle; noon (t=0.5 -> angle=PI) highest: elevation=-cos(angle)
    let elevation = -(angle).cos(); // t=0.5 -> 1 top; t=0 -> -1 bottom
    let azimuth = angle;
    Vec3::new(0.0, elevation, azimuth.sin()).normalize_or_zero()
}

/// Is it "daytime"? sun above horizon.
pub fn is_day(time_of_day: f32) -> bool {
    sun_direction(time_of_day).y > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ao_open_corner_full_brightness() {
        assert_eq!(ambient_occlusion(false, false, false), 1.0);
        assert_eq!(ambient_occlusion(false, false, true), AO_LEVELS[2]);
        assert_eq!(ambient_occlusion(true, false, false), AO_LEVELS[2]);
    }

    #[test]
    fn ao_two_sides_fully_occluded() {
        // side1 && side2 -> level 0 regardless of corner
        assert_eq!(ambient_occlusion(true, true, false), AO_LEVELS[0]);
        assert_eq!(ambient_occlusion(true, true, true), AO_LEVELS[0]);
    }

    #[test]
    fn ao_monotonic() {
        let a = ambient_occlusion(false, false, false);
        let b = ambient_occlusion(true, false, false);
        let c = ambient_occlusion(true, true, false);
        assert!(a > b && b > c);
    }

    #[test]
    fn sunlight_top_face_full() {
        let s = sunlight(Vec3::Y, Vec3::Y, 0.3, 0.7);
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sunlight_backface_ambient_only() {
        let s = sunlight(Vec3::NEG_Y, Vec3::Y, 0.3, 0.7);
        assert!((s - 0.3).abs() < 1e-5);
    }

    #[test]
    fn sunlight_never_below_ambient() {
        let s = sunlight(Vec3::X, Vec3::NEG_X, 0.25, 1.0);
        assert!(s >= 0.25);
    }

    #[test]
    fn fog_endpoints() {
        assert_eq!(fog_factor(0.0, 10.0, 50.0), 0.0);
        assert_eq!(fog_factor(10.0, 10.0, 50.0), 0.0);
        assert_eq!(fog_factor(50.0, 10.0, 50.0), 1.0);
        assert_eq!(fog_factor(999.0, 10.0, 50.0), 1.0);
        let mid = fog_factor(30.0, 10.0, 50.0);
        assert!((mid - 0.5).abs() < 1e-5, "mid {mid}");
    }

    #[test]
    fn sun_noon_is_up() {
        let d = sun_direction(0.5);
        assert!(d.y > 0.9, "noon sun up, {d:?}");
        assert!(is_day(0.5));
    }

    #[test]
    fn sun_midnight_is_down() {
        let d = sun_direction(0.0);
        assert!(d.y < -0.9, "midnight sun down, {d:?}");
        assert!(!is_day(0.0));
    }

    #[test]
    fn sun_direction_is_unit() {
        for i in 0..=10 {
            let t = i as f32 / 10.0;
            assert!((sun_direction(t).length() - 1.0).abs() < 1e-4);
        }
    }
}
