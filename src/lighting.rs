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

/// Smooth daylight factor `[0,1]` from the sun's elevation. `0` = deep night, `1` = full day.
/// Twilight ramps over a narrow band around the horizon.
pub fn daylight(time_of_day: f32) -> f32 {
    let elevation = sun_direction(time_of_day).y;
    smoothstep_range(-0.18, 0.18, elevation)
}

/// How "sunset/sunrise" it is: `1` when the sun crosses the horizon, `0` high in the sky or
/// deep at night. Used to tint the sky and sunlight warm.
pub fn sunset_amount(time_of_day: f32) -> f32 {
    let elevation = sun_direction(time_of_day).y.abs();
    let t = (elevation / 0.35).clamp(0.0, 1.0);
    (1.0 - t) * (1.0 - t)
}

/// Day and night sky palettes, plus a warm band at sunrise/sunset.
const DAY_ZENITH: [f32; 3] = [0.13, 0.35, 0.79];
const DAY_HORIZON: [f32; 3] = [0.48, 0.68, 0.93];
const NIGHT_ZENITH: [f32; 3] = [0.010, 0.014, 0.055];
const NIGHT_HORIZON: [f32; 3] = [0.030, 0.050, 0.120];
const SUNSET_ZENITH: [f32; 3] = [0.22, 0.22, 0.50];
const SUNSET_HORIZON: [f32; 3] = [1.00, 0.42, 0.18];

/// `(zenith, horizon)` colors for the sky at `time_of_day`, in linear RGB.
pub fn sky_colors(time_of_day: f32) -> ([f32; 3], [f32; 3]) {
    let day = daylight(time_of_day);
    let sunset = sunset_amount(time_of_day);
    let zenith = lerp3(
        lerp3(NIGHT_ZENITH, DAY_ZENITH, day),
        SUNSET_ZENITH,
        sunset * 0.55,
    );
    let horizon = lerp3(
        lerp3(NIGHT_HORIZON, DAY_HORIZON, day),
        SUNSET_HORIZON,
        sunset * 0.85,
    );
    (zenith, horizon)
}

/// Color of direct sunlight (also used as the moon's tint at night).
pub fn sun_color(time_of_day: f32) -> [f32; 3] {
    let day = daylight(time_of_day);
    let sunset = sunset_amount(time_of_day);
    lerp3(
        lerp3([0.35, 0.45, 0.80], [1.00, 0.96, 0.86], day),
        [1.00, 0.55, 0.25],
        sunset * 0.8,
    )
}

/// Strength of the direct sun term.
pub fn sun_intensity(time_of_day: f32) -> f32 {
    lerp(0.05, 0.85, daylight(time_of_day))
}

/// Ambient light term (never fully black, so caves/night remain readable).
pub fn ambient_light(time_of_day: f32) -> f32 {
    lerp(0.13, 0.42, daylight(time_of_day))
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

fn smoothstep_range(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    smoothstep(((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0))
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

    #[test]
    fn daylight_is_smooth_and_bounded() {
        assert!((daylight(0.5) - 1.0).abs() < 1e-5, "noon full day");
        assert!(daylight(0.0).abs() < 1e-5, "midnight full night");
        // Sunrise/sunset sit halfway between.
        let dawn = daylight(0.25);
        assert!((dawn - 0.5).abs() < 1e-4, "horizon daylight {dawn}");
        // Monotonic while the sun climbs.
        let mut prev = daylight(0.0);
        for i in 1..=5 {
            let d = daylight(i as f32 / 10.0);
            assert!(d >= prev, "daylight should not fall during ascent");
            prev = d;
        }
    }

    #[test]
    fn sunset_peaks_at_horizon() {
        assert!(sunset_amount(0.25) > 0.9);
        assert!(sunset_amount(0.75) > 0.9);
        assert!(sunset_amount(0.5) < 1e-5, "noon is not sunset");
        assert!(sunset_amount(0.0) < 1e-5, "midnight is not sunset");
    }

    #[test]
    fn sky_palette_differs_day_night_sunset() {
        let (day_z, day_h) = sky_colors(0.5);
        let (night_z, night_h) = sky_colors(0.0);
        let (dusk_z, dusk_h) = sky_colors(0.25);
        // Day is bright blue, night is very dark.
        assert!(day_h[2] > 0.9 && day_z[2] > 0.7);
        assert!(night_z.iter().all(|&c| c < 0.1));
        assert!(night_h.iter().all(|&c| c < 0.2));
        // Sunset horizon is warm (red dominates blue).
        assert!(dusk_h[0] > dusk_h[2] * 1.5, "dusk horizon {dusk_h:?}");
        assert_ne!(dusk_z, night_z);
        // Sanity: all channels in range.
        for c in [day_z, day_h, night_z, night_h, dusk_z, dusk_h] {
            assert!(c.iter().all(|&v| (0.0..=1.0).contains(&v)), "{c:?}");
        }
    }

    #[test]
    fn sunlight_warm_at_dusk_and_dim_at_night() {
        assert!(sun_intensity(0.5) > sun_intensity(0.0));
        assert!(ambient_light(0.5) > ambient_light(0.0));
        let dusk = sun_color(0.25);
        assert!(dusk[0] > dusk[2], "dusk sun should be warm: {dusk:?}");
    }
}
