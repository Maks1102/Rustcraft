// Procedural sky: a view-ray gradient with sun/moon discs, sun glow, stars and drifting
// blocky-ish clouds. Drawn as a fullscreen triangle before the world, no depth writes.

struct Light {
    sun_dir: vec3<f32>,          // toward the sun
    sun_intensity: f32,
    sun_color: vec3<f32>,
    ambient: f32,
    fog_color: vec3<f32>,        // horizon color
    fog_near: f32,
    fog_far: f32,
    screen_width: f32,
    screen_height: f32,
    time: f32,
    zenith_color: vec3<f32>,
    daylight: f32,
    sunset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> light: Light;

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(p[i], 1.0, 1.0);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        sum += value_noise(q) * amp;
        q *= 2.03;
        amp *= 0.5;
    }
    return sum;
}

/// Sparse round stars on a direction-space grid, twinkling over time.
fn star_field(dir: vec3<f32>) -> f32 {
    let p = dir * 140.0;
    let cell = floor(p);
    let f = fract(p) - 0.5;
    let h = hash31(cell);
    let seed = step(0.986, h);
    let shape = 1.0 - smoothstep(0.02, 0.17, length(f));
    let twinkle = 0.65 + 0.35 * sin(light.time * 2.0 + h * 80.0);
    return seed * shape * twinkle;
}

@fragment
fn fs_sky(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // Reconstruct the view ray from the inverse view-projection.
    let ndc = vec2<f32>(
        pos.x / max(light.screen_width, 1.0) * 2.0 - 1.0,
        1.0 - pos.y / max(light.screen_height, 1.0) * 2.0,
    );
    let far = light.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - light.camera_pos);
    let sun_dir = normalize(light.sun_dir);

    // --- base gradient: horizon -> zenith, darker below the horizon ---
    let up = clamp(dir.y, 0.0, 1.0);
    let t = pow(up, 0.45);
    var col = mix(light.fog_color, light.zenith_color, smoothstep(0.0, 1.0, t));
    let below = clamp(-dir.y * 2.0, 0.0, 1.0);
    col = mix(col, col * 0.45, below);

    // --- sun glow + disc ---
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_vis = smoothstep(-0.06, 0.04, sun_dir.y);
    let glow = pow(sun_dot, 8.0) * 0.14 + pow(sun_dot, 128.0) * 0.55;
    col += light.sun_color * glow * sun_vis;
    let sun_disc = smoothstep(0.99955, 0.99975, sun_dot) * sun_vis;
    col = mix(col, vec3<f32>(1.0, 0.98, 0.90), sun_disc);

    // --- moon opposite the sun, visible when the sun is down ---
    let moon_dir = -sun_dir;
    let moon_dot = max(dot(dir, moon_dir), 0.0);
    let moon_vis = smoothstep(-0.06, 0.06, moon_dir.y);
    let moon_disc = smoothstep(0.99975, 0.99988, moon_dot) * moon_vis;
    col = mix(col, vec3<f32>(0.82, 0.88, 1.0), moon_disc);

    // --- stars (fade in at night, dim near the horizon) ---
    let night = 1.0 - light.daylight;
    let stars = star_field(dir) * night * smoothstep(-0.05, 0.15, dir.y);
    col += vec3<f32>(0.85, 0.90, 1.0) * stars * 1.4;

    // --- drifting cloud layer ---
    let cloud_y = 120.0;
    if (dir.y > 0.012 && light.camera_pos.y < cloud_y) {
        // Clamp the plane distance: near the horizon the ray travels enormous distances and
        // the noise aliases into stair-steps. Fading out at grazing angles hides the seam.
        let t_plane = min((cloud_y - light.camera_pos.y) / dir.y, 700.0);
        let p = (light.camera_pos.xz + dir.xz * t_plane) * 0.012;
        let drift = vec2<f32>(light.time * 0.020, light.time * 0.006);
        let n = fbm(p + drift);
        let cover = smoothstep(0.54, 0.70, n);
        let fade = smoothstep(0.07, 0.20, dir.y);
        let sun_lit = 0.12 + 0.88 * light.daylight;
        let cloud_col = mix(
            vec3<f32>(0.10, 0.12, 0.18),
            vec3<f32>(1.0, 0.99, 0.96),
            sun_lit,
        );
        let tinted = mix(cloud_col, vec3<f32>(1.0, 0.72, 0.55), light.sunset * 0.35);
        let cloud_alpha = cover * fade * (0.55 + 0.35 * light.daylight);
        col = mix(col, tinted, cloud_alpha);
    }

    return vec4<f32>(col, 1.0);
}
