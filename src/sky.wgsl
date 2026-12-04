// Fullscreen-triangle sky gradient. No vertex buffer. Rendered first.

struct Light {
    sun_dir: vec3<f32>,
    sun_intensity: f32,
    sun_color: vec3<f32>,
    ambient: f32,
    fog_color: vec3<f32>,
    fog_near: f32,
    fog_far: f32,
    screen_height: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> light: Light;

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 1.0, 1.0);
}

@fragment
fn fs_sky(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // `pos.y` is framebuffer pixels (top=0). Map to gradient `t`: top=1 (zenith), bottom=0 (horizon).
    // We don't know height here; approximate gradient over screen via pos.y normalized is not possible
    // without a uniform, so use a soft vertical fade baked to a large constant. Horizon color = fog.
    let zenith = light.fog_color * 0.55 + vec3<f32>(0.10, 0.20, 0.45);
    let horizon = light.fog_color;
    // `pos.y` 0 at top; bigger = lower on screen. Fade horizon at bottom.
    let h = max(light.screen_height, 1.0);
    let t = clamp(1.0 - pos.y / h, 0.0, 1.0);
    return vec4<f32>(mix(horizon, zenith, smoothstep(0.0, 1.0, t)), 1.0);
}

