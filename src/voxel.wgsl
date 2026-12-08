// Voxel pipeline: camera + light uniforms; procedural atlas; per-vertex UV/shade/normal/AO;
// directional sunlight + moon fill; subtle per-block tint; distance fog to the sky horizon.

struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad0: f32,
};

struct Light {
    sun_dir: vec3<f32>,          // toward the sun
    sun_intensity: f32,
    sun_color: vec3<f32>,
    ambient: f32,
    fog_color: vec3<f32>,        // horizon color (matches the sky)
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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> light: Light;

@group(1) @binding(0) var atlas_tex: texture_2d<f32>;
@group(1) @binding(1) var atlas_samp: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) shade: f32,
    @location(3) normal: vec3<f32>,
    @location(4) ao: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
    @location(2) normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.uv = in.uv;
    out.shade = in.shade;
    out.normal = in.normal;
    out.ao = in.ao;
    out.world_pos = in.position;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, atlas_samp, in.uv);

    // directional sunlight + a little moonlight so night tops aren't pitch black
    let n = normalize(in.normal);
    let sun_dir = normalize(light.sun_dir);
    let diffuse = max(dot(n, sun_dir), 0.0);
    let moon = max(dot(n, -sun_dir), 0.0);
    let night = 1.0 - light.daylight;
    let lit = light.ambient + light.sun_intensity * diffuse + 0.14 * night * moon;
    let sun = light.sun_color * lit;

    // subtle per-block brightness variation breaks up repeated textures
    let cell = floor(in.world_pos - n * 0.5);
    let tint = 0.94 + 0.12 * hash31(cell);

    var color = tex.rgb * in.shade * in.ao * sun * tint;

    // distance fog -> sky horizon color
    let dist = length(in.world_pos - camera.camera_pos);
    let fog = smoothstep(light.fog_near, light.fog_far, dist);
    color = mix(color, light.fog_color, fog);

    return vec4<f32>(color, tex.a);
}
