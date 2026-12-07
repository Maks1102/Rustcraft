// Voxel pipeline: camera + light uniforms; procedural atlas; per-vertex UV/shade/normal/AO;
// directional sunlight; distance fog to horizon color.

struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad0: f32,
};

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, atlas_samp, in.uv);

    // directional sunlight + ambient, per-vertex AO, per-face shade
    let sun_dir = normalize(light.sun_dir);
    let diffuse = max(dot(normalize(in.normal), sun_dir), 0.0);
    let sun = light.sun_color * (light.ambient + light.sun_intensity * diffuse);
    var color = tex.rgb * in.shade * in.ao * sun;

    // distance fog -> horizon color
    let dist = length(in.world_pos - camera.camera_pos);
    let fog = smoothstep(light.fog_near, light.fog_far, dist);
    color = mix(color, light.fog_color, fog);

    return vec4<f32>(color, tex.a);
}

