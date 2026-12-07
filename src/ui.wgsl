// Screen-space UI. Vertices are NDC [-1,1] + RGB, atlas UV + a texture flag + alpha.
// Solid rects/text use `tex = 0`; block icons sample the procedural atlas with `tex = 1`.

struct UiVertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tex: f32,
    @location(4) alpha: f32,
};

struct UiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tex: f32,
    @location(3) alpha: f32,
};

@group(0) @binding(0) var atlas_tex: texture_2d<f32>;
@group(0) @binding(1) var atlas_samp: sampler;

@vertex
fn vs_ui(in: UiVertexIn) -> UiOut {
    var out: UiOut;
    out.clip = vec4<f32>(in.pos, 0.0, 1.0);
    out.color = in.color;
    out.uv = in.uv;
    out.tex = in.tex;
    out.alpha = in.alpha;
    return out;
}

@fragment
fn fs_ui(in: UiOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(atlas_tex, atlas_samp, in.uv);
    let rgb = mix(in.color, in.color * sampled.rgb, in.tex);
    let alpha = mix(in.alpha, in.alpha * sampled.a, in.tex);
    return vec4<f32>(rgb, alpha);
}
