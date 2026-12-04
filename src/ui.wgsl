// Minimal screen-space UI. No texture, no camera. Vertices are NDC [-1,1] + RGB color.

struct UiVertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec3<f32>,
};

struct UiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_ui(in: UiVertexIn) -> UiOut {
    var out: UiOut;
    out.clip = vec4<f32>(in.pos, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_ui(in: UiOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
