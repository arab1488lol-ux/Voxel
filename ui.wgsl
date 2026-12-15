// 2D overlay: colored triangles in pixel coordinates (origin top-left), alpha blended over the world.
struct Screen {
    size: vec2<f32>,
    srgb: f32,   // 1.0 when the target is sRGB and colors must be converted to linear
    pad: f32,
}

@group(0) @binding(0) var<uniform> screen: Screen;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    let ndc = vec2<f32>(v.pos.x / screen.size.x * 2.0 - 1.0, 1.0 - v.pos.y / screen.size.y * 2.0);
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var rgb = in.color.rgb;
    if screen.srgb > 0.5 {
        rgb = pow(rgb, vec3<f32>(2.2));
    }
    return vec4<f32>(rgb, in.color.a);
}
