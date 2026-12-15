// Rust 2021, wgpu 30: touch HUD. Layout, hit testing and shape building are pure functions (unit tested);
// `UiRenderer` only uploads the triangles and draws them over the finished world frame.
use bytemuck::{Pod, Zeroable};

/// Coordinates are physical pixels, origin top-left, y down.
pub type Point = [f32; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Jump,
    Fly,
    /// Only shown and active while flying.
    Down,
}

const STICK_DEAD_ZONE: f32 = 0.1;
const MOVE_ZONE_FRACTION: f32 = 0.45;
const HIT_SLACK: f32 = 1.25;
const CIRCLE_SEGMENTS: usize = 28;

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub width: f32,
    pub height: f32,
    unit: f32,
}

impl Layout {
    pub fn new(width: u32, height: u32) -> Layout {
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        Layout { width: w, height: h, unit: w.min(h) }
    }

    pub fn stick_radius(&self) -> f32 {
        self.unit * 0.16
    }

    pub fn knob_radius(&self) -> f32 {
        self.unit * 0.07
    }

    pub fn button_radius(&self) -> f32 {
        self.unit * 0.085
    }

    /// Where the stick base is drawn while nobody touches it.
    pub fn stick_home(&self) -> Point {
        [self.unit * 0.30, self.height - self.unit * 0.30]
    }

    pub fn button_center(&self, button: Button) -> Point {
        let r = self.button_radius();
        let margin = self.unit * 0.06;
        let jump = [self.width - margin - r, self.height - margin - r];
        match button {
            Button::Jump => jump,
            Button::Fly => [jump[0], jump[1] - 2.8 * r],
            Button::Down => [jump[0] - 2.8 * r, jump[1]],
        }
    }

    pub fn hit_button(&self, p: Point, flying: bool) -> Option<Button> {
        let r = self.button_radius() * HIT_SLACK;
        [Button::Jump, Button::Fly, Button::Down]
            .into_iter()
            .filter(|&b| b != Button::Down || flying)
            .find(|&b| {
                let c = self.button_center(b);
                (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) <= r * r
            })
    }

    /// Touches that start on the left part of the screen steer; the rest look around.
    pub fn is_move_zone(&self, p: Point) -> bool {
        p[0] < self.width * MOVE_ZONE_FRACTION
    }

    /// Stick deflection as (right, forward), each -1..1, length at most 1.
    pub fn stick_vector(&self, origin: Point, p: Point) -> [f32; 2] {
        let r = self.stick_radius();
        let (dx, dy) = ((p[0] - origin[0]) / r, (p[1] - origin[1]) / r);
        let len = (dx * dx + dy * dy).sqrt();
        if !len.is_finite() || len < STICK_DEAD_ZONE {
            return [0.0, 0.0];
        }
        let k = if len > 1.0 { 1.0 / len } else { 1.0 };
        [dx * k, -dy * k]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UiState {
    /// (origin, current position) of the touch that steers.
    pub stick: Option<(Point, Point)>,
    pub jump_down: bool,
    pub fly_down: bool,
    pub descend_down: bool,
    pub flying: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    /// sRGB-looking color with straight alpha; the shader converts it for sRGB targets.
    pub color: [f32; 4],
}

struct Shapes {
    verts: Vec<UiVertex>,
}

impl Shapes {
    fn tri(&mut self, a: Point, b: Point, c: Point, color: [f32; 4]) {
        for p in [a, b, c] {
            self.verts.push(UiVertex { pos: p, color });
        }
    }

    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        self.tri([x, y], [x + w, y], [x + w, y + h], color);
        self.tri([x, y], [x + w, y + h], [x, y + h], color);
    }

    fn point_on(c: Point, r: f32, i: usize) -> Point {
        let a = i as f32 / CIRCLE_SEGMENTS as f32 * std::f32::consts::TAU;
        [c[0] + r * a.cos(), c[1] + r * a.sin()]
    }

    fn circle(&mut self, c: Point, r: f32, color: [f32; 4]) {
        for i in 0..CIRCLE_SEGMENTS {
            self.tri(c, Self::point_on(c, r, i), Self::point_on(c, r, i + 1), color);
        }
    }

    fn ring(&mut self, c: Point, outer: f32, inner: f32, color: [f32; 4]) {
        for i in 0..CIRCLE_SEGMENTS {
            let (a0, a1) = (Self::point_on(c, outer, i), Self::point_on(c, outer, i + 1));
            let (b0, b1) = (Self::point_on(c, inner, i), Self::point_on(c, inner, i + 1));
            self.tri(a0, a1, b1, color);
            self.tri(a0, b1, b0, color);
        }
    }
}

/// Everything the HUD draws this frame, as a triangle list.
pub fn build(layout: &Layout, state: &UiState) -> Vec<UiVertex> {
    let mut s = Shapes { verts: Vec::with_capacity(1024) };
    let white = |a: f32| [1.0, 1.0, 1.0, a];

    // crosshair
    let (cx, cy) = (layout.width * 0.5, layout.height * 0.5);
    let arm = layout.unit * 0.025;
    let thick = (layout.unit * 0.004).max(2.0);
    s.rect(cx - arm, cy - thick * 0.5, 2.0 * arm, thick, white(0.8));
    s.rect(cx - thick * 0.5, cy - arm, thick, 2.0 * arm, white(0.8));

    // stick: base follows the touch origin, the knob follows the finger
    let (base, knob) = match state.stick {
        Some((origin, pos)) => {
            let r = layout.stick_radius();
            let (dx, dy) = (pos[0] - origin[0], pos[1] - origin[1]);
            let len = (dx * dx + dy * dy).sqrt();
            let travel = r - layout.knob_radius();
            let k = if len > r { travel / len } else { travel / r };
            (origin, [origin[0] + dx * k, origin[1] + dy * k])
        }
        None => (layout.stick_home(), layout.stick_home()),
    };
    s.circle(base, layout.stick_radius(), white(0.12));
    s.ring(base, layout.stick_radius(), layout.stick_radius() * 0.94, white(0.35));
    s.circle(knob, layout.knob_radius(), white(if state.stick.is_some() { 0.55 } else { 0.3 }));

    // buttons
    let r = layout.button_radius();
    let button = |b: Button, pressed: bool, lit: bool, s: &mut Shapes| {
        let c = layout.button_center(b);
        let alpha = if pressed { 0.5 } else if lit { 0.38 } else { 0.22 };
        s.circle(c, r, white(alpha));
        s.ring(c, r, r * 0.92, white(0.45));
        let icon = white(0.9);
        match b {
            Button::Jump => s.tri([c[0], c[1] - 0.45 * r], [c[0] - 0.42 * r, c[1] + 0.3 * r], [c[0] + 0.42 * r, c[1] + 0.3 * r], icon),
            Button::Down => s.tri([c[0], c[1] + 0.45 * r], [c[0] + 0.42 * r, c[1] - 0.3 * r], [c[0] - 0.42 * r, c[1] - 0.3 * r], icon),
            Button::Fly => {
                s.tri([c[0], c[1] - 0.5 * r], [c[0] - 0.36 * r, c[1]], [c[0] + 0.36 * r, c[1]], icon);
                s.tri([c[0], c[1] + 0.5 * r], [c[0] + 0.36 * r, c[1]], [c[0] - 0.36 * r, c[1]], icon);
            }
        }
    };
    button(Button::Jump, state.jump_down, false, &mut s);
    button(Button::Fly, state.fly_down, state.flying, &mut s);
    if state.flying {
        button(Button::Down, state.descend_down, false, &mut s);
    }
    s.verts
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScreenUniform {
    size: [f32; 2],
    srgb: f32,
    pad: f32,
}

const MAX_VERTICES: usize = 16384;

pub struct UiRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertices: wgpu::Buffer,
    srgb: bool,
}

impl UiRenderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> UiRenderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ui.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui screen"),
            size: std::mem::size_of::<ScreenUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui bind group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 8, shader_location: 1 },
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let vertices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui vertices"),
            size: (MAX_VERTICES * std::mem::size_of::<UiVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        UiRenderer { pipeline, uniform, bind_group, vertices, srgb: format.is_srgb() }
    }

    /// Draws `verts` on top of what `target` already holds.
    pub fn render(&self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, size: (u32, u32), verts: &[UiVertex]) {
        let count = verts.len().min(MAX_VERTICES);
        if count == 0 || size.0 == 0 || size.1 == 0 {
            return;
        }
        let screen = ScreenUniform { size: [size.0 as f32, size.1 as f32], srgb: if self.srgb { 1.0 } else { 0.0 }, pad: 0.0 };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&screen));
        queue.write_buffer(&self.vertices, 0, bytemuck::cast_slice(&verts[..count]));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.draw(0..count as u32, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [(u32, u32); 5] = [(2400, 1080), (1080, 2400), (800, 600), (320, 240), (1920, 1080)];

    #[test]
    fn buttons_fit_the_screen_and_do_not_overlap() {
        for (w, h) in SIZES {
            let l = Layout::new(w, h);
            let r = l.button_radius();
            let buttons = [Button::Jump, Button::Fly, Button::Down];
            for b in buttons {
                let c = l.button_center(b);
                assert!(c[0] - r >= 0.0 && c[0] + r <= l.width && c[1] - r >= 0.0 && c[1] + r <= l.height, "{b:?} off screen at {w}x{h}");
            }
            for (i, a) in buttons.iter().enumerate() {
                for b in &buttons[i + 1..] {
                    let (ca, cb) = (l.button_center(*a), l.button_center(*b));
                    let d = ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2)).sqrt();
                    assert!(d > 2.0 * r * HIT_SLACK, "{a:?} and {b:?} overlap at {w}x{h}");
                }
            }
            let home = l.stick_home();
            assert!(home[0] - l.stick_radius() >= 0.0 && home[1] + l.stick_radius() <= l.height);
        }
    }

    #[test]
    fn hit_testing() {
        let l = Layout::new(2400, 1080);
        assert_eq!(l.hit_button(l.button_center(Button::Jump), false), Some(Button::Jump));
        assert_eq!(l.hit_button(l.button_center(Button::Fly), false), Some(Button::Fly));
        assert_eq!(l.hit_button(l.button_center(Button::Down), false), None, "Down is inactive on the ground");
        assert_eq!(l.hit_button(l.button_center(Button::Down), true), Some(Button::Down));
        assert_eq!(l.hit_button([10.0, 10.0], true), None);
        assert!(l.is_move_zone([100.0, 500.0]));
        assert!(!l.is_move_zone([2000.0, 500.0]));
        // the jump button sits in the look zone but a touch on it must be a button, not a look drag
        assert!(!l.is_move_zone(l.button_center(Button::Jump)));
    }

    #[test]
    fn stick_vector_directions_dead_zone_and_clamp() {
        let l = Layout::new(2400, 1080);
        let o = [400.0, 800.0];
        assert_eq!(l.stick_vector(o, [403.0, 802.0]), [0.0, 0.0]);
        let up = l.stick_vector(o, [400.0, 800.0 - l.stick_radius() * 0.5]);
        assert!(up[1] > 0.4 && up[0].abs() < 1e-5, "{up:?}");
        let right = l.stick_vector(o, [400.0 + l.stick_radius() * 0.5, 800.0]);
        assert!(right[0] > 0.4 && right[1].abs() < 1e-5, "{right:?}");
        let far = l.stick_vector(o, [4000.0, -3000.0]);
        assert!((far[0].powi(2) + far[1].powi(2)).sqrt() <= 1.0001);
        assert_eq!(l.stick_vector(o, [f32::NAN, 0.0]), [0.0, 0.0]);
    }

    #[test]
    fn built_geometry_is_valid_and_on_screen() {
        for (w, h) in SIZES {
            let l = Layout::new(w, h);
            for flying in [false, true] {
                let home = l.stick_home();
                let state = UiState { stick: Some((home, [home[0] + 40.0, home[1] - 30.0])), jump_down: true, flying, ..Default::default() };
                let v = build(&l, &state);
                assert!(!v.is_empty() && v.len() % 3 == 0 && v.len() <= MAX_VERTICES);
                for p in &v {
                    assert!(p.pos.iter().chain(p.color.iter()).all(|c| c.is_finite()));
                    assert!(p.pos[0] >= -1.0 && p.pos[0] <= l.width + 1.0 && p.pos[1] >= -1.0 && p.pos[1] <= l.height + 1.0, "off screen at {w}x{h}");
                    assert!(p.color[3] > 0.0 && p.color[3] <= 1.0);
                }
            }
        }
    }

    #[test]
    fn down_button_appears_only_while_flying() {
        let l = Layout::new(2400, 1080);
        let ground = build(&l, &UiState::default());
        let air = build(&l, &UiState { flying: true, ..Default::default() });
        assert!(air.len() > ground.len());
    }

    #[test]
    fn stick_knob_stays_inside_the_base() {
        let l = Layout::new(2400, 1080);
        let origin = [400.0, 800.0];
        let v = build(&l, &UiState { stick: Some((origin, [4000.0, 800.0])), ..Default::default() });
        let base_edge = origin[0] + l.stick_radius();
        let stick_area: Vec<_> = v.iter().filter(|p| p.pos[0] < 900.0 && p.pos[1] > 650.0).collect();
        assert!(!stick_area.is_empty());
        assert!(stick_area.iter().all(|p| p.pos[0] <= base_edge + 1.0), "knob sticks out of the base");
    }
}
