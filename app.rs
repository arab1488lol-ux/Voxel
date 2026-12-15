// Rust 2021, winit 0.30 + wgpu 30: window, surface, input and the frame loop. Shared by desktop and Android.
// Android destroys the window when the app goes to the background: `suspended` drops every GPU object,
// `resumed` builds them again; the world and the player (CPU side) survive and meshes get re-uploaded.
use crate::math::Camera;
use crate::player::{Input, Player, Stepper};
use crate::render::Renderer;
use crate::ui::{self, Button, Layout, UiRenderer, UiState};
use crate::world::{default_workers, World, WorldConfig};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// How far the camera sees, in chunks. Fog hides the edge of the loaded area.
pub const VIEW_RADIUS_CHUNKS: i32 = 6;
const LOOK_SENSITIVITY: f32 = 0.005;
const UPLOADS_PER_FRAME: usize = 12;
/// Column where the player appears once its chunks are loaded.
const SPAWN_COLUMN: (i32, i32) = (8, 8);

fn fatal(msg: &str) {
    log::error!("{msg}");
    eprintln!("voxel: {msg}");
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    ui: UiRenderer,
}

impl Gfx {
    async fn new(window: Arc<Window>) -> Result<Gfx, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone()).map_err(|e| format!("create_surface: {e}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_adapter: {e}"))?;
        log::info!("adapter: {:?}", adapter.get_info());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("voxel device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface reports no formats")?;
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        let renderer = Renderer::new(&device, format, (config.width, config.height));
        let ui = UiRenderer::new(&device, format);
        Ok(Gfx { window, surface, device, queue, config, renderer, ui })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, (width, height));
    }

    fn layout(&self) -> Layout {
        Layout::new(self.config.width, self.config.height)
    }
}

#[derive(Clone, Copy, Debug)]
enum Role {
    /// Steering; `origin` is where the finger first touched.
    Stick { origin: [f32; 2] },
    Look,
    Button(Button),
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    id: u64,
    role: Role,
    pos: [f32; 2],
}

pub struct App {
    gfx: Option<Gfx>,
    world: World,
    player: Option<Player>,
    stepper: Stepper,
    touches: Vec<Touch>,
    fly_edge: bool,
    mouse_down: bool,
    mouse_last: [f32; 2],
    last_frame: Instant,
    fps_timer: Instant,
    fps_frames: u32,
}

impl App {
    pub fn new() -> App {
        let world = World::new(WorldConfig {
            seed: 1234,
            mesh_radius: VIEW_RADIUS_CHUNKS,
            y_min: 0,
            y_max: 3,
            workers: default_workers(),
            max_gen_in_flight: 16,
            max_mesh_in_flight: 32,
        });
        App {
            gfx: None,
            world,
            player: None,
            stepper: Stepper::new(),
            touches: Vec::new(),
            fly_edge: false,
            mouse_down: false,
            mouse_last: [0.0, 0.0],
            last_frame: Instant::now(),
            fps_timer: Instant::now(),
            fps_frames: 0,
        }
    }

    fn touch_down(&mut self, id: u64, pos: [f32; 2]) {
        let Some(gfx) = self.gfx.as_ref() else { return };
        let layout = gfx.layout();
        let flying = self.player.map_or(false, |p| p.flying);
        let role = if let Some(b) = layout.hit_button(pos, flying) {
            if b == Button::Fly {
                self.fly_edge = true;
            }
            Role::Button(b)
        } else if layout.is_move_zone(pos) && !self.touches.iter().any(|t| matches!(t.role, Role::Stick { .. })) {
            Role::Stick { origin: pos }
        } else {
            Role::Look
        };
        self.touches.retain(|t| t.id != id);
        self.touches.push(Touch { id, role, pos });
    }

    fn touch_move(&mut self, id: u64, pos: [f32; 2]) {
        let Some(t) = self.touches.iter_mut().find(|t| t.id == id) else { return };
        let delta = [pos[0] - t.pos[0], pos[1] - t.pos[1]];
        t.pos = pos;
        if matches!(t.role, Role::Look) {
            self.look_by_pixels(delta);
        }
    }

    fn touch_up(&mut self, id: u64) {
        self.touches.retain(|t| t.id != id);
    }

    fn look_by_pixels(&mut self, delta: [f32; 2]) {
        if let Some(p) = self.player.as_mut() {
            p.look_by(delta[0] * LOOK_SENSITIVITY, -delta[1] * LOOK_SENSITIVITY);
        }
    }

    fn button_down(&self, b: Button) -> bool {
        self.touches.iter().any(|t| matches!(t.role, Role::Button(x) if x == b))
    }

    fn ui_state(&self) -> UiState {
        let stick = self.touches.iter().find_map(|t| match t.role {
            Role::Stick { origin } => Some((origin, t.pos)),
            _ => None,
        });
        UiState {
            stick,
            jump_down: self.button_down(Button::Jump),
            fly_down: self.button_down(Button::Fly),
            descend_down: self.button_down(Button::Down),
            flying: self.player.map_or(false, |p| p.flying),
        }
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;

        // stream the world around the player (or around the spawn column until the player exists)
        let (px, pz) = self.player.map_or((SPAWN_COLUMN.0 as f32, SPAWN_COLUMN.1 as f32), |p| (p.pos[0], p.pos[2]));
        self.world.update((px / 16.0).floor() as i32, (pz / 16.0).floor() as i32);

        if self.player.is_none() {
            if let Some(h) = self.world.surface_height(SPAWN_COLUMN.0, SPAWN_COLUMN.1) {
                let mut p = Player::new([SPAWN_COLUMN.0 as f32 + 0.5, h as f32 + 1.0, SPAWN_COLUMN.1 as f32 + 0.5]);
                p.yaw = 0.6;
                p.pitch = -0.2;
                self.player = Some(p);
                self.last_frame = Instant::now();
            }
        }

        let ui_state = self.ui_state();
        let Some(gfx) = self.gfx.as_mut() else { return };
        let layout = gfx.layout();

        if let Some(player) = self.player.as_mut() {
            let [right, forward] = ui_state.stick.map_or([0.0, 0.0], |(o, p)| layout.stick_vector(o, p));
            let mut input = Input {
                move_right: right,
                move_forward: forward,
                jump: ui_state.jump_down,
                descend: ui_state.descend_down,
                toggle_fly: std::mem::take(&mut self.fly_edge),
            };
            for _ in 0..self.stepper.advance(dt) {
                player.step(&self.world, &input);
                input.toggle_fly = false; // one-shot
            }
        }

        gfx.renderer.sync_meshes(&gfx.device, &self.world, UPLOADS_PER_FRAME);

        let frame = match gfx.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gfx.surface.configure(&gfx.device, &gfx.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let camera = match self.player {
            Some(p) => Camera { pos: p.eye(), yaw: p.yaw, pitch: p.pitch, fov_y: 1.15, near: 0.1, far: 400.0 },
            None => Camera { pos: [8.0, 40.0, 8.0], yaw: 0.6, pitch: -0.2, fov_y: 1.15, near: 0.1, far: 400.0 },
        };
        let view_distance = (VIEW_RADIUS_CHUNKS as f32) * 16.0;
        gfx.renderer.render(&gfx.device, &gfx.queue, &view, &camera, view_distance);
        let hud = ui::build(&layout, &ui_state);
        gfx.ui.render(&gfx.device, &gfx.queue, &view, (gfx.config.width, gfx.config.height), &hud);
        gfx.window.pre_present_notify();
        gfx.queue.present(frame);

        self.fps_frames += 1;
        if self.fps_timer.elapsed().as_secs_f32() >= 2.0 {
            let s = gfx.renderer.stats;
            log::info!(
                "fps {:.0}, chunks drawn {}/{}, triangles {}, loaded {}",
                self.fps_frames as f32 / self.fps_timer.elapsed().as_secs_f32(),
                s.chunks_drawn,
                s.chunks_total,
                s.triangles_drawn,
                self.world.stats().loaded
            );
            self.fps_timer = Instant::now();
            self.fps_frames = 0;
        }
    }
}

impl Default for App {
    fn default() -> Self {
        App::new()
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let window = match event_loop.create_window(Window::default_attributes().with_title("Voxel")) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                fatal(&format!("create_window: {e}"));
                event_loop.exit();
                return;
            }
        };
        match pollster::block_on(Gfx::new(window)) {
            Ok(gfx) => {
                gfx.window.request_redraw();
                self.gfx = Some(gfx);
                self.touches.clear();
                self.last_frame = Instant::now();
            }
            Err(e) => {
                fatal(&e);
                event_loop.exit();
            }
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.gfx = None;
        self.touches.clear();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let to_point = |p: PhysicalPosition<f64>| [p.x as f32, p.y as f32];
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                self.frame();
                if let Some(gfx) = &self.gfx {
                    gfx.window.request_redraw();
                }
            }
            WindowEvent::Touch(t) => match t.phase {
                TouchPhase::Started => self.touch_down(t.id, to_point(t.location)),
                TouchPhase::Moved => self.touch_move(t.id, to_point(t.location)),
                TouchPhase::Ended | TouchPhase::Cancelled => self.touch_up(t.id),
            },
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.mouse_down = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = to_point(position);
                if self.mouse_down {
                    self.look_by_pixels([p[0] - self.mouse_last[0], p[1] - self.mouse_last[1]]);
                }
                self.mouse_last = p;
            }
            _ => {}
        }
    }
}

pub fn run(event_loop: EventLoop<()>) {
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    if let Err(e) = event_loop.run_app(&mut app) {
        fatal(&format!("event loop: {e}"));
    }
}
