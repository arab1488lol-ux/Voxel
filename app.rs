// Rust 2021, winit 0.30 + wgpu 30: window, surface and the frame loop. Shared by desktop and Android.
// Android destroys the window when the app goes to the background: `suspended` drops every GPU object,
// `resumed` builds them again, and the world (CPU side) keeps streaming meshes that get re-uploaded.
use crate::math::{forward, Camera};
use crate::render::Renderer;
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
const CRUISE_SPEED: f32 = 14.0;
const CRUISE_HEIGHT: f32 = 60.0;
const HEIGHT_ABOVE_GROUND: f32 = 14.0;
const HEIGHT_FOLLOW: f32 = 2.0;
const LOOK_SENSITIVITY: f32 = 0.005;
const UPLOADS_PER_FRAME: usize = 12;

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
        Ok(Gfx { window, surface, device, queue, config, renderer })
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
}

struct Drag {
    id: Option<u64>,
    last: PhysicalPosition<f64>,
}

pub struct App {
    gfx: Option<Gfx>,
    world: World,
    camera: Camera,
    last_frame: Instant,
    drag: Drag,
    mouse_down: bool,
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
            camera: Camera { pos: [8.0, CRUISE_HEIGHT, 8.0], yaw: 0.6, pitch: -0.45, fov_y: 1.15, near: 0.2, far: 400.0 },
            last_frame: Instant::now(),
            drag: Drag { id: None, last: PhysicalPosition::new(0.0, 0.0) },
            mouse_down: false,
            fps_timer: Instant::now(),
            fps_frames: 0,
        }
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        // cruise forward in the horizontal heading; touch or mouse drag only turns the view
        let f = forward(self.camera.yaw, 0.0);
        self.camera.pos[0] += f[0] * CRUISE_SPEED * dt;
        self.camera.pos[2] += f[2] * CRUISE_SPEED * dt;

        let cx = (self.camera.pos[0] / 16.0).floor() as i32;
        let cz = (self.camera.pos[2] / 16.0).floor() as i32;
        self.world.update(cx, cz);

        // glide over the terrain: follow the surface height under the camera while its chunk is loaded
        let ground = self.world.surface_height(self.camera.pos[0].floor() as i32, self.camera.pos[2].floor() as i32);
        if let Some(h) = ground {
            let target = h as f32 + HEIGHT_ABOVE_GROUND;
            self.camera.pos[1] += (target - self.camera.pos[1]) * (dt * HEIGHT_FOLLOW).min(1.0);
        }

        let Some(gfx) = self.gfx.as_mut() else { return };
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
        let view_distance = (VIEW_RADIUS_CHUNKS as f32) * 16.0;
        gfx.renderer.render(&gfx.device, &gfx.queue, &view, &self.camera, view_distance);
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

    fn drag_to(&mut self, pos: PhysicalPosition<f64>) {
        let dx = (pos.x - self.drag.last.x) as f32;
        let dy = (pos.y - self.drag.last.y) as f32;
        self.drag.last = pos;
        self.camera.look_by(dx * LOOK_SENSITIVITY, -dy * LOOK_SENSITIVITY);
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
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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
                TouchPhase::Started => {
                    if self.drag.id.is_none() {
                        self.drag = Drag { id: Some(t.id), last: t.location };
                    }
                }
                TouchPhase::Moved => {
                    if self.drag.id == Some(t.id) {
                        self.drag_to(t.location);
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    if self.drag.id == Some(t.id) {
                        self.drag.id = None;
                    }
                }
            },
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.mouse_down = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_down {
                    self.drag_to(position);
                } else {
                    self.drag.last = position;
                }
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
