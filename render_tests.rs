// Rust 2021: GPU smoke test. Renders the streamed world into an offscreen texture and checks the pixels.
// Needs a Vulkan/GL adapter (a software one such as lavapipe is enough), so it is ignored by default:
//   cargo test --lib -- --ignored --nocapture
// Set VOXEL_DUMP=/path/frame.rgba to also write the raw RGBA8 image.
use crate::math::Camera;
use crate::render::Renderer;
use crate::ui::{self, Layout, UiRenderer, UiState};
use crate::world::{World, WorldConfig};
use std::time::Duration;

const W: u32 = 320;
const H: u32 = 240;

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    println!("adapter: {:?}", adapter.get_info());
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .ok()
}

fn read_pixels(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (W * H * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map readback"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = slice.get_mapped_range().expect("mapped range").to_vec();
    data
}

#[test]
#[ignore]
fn renders_the_world_into_an_image() {
    let Some((device, queue)) = gpu() else {
        println!("no GPU adapter available, skipping");
        return;
    };

    let mut world = World::new(WorldConfig {
        seed: 1234,
        mesh_radius: 3,
        y_min: 0,
        y_max: 3,
        workers: 2,
        max_gen_in_flight: 16,
        max_mesh_in_flight: 16,
    });
    assert!(world.run_until_settled(0, 0, Duration::from_secs(120)));

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, format, (W, H));
    let uploaded = renderer.sync_meshes(&device, &world, usize::MAX);
    assert!(uploaded > 0);
    assert_eq!(renderer.sync_meshes(&device, &world, usize::MAX), 0, "second sync must upload nothing");

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let ground = world.surface_height(8, 8).expect("ground under the camera") as f32;
    let camera = Camera { pos: [8.0, ground + 14.0, 8.0], yaw: 0.6, pitch: -0.35, fov_y: 1.15, near: 0.2, far: 400.0 };
    renderer.render(&device, &queue, &view, &camera, 3.0 * 16.0);
    let layout = Layout::new(W, H);
    let hud = UiRenderer::new(&device, format);
    hud.render(&device, &queue, &view, (W, H), &ui::build(&layout, &UiState { flying: true, jump_down: true, ..Default::default() }));

    let s = renderer.stats;
    println!("chunks drawn {}/{}, triangles {}", s.chunks_drawn, s.chunks_total, s.triangles_drawn);
    assert!(s.chunks_drawn > 0 && s.triangles_drawn > 0);
    assert!(s.chunks_drawn < s.chunks_total, "frustum culling should drop some chunks");

    let px = read_pixels(&device, &queue, &texture);
    if let Ok(path) = std::env::var("VOXEL_DUMP") {
        std::fs::write(path, &px).expect("write dump");
    }
    let sky = renderer.sky_color();
    let to_byte = |c: f64| {
        // sRGB-encode the linear clear color the way the target does
        let v = c.clamp(0.0, 1.0);
        let e = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (e * 255.0).round() as i32
    };
    let sky_px = [to_byte(sky.r), to_byte(sky.g), to_byte(sky.b)];
    let (mut sky_count, mut green_count, mut other) = (0, 0, 0);
    for p in px.chunks(4) {
        let d = (p[0] as i32 - sky_px[0]).abs() + (p[1] as i32 - sky_px[1]).abs() + (p[2] as i32 - sky_px[2]).abs();
        if d <= 6 {
            sky_count += 1;
        } else {
            other += 1;
            if p[1] > p[0] && p[1] > p[2] {
                green_count += 1;
            }
        }
    }
    println!("sky pixels {sky_count}, other {other}, greenish {green_count}");
    assert!(other > (W * H) as usize / 5, "world should cover a good part of the image");
    assert!(green_count > 100, "grass should be visible");
    assert!(sky_count > 0, "some sky should remain");

    // HUD: the crosshair is white-ish at the screen center, the pressed jump button is brighter than the world around it
    let at = |x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        [px[i] as i32, px[i + 1] as i32, px[i + 2] as i32]
    };
    let center = at(W / 2, H / 2);
    assert!(center.iter().all(|&c| c > 200), "crosshair pixel {center:?}");
    let jump = layout.button_center(ui::Button::Jump);
    let icon = at(jump[0] as u32, (jump[1] + layout.button_radius() * 0.1) as u32);
    assert!(icon.iter().all(|&c| c > 190), "jump icon pixel {icon:?}");
    let down = layout.button_center(ui::Button::Down); // only drawn while flying
    let down_icon = at(down[0] as u32, (down[1] - layout.button_radius() * 0.1) as u32);
    assert!(down_icon.iter().all(|&c| c > 190), "down icon pixel {down_icon:?}");
}
