// Rust 2021, wgpu 30: draws the streamed world. Owns the pipeline, depth buffer and per-chunk GPU buffers.
// Device, queue and the color target belong to the caller (window surface or an offscreen texture).
use crate::math::{Camera, Frustum};
use crate::mesh::Vertex;
use crate::world::{ChunkPos, World};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const CHUNK_SIZE: f32 = crate::chunk::CS as f32;
const SKY_SRGB: [f32; 3] = [0.53, 0.81, 0.92];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    fog: [f32; 4],
    sky: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkUniform {
    origin: [f32; 4],
}

struct GpuMesh {
    serial: u64,
    /// None for chunks whose mesh is empty (all air or fully hidden).
    buffers: Option<GpuBuffers>,
}

struct GpuBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    bind_group: wgpu::BindGroup,
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub chunks_total: usize,
    pub chunks_drawn: usize,
    pub triangles_drawn: usize,
}

pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    chunk_layout: wgpu::BindGroupLayout,
    depth_view: wgpu::TextureView,
    size: (u32, u32),
    srgb: bool,
    meshes: HashMap<ChunkPos, GpuMesh>,
    pub stats: FrameStats,
}

fn depth_view(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn srgb_to_linear(c: f32) -> f32 {
    c.powf(2.2)
}

impl Renderer {
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, size: (u32, u32)) -> Renderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let uniform_entry = |visibility| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera layout"),
            entries: &[uniform_entry(wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let chunk_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk layout"),
            entries: &[uniform_entry(wgpu::ShaderStages::VERTEX)],
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel pipeline layout"),
            bind_group_layouts: &[Some(&camera_layout), Some(&chunk_layout)],
            immediate_size: 0,
        });

        let vertex_attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8x4, offset: 4, shader_location: 1 },
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attributes,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Renderer {
            pipeline,
            camera_buffer,
            camera_bind_group,
            chunk_layout,
            depth_view: depth_view(device, size),
            size,
            srgb: color_format.is_srgb(),
            meshes: HashMap::new(),
            stats: FrameStats::default(),
        }
    }

    /// Call when the color target changes size. Zero sizes are ignored (minimized window).
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if size.0 == 0 || size.1 == 0 || size == self.size {
            return;
        }
        self.size = size;
        self.depth_view = depth_view(device, size);
    }

    pub fn aspect(&self) -> f32 {
        self.size.0 as f32 / self.size.1.max(1) as f32
    }

    /// Clear color matching the sky the shader fogs toward.
    pub fn sky_color(&self) -> wgpu::Color {
        let c = |v: f32| if self.srgb { srgb_to_linear(v) as f64 } else { v as f64 };
        wgpu::Color { r: c(SKY_SRGB[0]), g: c(SKY_SRGB[1]), b: c(SKY_SRGB[2]), a: 1.0 }
    }

    pub fn gpu_chunk_count(&self) -> usize {
        self.meshes.len()
    }

    /// Uploads new or changed meshes (at most `max_uploads`) and drops meshes of unloaded chunks.
    /// Returns how many meshes were uploaded.
    pub fn sync_meshes(&mut self, device: &wgpu::Device, world: &World, max_uploads: usize) -> usize {
        self.meshes.retain(|&pos, _| world.mesh_serial(pos).is_some());

        let mut uploaded = 0;
        for (pos, serial, mesh) in world.iter_mesh_serials() {
            if self.meshes.get(&pos).map_or(false, |g| g.serial == serial) {
                continue;
            }
            if uploaded >= max_uploads {
                break;
            }
            let buffers = if mesh.indices.is_empty() || mesh.vertices.is_empty() {
                None
            } else {
                let origin = [pos.0 as f32 * CHUNK_SIZE, pos.1 as f32 * CHUNK_SIZE, pos.2 as f32 * CHUNK_SIZE];
                let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk vertices"),
                    contents: bytemuck::cast_slice(&mesh.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk indices"),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk origin"),
                    contents: bytemuck::bytes_of(&ChunkUniform { origin: [origin[0], origin[1], origin[2], 0.0] }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("chunk bind group"),
                    layout: &self.chunk_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
                });
                Some(GpuBuffers {
                    vertices,
                    indices,
                    index_count: mesh.indices.len() as u32,
                    bind_group,
                    min: origin,
                    max: [origin[0] + CHUNK_SIZE, origin[1] + CHUNK_SIZE, origin[2] + CHUNK_SIZE],
                })
            };
            self.meshes.insert(pos, GpuMesh { serial, buffers });
            uploaded += 1;
        }
        uploaded
    }

    /// Draws everything inside the view frustum into `target`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        camera: &Camera,
        view_distance: f32,
    ) {
        let view_proj = camera.view_proj(self.aspect());
        let sky = self.sky_color();
        let sky_lin = if self.srgb { [sky.r as f32, sky.g as f32, sky.b as f32] } else { SKY_SRGB };
        let uniform = CameraUniform {
            view_proj,
            cam_pos: [camera.pos[0], camera.pos[1], camera.pos[2], 0.0],
            fog: [view_distance * 0.6, view_distance * 0.97, 0.0, 0.0],
            sky: [sky_lin[0], sky_lin[1], sky_lin[2], if self.srgb { 1.0 } else { 0.0 }],
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));

        let frustum = Frustum::from_view_proj(&view_proj);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        let mut stats = FrameStats::default();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(sky), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            for gpu in self.meshes.values() {
                stats.chunks_total += 1;
                let Some(b) = &gpu.buffers else { continue };
                if !frustum.intersects_aabb(b.min, b.max) {
                    continue;
                }
                pass.set_bind_group(1, &b.bind_group, &[]);
                pass.set_vertex_buffer(0, b.vertices.slice(..));
                pass.set_index_buffer(b.indices.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..b.index_count, 0, 0..1);
                stats.chunks_drawn += 1;
                stats.triangles_drawn += b.index_count as usize / 3;
            }
        }
        queue.submit(Some(encoder.finish()));
        self.stats = stats;
    }
}
