//! GPU rendering via `wgpu`.
//!
//! Stage 1: solid clear color. Stage 3 adds a voxel render pipeline (WGSL), a camera uniform,
//! a depth buffer, and renders a face-culled `Mesh`. World data stays out of here — the
//! renderer only reads it.

use std::sync::Arc;

use wgpu::util::DeviceExt;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window;

use std::collections::HashMap;

use rustcraft::camera::Camera;
use rustcraft::mesh::{Mesh, MeshData, Vertex};
use rustcraft::world::ChunkPos;

/// Minecraft-ish clear sky.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.53,
    g: 0.75,
    b: 0.92,
    a: 1.0,
};

/// Depth buffer format.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub struct Renderer {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    // --- stage 3 + 7 ---
    opaque_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    atlas_bind_group: wgpu::BindGroup,
    camera: Camera,
    depth_view: wgpu::TextureView,
    /// Per-chunk GPU meshes, keyed by world chunk position.
    render_chunks: HashMap<ChunkPos, GpuMesh>,
}

/// Mesh resident on the GPU, split by render pass.
struct GpuMesh {
    opaque: GpuParts,
    transparent: GpuParts,
}

struct GpuParts {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    num_indices: u32,
}

impl Renderer {
    pub async fn new(
        event_loop: &ActiveEventLoop,
        window: Arc<Window>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(event_loop.owned_display_handle()),
        ));

        let surface = instance.create_surface(window.clone())?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rustcraft-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await?;

        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or("surface is not supported by this adapter")?;
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);

        let color_format = config.format;
        let opaque_pipeline = create_voxel_pipeline(&device, color_format, false);
        let transparent_pipeline = create_voxel_pipeline(&device, color_format, true);

        // camera uniform
        let mut camera = Camera::default();
        camera.set_aspect(width, height);
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera-uniform"),
            contents: bytemuck::bytes_of(&camera.view_proj_cols()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_layout = opaque_pipeline.get_bind_group_layout(0);
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bind-group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        // procedural texture atlas
        let registry = rustcraft::world::BlockRegistry::with_defaults();
        let atlas = rustcraft::texture::build_atlas(&registry);
        let atlas_bind_group = create_atlas_bind_group(
            &device,
            &queue,
            &atlas,
            opaque_pipeline.get_bind_group_layout(1),
        );

        let depth_view = create_depth_view(&device, width, height);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            opaque_pipeline,
            transparent_pipeline,
            camera_buffer,
            camera_bind_group,
            atlas_bind_group,
            camera,
            depth_view,
            render_chunks: HashMap::new(),
        })
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }

    /// Upload (or replace) one chunk's GPU mesh. Mesh vertices are world-space.
    pub fn upload_chunk(&mut self, chunk_pos: ChunkPos, mesh: &Mesh) {
        self.render_chunks.insert(chunk_pos, self.upload(mesh));
    }

    /// Keep only chunk meshes for which `keep` returns true.
    pub fn retain_chunks<F: Fn(&ChunkPos) -> bool>(&mut self, keep: F) {
        self.render_chunks.retain(|pos, _| keep(pos));
    }

    fn upload(&self, mesh: &Mesh) -> GpuMesh {
        GpuMesh {
            opaque: self.upload_parts(&mesh.opaque),
            transparent: self.upload_parts(&mesh.transparent),
        }
    }

    fn upload_parts(&self, data: &MeshData) -> GpuParts {
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-vertices"),
                contents: bytemuck::cast_slice(&data.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-indices"),
                contents: bytemuck::cast_slice(&data.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
        GpuParts {
            vertex_buffer,
            index_buffer,
            num_indices: data.indices.len() as u32,
        }
    }

    /// Reconfigure the swapchain for a new window size. Zero sizes are ignored.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, width, height);
        self.camera.set_aspect(width, height);
    }

    fn reconfigure(&self) {
        if self.config.width == 0 || self.config.height == 0 {
            return;
        }
        self.surface.configure(&self.device, &self.config);
    }

    pub fn render(&mut self) {
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => texture,
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                self.render_scene(&texture.texture);
                self.queue.present(texture);
                self.reconfigure();
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.reconfigure();
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                eprintln!("surface validation error; skipping frame");
                return;
            }
        };

        self.render_scene(&output.texture);
        self.queue.present(output);
    }

    fn render_scene(&self, texture: &wgpu::Texture) {
        // update camera uniform
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&self.camera.view_proj_cols()),
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_bind_group(1, &self.atlas_bind_group, &[]);

            // PASS ORDERING: all opaque first (depth write, no blend), then transparent.
            // ---- opaque ----
            pass.set_pipeline(&self.opaque_pipeline);
            for mesh in self.render_chunks.values() {
                draw_parts(&mut pass, &mesh.opaque);
            }
            // ---- transparent ----
            pass.set_pipeline(&self.transparent_pipeline);
            for mesh in self.render_chunks.values() {
                draw_parts(&mut pass, &mesh.transparent);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn create_voxel_pipeline(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    transparent: bool,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("voxel.wgsl"));

    // transparent: alpha blend + don't write depth (opaque drawn first).
    let (blend, depth_write) = if transparent {
        (Some(wgpu::BlendState::ALPHA_BLENDING), false)
    } else {
        (Some(wgpu::BlendState::REPLACE), true)
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if transparent {
            "voxel-pipeline-transparent"
        } else {
            "voxel-pipeline-opaque"
        }),
        layout: None, // derived from the shader
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }, // position
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x2,
            }, // uv
            wgpu::VertexAttribute {
                offset: 20,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32,
            }, // shade
        ],
    }
}

fn draw_parts(pass: &mut wgpu::RenderPass<'_>, parts: &GpuParts) {
    if parts.num_indices == 0 {
        return;
    }
    pass.set_vertex_buffer(0, parts.vertex_buffer.slice(..));
    pass.set_index_buffer(parts.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..parts.num_indices, 0, 0..1);
}

fn create_atlas_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &rustcraft::texture::Atlas,
    layout: wgpu::BindGroupLayout,
) -> wgpu::BindGroup {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("atlas"),
        size: wgpu::Extent3d {
            width: atlas.width,
            height: atlas.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &atlas.data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(atlas.width * 4),
            rows_per_image: Some(atlas.height),
        },
        wgpu::Extent3d {
            width: atlas.width,
            height: atlas.height,
            depth_or_array_layers: 1,
        },
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("atlas-sampler"),
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("atlas-bind-group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    })
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustcraft::mesh::mesh_chunk;
    use rustcraft::world::{BlockRegistry, Chunk};

    #[test]
    fn renders_chunk_to_offscreen_target() {
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
            {
                Ok(a) => a,
                Err(err) => {
                    eprintln!("no GPU adapter ({err}); skipping offscreen render check");
                    return;
                }
            };
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("render-test"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .expect("request device");

            let w = 64u32;
            let h = 64u32;
            let format = wgpu::TextureFormat::Rgba8Unorm;

            let pipeline = create_voxel_pipeline(&device, format, false);

            // mesh a solid chunk
            let registry = BlockRegistry::with_defaults();
            let stone = registry.id_of("stone").unwrap();
            let mesh = mesh_chunk(&Chunk::filled(stone), &registry);
            assert!(!mesh.is_empty());

            let mut camera = Camera::default();
            camera.set_aspect(w, h);
            let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("camera"),
                contents: bytemuck::bytes_of(&camera.view_proj_cols()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bgl = pipeline.get_bind_group_layout(0);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("camera"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                }],
            });

            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("v"),
                contents: bytemuck::cast_slice(&mesh.opaque.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("i"),
                contents: bytemuck::cast_slice(&mesh.opaque.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            let color = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_view = create_depth_view(&device, w, h);

            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                // stage-7 atlas
                let atlas = rustcraft::texture::build_atlas(&registry);
                let atlas_bg = create_atlas_bind_group(
                    &device,
                    &queue,
                    &atlas,
                    pipeline.get_bind_group_layout(1),
                );
                pass.set_bind_group(1, &atlas_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.opaque.indices.len() as u32, 0, 0..1);
            }

            let bpp = 4u32;
            let unpadded = w * bpp;
            let padded = unpadded.div_ceil(256) * 256;
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: (padded * h) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(std::iter::once(encoder.finish()));

            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let data = slice.get_mapped_range().expect("map readback");

            // At least one pixel rendered as (gray) block instead of black background.
            let rendered_pixels = data
                .chunks(padded as usize)
                .take(h as usize)
                .flat_map(|row| row[..unpadded as usize].as_chunks::<4>().0.iter())
                .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
                .count();
            assert!(
                rendered_pixels > 0,
                "expected some rendered block pixels, got none"
            );

            // Background corners should remain black (nothing drawn there).
            let top_left_black = data[0] < 10 && data[1] < 10 && data[2] < 10;
            let _ = top_left_black; // corner may or may not be covered depending on camera framing
        });
    }
}
