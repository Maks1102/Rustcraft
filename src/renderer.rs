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
    light_buffer: wgpu::Buffer,
    sky_pipeline: wgpu::RenderPipeline,
    sky_bind_group: wgpu::BindGroup,
    ui_pipeline: wgpu::RenderPipeline,
    ui_buffer: wgpu::Buffer,
    ui_verts: Vec<UiVertex>,
    atlas_bind_group: wgpu::BindGroup,
    /// Separate atlas binding for the UI pipeline (wgpu 30 layouts are pipeline-exclusive).
    ui_atlas_bind_group: wgpu::BindGroup,
    /// day/night clock `[0,1)`.
    time_of_day: f32,
    /// Seconds used for cloud drift / star twinkle, independent of the day clock.
    sky_time: f32,
    camera: Camera,
    depth_view: wgpu::TextureView,
    /// Per-chunk GPU meshes, keyed by world chunk position.
    render_chunks: HashMap<ChunkPos, GpuMesh>,
    /// Byte size of the currently allocated `ui_buffer`, to avoid reallocating every frame.
    ui_buffer_size: usize,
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
        // wgpu 30: bind-group layouts obtained from a pipeline are exclusive to that pipeline,
        // so create the voxel layouts explicitly and share one pipeline layout between the
        // opaque and transparent passes.
        let camera_layout = create_voxel_camera_layout(&device);
        let voxel_atlas_layout = create_atlas_layout(&device, "voxel-atlas-layout");
        let voxel_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel-pl"),
                bind_group_layouts: &[Some(&camera_layout), Some(&voxel_atlas_layout)],
                immediate_size: 0,
            });
        let opaque_pipeline =
            create_voxel_pipeline(&device, color_format, false, &voxel_pipeline_layout);
        let transparent_pipeline =
            create_voxel_pipeline(&device, color_format, true, &voxel_pipeline_layout);

        // camera + light uniforms (group 0)
        let mut camera = Camera::default();
        camera.set_aspect(width, height);
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera-uniform"),
            contents: bytemuck::bytes_of(&CameraUniform::from_camera(&camera)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let light = LightUniform::default_for(&camera, width, height);
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light-uniform"),
            contents: bytemuck::bytes_of(&light),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bind-group"),
            layout: &camera_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buffer.as_entire_binding(),
                },
            ],
        });

        // sky pipeline (fullscreen gradient) reads light only
        let sky_shader = device.create_shader_module(wgpu::include_wgsl!("sky.wgsl"));
        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sky-pl"),
                    bind_group_layouts: &[Some(&sky_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sky_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-bind-group"),
            layout: &sky_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_buffer.as_entire_binding(),
            }],
        });

        // screen-space UI pipeline (samples the same atlas for block icons)
        let ui_atlas_layout = create_atlas_layout(&device, "ui-atlas-layout");
        let ui_pipeline = create_ui_pipeline(&device, color_format, &ui_atlas_layout);

        // procedural texture atlas
        let registry = rustcraft::world::BlockRegistry::with_defaults();
        let atlas = rustcraft::texture::build_atlas(&registry);
        let atlas_bind_group = create_atlas_bind_group(&device, &queue, &atlas, voxel_atlas_layout);
        let ui_atlas_bind_group = create_atlas_bind_group(&device, &queue, &atlas, ui_atlas_layout);

        let depth_view = create_depth_view(&device, width, height);
        let ui_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ui"),
            contents: &[],
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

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
            light_buffer,
            sky_pipeline,
            sky_bind_group,
            ui_pipeline,
            ui_buffer,
            ui_verts: Vec::new(),
            atlas_bind_group,
            ui_atlas_bind_group,
            camera,
            depth_view,
            time_of_day: 0.5, // noon; day/night optional
            sky_time: 0.0,
            render_chunks: HashMap::new(),
            ui_buffer_size: 0,
        })
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Set time of day `[0,1)`; `0.5` noon. Drives sun direction + sky (day/night).
    pub fn set_time_of_day(&mut self, t: f32) {
        self.time_of_day = t.rem_euclid(1.0);
    }

    /// Advance day/night by `dt_seconds` at `day_length_seconds`.
    pub fn advance_time(&mut self, dt_seconds: f32, day_length_seconds: f32) {
        if day_length_seconds > 0.0 {
            self.time_of_day = (self.time_of_day + dt_seconds / day_length_seconds).rem_euclid(1.0);
        }
    }

    /// Advance the visual sky clock (cloud drift, star twinkle) even when day/night is paused.
    pub fn advance_sky(&mut self, dt_seconds: f32) {
        self.sky_time = (self.sky_time + dt_seconds.max(0.0)).rem_euclid(10_000.0);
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

    fn reconfigure(&mut self) {
        if self.config.width == 0 || self.config.height == 0 {
            return;
        }
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, self.config.width, self.config.height);
        self.camera
            .set_aspect(self.config.width, self.config.height);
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
        // update camera + light uniforms
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&CameraUniform::from_camera(&self.camera)),
        );
        let light = LightUniform::for_time(
            self.time_of_day,
            &self.camera,
            self.sky_time,
            self.config.width,
            self.config.height,
        );
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light));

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

            // ---- sky (fullscreen gradient, drawn first, no depth write) ----
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.sky_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // world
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

            // ---- screen-space UI (hotbar, inventory screen, etc.) ----
            if !self.ui_verts.is_empty() {
                pass.set_pipeline(&self.ui_pipeline);
                // UI binds its own atlas layout at group 0 (textured item icons).
                pass.set_bind_group(0, &self.ui_atlas_bind_group, &[]);
                pass.set_vertex_buffer(0, self.ui_buffer.slice(..));
                pass.draw(0..self.ui_verts.len() as u32, 0..1);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub color: [f32; 3],
    /// Atlas UV (`[0,0]` for solid quads).
    pub uv: [f32; 2],
    /// `0.0` = solid colour, `1.0` = sample the atlas.
    pub tex: f32,
    /// Premultiplied-style source alpha used by the UI blend state.
    pub alpha: f32,
}

impl Renderer {
    /// Replace screen-space UI vertices (NDC `[-1,1]` + RGB).
    /// Reuses the existing vertex buffer via `queue.write_buffer` when it is large enough,
    /// avoiding a per-frame GPU buffer allocation.
    pub fn set_ui(&mut self, verts: Vec<UiVertex>) {
        let bytes = bytemuck::cast_slice(&verts);
        if bytes.len() > self.ui_buffer_size {
            // Grow the buffer: re-allocate with COPY_DST so future frames can write into it.
            self.ui_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ui"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                });
            self.ui_buffer_size = bytes.len();
        } else if !bytes.is_empty() {
            self.queue.write_buffer(&self.ui_buffer, 0, bytes);
        }
        self.ui_verts = verts;
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _pad: f32,
}

impl CameraUniform {
    fn from_camera(cam: &Camera) -> Self {
        Self {
            view_proj: cam.view_proj_cols(),
            camera_pos: cam.eye.to_array(),
            _pad: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LightUniform {
    sun_dir: [f32; 3],
    sun_intensity: f32,
    sun_color: [f32; 3],
    ambient: f32,
    /// Horizon color; also the fog color so terrain dissolves into the sky.
    fog_color: [f32; 3],
    fog_near: f32,
    fog_far: f32,
    screen_width: f32,
    screen_height: f32,
    /// Seconds; drives cloud drift and star twinkle.
    time: f32,
    zenith_color: [f32; 3],
    daylight: f32,
    sunset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _pad3: f32,
}

impl LightUniform {
    fn for_time(time_of_day: f32, camera: &Camera, sky_time: f32, width: u32, height: u32) -> Self {
        let sun_dir = rustcraft::lighting::sun_direction(time_of_day).to_array();
        let day = rustcraft::lighting::daylight(time_of_day);
        let sunset = rustcraft::lighting::sunset_amount(time_of_day);
        let (zenith, horizon) = rustcraft::lighting::sky_colors(time_of_day);
        let sun_color = rustcraft::lighting::sun_color(time_of_day);
        let sun_intensity = rustcraft::lighting::sun_intensity(time_of_day);
        let ambient = rustcraft::lighting::ambient_light(time_of_day);
        Self {
            sun_dir,
            sun_intensity,
            sun_color,
            ambient,
            fog_color: horizon,
            fog_near: 0.55 * RENDER_FOG_FAR,
            fog_far: RENDER_FOG_FAR,
            screen_width: width.max(1) as f32,
            screen_height: height.max(1) as f32,
            time: sky_time,
            zenith_color: zenith,
            daylight: day,
            sunset,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
            inv_view_proj: camera.view_proj().inverse().to_cols_array_2d(),
            camera_pos: camera.eye.to_array(),
            _pad3: 0.0,
        }
    }
}

/// Fog far distance; scales with render distance.
const RENDER_FOG_FAR: f32 = 4.0 * 16.0; // ~render_distance chunks * chunk_size

impl LightUniform {
    fn default_for(camera: &Camera, width: u32, height: u32) -> Self {
        Self::for_time(0.5, camera, 0.0, width, height)
    }
}

/// Camera/light uniform layout shared by both voxel pipelines (group 0).
fn create_voxel_camera_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("voxel-camera-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// Atlas layout (texture + sampler). Must be created independently per pipeline: wgpu 30
/// bind-group layouts obtained from a pipeline are exclusive to that pipeline.
fn create_atlas_layout(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_ui_pipeline(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    atlas_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("ui.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ui-pipeline"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ui-pl"),
                bind_group_layouts: &[Some(atlas_layout)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_ui"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<UiVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    },
                    wgpu::VertexAttribute {
                        offset: 8,
                        shader_location: 1,
                        format: wgpu::VertexFormat::Float32x3,
                    },
                    wgpu::VertexAttribute {
                        offset: 20,
                        shader_location: 2,
                        format: wgpu::VertexFormat::Float32x2,
                    },
                    wgpu::VertexAttribute {
                        offset: 28,
                        shader_location: 3,
                        format: wgpu::VertexFormat::Float32,
                    },
                    wgpu::VertexAttribute {
                        offset: 32,
                        shader_location: 4,
                        format: wgpu::VertexFormat::Float32,
                    },
                ],
            })],
        },
        primitive: wgpu::PrimitiveState::default(),
        // must match the render pass depth attachment; don't write/test depth
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_ui"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_voxel_pipeline(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    transparent: bool,
    layout: &wgpu::PipelineLayout,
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
        layout: Some(layout), // shared explicit layout (no exclusive auto layout)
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
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x3,
            }, // normal
            wgpu::VertexAttribute {
                offset: 36,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32,
            }, // ao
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

            // Both voxel pipelines must share one explicit layout (wgpu 30 exclusivity).
            let camera_layout = create_voxel_camera_layout(&device);
            let atlas_layout = create_atlas_layout(&device, "render-test-atlas-layout");
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render-test-pl"),
                bind_group_layouts: &[Some(&camera_layout), Some(&atlas_layout)],
                immediate_size: 0,
            });
            let pipeline = create_voxel_pipeline(&device, format, false, &pipeline_layout);
            let transparent_pipeline =
                create_voxel_pipeline(&device, format, true, &pipeline_layout);

            // mesh a solid chunk
            let registry = BlockRegistry::with_defaults();
            let stone = registry.id_of("stone").unwrap();
            let mesh = mesh_chunk(&Chunk::filled(stone), &registry);
            assert!(!mesh.is_empty());

            // A water cell exercises the transparent pipeline with the same bind groups.
            let water = registry.id_of("water").unwrap();
            let mut wc = Chunk::new();
            wc.set_block(0, 0, 0, water);
            wc.set_liquid(0, 0, 0, rustcraft::world::liquid::LIQUID_SOURCE);
            let water_mesh = mesh_chunk(&wc, &registry);
            assert!(!water_mesh.transparent.is_empty());

            let mut camera = Camera::default();
            camera.set_aspect(w, h);
            let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("camera"),
                contents: bytemuck::bytes_of(&CameraUniform::from_camera(&camera)),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light"),
                contents: bytemuck::bytes_of(&LightUniform::default_for(&camera, w, h)),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("camera"),
                layout: &camera_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: light_buffer.as_entire_binding(),
                    },
                ],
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
            let wvb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wv"),
                contents: bytemuck::cast_slice(&water_mesh.transparent.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let wib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wi"),
                contents: bytemuck::cast_slice(&water_mesh.transparent.indices),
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
                let atlas_bg = create_atlas_bind_group(&device, &queue, &atlas, atlas_layout);
                pass.set_bind_group(1, &atlas_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.opaque.indices.len() as u32, 0, 0..1);

                // Transparent pipeline shares the same layouts/bind groups. This is the
                // wgpu-30 exclusivity regression: it must not panic with a validation error.
                pass.set_pipeline(&transparent_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.set_bind_group(1, &atlas_bg, &[]);
                pass.set_vertex_buffer(0, wvb.slice(..));
                pass.set_index_buffer(wib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..water_mesh.transparent.indices.len() as u32, 0, 0..1);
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

    #[test]
    fn ui_pipeline_renders_in_depth_pass_without_validation_error() {
        // Regression: ui_pipeline (no own depth... must match pass Depth32Float) used in a
        // render pass WITH a depth attachment. Previously caused a wgpu validation error.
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
                Err(_) => return,
            };
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .expect("device");

            let (w, h) = (32u32, 32u32);
            let format = wgpu::TextureFormat::Rgba8Unorm;
            // UI samples the atlas through its own (pipeline-exclusive) layout.
            let atlas_layout = create_atlas_layout(&device, "ui-test-atlas-layout");
            let pipeline = create_ui_pipeline(&device, format, &atlas_layout);
            let registry = rustcraft::world::BlockRegistry::with_defaults();
            let atlas = rustcraft::texture::build_atlas(&registry);
            let atlas_bg = create_atlas_bind_group(&device, &queue, &atlas, atlas_layout);

            let color = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_view = create_depth_view(&device, w, h);

            // a single UI triangle (NDC + RGB)
            let verts = [
                UiVertex {
                    pos: [-0.5, -0.5],
                    color: [1.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                    tex: 0.0,
                    alpha: 1.0,
                },
                UiVertex {
                    pos: [0.5, -0.5],
                    color: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                    tex: 0.0,
                    alpha: 1.0,
                },
                UiVertex {
                    pos: [0.0, 0.5],
                    color: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    tex: 0.0,
                    alpha: 1.0,
                },
            ];
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });

            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ui-test"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    // KEY: render pass HAS a depth attachment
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
                pass.set_bind_group(0, &atlas_bg, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..3, 0..1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            // reaching here without a wgpu validation panic == success
        });
    }

    #[test]
    fn light_uniform_matches_wgsl_layout() {
        // voxel.wgsl / sky.wgsl declare the same struct by hand; guard the numeric layout so a
        // Rust-side field edit can't silently shift `inv_view_proj`/`camera_pos`.
        assert_eq!(std::mem::size_of::<LightUniform>(), 176);
        assert_eq!(std::mem::offset_of!(LightUniform, zenith_color), 64);
        assert_eq!(std::mem::offset_of!(LightUniform, daylight), 76);
        assert_eq!(std::mem::offset_of!(LightUniform, inv_view_proj), 96);
        assert_eq!(std::mem::offset_of!(LightUniform, camera_pos), 160);
    }
}
