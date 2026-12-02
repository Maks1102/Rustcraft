//! Headless smoke test: render one frame offscreen and read pixels back.
//!
//! This proves the GPU path works without opening a window. If no GPU/software adapter is
//! available in the environment, the test prints a note and passes (nothing to verify).

/// Matches `CLEAR_COLOR` in `renderer.rs`, but we render to a plain `Rgba8Unorm` target here
/// so readback values are not sRGB-converted.
const EXPECTED: [u8; 3] = [135, 191, 235]; // ~0.53, 0.75, 0.92 * 255

#[test]
fn renders_clear_color_offscreen() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
        {
            Ok(adapter) => adapter,
            Err(err) => {
                eprintln!("no GPU adapter available ({err}); skipping offscreen render check");
                return;
            }
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("headless-test-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .expect("request device");

        let size = 8u32;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let clear = wgpu::Color {
            r: 0.53,
            g: 0.75,
            b: 0.92,
            a: 1.0,
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-encoder"),
        });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }

        // Copy back. `bytes_per_row` must be a multiple of 256.
        let bytes_per_pixel = 4u32;
        let unpadded_row = size * bytes_per_pixel;
        let padded_row = unpadded_row.div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * size) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().expect("map readback buffer");

        // Check every pixel in the first row (unpadded region).
        let (pixels, _padding) = data[..unpadded_row as usize].as_chunks::<4>();
        for px in pixels {
            let diff = |a: u8, b: u8| (a as i32 - b as i32).abs();
            assert!(
                diff(px[0], EXPECTED[0]) <= 3
                    && diff(px[1], EXPECTED[1]) <= 3
                    && diff(px[2], EXPECTED[2]) <= 3
                    && px[3] == 255,
                "unexpected pixel {px:?}, expected ~{EXPECTED:?}"
            );
        }
    });
}
