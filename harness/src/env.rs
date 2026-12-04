//! The harness's own part of every frame, the same for every technique: sky and terrain before
//! the technique draws, exposure and tonemap to the screen after it.

use crate::gpu::{Ctx, FrameInfo, HDR_FORMAT, LDR_FORMAT};
use crate::pack::{Scene, Terrain};
use glam::Vec3;

/// Cells per side of a terrain chunk (the unit of frustum culling).
const CHUNK: usize = 64;

struct Chunk {
    lo: Vec3,
    hi: Vec3,
    first: u32,
    count: u32,
}

pub struct Environment {
    sky: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    chunks: Vec<Chunk>,
    pub drawn_triangles: u32,
}

impl Environment {
    pub fn new(ctx: &Ctx, terrain: &Terrain, scene: &Scene) -> Self {
        let d = &ctx.device;
        let n = terrain.n;

        // ---- the mesh: position, normal + bank (4 x snorm8), water depth: 20 bytes a vertex
        let mut vb = vec![0u8; n * n * 20];
        for j in 0..n {
            for i in 0..n {
                let k = j * n + i;
                let (il, ir, jd, ju) = (i.saturating_sub(1), (i + 1).min(n - 1), j.saturating_sub(1), (j + 1).min(n - 1));
                // (world.rs World::mesh)
                let elevation = |index| {
                    let height: f32 = terrain.heights[index];
                    if height.is_finite() { height } else if terrain.heights[k].is_finite() { terrain.heights[k] } else { 0.0 }
                };
                let dx = (elevation(j * n + ir) - elevation(j * n + il)) / (terrain.xs[ir] - terrain.xs[il]).max(1e-3);
                let dz = (elevation(ju * n + i) - elevation(jd * n + i)) / (terrain.xs[ju] - terrain.xs[jd]).max(1e-3);
                let nrm = Vec3::new(-dx, 1.0, -dz).normalize();
                let o = k * 20;
                vb[o..o + 12].copy_from_slice(bytemuck::cast_slice(&[terrain.xs[i], elevation(k), terrain.xs[j]]));
                let q = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                vb[o + 12..o + 16].copy_from_slice(&[q(nrm.x), q(nrm.y), q(nrm.z), q(terrain.bank[k] as f32 / 255.0)]);
                vb[o + 16..o + 20].copy_from_slice(&terrain.depth[k].to_le_bytes());
            }
        }
        let vertices = ctx.buffer_with("terrain vertices", wgpu::BufferUsages::VERTEX, &vb);
        drop(vb);

        // ---- indices, chunk by chunk, and each chunk's box
        let cells = n - 1;
        let mut ib: Vec<u32> = Vec::with_capacity(cells * cells * 6);
        let mut chunks = Vec::new();
        for cj in (0..cells).step_by(CHUNK) {
            for ci in (0..cells).step_by(CHUNK) {
                let (j1, i1) = ((cj + CHUNK).min(cells), (ci + CHUNK).min(cells));
                let first = ib.len() as u32;
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for j in cj..j1 {
                    for i in ci..i1 {
                        let a = (j * n + i) as u32;
                        let (b, c) = (a + 1, a + n as u32);
                        for triangle in [[a, c, b], [b, c, c + 1]] {
                            if triangle.iter().all(|&index| terrain.heights[index as usize].is_finite()) {
                                ib.extend_from_slice(&triangle);
                            }
                        }
                    }
                }
                for j in cj..=j1 {
                    for i in ci..=i1 {
                        let k = j * n + i;
                        lo = lo.min(terrain.heights[k]);
                        hi = hi.max(terrain.heights[k] + terrain.depth[k]);
                    }
                }
                if first as usize == ib.len() { continue; }
                chunks.push(Chunk { lo: Vec3::new(terrain.xs[ci], lo, terrain.xs[cj]), hi: Vec3::new(terrain.xs[i1], hi, terrain.xs[j1]), first, count: ib.len() as u32 - first });
            }
        }
        let indices = ctx.buffer_with("terrain indices", wgpu::BufferUsages::INDEX, bytemuck::cast_slice(&ib));
        drop(ib);

        // ---- the scene's far mask
        let res = scene.far_res as u32;
        let size = wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 };
        let mask = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("far mask"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &mask, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            scene.far_mask(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(res * 4), rows_per_image: Some(res) },
            size,
        );
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mask sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("environment"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("environment"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("environment"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = ctx.shader("environment", include_str!("shaders/env.wgsl"));
        let target = [Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })];
        let sky = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                ..ctx.depth_state()
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_sky"), compilation_options: Default::default(), targets: &target }),
            multiview_mask: None,
            cache: None,
        });
        let ground = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_terrain"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 20,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Float32],
                })],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(ctx.depth_state()),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_terrain"), compilation_options: Default::default(), targets: &target }),
            multiview_mask: None,
            cache: None,
        });
        Environment { sky, ground, bind, vertices, indices, chunks, drawn_triangles: 0 }
    }

    /// Clear the frame's targets and draw the sky and the terrain chunks in the frustum.
    pub fn draw(&mut self, ctx: &Ctx, frame: &FrameInfo, enc: &mut wgpu::CommandEncoder) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("environment"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &ctx.targets.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &ctx.targets.depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: ctx.timer.render("environment"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.sky);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.ground);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        // runs of neighbouring visible chunks go out as one draw
        let mut run: Option<(u32, u32)> = None;
        let mut drawn = 0;
        for c in &self.chunks {
            let visible = frame.box_visible(c.lo, c.hi);
            match (&mut run, visible) {
                (Some(r), true) if r.0 + r.1 == c.first => r.1 += c.count,
                (r, _) => {
                    if let Some((first, count)) = r.take() {
                        pass.draw_indexed(first..first + count, 0, 0..1);
                        drawn += count / 3;
                    }
                    if visible {
                        *r = Some((c.first, c.count));
                    }
                }
            }
        }
        if let Some((first, count)) = run {
            pass.draw_indexed(first..first + count, 0, 0..1);
            drawn += count / 3;
        }
        self.drawn_triangles = drawn;
    }
}

/// HDR -> the screen and the LDR target (what a capture reads back), in one pass.
pub struct Present {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl Present {
    pub fn new(ctx: &Ctx, surface_format: wgpu::TextureFormat) -> Self {
        let d = &ctx.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ctx.targets.hdr_view) },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("present"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = ctx.shader("present", include_str!("shaders/present.wgsl"));
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_present"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_present"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState { format: surface_format, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    Some(wgpu::ColorTargetState { format: LDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        Present { pipeline, bind }
    }

    pub fn draw(&self, ctx: &Ctx, enc: &mut wgpu::CommandEncoder, screen: &wgpu::TextureView) {
        let attach = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present"),
            color_attachments: &[attach(screen), attach(&ctx.targets.ldr_view)],
            depth_stencil_attachment: None,
            timestamp_writes: ctx.timer.render("present"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..3, 0..1);
    }
}
