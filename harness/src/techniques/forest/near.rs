//! Technique "forest", the near band: technique `near`'s meshes (t5_near.rs), its loading of the
//! reduced meshes and materials, its per-frame gathering of the plants within the mesh distance
//! and of their parts' levels, and its instanced draws, here drawing into the forest's G-buffer
//! (forest/mesh.wgsl). Leaf mode, dissolve and level choice are `near`'s defaults; the impostor
//! copy of each plant is drawn by the march (forest/march.wgsl), which dissolves against the
//! meshes with the same random number.

use super::near_data as data;
use super::G_FORMATS;
use crate::gpu::{Ctx, FrameInfo};
use crate::pack::variant_of;
use crate::techniques::World;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};
use wasm_bindgen::JsValue;

const MAX_TREES: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TreeRec {
    pos: [f32; 3],
    scale: f32,
    yaw: f32,
    up_x: f32,
    up_z: f32,
    fade: f32,
    data: u32,
    plant: u32,
    first_part: u32,
    width: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

#[derive(Clone, Copy)]
struct Bucket {
    variant: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
}

struct PartCpu {
    centre: Vec3,
    radius: f32,
    scale: f32,
    first_level: u32,
    level_count: u32,
}

struct VariantMeshes {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    textures: wgpu::BindGroup,
    parts: Vec<PartCpu>,
    first_part: u32,
    levels: Vec<(f32, u32)>,
}

struct PlantGrid {
    lo: [f32; 2],
    cell: f32,
    n: [usize; 2],
    starts: Vec<u32>,
    order: Vec<u32>,
}

impl PlantGrid {
    fn new(world: &World) -> Self {
        let (up, tilted) = (world.scene.upright(), world.scene.tilted());
        let xz = |i: usize| if i < up.len() { (up[i].pos[0], up[i].pos[2]) } else { (tilted[i - up.len()].pos[0], tilted[i - up.len()].pos[2]) };
        let total = up.len() + tilted.len();
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for i in 0..total {
            let (x, z) = xz(i);
            lo = [lo[0].min(x), lo[1].min(z)];
            hi = [hi[0].max(x), hi[1].max(z)];
        }
        if total == 0 {
            (lo, hi) = ([0.0; 2], [1.0; 2]);
        }
        let cell = 32.0;
        let n = [((hi[0] - lo[0]) / cell) as usize + 1, ((hi[1] - lo[1]) / cell) as usize + 1];
        let at = |x: f32, z: f32| ((z - lo[1]) / cell) as usize * n[0] + ((x - lo[0]) / cell) as usize;
        let mut starts = vec![0u32; n[0] * n[1] + 1];
        for i in 0..total {
            let (x, z) = xz(i);
            starts[at(x, z) + 1] += 1;
        }
        for k in 1..starts.len() {
            starts[k] += starts[k - 1];
        }
        let mut fill = starts.clone();
        let mut order = vec![0u32; total];
        for i in 0..total {
            let (x, z) = xz(i);
            let c = at(x, z);
            order[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        PlantGrid { lo, cell, n, starts, order }
    }

    fn for_each_near(&self, x: f32, z: f32, reach: f32, mut f: impl FnMut(u32)) {
        let c = |v: f32, k: usize| (((v - self.lo[k]) / self.cell).floor() as isize).clamp(0, self.n[k] as isize - 1) as usize;
        for j in c(z - reach, 1)..=c(z + reach, 1) {
            for i in c(x - reach, 0)..=c(x + reach, 0) {
                let k = j * self.n[0] + i;
                for &p in &self.order[self.starts[k] as usize..self.starts[k + 1] as usize] {
                    f(p);
                }
            }
        }
    }
}

fn arc(n: Vec3, v: Vec3) -> Vec3 {
    let a = Vec3::new(n.z, 0.0, -n.x);
    v * n.y + a.cross(v) + a * (a.dot(v) / (1.0 + n.y))
}

fn plant_rot(yaw: f32, up_x: f32, up_z: f32) -> Mat3 {
    let (s, c) = yaw.sin_cos();
    let (mut x, mut y, mut z) = (Vec3::new(c, 0.0, -s), Vec3::Y, Vec3::new(s, 0.0, c));
    if up_x != 0.0 || up_z != 0.0 {
        let n = Vec3::new(up_x, (1.0 - up_x * up_x - up_z * up_z).max(0.0).sqrt(), up_z);
        x = arc(n, x);
        y = n;
        z = arc(n, z);
    }
    Mat3::from_cols(x, y, z)
}

fn band_fade(centre: f32, width: f32, d: f32) -> f32 {
    let x = ((centre + 0.5 * width - d) / width.max(1e-3)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

pub struct Meshes {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    grid: PlantGrid,
    meshes: Vec<Option<VariantMeshes>>,
    buckets: Vec<Bucket>,
    max_reach_scale: f32,
    trees_buf: wgpu::Buffer,
    part_inst: wgpu::Buffer,
    part_inst_cap: usize,
    indirect: wgpu::Buffer,
    indirect_ok: bool,
    trees: Vec<TreeRec>,
    triples: Vec<[u32; 3]>,
    sorted: Vec<[u32; 2]>,
    draws: Vec<(u32, DrawArgs)>,
    counts: Vec<u32>,
    pub load_ms: f64,
    pub megabytes: f64,
    /// per variant: (foliage brightness, translucency map mean); (1, 0.33) when it has no meshes
    pub species: Vec<(f32, f32)>,
    pub has_mesh: Vec<bool>,
}

impl Meshes {
    /// The files, the materials and the pipeline. `info_buf` and `fu_buf` are the forest's
    /// variant table and uniform block (forest/shared.wgsl).
    #[allow(clippy::type_complexity)]
    fn load(ctx: &Ctx, world: &World) -> (Vec<Option<VariantMeshes>>, Vec<Bucket>, Vec<[f32; 12]>, Vec<(f32, f32)>, f64, wgpu::BindGroupLayout) {
        let d = &ctx.device;
        let pack = if world.scene.has_widths() { "pgmaps".into() }
            else { data::url_param("pack").unwrap_or_else(|| "temperate8".into()) };
        let base = format!("packs/{pack}/");
        let mat_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("forest materials"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let mat_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest materials"),
            entries: &[tex_entry(0), tex_entry(1), tex_entry(2), tex_entry(3), wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }],
        });
        let dummy = |rgba: [u8; 4]| {
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("forest dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &rgba,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            t.create_view(&Default::default())
        };
        let dummies = [dummy([128, 128, 128, 255]), dummy([128, 128, 255, 255]), dummy([110, 90, 70, 255]), dummy([128, 128, 255, 255])];
        // All PGMaps drawings sample one generated sheet of bough and leaf coverage.
        let spray = if world.scene.has_widths() {
            data::fetch_sync("packs/pgmaps/spray.bin").ok().and_then(|bytes| {
                if bytes.len() < 16 || &bytes[..4] != b"SISP" { return None; }
                let width = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
                let height = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
                if width == 0 || height == 0 || width > 1024 || height > 1024
                    || bytes.len() != 16 + (width * height * 4) as usize { return None; }
                let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
                let texture = d.create_texture(&wgpu::TextureDescriptor {
                    label: Some("PGMaps generated foliage"), size, mip_level_count: 1, sample_count: 1,
                    dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                ctx.queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    &bytes[16..],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
                    size,
                );
                Some(texture.create_view(&Default::default()))
            })
        } else { None };
        let mut meshes: Vec<Option<VariantMeshes>> = Vec::new();
        let mut buckets: Vec<Bucket> = Vec::new();
        let mut part_recs: Vec<[f32; 12]> = Vec::new();
        let mut species: Vec<(f32, f32)> = Vec::new();
        let mut mesh_bytes = 0usize;
        let mut species_tex: std::collections::HashMap<String, wgpu::BindGroup> = std::collections::HashMap::new();
        for (vi, v) in world.variants.iter().enumerate() {
            let file = match data::fetch_sync(&format!("{base}near_{vi:02}.bin")) {
                Ok(f) => f,
                Err(e) => {
                    web_sys::console::warn_1(&JsValue::from_str(&format!("forest: {e}: this variant has no meshes (python tools/near_lods.py builds the file)")));
                    meshes.push(None);
                    species.push((1.0, 0.33));
                    continue;
                }
            };
            let nf = data::parse_near(&file).unwrap_or_else(|e| panic!("near_{vi:02}.bin: {e}"));
            mesh_bytes += nf.vertices.len() + nf.indices.len();
            let vertices = ctx.buffer_with("forest mesh vertices", wgpu::BufferUsages::VERTEX, &file[nf.vertices.clone()]);
            let indices = ctx.buffer_with("forest mesh indices", wgpu::BufferUsages::INDEX, &file[nf.indices.clone()]);
            let mut levels: Vec<(f32, u32)> = Vec::with_capacity(nf.levels.len());
            for (li, l) in nf.levels.iter().enumerate() {
                let same = li > 0 && nf.levels[li - 1].first_index == l.first_index && nf.levels[li - 1].base_vertex == l.base_vertex;
                if !same {
                    buckets.push(Bucket { variant: vi as u32, first_index: l.first_index, index_count: l.index_count, base_vertex: l.base_vertex as i32 });
                }
                levels.push((l.cell, buckets.len() as u32 - 1));
            }
            let first_part = part_recs.len() as u32;
            let parts = nf
                .parts
                .iter()
                .map(|p| {
                    let m = &nf.meshes[p.mesh as usize];
                    part_recs.push(p.m);
                    PartCpu { centre: p.apply(m.centre), radius: m.radius * p.scale, scale: p.scale, first_level: m.first_level, level_count: m.level_count }
                })
                .collect();
            species.push((nf.brightness, nf.translucency));
            drop(file);
            if !species_tex.contains_key(&v.species) {
                let mut views: [Option<wgpu::TextureView>; 4] = [None, None, None, None];
                match data::fetch_sync(&format!("{base}tex_{}.bin", v.species)) {
                    Ok(tf) => {
                        for m in data::parse_textures(&tf).unwrap_or_else(|e| panic!("tex_{}.bin: {e}", v.species)) {
                            if m.slot > 3 {
                                continue;
                            }
                            let tex = d.create_texture(&wgpu::TextureDescriptor {
                                label: Some("forest material"),
                                size: wgpu::Extent3d { width: m.width, height: m.height, depth_or_array_layers: 1 },
                                mip_level_count: m.levels,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: if m.srgb { wgpu::TextureFormat::Bc7RgbaUnormSrgb } else { wgpu::TextureFormat::Bc7RgbaUnorm },
                                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                                view_formats: &[],
                            });
                            let mut o = m.offset;
                            for l in 0..m.levels {
                                let (bw, bh) = (((m.width >> l).max(1)).div_ceil(4), ((m.height >> l).max(1)).div_ceil(4));
                                let bytes = (bw * bh * 16) as usize;
                                ctx.queue.write_texture(
                                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: l, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                                    &tf[o..o + bytes],
                                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bw * 16), rows_per_image: Some(bh) },
                                    wgpu::Extent3d { width: bw * 4, height: bh * 4, depth_or_array_layers: 1 },
                                );
                                o += bytes;
                            }
                            mesh_bytes += m.bytes;
                            views[m.slot as usize] = Some(tex.create_view(&Default::default()));
                        }
                    }
                    Err(e) => web_sys::console::warn_1(&JsValue::from_str(&format!("forest: {e}: flat colours instead"))),
                }
                if spray.is_some() { views[0] = spray.clone(); }
                let view = |k: usize| wgpu::BindGroupEntry { binding: k as u32, resource: wgpu::BindingResource::TextureView(views[k].as_ref().unwrap_or(&dummies[k])) };
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("forest materials"),
                    layout: &mat_layout,
                    entries: &[view(0), view(1), view(2), view(3), wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&mat_sampler) }],
                });
                species_tex.insert(v.species.clone(), bg);
            }
            meshes.push(Some(VariantMeshes { vertices, indices, textures: species_tex[&v.species].clone(), parts, first_part, levels }));
        }
        if part_recs.is_empty() {
            part_recs.push([0.0; 12]);
        }
        (meshes, buckets, part_recs, species, mesh_bytes as f64 / 1e6, mat_layout)
    }

    /// Load the meshes and materials and make the pipeline. `info_buf` and `fu_buf` are the
    /// forest's variant table and uniform block (forest/shared.wgsl); `shader` the mesh shader's source.
    pub fn new(ctx: &Ctx, world: &World, info_buf: &wgpu::Buffer, fu_buf: &wgpu::Buffer, shader: &str) -> Self {
        let d = &ctx.device;
        let t0 = crate::now();
        let (meshes, buckets, part_recs, species, megabytes, mat_layout) = Self::load(ctx, world);
        let load_ms = crate::now() - t0;
        let parts_buf = ctx.buffer_with("forest mesh parts", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&part_recs));
        let trees_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("forest mesh trees"), size: (MAX_TREES * std::mem::size_of::<TreeRec>()) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let part_inst_cap = 1 << 20;
        let part_inst = d.create_buffer(&wgpu::BufferDescriptor { label: Some("forest mesh part instances"), size: (part_inst_cap * 8) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let indirect = d.create_buffer(&wgpu::BufferDescriptor { label: Some("forest mesh indirect"), size: (buckets.len().max(1) * 20) as u64, usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let blue = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("forest blue noise"),
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &blue, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            include_bytes!("../near/bluenoise64.bin"),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(64), rows_per_image: Some(64) },
            wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tex = |binding: u32, dim: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false },
            count: None,
        };
        let arr = wgpu::TextureViewDimension::D2Array;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest meshes"),
            entries: &[
                uniform(0),
                uniform(1),
                tex(2, arr),
                tex(3, arr),
                tex(4, arr),
                tex(5, arr),
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                uniform(7),
                storage(8),
                storage(9),
                tex(10, wgpu::TextureViewDimension::D2),
            ],
        });
        let a = world.atlases;
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let blue_view = blue.create_view(&Default::default());
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("forest meshes"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: info_buf.as_entire_binding() },
                view(2, &a.albedo),
                view(3, &a.normal),
                view(4, &a.depth),
                view(5, &a.vis),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: fu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: parts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: trees_buf.as_entire_binding() },
                view(10, &blue_view),
            ],
        });
        let module = ctx.shader("forest meshes", shader);
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("forest meshes"), bind_group_layouts: &[Some(&layout), Some(&mat_layout)], immediate_size: 0 });
        let targets: Vec<Option<wgpu::ColorTargetState>> = G_FORMATS.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })).collect();
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("forest meshes"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout { array_stride: data::VERTEX_BYTES as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint8x4, 2 => Float32x2] }),
                    Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![3 => Uint32x2] }),
                ],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(ctx.depth_state()),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_mesh"), compilation_options: Default::default(), targets: &targets }),
            multiview_mask: None,
            cache: None,
        });
        let has_mesh = meshes.iter().map(|m| m.is_some()).collect();
        let n_buckets = buckets.len();
        Meshes {
            pipeline,
            bind,
            grid: PlantGrid::new(world),
            meshes,
            buckets,
            max_reach_scale: world.variants.iter().map(|v| v.lod_scale).fold(0.0f32, f32::max),
            trees_buf,
            part_inst,
            part_inst_cap,
            indirect,
            indirect_ok: ctx.features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            trees: Vec::new(),
            triples: Vec::new(),
            sorted: Vec::new(),
            draws: Vec::new(),
            counts: vec![0; n_buckets + 1],
            load_ms,
            megabytes,
            species,
            has_mesh,
        }
    }

    /// The plants within the mesh distance, their parts in the frustum and each part's level
    /// (t5_near.rs gather, with its defaults: per-frame dissolve, culling on, k pixels).
    pub fn gather(&mut self, ctx: &Ctx, world: &World, frame: &FrameInfo, lod: f32, band: f32, k: f32) {
        self.trees.clear();
        self.triples.clear();
        self.draws.clear();
        self.sorted.clear();
        if lod <= 0.0 {
            return;
        }
        let cam = frame.cam.pos;
        let (upright, tilted) = (world.scene.upright(), world.scene.tilted());
        let far = lod + 0.5 * band;
        let reach = far * self.max_reach_scale + 24.0;
        let (trees, triples, meshes) = (&mut self.trees, &mut self.triples, &self.meshes);
        self.grid.for_each_near(cam.x, cam.z, reach, |pi| {
            let i = pi as usize;
            let (pos, scale, yaw, up_x, up_z, data) = if i < upright.len() {
                let p = &upright[i];
                (Vec3::from(p.pos), p.scale, p.yaw, 0.0, 0.0, p.data)
            } else {
                let p = &tilted[i - upright.len()];
                (Vec3::from(p.pos), p.scale, p.yaw, p.up_x, p.up_z, p.data)
            };
            let width = world.scene.width_scale(i, scale);
            let axes = Vec3::new(width, scale, width);
            let extent = scale.max(width);
            let vi = variant_of(data);
            let Some(vm) = meshes[vi].as_ref() else { return };
            let v = &world.variants[vi];
            if frame.gap_hides(pos, (v.bmax.x - v.bmin.x) * width * 0.5) { return; }
            if (pos - cam).length_squared() > (far * v.lod_scale + 2.0 * v.radius * extent + 2.0).powi(2) || trees.len() >= MAX_TREES {
                return;
            }
            let rot = plant_rot(yaw, up_x, up_z);
            let centre = pos + rot * (v.center * axes);
            let d = centre.distance(cam);
            let fade = band_fade(lod, band, d / v.lod_scale.max(1e-3));
            if fade <= 0.0 {
                return;
            }
            let r_tree = v.radius * extent;
            let inside = frame.planes.iter().map(|p| p.truncate().dot(centre) + p.w).fold(f32::MAX, f32::min);
            if inside < -r_tree {
                return;
            }
            let whole = inside >= r_tree;
            let slot = trees.len() as u32;
            trees.push(TreeRec { pos: pos.to_array(), scale, yaw, up_x, up_z, fade, data, plant: pi, first_part: vm.first_part, width });
            for (kk, part) in vm.parts.iter().enumerate() {
                let c = pos + rot * (part.centre * axes);
                let r = part.radius * extent;
                if !whole && !frame.sphere_visible(c, r) {
                    continue;
                }
                let dd = (c.distance(cam) - r).max(0.05);
                let allowed = k * dd * frame.pixel_angle / (part.scale * extent).max(1e-6);
                let levels = &vm.levels[part.first_level as usize..(part.first_level + part.level_count) as usize];
                let mut pick = levels[0].1;
                for l in levels {
                    if l.0 <= allowed {
                        pick = l.1;
                    }
                }
                triples.push([pick, slot, vm.first_part + kk as u32]);
            }
        });
        self.counts.iter_mut().for_each(|c| *c = 0);
        for t in &self.triples {
            self.counts[t[0] as usize + 1] += 1;
        }
        for k in 1..self.counts.len() {
            self.counts[k] += self.counts[k - 1];
        }
        self.sorted.resize(self.triples.len(), [0, 0]);
        let mut fill = self.counts.clone();
        for t in &self.triples {
            let at = &mut fill[t[0] as usize];
            self.sorted[*at as usize] = [t[1], t[2]];
            *at += 1;
        }
        for (b, bucket) in self.buckets.iter().enumerate() {
            let (first, end) = (self.counts[b], self.counts[b + 1]);
            if end > first {
                self.draws.push((bucket.variant, DrawArgs { index_count: bucket.index_count, instance_count: end - first, first_index: bucket.first_index, base_vertex: bucket.base_vertex, first_instance: first }));
            }
        }
        if self.sorted.len() > self.part_inst_cap {
            self.part_inst_cap = self.sorted.len().next_power_of_two();
            self.part_inst = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("forest mesh part instances"), size: (self.part_inst_cap * 8) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if !self.trees.is_empty() {
            ctx.queue.write_buffer(&self.trees_buf, 0, bytemuck::cast_slice(&self.trees));
            ctx.queue.write_buffer(&self.part_inst, 0, bytemuck::cast_slice(&self.sorted));
            let args: Vec<DrawArgs> = self.draws.iter().map(|d| d.1).collect();
            ctx.queue.write_buffer(&self.indirect, 0, bytemuck::cast_slice(&args));
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        if self.draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(1, self.part_inst.slice(..));
        let mut bound = u32::MAX;
        for (k, (variant, a)) in self.draws.iter().enumerate() {
            if *variant != bound {
                let vm = self.meshes[*variant as usize].as_ref().unwrap();
                pass.set_vertex_buffer(0, vm.vertices.slice(..));
                pass.set_index_buffer(vm.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.set_bind_group(1, &vm.textures, &[]);
                bound = *variant;
            }
            if self.indirect_ok {
                pass.draw_indexed_indirect(&self.indirect, k as u64 * 20);
            } else {
                pass.draw_indexed(a.first_index..a.first_index + a.index_count, a.base_vertex, a.first_instance..a.first_instance + a.instance_count);
            }
        }
    }

    pub fn stats(&self) -> Vec<(String, f64)> {
        let triangles: f64 = self.draws.iter().map(|d| d.1.index_count as f64 / 3.0 * d.1.instance_count as f64).sum();
        vec![
            ("mesh plants".into(), self.trees.len() as f64),
            ("mesh parts".into(), self.sorted.len() as f64),
            ("mesh triangles".into(), triangles),
            ("mesh draws".into(), self.draws.len() as f64),
            ("mesh megabytes".into(), self.megabytes),
            ("mesh load ms".into(), self.load_ms),
        ]
    }
}
