//! Sun shadows: the desktop engine's shadow ray, traced in WGSL through a software structure.
//!
//! Primary visibility is the baseline's (one camera-facing impostor quad per plant), written to
//! a G-buffer. One full-screen pass then sends, for every pixel of the plants and of the ground,
//! the desktop's shadow ray to the sun: the trees along it come from a 2.5D grid over the terrain
//! (or a BVH, or cascaded shadow maps as the control), and each of them runs impostor.rint's
//! layered march of the atlas frame that faces the sun. The same pass lights the pixel
//! (`shade_plant`; the ground as env.wgsl lights it, with the traced shadow in place of its
//! stand-in).
//!
//! Variants are chosen in the page's address, after `technique=shadows` (web/RESULTS-shadows.md
//! lists them): `sv=grid|bvh|csm|env|none`, `cell=8`, `hmax=0|1|2`, `ns=16`, `f3=1`, `proj=1|2`,
//! `acc=1`, `dist=<m>`, `count=1`, `build=gpu`, ...

use super::{Entry, Technique, World};
use crate::gpu::{Ctx, FrameInfo, HDR_FORMAT};
use crate::pack::variant_of;
use bytemuck::{Pod, Zeroable};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[path = "shadows/build.rs"]
pub(crate) mod build;
#[path = "shadows/csm.rs"]
mod csm;

pub const ENTRY: Entry = Entry {
    name: "shadows",
    about: "the desktop's sun shadow march, traced through a 2.5D tree grid in a full-screen pass",
    atlas_skip_levels: 0,
    keep_atlas_files: false,
    create: |ctx, world| Box::new(Shadows::new(ctx, world)),
};

/// One plant as eight words, shared by the march and the trace. The appended dimensions are
/// zero for benchmark packs, which use the original packed uniform scale.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
    pub pos: [f32; 3],
    /// yaw in the low 16 bits (a full turn = 65536), scale in the high 16 (4.0 = 65535)
    pub yaw_scale: u32,
    pub data: u32,
    /// the up axis of a plant lying on a slope: x and z, snorm16 (0, 0 = upright)
    pub tilt: [i16; 2],
    pub size: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VariantInfo {
    center_radius: [f32; 4],
    frame: [f32; 4],
    atlas: [f32; 4],
    res: [f32; 4],
    trans: [f32; 4],
    bmin: [f32; 4],
    bmax: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub grid: [f32; 4],
    pub dims: [u32; 4],
    pub level_off: [[u32; 4]; 2],
    pub level_n: [[u32; 4]; 2],
    pub opt: [f32; 4],
    pub terr: [f32; 4],
    pub csm: [f32; 4],
    pub cascades: [[[f32; 4]; 4]; 4],
    pub cascade_far: [f32; 4],
}

const MAX_VARIANTS: usize = 64;

/// What the page's address asks for.
#[derive(Clone, Debug)]
pub struct Opts {
    /// grid, bvh, csm, env (the harness's stand-in, through this technique's passes), none
    pub structure: String,
    pub cell: f32,
    /// 0 no height bounds, 1 a top per cell (and the forest's highest top), 2 the pyramid
    pub hmax: u32,
    /// coverage thresholds per march (1: the desktop's single stochastic sample)
    pub ns: u32,
    /// march all three frames around the sun's direction, by weight (0: pick one)
    pub frames3: bool,
    /// 1, 2: the sun-facing frame as a shadow map, looked up instead of marched
    pub project: u32,
    /// average the shadow term over the frames the camera stands still
    pub acc: bool,
    /// traced shadows up to this distance from the camera (m)
    pub dist: f32,
    pub tmax: f32,
    pub count: bool,
    /// the references' height byte (0: off)
    pub hbyte: bool,
    /// with `acc`: move each frame's ray within the pixel's footprint (0: off)
    pub jitter: bool,
    /// where a plant pixel's shadow ray starts: 0 the baseline's parallax estimate, 1 the
    /// desktop's camera march of the frame nearest the view, 2 that march with the desktop's
    /// random frame and threshold (default: 2 with `acc`, else 1)
    pub pos: u32,
    /// experiment: a plant pixel whose camera march finds no surface: 0 the parallax estimate, 1 dark
    pub miss: u32,
    /// experiment: leave the pixel's own plant out of its shadow ray
    pub skip_self: bool,
    /// the terrain's own cast shadow (0: trees only)
    pub terrain: bool,
    /// the level the walk starts at (default: the top)
    pub start: i32,
    pub leaf: u32,
    /// "cpu" (in WASM, once) or "gpu" (a compute pass, every frame)
    pub build: String,
    /// with `build=gpu`: the grid is a square of this side around the camera (0: the whole forest)
    pub window: f32,
    pub cascades: u32,
    pub csm_size: u32,
    pub csm_far: f32,
    pub csm_bias: f32,
}

fn url_query() -> String {
    js_sys::eval("location.search").ok().and_then(|v| v.as_string()).unwrap_or_default()
}

impl Opts {
    fn parse(q: &str) -> Self {
        let get = |key: &str| -> Option<String> { q.trim_start_matches('?').split('&').filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v.to_string()) };
        let num = |key: &str, default: f32| get(key).and_then(|v| v.parse::<f32>().ok()).unwrap_or(default);
        Opts {
            structure: get("sv").unwrap_or_else(|| "grid".into()),
            cell: num("cell", 8.0),
            hmax: num("hmax", 2.0) as u32,
            ns: (num("ns", 16.0) as u32).clamp(1, 32),
            frames3: num("f3", 0.0) > 0.5,
            project: num("proj", 0.0) as u32,
            acc: num("acc", 1.0) > 0.5,
            dist: num("dist", 1e9),
            tmax: num("tmax", 1e4),
            count: num("count", 0.0) > 0.5,
            hbyte: num("hbyte", 1.0) > 0.5,
            jitter: num("jit", 1.0) > 0.5,
            miss: num("miss", 0.0) as u32,
            terrain: num("terr", 0.0) > 0.5,
            skip_self: num("self", 0.0) > 0.5,
            pos: num("pos", if num("acc", 1.0) > 0.5 { 2.0 } else { 1.0 }) as u32,
            start: num("start", 0.0) as i32,
            leaf: (num("leaf", 4.0) as u32).clamp(1, 31),
            build: get("build").unwrap_or_else(|| "cpu".into()),
            window: num("window", 0.0),
            cascades: (num("cascades", 4.0) as u32).clamp(1, 4),
            csm_size: (num("csmsize", 4096.0) as u32).clamp(256, 8192),
            csm_far: num("csmfar", 4000.0),
            csm_bias: num("csmbias", 0.3),
        }
    }

    fn header(&self) -> String {
        let s = match self.structure.as_str() {
            "none" => 0,
            "grid" => 1,
            "bvh" => 2,
            "env" => 3,
            "csm" => 4,
            other => panic!("shadows: no structure named {other} (grid, bvh, csm, env, none)"),
        };
        format!(
            "const OPT_STRUCT: u32 = {s}u;\nconst OPT_NS: u32 = {}u;\nconst OPT_FRAMES3: bool = {};\nconst OPT_PROJECT: u32 = {}u;\nconst OPT_COUNT: bool = {};\nconst OPT_HMAX: u32 = {}u;\nconst OPT_ACC: bool = {};\nconst OPT_HBYTE: bool = {};\nconst OPT_PAIRS: bool = {};
const OPT_JITTER: bool = {};
const OPT_MISS: u32 = {}u;
const OPT_TERRAIN: bool = {};
const OPT_SELF: bool = {};
const OPT_POS: u32 = {}u;\n",
            self.ns, self.frames3, self.project, self.count, self.hmax, self.acc, self.hbyte && self.hmax >= 1, self.structure == "grid" && self.build == "gpu", self.jitter, self.miss, self.terrain, self.skip_self, self.pos
        )
    }
}

pub fn now_ms() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
}

fn pack_yaw_scale(yaw: f32, scale: f32) -> u32 {
    let turn = (yaw / std::f32::consts::TAU).rem_euclid(1.0);
    let y = ((turn * 65536.0).round() as u32) & 0xFFFF;
    let s = ((scale / 4.0).clamp(0.0, 1.0) * 65535.0).round() as u32;
    y | s << 16
}

pub struct Shadows {
    opts: Opts,
    gbuffer: wgpu::RenderPipeline,
    gbuffer_bind: wgpu::BindGroup,
    g_views: [wgpu::TextureView; 4],
    resolve: wgpu::RenderPipeline,
    bind0: wgpu::BindGroup,
    bind1: wgpu::BindGroup,
    bind2: [wgpu::BindGroup; 2],
    history: [wgpu::TextureView; 2],
    instances: wgpu::Buffer,
    count: u32,
    params: Params,
    params_buf: wgpu::Buffer,
    counters: wgpu::Buffer,
    counters_read: wgpu::Buffer,
    counters_busy: Rc<Cell<bool>>,
    counters_copied: bool,
    counted: Rc<RefCell<[u32; 16]>>,
    csm: Option<csm::Cascades>,
    gpu_build: Option<build::GpuGrid>,
    facts: Vec<(String, f64)>,
}

impl Shadows {
    fn new(ctx: &Ctx, world: &World) -> Self {
        let d = &ctx.device;
        let opts = Opts::parse(&url_query());
        assert!(world.variants.len() <= MAX_VARIANTS, "the variant table holds {MAX_VARIANTS}");
        let mut facts: Vec<(String, f64)> = Vec::new();

        // ---- every plant of the scene, in the pack's order (the baseline's buffer)
        let (upright, tilted) = (world.scene.upright(), world.scene.tilted());
        let mut inst: Vec<Instance> = Vec::with_capacity(upright.len() + tilted.len());
        inst.extend(upright.iter().map(|p| Instance { pos: p.pos, yaw_scale: pack_yaw_scale(p.yaw, p.scale), data: p.data, tilt: [0, 0], size: [0.0; 2] }));
        let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        inst.extend(tilted.iter().map(|p| Instance { pos: p.pos, yaw_scale: pack_yaw_scale(p.yaw, p.scale), data: p.data, tilt: [q(p.up_x), q(p.up_z)], size: [0.0; 2] }));
        debug_assert!(inst.iter().all(|i| variant_of(i.data) < world.variants.len()));
        let count = inst.len() as u32;
        let instances = ctx.buffer_with("shadows instances", wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&inst));

        // ---- per variant
        let mut infos = [VariantInfo::zeroed(); MAX_VARIANTS];
        for (i, (v, a)) in world.variants.iter().zip(&world.atlases.places).enumerate() {
            infos[i] = VariantInfo {
                center_radius: [v.center.x, v.center.y, v.center.z, v.radius],
                frame: [v.frame_half[0], v.frame_half[1], v.cull, v.class()],
                atlas: [a.uv_scale[0], a.uv_scale[1], v.grid as f32, a.mips as f32],
                res: [a.res[0], a.res[1], a.layer as f32, 0.0],
                trans: [v.impostor_trans[0], v.impostor_trans[1], v.impostor_trans[2], 0.0],
                bmin: [v.bmin.x, v.bmin.y, v.bmin.z, 0.0],
                bmax: [v.bmax.x, v.bmax.y, v.bmax.z, 0.0],
            };
        }
        let info_buf = ctx.buffer_with("shadows variants", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&infos));

        // ---- the structure the shadow rays walk
        let mut params = Params::zeroed();
        params.opt = [opts.dist, 0.0, opts.tmax, 0.0];
        let storage = wgpu::BufferUsages::STORAGE;
        let dummy = |label: &str| ctx.buffer_with(label, storage, &[0u8; 64]);
        let (mut cell_start, mut cell_items, mut cell_hmax, mut bvh_nodes) = (None, None, None, None);
        let mut gpu_build = None;
        let boxes = build::plant_boxes(&inst, world.variants);
        match opts.structure.as_str() {
            "grid" if opts.build == "gpu" => {
                let g = build::GpuGrid::new(ctx, &opts, &boxes, &instances, &info_buf, &mut params, &mut facts);
                cell_start = Some(g.cell_start.clone());
                cell_items = Some(g.cell_items.clone());
                cell_hmax = Some(g.cell_hmax.clone());
                gpu_build = Some(g);
            }
            "grid" => {
                let t0 = now_ms();
                let g = build::Grid::build(&boxes, opts.cell);
                facts.push(("grid build ms (CPU, in WASM)".into(), now_ms() - t0));
                facts.push(("grid cells per side".into(), g.n as f64));
                facts.push(("grid levels".into(), g.levels as f64));
                facts.push(("grid tree references".into(), g.items.len() as f64));
                facts.push(("grid references per plant".into(), g.items.len() as f64 / count.max(1) as f64));
                facts.push(("grid occupied cells".into(), g.occupied as f64));
                facts.push(("grid most trees in a cell".into(), g.most as f64));
                facts.push(("grid megabytes".into(), (g.start.len() * 4 + g.items.len() * 4 + g.hmax.len() * 4) as f64 / 1e6));
                g.params(&mut params, opts.start);
                cell_start = Some(ctx.buffer_with("grid cell starts", storage, bytemuck::cast_slice(&g.start)));
                cell_items = Some(ctx.buffer_with("grid tree references", storage, bytemuck::cast_slice(&g.items)));
                cell_hmax = Some(ctx.buffer_with("grid cell tops", storage, bytemuck::cast_slice(&g.hmax)));
            }
            "bvh" => {
                let t0 = now_ms();
                let b = build::Bvh::build(&boxes, opts.leaf);
                facts.push(("bvh build ms (CPU, in WASM)".into(), now_ms() - t0));
                facts.push(("bvh nodes".into(), (b.nodes.len() / 8) as f64));
                facts.push(("bvh megabytes".into(), (b.nodes.len() * 4 + b.items.len() * 4) as f64 / 1e6));
                params.dims[2] = (b.nodes.len() / 8) as u32;
                cell_items = Some(ctx.buffer_with("bvh items", storage, bytemuck::cast_slice(&b.items)));
                bvh_nodes = Some(ctx.buffer_with("bvh nodes", storage, bytemuck::cast_slice(&b.nodes)));
            }
            _ => {}
        }
        drop(boxes);
        drop(inst);
        let cell_start = cell_start.unwrap_or_else(|| dummy("no cell starts"));
        let cell_items = cell_items.unwrap_or_else(|| dummy("no items"));
        let cell_hmax = cell_hmax.unwrap_or_else(|| dummy("no cell tops"));
        let bvh_nodes = bvh_nodes.unwrap_or_else(|| dummy("no bvh"));

        // ---- the G-buffer
        let (w, h) = (ctx.targets.width, ctx.targets.height);
        let target = |label: &str, format: wgpu::TextureFormat| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        const G_FORMATS: [wgpu::TextureFormat; 4] = [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::R32Uint];
        let g_views = [target("g albedo", G_FORMATS[0]), target("g normal", G_FORMATS[1]), target("g visibility", G_FORMATS[2]), target("g plant", G_FORMATS[3])];
        let history = [target("shadow term a", wgpu::TextureFormat::R16Float), target("shadow term b", wgpu::TextureFormat::R16Float)];

        let tex = |binding: u32, dim: wgpu::TextureViewDimension, ty: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: ty, view_dimension: dim, multisampled: false },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let raw = wgpu::TextureSampleType::Float { filterable: false };
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let store = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let sampler = |binding: u32, ty: wgpu::SamplerBindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(ty), count: None };
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let a = world.atlases;
        let d2a = wgpu::TextureViewDimension::D2Array;
        let d2 = wgpu::TextureViewDimension::D2;

        // ---- pass 1: the plants into the G-buffer
        let g_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadows gbuffer"),
            entries: &[uniform(0), uniform(1), tex(2, d2a, float), tex(3, d2a, float), tex(4, d2a, float), tex(5, d2a, float), sampler(6, wgpu::SamplerBindingType::Filtering)],
        });
        let gbuffer_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadows gbuffer"),
            layout: &g_layout,
            entries: &[
                buf(0, &ctx.frame_buffer),
                buf(1, &info_buf),
                view(2, &a.albedo),
                view(3, &a.normal),
                view(4, &a.depth),
                view(5, &a.vis),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&a.sampler) },
            ],
        });
        let g_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadows gbuffer"), bind_group_layouts: &[Some(&g_layout)], immediate_size: 0 });
        let g_module = ctx.shader("shadows gbuffer", include_str!("shadows/gbuffer.wgsl"));
        let g_targets: Vec<Option<wgpu::ColorTargetState>> = G_FORMATS.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })).collect();
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Uint32, 3 => Snorm16x2],
        };
        let gbuffer = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadows gbuffer"),
            layout: Some(&g_pl),
            vertex: wgpu::VertexState { module: &g_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(instance_layout.clone())] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(ctx.depth_state()),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &g_module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &g_targets }),
            multiview_mask: None,
            cache: None,
        });

        // ---- the control: cascaded shadow maps of the impostors
        let csm = (opts.structure == "csm").then(|| csm::Cascades::new(ctx, &opts, &instances, &info_buf, world, instance_layout, &mut facts));

        // ---- the terrain as the resolve pass reads it: the mesh's vertex normals and water depth
        let terrain = world.terrain;
        let n = terrain.n;
        let mut nrm = vec![0u8; n * n * 4];
        let mut hd = vec![0f32; n * n * 2];
        for j in 0..n {
            for i in 0..n {
                let k = j * n + i;
                let (il, ir, jd, ju) = (i.saturating_sub(1), (i + 1).min(n - 1), j.saturating_sub(1), (j + 1).min(n - 1));
                // (env.rs, which has it from world.rs World::mesh)
                let dx = (terrain.heights[j * n + ir] - terrain.heights[j * n + il]) / (terrain.xs[ir] - terrain.xs[il]).max(1e-3);
                let dz = (terrain.heights[ju * n + i] - terrain.heights[jd * n + i]) / (terrain.xs[ju] - terrain.xs[jd]).max(1e-3);
                let nv = glam::Vec3::new(-dx, 1.0, -dz).normalize();
                let q8 = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                nrm[k * 4..k * 4 + 4].copy_from_slice(&[q8(nv.x), q8(nv.y), q8(nv.z), q8(terrain.bank[k] as f32 / 255.0)]);
                hd[k * 2] = terrain.heights[k];
                hd[k * 2 + 1] = terrain.depth[k];
            }
        }
        let grid_tex = |label: &str, format: wgpu::TextureFormat, texel: u32, data: &[u8], side: u32| {
            let size = wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 };
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * texel), rows_per_image: Some(side) },
                size,
            );
            t.create_view(&Default::default())
        };
        let terr_nrm = grid_tex("terrain normals", wgpu::TextureFormat::Rgba8Snorm, 4, &nrm, n as u32);
        let terr_hd = grid_tex("terrain heights", wgpu::TextureFormat::Rg32Float, 8, bytemuck::cast_slice(&hd), n as u32);
        drop((nrm, hd));
        // (which vertex a coordinate is at: a table every 2 m, finer than the mesh's 3 m cells)
        const LUT_STEP: f32 = 2.0;
        let lut_n = (2.0 * terrain.half / LUT_STEP).ceil() as usize + 1;
        let lut: Vec<u32> = (0..lut_n)
            .map(|k| {
                let x = -terrain.half + k as f32 * LUT_STEP;
                (terrain.xs.partition_point(|&c| c <= x).clamp(1, n - 1) - 1) as u32
            })
            .collect();
        params.terr = [terrain.half, LUT_STEP, n as f32, lut_n as f32];
        // (the highest ground or water: a shadow ray above it is clear of the terrain)
        params.opt[1] = terrain.heights.iter().zip(&terrain.depth).map(|(h, w)| h + w).fold(f32::MIN, f32::max) + 1.0;
        let terr_xs = ctx.buffer_with("terrain coordinates", storage, bytemuck::cast_slice(&terrain.xs));
        let terr_lut = ctx.buffer_with("terrain index table", storage, bytemuck::cast_slice(&lut));
        let res = world.scene.far_res as u32;
        let far_mask = grid_tex("far mask", wgpu::TextureFormat::Rgba8Unorm, 4, world.scene.far_mask(), res);
        let mask_sampler = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("mask sampler"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });

        // ---- pass 2: trace and light
        let params_buf = ctx.buffer_with("shadows params", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&params));
        let counters = d.create_buffer(&wgpu::BufferDescriptor { label: Some("shadow counters"), size: 64, usage: storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let counters_read = d.create_buffer(&wgpu::BufferDescriptor { label: Some("shadow counters readback"), size: 64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let depth_only = wgpu::TextureSampleType::Depth;
        let l0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadows resolve 0"),
            entries: &[
                uniform(0),
                uniform(1),
                uniform(2),
                tex(3, d2, depth_only),
                tex(4, d2, float),
                tex(5, d2, float),
                tex(6, d2, float),
                tex(7, d2, wgpu::TextureSampleType::Uint),
                tex(8, d2a, float),
                sampler(9, wgpu::SamplerBindingType::Filtering),
                store(10, true),
            ],
        });
        let l1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadows resolve 1"),
            entries: &[store(0, true), store(1, true), store(2, true), store(3, true), store(4, false), tex(5, d2a, depth_only), sampler(6, wgpu::SamplerBindingType::Comparison)],
        });
        let l2 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadows resolve 2"),
            entries: &[tex(0, d2, float), sampler(1, wgpu::SamplerBindingType::Filtering), tex(2, d2, float), tex(3, d2, raw), store(4, true), store(5, true), tex(6, d2, float)],
        });
        let bind0 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadows resolve 0"),
            layout: &l0,
            entries: &[
                buf(0, &ctx.frame_buffer),
                buf(1, &info_buf),
                buf(2, &params_buf),
                view(3, &ctx.targets.depth_view),
                view(4, &g_views[0]),
                view(5, &g_views[1]),
                view(6, &g_views[2]),
                view(7, &g_views[3]),
                view(8, &a.depth),
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                buf(10, &instances),
            ],
        });
        let no_map = csm::dummy_map(ctx);
        let (map_view, map_sampler) = csm.as_ref().map_or((&no_map.0, &no_map.1), |c| (&c.array_view, &c.compare));
        let bind1 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadows resolve 1"),
            layout: &l1,
            entries: &[
                buf(0, &cell_start),
                buf(1, &cell_items),
                buf(2, &cell_hmax),
                buf(3, &bvh_nodes),
                buf(4, &counters),
                view(5, map_view),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(map_sampler) },
            ],
        });
        let bind2 = [1usize, 0].map(|old| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadows resolve 2"),
                layout: &l2,
                entries: &[
                    view(0, &far_mask),
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&mask_sampler) },
                    view(2, &terr_nrm),
                    view(3, &terr_hd),
                    buf(4, &terr_xs),
                    buf(5, &terr_lut),
                    view(6, &history[old]),
                ],
            })
        });
        let r_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadows resolve"), bind_group_layouts: &[Some(&l0), Some(&l1), Some(&l2)], immediate_size: 0 });
        let source = format!("{}{}", opts.header(), include_str!("shadows/resolve.wgsl"));
        let r_module = ctx.shader("shadows resolve", &source);
        let resolve = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadows resolve"),
            layout: Some(&r_pl),
            vertex: wgpu::VertexState { module: &r_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &r_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R16Float, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        Shadows {
            opts,
            gbuffer,
            gbuffer_bind,
            g_views,
            resolve,
            bind0,
            bind1,
            bind2,
            history,
            instances,
            count,
            params,
            params_buf,
            counters,
            counters_read,
            counters_busy: Default::default(),
            counters_copied: false,
            counted: Default::default(),
            csm,
            gpu_build,
            facts,
        }
    }
}

impl Technique for Shadows {
    fn render(&mut self, ctx: &Ctx, _world: &World, frame: &FrameInfo, enc: &mut wgpu::CommandEncoder) {
        // the counters of the frame before last, now that it has been submitted
        if self.opts.count && self.counters_copied && !self.counters_busy.get() {
            self.counters_busy.set(true);
            self.counters_copied = false;
            let (busy, counted, read) = (self.counters_busy.clone(), self.counted.clone(), self.counters_read.clone());
            self.counters_read.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    if let Ok(data) = read.slice(..).get_mapped_range() {
                        counted.borrow_mut().copy_from_slice(bytemuck::cast_slice(&data[..]));
                    }
                    read.unmap();
                }
                busy.set(false);
            });
        }
        if self.opts.count {
            ctx.queue.write_buffer(&self.counters, 0, &[0u8; 64]);
        }
        if let Some(c) = &mut self.csm {
            c.place(ctx, frame, &mut self.params);
            ctx.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        }
        if let Some(g) = &mut self.gpu_build {
            if g.encode(ctx, enc, frame.cam.pos, &mut self.params) {
                ctx.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
            }
        }

        {
            let clear = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadows gbuffer"),
                color_attachments: &[clear(&self.g_views[0]), clear(&self.g_views[1]), clear(&self.g_views[2]), clear(&self.g_views[3])],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("plants"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.gbuffer);
            pass.set_bind_group(0, &self.gbuffer_bind, &[]);
            pass.set_vertex_buffer(0, self.instances.slice(..));
            pass.draw(0..4, 0..self.count);
        }
        if let Some(c) = &self.csm {
            c.draw(ctx, enc, &self.instances, self.count);
        }
        {
            let new = (frame.index % 2) as usize;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadows resolve"),
                color_attachments: &[
                    Some(ctx.hdr_attachment()),
                    Some(wgpu::RenderPassColorAttachment { view: &self.history[new], depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store } }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: ctx.timer.render("shadows"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.bind0, &[]);
            pass.set_bind_group(1, &self.bind1, &[]);
            // (bind2[k] reads the history that frame k did not write)
            pass.set_bind_group(2, &self.bind2[new], &[]);
            pass.draw(0..3, 0..1);
        }
        if self.opts.count && !self.counters_busy.get() {
            enc.copy_buffer_to_buffer(&self.counters, 0, &self.counters_read, 0, 64);
            self.counters_copied = true;
        }
    }

    fn stats(&self) -> Vec<(String, f64)> {
        let mut out = vec![("instances drawn".into(), self.count as f64)];
        out.extend(self.facts.iter().cloned());
        if let Some(g) = &self.gpu_build {
            out.extend(g.stats());
        }
        if self.opts.count {
            let c = *self.counted.borrow();
            let rays = c[9].max(1) as f64;
            out.push(("pixels lit".into(), c[0] as f64));
            out.push(("shadow rays".into(), c[9] as f64));
            out.push(("walk steps per ray".into(), c[1] as f64 / rays));
            out.push(("cells or leaves read per ray".into(), c[2] as f64 / rays));
            out.push(("tree references per ray".into(), c[3] as f64 / rays));
            out.push(("trees entered per ray".into(), c[4] as f64 / rays));
            out.push(("frames marched per ray".into(), c[5] as f64 / rays));
            out.push(("atlas texels read per ray".into(), c[6] as f64 / rays));
            out.push(("most walk steps of a ray".into(), c[7] as f64));
            out.push(("most trees entered by a ray".into(), c[8] as f64));
            out.push(("plant pixels".into(), c[11] as f64));
            out.push(("plant pixels the camera march passed through".into(), c[10] as f64));
        }
        out
    }
}
