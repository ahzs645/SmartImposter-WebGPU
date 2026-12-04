//! The far field: the trees that cover two pixels or fewer, drawn by a compute-shader point and
//! micro-splat rasteriser instead of a quad or a box each (web/RESULTS-far.md has the
//! experiments and what they found).
//!
//! The trees that can ever be that small are kept as compact records sorted into square tiles,
//! each tile's records in an order whose every prefix is evenly spread, so that level of detail
//! is a count per tile. Per frame: tiles are culled (frustum, the far field's nearest distance,
//! the terrain's depth pyramid) into a list of items of 64 records; a compute pass tests every
//! pixel sample inside each tree's view rectangle and keeps the nearest per pixel with a 32-bit
//! atomic on the depth; a second pass writes which tree that was; one full-screen pass lights
//! each pixel's tree. Trees larger than the handover size are drawn by a stand-in (quads with
//! the same per-sample test): another session builds the real march for them.
//!
//! One build of the shaders per experiment: the page's `far=` parameter is a list of
//! `key:value` pairs (`Config::parse`), turned into WGSL constants. `tools/far_run.py` runs
//! one.

use super::{Entry, Technique, World};
use crate::gpu::{Camera, Ctx, FrameInfo, FrameUniform, HDR_FORMAT};
use crate::pack::{Upright, KIND_TREE};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::cell::RefCell;
use std::rc::Rc;

pub const ENTRY: Entry = Entry {
    name: "far",
    about: "far field: tile-culled compute point / micro-splat rasteriser with 32-bit atomics, visibility-buffer resolve",
    atlas_skip_levels: 0,
    keep_atlas_files: false,
    create: |ctx, world| Box::new(Far::new(ctx, world)),
};

const MAX_VARIANTS: usize = 64;
const RANK_BITS: u32 = 13;
const HGRID: usize = 17;

// ------------------------------------------------------------------------------------ config

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rast {
    /// compute: depth, then the tree; a full-screen resolve lights it (visibility buffer)
    C2v,
    /// compute: depth, then the lit colour; a full-screen pass copies it
    C2c,
    /// compute: one pass, 8 bits of depth and 24 of record index in one word; resolve
    C1p,
    /// hardware point list (the control)
    Hwp,
    /// hardware one-pixel quads (the control)
    Hwq,
}

impl Rast {
    fn name(self) -> &'static str {
        match self {
            Rast::C2v => "c2v",
            Rast::C2c => "c2c",
            Rast::C1p => "c1p",
            Rast::Hwp => "hwp",
            Rast::Hwq => "hwq",
        }
    }
    fn global_ids(self) -> bool {
        matches!(self, Rast::C1p | Rast::Hwp | Rast::Hwq)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Order {
    Scene,
    Hash,
    Bayer,
    Elim,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cull {
    None,
    Cpu,
    Gpu,
    Hiz,
}

#[derive(Clone, Debug)]
struct Config {
    rast: Vec<Rast>,
    /// every tree is a point, whatever its size (the rasterisers' timing runs)
    all: bool,
    /// handover: crown frame width in pixels under which a tree is the far field's
    hand: f32,
    /// half width of the handover band, as a fraction of `hand`
    xf: f32,
    /// draw the nearer trees with the stand-in
    mid: bool,
    /// move the sample point in the pixel every frame (Halton)
    jitter: bool,
    /// average this many frames while the camera stands still (1: none)
    acc: u32,
    /// 0 the view's texel, 1 the view's mean texel, 2 the lit table, 3 a flat colour
    col: u32,
    /// 0 sample points in the tree's rectangle, 1 a point with probability = area, 2 a bare point
    est: u32,
    /// 0 white per (pixel, frame, tree), 1 without the frame, 2 golden ratio in time, 3 that with gradient noise in space
    noise: u32,
    /// 0 one of three views by chance, 1 the nearest
    view: u32,
    parallax: u32,
    /// 0 none, 1 a prefix of the tile's order, 2 the desktop's levels and dissolve
    thin: u32,
    /// 0 by distance (the desktop's curve), 1 by size
    sched: u32,
    /// 0 the last kept trees shrink, 1 they dissolve by chance, 2 they pop
    fade: u32,
    /// kept trees grow to cover what the dropped ones did
    comp: bool,
    contrast: f32,
    thin_base: f32,
    thin_near: f32,
    thin_t: f32,
    order: Order,
    cull: Cull,
    rec: u32,
    /// show which pixels the far field drew, not the picture
    mask: bool,
    tile: f32,
    bins: u32,
    self_shadow: bool,
    /// measure how much the picture changes from frame to frame, and post it beside the run's results
    metric: bool,
}

fn page_query() -> String {
    let get = |o: &wasm_bindgen::JsValue, k: &str| js_sys::Reflect::get(o, &wasm_bindgen::JsValue::from_str(k)).ok();
    let search = get(&js_sys::global(), "location").and_then(|l| get(&l, "search")).and_then(|s| s.as_string()).unwrap_or_default();
    js_sys::decode_uri_component(&search).ok().and_then(|s| s.as_string()).unwrap_or(search)
}

fn query_value(query: &str, name: &str) -> Option<String> {
    query.trim_start_matches('?').split('&').find_map(|kv| kv.strip_prefix(name).and_then(|v| v.strip_prefix('=')).map(|v| v.to_string()))
}

impl Config {
    fn parse(text: &str) -> Config {
        let mut c = Config {
            rast: vec![Rast::C2v],
            all: false,
            hand: 2.0,
            xf: 0.25,
            mid: true,
            jitter: false,
            acc: 1,
            col: 0,
            est: 0,
            noise: 1,
            view: 0,
            parallax: 0,
            thin: 0,
            sched: 0,
            fade: 0,
            comp: false,
            contrast: 0.0,
            thin_base: 2443.4,
            thin_near: 6000.0,
            thin_t: 0.3,
            order: Order::Bayer,
            cull: Cull::Gpu,
            rec: 8,
            mask: false,
            tile: 256.0,
            bins: 32,
            self_shadow: false,
            metric: false,
        };
        for kv in text.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once(':').unwrap_or((kv, "1"));
            let f = || v.parse::<f32>().unwrap_or_else(|_| panic!("far: {k} needs a number, not {v}"));
            let on = v != "0";
            match k {
                "rast" => {
                    c.rast = v
                        .split('+')
                        .map(|r| match r {
                            "c2v" => Rast::C2v,
                            "c2c" => Rast::C2c,
                            "c1p" => Rast::C1p,
                            "hwp" => Rast::Hwp,
                            "hwq" => Rast::Hwq,
                            _ => panic!("far: no rasteriser {r}"),
                        })
                        .collect()
                }
                "all" => c.all = on,
                "hand" => c.hand = f(),
                "xf" => c.xf = f(),
                "mid" => c.mid = on,
                "jit" => c.jitter = on,
                "acc" => c.acc = (f() as u32).max(1),
                "col" => c.col = ["texel", "mean", "table", "flat"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no colour {v}")) as u32,
                "est" => c.est = ["sample", "prob", "point"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no estimator {v}")) as u32,
                "noise" => c.noise = ["white", "static", "gr", "ign"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no noise {v}")) as u32,
                "view" => c.view = ["chance", "nearest"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no view {v}")) as u32,
                "parallax" => c.parallax = f() as u32,
                "thin" => c.thin = ["none", "prefix", "desk"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no thinning {v}")) as u32,
                "sched" => c.sched = ["dist", "size", "ramp"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no schedule {v}")) as u32,
                "fade" => c.fade = ["shrink", "chance", "pop"].iter().position(|n| *n == v).unwrap_or_else(|| panic!("far: no fade {v}")) as u32,
                "comp" => c.comp = on,
                "contrast" => c.contrast = f(),
                "tbase" => c.thin_base = f(),
                "tnear" => c.thin_near = f(),
                "tfade" => c.thin_t = f(),
                "order" => {
                    c.order = match v {
                        "scene" => Order::Scene,
                        "hash" => Order::Hash,
                        "bayer" => Order::Bayer,
                        "elim" => Order::Elim,
                        _ => panic!("far: no order {v}"),
                    }
                }
                "cull" => {
                    c.cull = match v {
                        "none" => Cull::None,
                        "cpu" => Cull::Cpu,
                        "gpu" => Cull::Gpu,
                        "hiz" => Cull::Hiz,
                        _ => panic!("far: no culling {v}"),
                    }
                }
                "rec" => c.rec = f() as u32,
                "mask" => c.mask = on,
                "tile" => c.tile = f(),
                "bins" => c.bins = f() as u32,
                "ss" => c.self_shadow = on,
                "metric" => c.metric = on,
                _ => panic!("far: no setting {k}"),
            }
        }
        if c.all {
            c.est = 2;
            c.mid = false;
        }
        if c.est != 0 {
            c.mid = c.mid && c.est == 1;
        }
        assert!(matches!(c.rec, 24 | 16 | 8 | 4), "far: records of 24, 16, 8 or 4 bytes");
        if c.rast.iter().any(|r| r.global_ids()) {
            assert!(c.rec >= 16 && c.all && c.thin == 0, "far: the hardware and packed rasterisers take whole-scene records (rec:16 or 24) as bare points (all:1), not thinned");
        }
        if c.sched == 1 && c.thin_base > 100.0 {
            c.thin_base = 1.0;
        }
        c
    }

    fn global_ids(&self) -> bool {
        self.rast.iter().any(|r| r.global_ids())
    }

    /// The constants in front of every shader of the technique. `mid`: for the stand-in, which
    /// is neither thinned nor a point.
    fn header(&self, mid: bool) -> String {
        let b = |v: bool| if v { "true" } else { "false" };
        let est = if mid { 0 } else { self.est };
        let thin = if mid { 0 } else { self.thin };
        let col = if mid { if self.col == 3 { 3 } else { 0 } } else { self.col };
        format!(
            "const REC: u32 = {}u;\nconst EST: u32 = {}u;\nconst COL: u32 = {}u;\nconst NOISE: u32 = {}u;\nconst VIEW: u32 = {}u;\nconst PARALLAX: i32 = {};\nconst THIN: u32 = {}u;\nconst SCHED: u32 = {}u;\nconst FADE: u32 = {}u;\nconst COMP: bool = {};\nconst CONTRAST: bool = {};\nconst ALL: bool = {};\nconst ID_GLOBAL: bool = {};\nconst MASK: bool = {};\nconst HIZ: bool = {};\nconst MAX_SPAN: i32 = {};\n",
            self.rec,
            est,
            col,
            self.noise,
            self.view,
            self.parallax,
            thin,
            self.sched,
            self.fade,
            b(self.comp && !mid),
            b(self.contrast > 0.0 && !mid),
            b(self.all && !mid),
            b(self.global_ids() && !mid),
            b(self.mask && !mid),
            b(self.cull == Cull::Hiz),
            if self.comp { 48 } else { ((self.hand * (1.0 + self.xf) * 2.6).ceil() as i32 + 2).clamp(4, 48) }
        )
    }
}

// ------------------------------------------------------------------------------- GPU structs

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VariantInfo {
    center_radius: [f32; 4],
    frame: [f32; 4],
    atlas: [f32; 4],
    res: [f32; 4],
    trans: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct TileInfo {
    base: u32,
    count: u32,
    y0: f32,
    yscale: f32,
    lo: f32,
    hi: f32,
    far_min: f32,
    wmax: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FarU {
    jitter: [f32; 4],
    grid: [f32; 4],
    thin: [f32; 4],
    quant: [f32; 4],
    misc: [u32; 4],
    planes: [[f32; 4]; 5],
}

/// The baseline's instance (t0_baseline.rs), for the plants that lie on a slope.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BaseInstance {
    pos: [f32; 3],
    yaw_scale: u32,
    data: u32,
    tilt: [i16; 2],
}

// --------------------------------------------------------------------------------- ordering

fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
    (word >> 22) ^ word
}

/// The place of cell (i, j) in the ordered-dither order of a 2^bits square: every prefix of
/// the order is spread as evenly over the square as a prefix can be, and the first 1 / 4^k of
/// it is every 2^k-th cell both ways.
fn bayer(i: u32, j: u32, bits: u32) -> u32 {
    let mut v = 0;
    for b in 0..bits {
        let (x, y) = ((i >> b) & 1, (j >> b) & 1);
        v = (v << 2) | ((x ^ y) << 1) | y;
    }
    v
}

/// Weighted sample elimination (Yuksel 2015) run as a progressive order: the set is halved
/// again and again, each time removing the point with the largest weight (the sum over its
/// neighbours within 2 r of (1 - d / 2r)^8, r the largest disc radius the target count could
/// have), and the order is the removals reversed. `pts`: positions in the tile; returns the
/// order as indices into it.
fn eliminate(pts: &[[f32; 2]], side: f32) -> Vec<u32> {
    let n = pts.len();
    let mut alive: Vec<u32> = (0..n as u32).collect();
    let mut removed: Vec<u32> = Vec::with_capacity(n);
    // (the ground the points stand on: the 16 m cells that hold one)
    let cells = (side / 16.0).ceil() as usize;
    let mut occ = vec![false; cells * cells];
    for p in pts {
        occ[((p[1] / 16.0) as usize).min(cells - 1) * cells + ((p[0] / 16.0) as usize).min(cells - 1)] = true;
    }
    let area = occ.iter().filter(|o| **o).count() as f32 * 256.0;
    let mut weight = vec![0f32; n];
    let mut stamp = vec![0u32; n];
    let mut dead = vec![false; n];
    while alive.len() > 4 {
        let target = alive.len().div_ceil(2);
        let r = (area / (2.0 * 3f32.sqrt() * target as f32)).sqrt();
        let reach = 2.0 * r;
        let g = ((side / reach).ceil() as usize).clamp(1, 512);
        let cell = |p: [f32; 2]| (((p[0] / side * g as f32) as usize).min(g - 1), ((p[1] / side * g as f32) as usize).min(g - 1));
        let mut start = vec![0u32; g * g + 1];
        for &i in &alive {
            let (x, y) = cell(pts[i as usize]);
            start[y * g + x + 1] += 1;
        }
        for k in 0..g * g {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut bucket = vec![0u32; alive.len()];
        for &i in &alive {
            let (x, y) = cell(pts[i as usize]);
            bucket[fill[y * g + x] as usize] = i;
            fill[y * g + x] += 1;
        }
        let w = |a: [f32; 2], b: [f32; 2]| -> f32 {
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            if d >= reach {
                0.0
            } else {
                (1.0 - d / reach).powi(8)
            }
        };
        let near = |i: u32, f: &mut dyn FnMut(u32)| {
            let (x, y) = cell(pts[i as usize]);
            for yy in y.saturating_sub(1)..=(y + 1).min(g - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(g - 1) {
                    for &j in &bucket[start[yy * g + xx] as usize..start[yy * g + xx + 1] as usize] {
                        if j != i {
                            f(j);
                        }
                    }
                }
            }
        };
        let mut heap = std::collections::BinaryHeap::with_capacity(alive.len() * 2);
        for &i in &alive {
            let mut s = 0.0;
            near(i, &mut |j| s += w(pts[i as usize], pts[j as usize]));
            weight[i as usize] = s;
            stamp[i as usize] += 1;
            heap.push((s.to_bits(), stamp[i as usize], i));
        }
        let mut left = alive.len();
        while left > target {
            let Some((_, st, i)) = heap.pop() else { break };
            if dead[i as usize] || st != stamp[i as usize] {
                continue;
            }
            dead[i as usize] = true;
            removed.push(i);
            left -= 1;
            let mut touched: Vec<u32> = Vec::new();
            near(i, &mut |j| {
                if !dead[j as usize] {
                    touched.push(j);
                }
            });
            for j in touched {
                let d = w(pts[i as usize], pts[j as usize]);
                if d > 0.0 {
                    weight[j as usize] = (weight[j as usize] - d).max(0.0);
                    stamp[j as usize] += 1;
                    heap.push((weight[j as usize].to_bits(), stamp[j as usize], j));
                }
            }
        }
        alive.retain(|i| !dead[*i as usize]);
    }
    alive.extend(removed.iter().rev());
    alive
}

// ------------------------------------------------------------------------------- the technique

struct RastSet {
    kind: Rast,
    labels: [String; 3],
}

pub struct Far {
    cfg: Config,
    /// (technique `forest`) leave the full-screen resolve out: the caller resolves into its own targets
    pub(crate) skip_resolve: bool,
    /// (technique `forest`) what its own resolve needs: the far field's layout, bind groups and shader constants
    pub(crate) pl_draw: wgpu::PipelineLayout,
    pub(crate) header: String,
    /// per variant: whether it has far-field records
    pub(crate) far_capable: Vec<bool>,
    // data
    tiles: Vec<TileInfo>,
    tile_side: u32,
    tile_origin: f32,
    records: u32,
    record_bytes: u64,
    items_all: u32,
    pub(crate) quant: [f32; 2],
    pixel_angle: f32,
    build_ms: f64,
    order_ms: f64,
    height_error: f32,
    // GPU
    far_u: wgpu::Buffer,
    pub(crate) bind0: wgpu::BindGroup,
    bind_raster: [wgpu::BindGroup; 4],
    pub(crate) bind_draw: [wgpu::BindGroup; 3],
    bind_cull: wgpu::BindGroup,
    raster: wgpu::ComputePipeline,
    depth_from_texture: wgpu::ComputePipeline,
    cull: Option<wgpu::ComputePipeline>,
    resolve: wgpu::RenderPipeline,
    hw_point: Option<wgpu::RenderPipeline>,
    hw_quad: Option<wgpu::RenderPipeline>,
    items: wgpu::Buffer,
    counter: wgpu::Buffer,
    args: wgpu::Buffer,
    depthbuf: wgpu::Buffer,
    ids: wgpu::Buffer,
    sets: Vec<RastSet>,
    // the stand-in
    mid: Option<Mid>,
    // the depth pyramid
    pyramid: Option<Pyramid>,
    // averaging
    acc: Option<Acc>,
    metric: Option<Metric>,
    // counters
    items_drawn: u32,
    gpu_items: Rc<RefCell<u32>>,
    readback: Vec<wgpu::Buffer>,
    free: Rc<RefCell<Vec<wgpu::Buffer>>>,
    cpu_items: Vec<u32>,
}

struct Mid {
    pipeline: wgpu::RenderPipeline,
    upright: wgpu::Buffer,
    upright_count: u32,
    tilted_pipeline: wgpu::RenderPipeline,
    tilted_bind: wgpu::BindGroup,
    tilted: wgpu::Buffer,
    tilted_count: u32,
}

struct Pyramid {
    first: wgpu::RenderPipeline,
    next: wgpu::RenderPipeline,
    views: Vec<wgpu::TextureView>,
    binds: Vec<wgpu::BindGroup>,
    whole: wgpu::TextureView,
}

/// Frame-to-frame change of the picture (tf_far_metric.wgsl), read back and posted to the
/// run's folder as far_metric.json: per frame [frame, frames the camera stood still, sum and
/// count over far-field pixels, sum and count over all pixels], sums in 1 / 65535 of full
/// luminance.
struct Metric {
    pipeline: wgpu::ComputePipeline,
    binds: [wgpu::BindGroup; 2],
    sums: wgpu::Buffer,
    rows: u32,
    run: String,
    waiting: Vec<(wgpu::Buffer, u32, u32)>,
    free: Rc<RefCell<Vec<wgpu::Buffer>>>,
    log: Rc<RefCell<Vec<[f64; 6]>>>,
    posted: usize,
}

impl Metric {
    fn new(ctx: &Ctx, depthbuf: &wgpu::Buffer, ids: &wgpu::Buffer, run: String) -> Self {
        let d = &ctx.device;
        let (w, h) = (ctx.targets.width, ctx.targets.height);
        let views: Vec<wgpu::TextureView> = (0..2)
            .map(|_| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some("far metric history"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
            })
            .collect();
        let sums = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far metric"), size: h as u64 * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("far metric"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let cs = wgpu::ShaderStages::COMPUTE;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far metric"),
            entries: &[
                uniform_entry(0, cs),
                texture_entry(1, cs, float, wgpu::TextureViewDimension::D2),
                storage_entry(2, cs, true),
                storage_entry(3, cs, true),
                texture_entry(4, cs, float, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: cs, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
                storage_entry(7, cs, false),
            ],
        });
        let binds = std::array::from_fn(|k| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far metric"),
                layout: &layout,
                entries: &[
                    buf(0, &ctx.frame_buffer),
                    tex(1, &ctx.targets.hdr_view),
                    buf(2, depthbuf),
                    buf(3, ids),
                    tex(4, &views[k]),
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sampler) },
                    tex(6, &views[1 - k]),
                    buf(7, &sums),
                ],
            })
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far metric"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = ctx.shader("far metric", include_str!("tf_far_metric.wgsl"));
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("far metric"), layout: Some(&pl), module: &module, entry_point: Some("cs_metric"), compilation_options: Default::default(), cache: None });
        Metric { pipeline, binds, sums, rows: h, run, waiting: Vec::new(), free: Default::default(), log: Default::default(), posted: 0 }
    }

    /// Map what earlier frames measured (their commands are in by now), and post the log now and then.
    fn collect(&mut self) {
        for (b, index, still) in self.waiting.drain(..) {
            let (free, log, bb, rows) = (self.free.clone(), self.log.clone(), b.clone(), self.rows as usize);
            b.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    if let Ok(data) = bb.slice(..).get_mapped_range() {
                        let v: &[u32] = bytemuck::cast_slice(&data[..rows * 16]);
                        let mut t = [0f64; 4];
                        for r in v.chunks_exact(4) {
                            for k in 0..4 {
                                t[k] += r[k] as f64;
                            }
                        }
                        log.borrow_mut().push([index as f64, still as f64, t[0], t[1], t[2], t[3]]);
                    }
                    bb.unmap();
                    free.borrow_mut().push(bb);
                }
            });
        }
        let n = self.log.borrow().len();
        if n >= self.posted + 25 {
            self.posted = n;
            let body = format!("[{}]", self.log.borrow().iter().map(|r| format!("[{},{},{},{},{},{}]", r[0], r[1], r[2], r[3], r[4], r[5])).collect::<Vec<_>>().join(","));
            post(&format!("/save/{}/far_metric.json", self.run), &body);
        }
    }

    fn draw(&mut self, ctx: &Ctx, enc: &mut wgpu::CommandEncoder, frame: &FrameInfo) {
        enc.clear_buffer(&self.sums, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("far metric"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.binds[frame.index as usize & 1], &[]);
            pass.dispatch_workgroups(ctx.targets.width.div_ceil(8), ctx.targets.height.div_ceil(8), 1);
        }
        let b = self.free.borrow_mut().pop().unwrap_or_else(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("far metric readback"), size: self.rows as u64 * 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        enc.copy_buffer_to_buffer(&self.sums, 0, &b, 0, self.rows as u64 * 16);
        self.waiting.push((b, frame.index, frame.still));
    }
}

/// POST `body` to the harness's server (tools/serve.py /save/...).
fn post(path: &str, body: &str) {
    use wasm_bindgen::{JsCast, JsValue};
    let g = js_sys::global();
    let Ok(f) = js_sys::Reflect::get(&g, &JsValue::from_str("fetch")) else { return };
    let Ok(f) = f.dyn_into::<js_sys::Function>() else { return };
    let init = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&init, &JsValue::from_str("method"), &JsValue::from_str("POST"));
    let _ = js_sys::Reflect::set(&init, &JsValue::from_str("body"), &JsValue::from_str(body));
    let _ = f.call2(&g, &JsValue::from_str(path), &init);
}

struct Acc {
    blend: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    view: wgpu::TextureView,
    from_hdr: wgpu::BindGroup,
    from_acc: wgpu::BindGroup,
}

fn now() -> f64 {
    js_sys::Date::now()
}

fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn storage_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn texture_entry(binding: u32, visibility: wgpu::ShaderStages, sample_type: wgpu::TextureSampleType, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, count: None }
}
fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}
fn tex(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
}

impl Far {
    fn new(ctx: &Ctx, world: &World) -> Self {
        Self::with_text(ctx, world, &query_value(&page_query(), "far").unwrap_or_default())
    }

    /// (technique `forest`) the handover size and band: crown frame width in pixels, half width as a fraction
    pub(crate) fn handover(&self) -> [f32; 2] {
        [self.cfg.hand, self.cfg.xf]
    }

    /// The far field with its settings given as the `far=` parameter's text.
    pub(crate) fn with_text(ctx: &Ctx, world: &World, text: &str) -> Self {
        let query = page_query();
        let mut cfg = Config::parse(text);
        // Keep both dimensions and the exact centre used by the march at the handoff.
        if world.scene.has_widths() { cfg.rec = 32; }
        let d = &ctx.device;
        let t_start = now();
        assert!(world.variants.len() <= MAX_VARIANTS);
        let (width, height) = (ctx.targets.width, ctx.targets.height);
        let pixel_angle = 2.0 * (ctx.fov_y_deg.to_radians() * 0.5).tan() / height as f32;

        // ---- which trees can ever be in the far field
        let trees: &[Upright] = &world.scene.upright()[..world.scene.trees];
        let (mut smin, mut smax) = (f32::MAX, f32::MIN);
        for t in trees {
            smin = smin.min(t.scale);
            smax = smax.max(t.scale);
        }
        if trees.is_empty() {
            (smin, smax) = (1.0, 1.0);
        }
        let levels = if cfg.rec == 4 { 7.0 } else { 63.0 };
        let sstep = ((smax - smin) / levels).max(1e-6);
        // (a variant that dissolves at its draw distance before its smallest tree is small
        // enough never gets there: a third of this pack's trees, the hazel)
        let far_capable: Vec<bool> = world
            .variants
            .iter()
            .map(|v| v.kind == KIND_TREE && (cfg.all || v.cull <= 0.0 || v.cull > 2.0 * v.frame_half[0] * smin / (cfg.hand * (1.0 + cfg.xf) * pixel_angle)))
            .collect();

        // ---- tiles: a square grid over the grown forest; the records sorted by tile
        let tile = cfg.tile;
        let half = ((world.scene.forest_radius + 32.0) / tile).ceil() * tile;
        let side = (2.0 * half / tile) as usize;
        assert!(side * side < 65536, "far: more tiles than an item can name");
        let tile_of = |t: &Upright| -> usize {
            let x = (((t.pos[0] + half) / tile) as usize).min(side - 1);
            let z = (((t.pos[2] + half) / tile) as usize).min(side - 1);
            z * side + x
        };
        let mut tiles = vec![TileInfo::default(); side * side];
        for t in trees {
            if far_capable[(t.data & 0xFF) as usize] {
                tiles[tile_of(t)].count += 1;
            }
        }
        let mut base = 0u32;
        for ti in tiles.iter_mut() {
            ti.base = base;
            base += ti.count;
            assert!(ti.count < (1 << RANK_BITS), "far: a tile holds more records than an id can name; use smaller tiles");
        }
        let n_records = base as usize;
        let mut order: Vec<u32> = vec![0; n_records];
        {
            let mut fill: Vec<u32> = tiles.iter().map(|t| t.base).collect();
            for (i, t) in trees.iter().enumerate() {
                if far_capable[(t.data & 0xFF) as usize] {
                    let k = tile_of(t);
                    order[fill[k] as usize] = i as u32;
                    fill[k] += 1;
                }
            }
        }

        // ---- each tile's order: every prefix evenly spread
        let t_order = now();
        for (k, ti) in tiles.iter().enumerate() {
            let slice = &mut order[ti.base as usize..(ti.base + ti.count) as usize];
            let corner = [(k % side) as f32 * tile - half, (k / side) as f32 * tile - half];
            match cfg.order {
                Order::Scene => {}
                Order::Hash => slice.sort_unstable_by_key(|i| pcg(*i)),
                Order::Bayer => {
                    // (64 x 64 cells of the tile, in ordered-dither order; trees of a cell by chance)
                    let cell = tile / 64.0;
                    slice.sort_unstable_by_key(|i| {
                        let p = trees[*i as usize].pos;
                        let (cx, cz) = ((((p[0] - corner[0]) / cell) as u32).min(63), (((p[2] - corner[1]) / cell) as u32).min(63));
                        ((bayer(cx, cz, 6) as u64) << 32) | pcg(*i) as u64
                    });
                }
                Order::Elim => {
                    let pts: Vec<[f32; 2]> = slice.iter().map(|i| [trees[*i as usize].pos[0] - corner[0], trees[*i as usize].pos[2] - corner[1]]).collect();
                    let o = eliminate(&pts, tile);
                    let old = slice.to_vec();
                    for (dst, src) in slice.iter_mut().zip(o) {
                        *dst = old[src as usize];
                    }
                }
            }
        }
        let order_ms = now() - t_order;

        // ---- the tiles' numbers, and the records
        let far_dist = |t: &Upright, extent: f32| 2.0 * world.variants[(t.data & 0xFF) as usize].frame_half[0] * extent / (cfg.hand * (1.0 + cfg.xf) * pixel_angle);
        for ti in tiles.iter_mut() {
            let (mut y0, mut y1, mut top, mut far_min, mut wmax) = (f32::MAX, f32::MIN, f32::MIN, f32::MAX, 0f32);
            for i in &order[ti.base as usize..(ti.base + ti.count) as usize] {
                let t = &trees[*i as usize];
                let v = &world.variants[(t.data & 0xFF) as usize];
                y0 = y0.min(t.pos[1]);
                y1 = y1.max(t.pos[1]);
                top = top.max(t.pos[1] + v.bmax.y * t.scale);
                let extent = t.scale.max(world.scene.width_scale(*i as usize, t.scale));
                far_min = far_min.min(far_dist(t, extent));
                wmax = wmax.max(2.0 * v.frame_half[0].max(v.frame_half[1]) * extent);
            }
            if ti.count > 0 {
                ti.y0 = y0;
                ti.yscale = ((y1 - y0) / 1023.0).max(1e-4);
                ti.lo = y0 - 1.0;
                ti.hi = top + 1.0;
                ti.far_min = far_min;
                ti.wmax = wmax;
            }
        }
        let look_word = |t: &Upright| -> u32 {
            let turn = (t.yaw / std::f32::consts::TAU).rem_euclid(1.0);
            let yaw = ((turn * 128.0) as u32).min(127);
            let sq = (((t.scale - smin) / sstep + 0.5).floor() as u32).min(63);
            (t.data & 63) | ((t.data >> 8) & 0x1FFF) << 6 | sq << 19 | yaw << 25
        };
        let words = (cfg.rec / 4) as usize;
        let mut rec: Vec<u32> = vec![0; (n_records * words).max(4)];
        let mut heights: Vec<f32> = vec![0.0; 4];
        let mut height_error = 0f32;
        if cfg.rec == 4 {
            assert!(world.variants.len() <= 8, "far: a 4 byte record names 8 variants");
            heights = vec![0.0; side * side * HGRID * HGRID];
            for k in 0..side * side {
                if tiles[k].count == 0 {
                    continue;
                }
                let corner = [(k % side) as f32 * tile - half, (k / side) as f32 * tile - half];
                for j in 0..HGRID {
                    for i in 0..HGRID {
                        heights[k * HGRID * HGRID + j * HGRID + i] = world.terrain.height_at(corner[0] + i as f32 * tile / (HGRID - 1) as f32, corner[1] + j as f32 * tile / (HGRID - 1) as f32);
                    }
                }
            }
        }
        for (k, ti) in tiles.iter().enumerate() {
            let corner = [(k % side) as f32 * tile - half, (k / side) as f32 * tile - half];
            for r in 0..ti.count as usize {
                let o = (ti.base as usize + r) * words;
                let index = order[ti.base as usize + r] as usize;
                let t = &trees[index];
                match cfg.rec {
                    32 => {
                        rec[o..o + 6].copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(t)));
                        rec[o + 6] = world.scene.width_scale(index, t.scale).to_bits();
                    }
                    24 => rec[o..o + 6].copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(t))),
                    16 => {
                        rec[o] = t.pos[0].to_bits();
                        rec[o + 1] = t.pos[1].to_bits();
                        rec[o + 2] = t.pos[2].to_bits();
                        rec[o + 3] = look_word(t);
                    }
                    8 => {
                        let q = |v: f32| ((v / tile * 2048.0) as u32).min(2047);
                        let y = (((t.pos[1] - ti.y0) / ti.yscale + 0.5).floor() as u32).min(1023);
                        rec[o] = q(t.pos[0] - corner[0]) | q(t.pos[2] - corner[1]) << 11 | y << 22;
                        rec[o + 1] = look_word(t);
                    }
                    _ => {
                        let q = |v: f32| ((v / tile * 512.0) as u32).min(511);
                        let (qx, qz) = (q(t.pos[0] - corner[0]), q(t.pos[2] - corner[1]));
                        let turn = (t.yaw / std::f32::consts::TAU).rem_euclid(1.0);
                        let seed = (t.data >> 8) & 0x1FFF;
                        let hue = (((seed & 63) as f32 / 21.0 + 0.5) as u32).min(3);
                        let bright = (((seed >> 6) as f32 / 42.0 + 0.5) as u32).min(3);
                        let sq = (((t.scale - smin) / sstep + 0.5).floor() as u32).min(7);
                        rec[o] = qx | qz << 9 | (t.data & 7) << 18 | sq << 21 | ((turn * 16.0) as u32).min(15) << 24 | hue << 28 | bright << 30;
                        // how far the tile's height grid is from where the tree stands
                        let g = [(qx as f32 + 0.5) / 512.0 * (HGRID - 1) as f32, (qz as f32 + 0.5) / 512.0 * (HGRID - 1) as f32];
                        let (i, j) = ((g[0] as usize).min(HGRID - 2), (g[1] as usize).min(HGRID - 2));
                        let (fx, fz) = (g[0] - i as f32, g[1] - j as f32);
                        let h = |a: usize, b: usize| heights[k * HGRID * HGRID + b * HGRID + a];
                        let y = (h(i, j) * (1.0 - fx) + h(i + 1, j) * fx) * (1.0 - fz) + (h(i, j + 1) * (1.0 - fx) + h(i + 1, j + 1) * fx) * fz;
                        height_error = height_error.max((y - t.pos[1]).abs());
                    }
                }
            }
        }
        drop(order);
        let record_bytes = (n_records * words * 4) as u64;
        let build_ms = now() - t_start;

        let storage = wgpu::BufferUsages::STORAGE;
        let records_buf = ctx.buffer_with("far records", storage, bytemuck::cast_slice(&rec));
        drop(rec);
        let tiles_buf = ctx.buffer_with("far tiles", storage, bytemuck::cast_slice(&tiles));
        let heights_buf = ctx.buffer_with("far tile heights", storage, bytemuck::cast_slice(&heights));
        drop(heights);

        // ---- per variant
        let mut infos = [VariantInfo::zeroed(); MAX_VARIANTS];
        for (i, (v, a)) in world.variants.iter().zip(&world.atlases.places).enumerate() {
            assert!(v.grid == 12, "far: the tables are laid out for 12 x 12 views");
            infos[i] = VariantInfo {
                center_radius: [v.center.x, v.center.y, v.center.z, v.radius],
                frame: [v.frame_half[0], v.frame_half[1], v.cull, v.class()],
                atlas: [a.uv_scale[0], a.uv_scale[1], v.grid as f32, a.mips as f32],
                res: [a.res[0], a.res[1], a.layer as f32, if far_capable[i] && !cfg.all { 1.0 } else { 0.0 }],
                trans: [v.impostor_trans[0], v.impostor_trans[1], v.impostor_trans[2], 0.0],
            };
        }
        let info_buf = ctx.buffer_with("far variants", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&infos));

        // ---- the tables: every view's mean texel, and its mean lit colour by the sun's direction
        let nv = world.variants.len() as u32;
        let mean_entries = nv * 144 * 4;
        let table_entries = mean_entries + nv * 144 * cfg.bins * 2;
        let tables = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far tables"), size: table_entries as u64 * 16, usage: storage, mapped_at_creation: false });
        Self::bake(ctx, world, &info_buf, &tables, &cfg, mean_entries);

        // ---- the buffers of a frame
        let items_all: u32 = tiles.iter().map(|t| t.count.div_ceil(64)).sum();
        let items = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far items"), size: (items_all.max(1) as u64) * 4, usage: storage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let counter = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far item count"), size: 16, usage: storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let args = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far dispatch"), size: 16, usage: storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT, mapped_at_creation: false });
        let pixels = (width * height) as u64 * 4;
        let depthbuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far depth"), size: pixels, usage: storage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ids = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far ids"), size: pixels, usage: storage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        if cfg.cull == Cull::None {
            let mut all: Vec<u32> = Vec::with_capacity(items_all as usize);
            for (k, t) in tiles.iter().enumerate() {
                all.extend((0..t.count.div_ceil(64)).map(|c| k as u32 | c << 16));
            }
            for (k, piece) in all.chunks(4 << 20).enumerate() {
                ctx.queue.write_buffer(&items, (k * (16 << 20)) as u64, bytemuck::cast_slice(piece));
            }
            ctx.queue.write_buffer(&counter, 0, bytemuck::cast_slice(&[items_all, 0, 0, 0]));
        }
        let far_u = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far uniform"), size: std::mem::size_of::<FarU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let pass_u: Vec<wgpu::Buffer> = (0..4u32).map(|m| ctx.buffer_with("far pass", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&[m, 0, 0, 0]))).collect();

        // ---- layouts and bind groups
        let all_stages = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far shared"),
            entries: &[
                uniform_entry(0, all_stages),
                uniform_entry(1, all_stages),
                uniform_entry(2, all_stages),
                storage_entry(3, all_stages, true),
                storage_entry(4, all_stages, true),
                texture_entry(5, all_stages, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(6, all_stages, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(7, all_stages, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(8, all_stages, float, wgpu::TextureViewDimension::D2Array),
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: all_stages, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                storage_entry(10, all_stages, true),
                storage_entry(11, all_stages, true),
            ],
        });
        let a = world.atlases;
        let bind0 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("far shared"),
            layout: &layout0,
            entries: &[
                buf(0, &ctx.frame_buffer),
                buf(1, &info_buf),
                buf(2, &far_u),
                buf(3, &tiles_buf),
                buf(4, &records_buf),
                tex(5, &a.albedo),
                tex(6, &a.normal),
                tex(7, &a.depth),
                tex(8, &a.vis),
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                buf(10, &tables),
                buf(11, &heights_buf),
            ],
        });
        let cs = wgpu::ShaderStages::COMPUTE;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let layout_raster = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far raster"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, cs, true),
                storage_entry(2, cs, true),
                storage_entry(3, cs, false),
                storage_entry(4, cs, false),
                texture_entry(5, cs, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2),
            ],
        });
        let bind_raster: [wgpu::BindGroup; 4] = std::array::from_fn(|m| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far raster"),
                layout: &layout_raster,
                entries: &[buf(0, &pass_u[m]), buf(1, &items), buf(2, &counter), buf(3, &depthbuf), buf(4, &ids), tex(5, &ctx.targets.depth_view)],
            })
        });
        let layout_draw = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far draw"),
            entries: &[uniform_entry(0, fs), storage_entry(1, fs, true), storage_entry(2, fs, true)],
        });
        let bind_draw: [wgpu::BindGroup; 3] = std::array::from_fn(|m| {
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("far draw"), layout: &layout_draw, entries: &[buf(0, &pass_u[m]), buf(1, &depthbuf), buf(2, &ids)] })
        });

        // ---- the terrain's depth pyramid
        let pyramid = (cfg.cull == Cull::Hiz).then(|| Pyramid::new(ctx));
        let layout_cull = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far cull"),
            entries: &[
                storage_entry(0, cs, false),
                storage_entry(1, cs, false),
                storage_entry(2, cs, false),
                texture_entry(3, cs, wgpu::TextureSampleType::Float { filterable: false }, wgpu::TextureViewDimension::D2),
            ],
        });
        let bind_cull = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("far cull"),
            layout: &layout_cull,
            entries: &[buf(0, &items), buf(1, &counter), buf(2, &args), tex(3, pyramid.as_ref().map_or(&ctx.targets.hdr_view, |p| &p.whole))],
        });

        // ---- pipelines
        let core = include_str!("tf_far_core.wgsl");
        let head = cfg.header(false);
        let raster_module = ctx.shader("far raster", &format!("{head}{core}\n{}", include_str!("tf_far_compute.wgsl")));
        let pl_raster = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far raster"), bind_group_layouts: &[Some(&layout0), Some(&layout_raster)], immediate_size: 0 });
        let raster = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("far raster"), layout: Some(&pl_raster), module: &raster_module, entry_point: Some("cs_raster"), compilation_options: Default::default(), cache: None });
        let depth_from_texture = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("far depth from texture"), layout: Some(&pl_raster), module: &raster_module,
            entry_point: Some("cs_depth_from_texture"), compilation_options: Default::default(), cache: None,
        });
        let cull = matches!(cfg.cull, Cull::Gpu | Cull::Hiz).then(|| {
            let module = ctx.shader("far cull", &format!("{head}{core}\n{}", include_str!("tf_far_cull.wgsl")));
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far cull"), bind_group_layouts: &[Some(&layout0), Some(&layout_cull)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("far cull"), layout: Some(&pl), module: &module, entry_point: Some("cs_cull"), compilation_options: Default::default(), cache: None })
        });
        let draw_module = ctx.shader("far draw", &format!("{head}{core}\n{}", include_str!("tf_far_draw.wgsl")));
        let pl_draw = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far draw"), bind_group_layouts: &[Some(&layout0), Some(&layout_draw)], immediate_size: 0 });
        let target = [Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })];
        let render = |label: &str, module: &wgpu::ShaderModule, vs: &str, fsn: &str, topology: wgpu::PrimitiveTopology, depth: wgpu::DepthStencilState, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl_draw),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: wgpu::PrimitiveState { topology, cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some(fsn), compilation_options: Default::default(), targets: &target }),
                multiview_mask: None,
                cache: None,
            })
        };
        let always = wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Always), ..ctx.depth_state() };
        let resolve = render("far resolve", &draw_module, "vs_full", "fs_resolve", wgpu::PrimitiveTopology::TriangleList, always, &[]);
        let hw_point = cfg.rast.contains(&Rast::Hwp).then(|| render("far points", &draw_module, "vs_point", "fs_hw", wgpu::PrimitiveTopology::PointList, ctx.depth_state(), &[]));
        let hw_quad = cfg.rast.contains(&Rast::Hwq).then(|| render("far quads", &draw_module, "vs_quad", "fs_hw", wgpu::PrimitiveTopology::TriangleStrip, ctx.depth_state(), &[]));

        // ---- the stand-in for the nearer trees
        let mid = cfg.mid.then(|| {
            let module = ctx.shader("far stand-in", &format!("{}{core}\n{}", cfg.header(true), include_str!("tf_far_draw.wgsl")));
            let pipeline = render(
                "far stand-in",
                &module,
                "vs_mid",
                "fs_mid",
                wgpu::PrimitiveTopology::TriangleStrip,
                ctx.depth_state(),
                &[Some(wgpu::VertexBufferLayout { array_stride: 24, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32, 3 => Uint32] })],
            );
            let upright = world.scene.upright();
            let upright_buf = ctx.buffer_with("far stand-in plants", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(upright));
            // (the plants that lie on a slope, grass patches near the start: the baseline's quads)
            let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let pack = |yaw: f32, scale: f32| -> u32 {
                let turn = (yaw / std::f32::consts::TAU).rem_euclid(1.0);
                (((turn * 65536.0).round() as u32) & 0xFFFF) | (((scale / 4.0).clamp(0.0, 1.0) * 65535.0).round() as u32) << 16
            };
            let tilted: Vec<BaseInstance> = world.scene.tilted().iter().map(|p| BaseInstance { pos: p.pos, yaw_scale: pack(p.yaw, p.scale), data: p.data, tilt: [q(p.up_x), q(p.up_z)] }).collect();
            let tilted_buf = ctx.buffer_with("far stand-in tilted", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&tilted));
            let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("far stand-in tilted"),
                entries: &[
                    uniform_entry(0, vf),
                    uniform_entry(1, vf),
                    texture_entry(2, fs, float, wgpu::TextureViewDimension::D2Array),
                    texture_entry(3, fs, float, wgpu::TextureViewDimension::D2Array),
                    texture_entry(4, fs, float, wgpu::TextureViewDimension::D2Array),
                    texture_entry(5, fs, float, wgpu::TextureViewDimension::D2Array),
                    wgpu::BindGroupLayoutEntry { binding: 6, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                ],
            });
            let tilted_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far stand-in tilted"),
                layout: &layout,
                entries: &[buf(0, &ctx.frame_buffer), buf(1, &info_buf), tex(2, &a.albedo), tex(3, &a.normal), tex(4, &a.depth), tex(5, &a.vis), wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&a.sampler) }],
            });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far stand-in tilted"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
            let base = ctx.shader("far stand-in tilted", include_str!("t0_baseline.wgsl"));
            let tilted_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("far stand-in tilted"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &base,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 24, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Uint32, 3 => Snorm16x2] })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
                depth_stencil: Some(ctx.depth_state()),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &base, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target }),
                multiview_mask: None,
                cache: None,
            });
            Mid { pipeline, upright: upright_buf, upright_count: upright.len() as u32, tilted_pipeline, tilted_bind, tilted: tilted_buf, tilted_count: tilted.len() as u32 }
        });

        let acc = (cfg.acc > 1).then(|| Acc::new(ctx));
        let metric = cfg.metric.then(|| Metric::new(ctx, &depthbuf, &ids, query_value(&query, "run").unwrap_or_else(|| "far".into())));
        let sweep = cfg.rast.len() > 1;
        let sets = cfg
            .rast
            .iter()
            .map(|r| {
                let p = if sweep { r.name() } else { "far" };
                let labels = match r {
                    Rast::C2v => [format!("{p} depth"), format!("{p} tree"), format!("{p} resolve")],
                    Rast::C2c => [format!("{p} depth"), format!("{p} colour"), format!("{p} copy")],
                    Rast::C1p => [format!("{p} packed"), String::new(), format!("{p} resolve")],
                    Rast::Hwp | Rast::Hwq => [format!("{p} draw"), String::new(), String::new()],
                };
                RastSet { kind: *r, labels }
            })
            .collect();

        Far {
            skip_resolve: false,
            pl_draw,
            header: head.clone(),
            far_capable: far_capable.clone(),
            cfg,
            tiles,
            tile_side: side as u32,
            tile_origin: -half,
            records: n_records as u32,
            record_bytes,
            items_all,
            quant: [smin, sstep],
            pixel_angle,
            build_ms,
            order_ms,
            height_error,
            far_u,
            bind0,
            bind_raster,
            bind_draw,
            bind_cull,
            raster,
            depth_from_texture,
            cull,
            resolve,
            hw_point,
            hw_quad,
            items,
            counter,
            args,
            depthbuf,
            ids,
            sets,
            mid,
            pyramid,
            acc,
            metric,
            items_drawn: 0,
            gpu_items: Rc::new(RefCell::new(0)),
            readback: Vec::new(),
            free: Default::default(),
            cpu_items: Vec::new(),
        }
    }

    /// Fill the tables on the GPU, once (tf_far_bake.wgsl).
    fn bake(ctx: &Ctx, world: &World, info_buf: &wgpu::Buffer, tables: &wgpu::Buffer, cfg: &Config, mean_entries: u32) {
        let d = &ctx.device;
        // (the harness has not drawn a frame yet: the bake's own `Frame`, for the sun)
        let info = FrameInfo::new(Camera { pos: Vec3::ZERO, yaw: 0.0, pitch: 0.0 }, ctx.fov_y_deg, ctx.targets.width, ctx.targets.height, 0, 0, None);
        let uniform = FrameUniform::new(&info, &ctx.light, ctx.targets.width, ctx.targets.height, world.scene.forest_radius, world.terrain.half, 0, 0);
        let frame = ctx.buffer_with("far bake frame", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&uniform));
        let nv = world.variants.len() as u32;
        let bake_u = ctx.buffer_with("far bake", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&[nv, cfg.bins, mean_entries, cfg.self_shadow as u32]));
        let cs = wgpu::ShaderStages::COMPUTE;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far bake"),
            entries: &[
                uniform_entry(0, cs),
                uniform_entry(1, cs),
                uniform_entry(2, cs),
                texture_entry(3, cs, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(4, cs, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(5, cs, float, wgpu::TextureViewDimension::D2Array),
                texture_entry(6, cs, float, wgpu::TextureViewDimension::D2Array),
                storage_entry(7, cs, false),
            ],
        });
        let a = world.atlases;
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("far bake"),
            layout: &layout,
            entries: &[buf(0, &frame), buf(1, info_buf), buf(2, &bake_u), tex(3, &a.albedo), tex(4, &a.normal), tex(5, &a.depth), tex(6, &a.vis), buf(7, tables)],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far bake"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = ctx.shader("far bake", include_str!("tf_far_bake.wgsl"));
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("far bake"), layout: Some(&pl), module: &module, entry_point: Some("cs_bake"), compilation_options: Default::default(), cache: None });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("far bake"), timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            let jobs = nv * 144 * (cfg.bins + 1);
            pass.dispatch_workgroups(256, jobs.div_ceil(16384), 1);
        }
        ctx.queue.submit([enc.finish()]);
    }

    fn tile_box(&self, k: usize) -> (Vec3, Vec3) {
        let t = &self.tiles[k];
        let (x, z) = (self.tile_origin + (k as u32 % self.tile_side) as f32 * self.cfg.tile, self.tile_origin + (k as u32 / self.tile_side) as f32 * self.cfg.tile);
        (Vec3::new(x - t.wmax, t.lo, z - t.wmax), Vec3::new(x + self.cfg.tile + t.wmax, t.hi, z + self.cfg.tile + t.wmax))
    }

    fn thin_levels(&self, dist: f32, wpx: f32) -> f32 {
        if self.cfg.sched == 1 {
            return (self.cfg.thin_base / wpx).log2().max(0.0);
        }
        let x = ((dist - 0.5 * self.cfg.thin_near) / (0.5 * self.cfg.thin_near)).clamp(0.0, 1.0);
        (dist / self.cfg.thin_base).log2().max(0.0) * (x * x * (3.0 - 2.0 * x))
    }

    /// tf_far_cull.wgsl on the CPU (without the depth pyramid): the frame's items.
    fn cull_cpu(&mut self, frame: &FrameInfo) {
        let mut out = std::mem::take(&mut self.cpu_items);
        out.clear();
        for k in 0..self.tiles.len() {
            let t = self.tiles[k];
            if t.count == 0 {
                continue;
            }
            let (lo, hi) = self.tile_box(k);
            if !frame.box_visible(lo, hi) {
                continue;
            }
            let cam = frame.cam.pos;
            let dmin = cam.distance(cam.clamp(lo, hi));
            let far_corner = Vec3::select((hi - cam).abs().cmpgt((lo - cam).abs()), hi, lo);
            if !self.cfg.all && cam.distance(far_corner) < t.far_min {
                continue;
            }
            let mut n = t.count;
            if self.cfg.thin != 0 {
                let dd = dmin.max(1.0);
                let l = self.thin_levels(dd, t.wmax / (dd * self.pixel_angle));
                let keep = if self.cfg.thin == 2 {
                    (t.count as f32 * (-2.0 * l.floor()).exp2()).ceil() as u32
                } else {
                    let u = (-2.0 * l).exp2();
                    let tt = self.cfg.thin_t.min((1.0 - u) / u.max(1e-6));
                    (t.count as f32 * (u * (1.0 + tt)).min(1.0)).ceil() as u32 + 1
                };
                n = n.min(keep);
            }
            out.extend((0..n.div_ceil(64)).map(|c| k as u32 | c << 16));
        }
        self.cpu_items = out;
    }
}

/// The layout and the module of tf_far_util.wgsl's full-screen passes: a depth texture and a
/// float texture to read.
fn util_parts(ctx: &Ctx) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout, wgpu::ShaderModule) {
    let d = &ctx.device;
    let fs = wgpu::ShaderStages::FRAGMENT;
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("far util"),
        entries: &[
            texture_entry(0, fs, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2),
            texture_entry(1, fs, wgpu::TextureSampleType::Float { filterable: false }, wgpu::TextureViewDimension::D2),
        ],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far util"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("far util"), source: wgpu::ShaderSource::Wgsl(include_str!("tf_far_util.wgsl").into()) });
    (layout, pl, module)
}

fn util_pipeline(ctx: &Ctx, pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, fsn: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>) -> wgpu::RenderPipeline {
    ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fsn),
        layout: Some(pl),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module, entry_point: Some(fsn), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })] }),
        multiview_mask: None,
        cache: None,
    })
}

fn util_pass<'a>(enc: &'a mut wgpu::CommandEncoder, view: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>, timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("far util"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

impl Pyramid {
    /// Half the picture's size at its first level, down to one texel.
    fn new(ctx: &Ctx) -> Self {
        let d = &ctx.device;
        let (w, h) = (ctx.targets.width / 2, ctx.targets.height / 2);
        let levels = 32 - w.max(h).leading_zeros();
        let texture = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("far depth pyramid"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let views: Vec<wgpu::TextureView> = (0..levels).map(|l| texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: l, mip_level_count: Some(1), ..Default::default() })).collect();
        let whole = texture.create_view(&Default::default());
        let (layout, pl, module) = util_parts(ctx);
        let binds = (0..levels as usize)
            .map(|l| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("far depth pyramid"),
                    layout: &layout,
                    entries: &[tex(0, &ctx.targets.depth_view), tex(1, if l == 0 { &ctx.targets.hdr_view } else { &views[l - 1] })],
                })
            })
            .collect();
        Pyramid {
            first: util_pipeline(ctx, &pl, &module, "fs_pyramid_first", wgpu::TextureFormat::R32Float, None),
            next: util_pipeline(ctx, &pl, &module, "fs_pyramid_next", wgpu::TextureFormat::R32Float, None),
            views,
            binds,
            whole,
        }
    }

    fn draw(&self, ctx: &Ctx, enc: &mut wgpu::CommandEncoder) {
        for (l, view) in self.views.iter().enumerate() {
            let mut pass = util_pass(enc, view, wgpu::LoadOp::Clear(wgpu::Color::BLACK), ctx.timer.render("far depth pyramid"));
            pass.set_pipeline(if l == 0 { &self.first } else { &self.next });
            pass.set_bind_group(0, &self.binds[l], &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

impl Acc {
    fn new(ctx: &Ctx) -> Self {
        let d = &ctx.device;
        let texture = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("far average"),
            size: wgpu::Extent3d { width: ctx.targets.width, height: ctx.targets.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let (layout, pl, module) = util_parts(ctx);
        let bind = |v: &wgpu::TextureView| d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("far average"), layout: &layout, entries: &[tex(0, &ctx.targets.depth_view), tex(1, v)] });
        let mix = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Constant, dst_factor: wgpu::BlendFactor::OneMinusConstant, operation: wgpu::BlendOperation::Add };
        Acc {
            blend: util_pipeline(ctx, &pl, &module, "fs_copy", HDR_FORMAT, Some(wgpu::BlendState { color: mix, alpha: mix })),
            copy: util_pipeline(ctx, &pl, &module, "fs_copy", HDR_FORMAT, None),
            from_hdr: bind(&ctx.targets.hdr_view),
            from_acc: bind(&view),
            view,
        }
    }

    /// Mix this frame into the average with `weight`, and show the average.
    fn draw(&self, ctx: &Ctx, enc: &mut wgpu::CommandEncoder, weight: f64) {
        {
            let mut pass = util_pass(enc, &self.view, wgpu::LoadOp::Load, ctx.timer.render("far average"));
            pass.set_pipeline(&self.blend);
            pass.set_blend_constant(wgpu::Color { r: weight, g: weight, b: weight, a: weight });
            pass.set_bind_group(0, &self.from_hdr, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = util_pass(enc, &ctx.targets.hdr_view, wgpu::LoadOp::Load, ctx.timer.render("far average"));
        pass.set_pipeline(&self.copy);
        pass.set_bind_group(0, &self.from_acc, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl Technique for Far {
    fn render(&mut self, ctx: &Ctx, world: &World, frame: &FrameInfo, enc: &mut wgpu::CommandEncoder) {
        let cfg = self.cfg.clone();
        let (width, height) = (ctx.targets.width, ctx.targets.height);

        // (last frame's counters come back now that its commands are in)
        for b in self.readback.drain(..) {
            let (free, value, bb) = (self.free.clone(), self.gpu_items.clone(), b.clone());
            b.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    if let Ok(data) = bb.slice(..).get_mapped_range() {
                        *value.borrow_mut() = u32::from_le_bytes(data[..4].try_into().unwrap());
                    }
                    bb.unmap();
                    free.borrow_mut().push(bb);
                }
            });
        }

        if let Some(m) = &mut self.metric {
            m.collect();
        }

        // ---- this frame's numbers
        let seq = if cfg.acc > 1 { frame.still % cfg.acc } else { frame.index } % 1024;
        let jitter = if cfg.jitter { [halton(seq + 1, 2), halton(seq + 1, 3)] } else { [0.5, 0.5] };
        let u = FarU {
            jitter: [jitter[0], jitter[1], cfg.hand, cfg.xf],
            grid: [cfg.tile, self.tile_origin, self.tile_side as f32, self.records as f32],
            thin: [cfg.thin_base, cfg.thin_near, cfg.thin_t, cfg.contrast],
            quant: [self.quant[0], self.quant[1], cfg.bins as f32, (world.variants.len() * 144 * 4) as f32],
            misc: [frame.index, 0, self.tiles.len() as u32, 0],
            planes: std::array::from_fn(|k| frame.planes[k].to_array()),
        };
        ctx.queue.write_buffer(&self.far_u, 0, bytemuck::bytes_of(&u));

        // ---- the terrain's depth pyramid, from the depth the harness has just drawn
        if let Some(p) = &self.pyramid {
            p.draw(ctx, enc);
        }

        // ---- the nearer trees
        if let Some(m) = &self.mid {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("far stand-in"),
                color_attachments: &[Some(ctx.hdr_attachment())],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("stand-in for the nearer trees"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&m.pipeline);
            pass.set_bind_group(0, &self.bind0, &[]);
            pass.set_bind_group(1, &self.bind_draw[0], &[]);
            pass.set_vertex_buffer(0, m.upright.slice(..));
            pass.draw(0..4, 0..m.upright_count);
            if m.tilted_count > 0 {
                pass.set_pipeline(&m.tilted_pipeline);
                pass.set_bind_group(0, &m.tilted_bind, &[]);
                pass.set_vertex_buffer(0, m.tilted.slice(..));
                pass.draw(0..4, 0..m.tilted_count);
            }
        }

        // ---- which tiles
        let set = &self.sets[frame.index as usize % self.sets.len()];
        let kind = set.kind;
        let labels = set.labels.clone();
        let compute = !matches!(kind, Rast::Hwp | Rast::Hwq);
        let mut direct = self.items_all;
        match cfg.cull {
            Cull::None => {}
            Cull::Cpu => {
                self.cull_cpu(frame);
                direct = self.cpu_items.len() as u32;
                if direct > 0 {
                    ctx.queue.write_buffer(&self.items, 0, bytemuck::cast_slice(&self.cpu_items));
                }
                ctx.queue.write_buffer(&self.counter, 0, bytemuck::cast_slice(&[direct, 0, 0, 0]));
            }
            Cull::Gpu | Cull::Hiz => {
                ctx.queue.write_buffer(&self.counter, 0, bytemuck::cast_slice(&[0u32, 0, 0, 0]));
                ctx.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[256u32, 0, 1, 0]));
                if compute {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("far cull"), timestamp_writes: ctx.timer.compute("far tile cull") });
                    pass.set_pipeline(self.cull.as_ref().unwrap());
                    pass.set_bind_group(0, &self.bind0, &[]);
                    pass.set_bind_group(1, &self.bind_cull, &[]);
                    pass.dispatch_workgroups((self.tiles.len() as u32).div_ceil(64), 1, 1);
                }
            }
        }
        self.items_drawn = direct;
        let indirect = matches!(cfg.cull, Cull::Gpu | Cull::Hiz);
        if indirect && compute {
            let b = self.free.borrow_mut().pop().unwrap_or_else(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("far readback"), size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
            enc.copy_buffer_to_buffer(&self.counter, 0, &b, 0, 16);
            self.readback.push(b);
        }

        // ---- the rasteriser
        let raster_pass = |enc: &mut wgpu::CommandEncoder, mode: usize, label: &str| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("far raster"), timestamp_writes: ctx.timer.compute(label) });
            pass.set_pipeline(&self.raster);
            pass.set_bind_group(0, &self.bind0, &[]);
            pass.set_bind_group(1, &self.bind_raster[mode], &[]);
            if indirect {
                pass.dispatch_workgroups_indirect(&self.args, 0);
            } else if direct > 0 {
                pass.dispatch_workgroups(direct.min(256), direct.div_ceil(256), 1);
            }
        };
        let resolve_pass = |enc: &mut wgpu::CommandEncoder, mode: usize, label: &str| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("far resolve"),
                color_attachments: &[Some(ctx.hdr_attachment())],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render(label),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.bind0, &[]);
            pass.set_bind_group(1, &self.bind_draw[mode], &[]);
            pass.draw(0..3, 0..1);
        };
        let copy_depth = |enc: &mut wgpu::CommandEncoder| {
            // Texture copies require rows padded to 256 bytes. Keep the fast copy on
            // aligned widths and initialise the same compact buffer by compute otherwise.
            if width * 4 % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT != 0 {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("far depth from texture"), timestamp_writes: ctx.timer.compute("far depth copy"),
                });
                pass.set_pipeline(&self.depth_from_texture);
                pass.set_bind_group(0, &self.bind0, &[]);
                pass.set_bind_group(1, &self.bind_raster[0], &[]);
                pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(8), 1);
                return;
            }
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &ctx.targets.depth, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::DepthOnly },
                wgpu::TexelCopyBufferInfo { buffer: &self.depthbuf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) } },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        };
        match kind {
            Rast::C2v => {
                copy_depth(enc);
                enc.clear_buffer(&self.ids, 0, None);
                raster_pass(enc, 0, &labels[0]);
                raster_pass(enc, 1, &labels[1]);
                if !self.skip_resolve {
                    resolve_pass(enc, 0, &labels[2]);
                }
            }
            Rast::C2c => {
                copy_depth(enc);
                enc.clear_buffer(&self.ids, 0, None);
                raster_pass(enc, 0, &labels[0]);
                raster_pass(enc, 2, &labels[1]);
                resolve_pass(enc, 1, &labels[2]);
            }
            Rast::C1p => {
                enc.clear_buffer(&self.ids, 0, None);
                raster_pass(enc, 3, &labels[0]);
                resolve_pass(enc, 2, &labels[2]);
            }
            Rast::Hwp | Rast::Hwq => {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("far hardware"),
                    color_attachments: &[Some(ctx.hdr_attachment())],
                    depth_stencil_attachment: Some(ctx.depth_attachment()),
                    timestamp_writes: ctx.timer.render(&labels[0]),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.bind0, &[]);
                pass.set_bind_group(1, &self.bind_draw[0], &[]);
                if kind == Rast::Hwp {
                    pass.set_pipeline(self.hw_point.as_ref().unwrap());
                    pass.draw(0..self.records, 0..1);
                } else {
                    pass.set_pipeline(self.hw_quad.as_ref().unwrap());
                    pass.draw(0..4, 0..self.records);
                }
            }
        }

        // ---- the average of the frames since the camera stopped
        if let Some(a) = &self.acc {
            let k = if frame.still == 0 { 1 } else { frame.still % cfg.acc + 1 };
            a.draw(ctx, enc, 1.0 / k as f64);
        }
        if let Some(m) = &mut self.metric {
            m.draw(ctx, enc, frame);
        }
    }

    fn stats(&self) -> Vec<(String, f64)> {
        let items = if matches!(self.cfg.cull, Cull::Gpu | Cull::Hiz) { *self.gpu_items.borrow() } else { self.items_drawn };
        vec![
            ("far records".into(), self.records as f64),
            ("far record megabytes".into(), self.record_bytes as f64 / 1e6),
            ("far bytes per record".into(), self.cfg.rec as f64),
            ("far tiles".into(), self.tiles.iter().filter(|t| t.count > 0).count() as f64),
            ("far items drawn (64 records each)".into(), items as f64),
            ("far items in all".into(), self.items_all as f64),
            ("far build ms (sort, order, pack)".into(), self.build_ms),
            ("far order ms".into(), self.order_ms),
            ("far height error m (4 byte records)".into(), self.height_error as f64),
        ]
    }
}
