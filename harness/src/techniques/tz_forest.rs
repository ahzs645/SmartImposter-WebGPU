//! Technique "forest": the five techniques of the WebGPU experiments as one renderer, each in the
//! band it was built for (web/RESULTS-combined.md has the measurements):
//!
//! * **near** (t5_near): real meshes within the desktop's mesh distance (50 m, band 12 m, scaled
//!   per variant), dissolved against the impostor copy pixel by pixel (forest/near.rs, mesh.wgsl);
//! * **march** (tm_march): the desktop's parallax octahedral march on rasterised boxes for every
//!   plant the far field does not take (forest/march.wgsl);
//! * **far** (tf_far): the compute point rasteriser for crowns under about 2 px, its own records,
//!   culling and depth / tree passes, resolved into the G-buffer (forest/far_gbuf.wgsl);
//! * **shadows** (ts_shadows): the desktop's sun-shadow march through the 2.5D grid, out to
//!   `dist` metres, applied to every band in one lighting pass (forest/light.wgsl);
//! * **canopy** (t5_canopy): the canopy height map and the geometric-optical model for the
//!   shadows beyond, and (switch `thin`) for trees thinned away;
//! * one temporal pass (t5_near's): jitter, reprojection, and a still camera's plain average.
//!
//! Every band writes one G-buffer (forest/shared.wgsl) into the frame's one reverse-Z depth; one
//! full-screen pass lights it. Switches ride in the page's address, `&fo=key:value,...`
//! (`Config`).

#[path = "near/data.rs"]
mod near_data;
#[path = "forest/near.rs"]
mod near;

use super::t5_canopy::{axis, build_height, f32s, generated_crowns, parse_tables, texture, u32_at, upload_rgba16, CanopyU, GOLIT};
use super::t5_near::temporal::Temporal;
use super::tf_far::Far;
use super::ts_shadows::build::{plant_boxes, Grid};
use super::ts_shadows::{Instance, Params};
use super::{Entry, Technique, World};
use crate::gpu::{Ctx, FrameInfo, DEPTH_FORMAT, HDR_FORMAT};
use crate::pack::{variant_of, KIND_TREE};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub const ENTRY: Entry = Entry {
    name: "forest",
    about: "the five techniques combined: meshes near, the march, far points, traced and canopy shadows, one temporal pass",
    atlas_skip_levels: 0,
    keep_atlas_files: true,
    create: |ctx, world| Box::new(Forest::new(ctx, world)),
};

/// The G-buffer's targets (forest/shared.wgsl).
pub const G_FORMATS: [wgpu::TextureFormat; 4] = [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rg32Uint];

// ------------------------------------------------------------------------------------ switches

#[derive(Clone, Debug)]
struct Config {
    /// traced shadows out to `dist` m, fading to the canopy's by `fade` m (default: the whole
    /// forest traced; RESULTS-combined.md, rows f01, f05, f06, f12: the canopy's far shadows are
    /// further from the desktop than tracing, for 0.6 ms at the worst station)
    dist: f32,
    fade: f32,
    /// 0 no shadows, 1 the canopy's only, 2 traced + canopy
    shadow: u32,
    /// ground sky light: 0 the harness's stand-in (by cover), 1 the canopy's gap fraction
    gnd: u32,
    /// far-field handover: crown frame width in pixels, half band as a fraction
    hand: f32,
    xf: f32,
    /// mesh distance and band (m); 0: no meshes
    lod: f32,
    band: f32,
    /// mesh levels: grid of at most `k` pixels
    k: f32,
    /// the march's groups of draws
    slabs: u32,
    /// the temporal pass
    taa: bool,
    /// coverage thresholds per shadow march (technique `shadows`' `ns`; 1 = the desktop's single sample)
    ns: u32,
    /// thin the trees the far field could have between d0 and d1 (m), the canopy's model filling in
    thin: bool,
    d0: f32,
    d1: f32,
    /// canopy shadows hand over to the model's sunlit shares between these (m)
    s0: f32,
    s1: f32,
}

impl Config {
    fn from_page() -> Self {
        let mut c = Config { dist: 1.0e6, fade: 1.0e6, shadow: 2, gnd: 1, hand: 2.0, xf: 0.25, lod: 50.0, band: 12.0, k: 1.0, slabs: 4, taa: true, ns: 16, thin: false, d0: 2500.0, d1: 4500.0, s0: 1200.0, s1: 3000.0 };
        let text = near_data::url_param("fo").unwrap_or_default();
        for item in text.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = item.split_once(':').unwrap_or((item, "1"));
            let f = v.parse::<f32>().unwrap_or(0.0);
            match k {
                "dist" => c.dist = f,
                "fade" => c.fade = f,
                "shadow" => c.shadow = f as u32,
                "gnd" => c.gnd = f as u32,
                "hand" => c.hand = f,
                "xf" => c.xf = f,
                "lod" => c.lod = f,
                "band" => c.band = f,
                "k" => c.k = f,
                "slabs" => c.slabs = (f as u32).max(1),
                "taa" => c.taa = f != 0.0,
                "ns" => c.ns = (f as u32).clamp(1, 32),
                "thin" => c.thin = f != 0.0,
                "d0" => c.d0 = f,
                "d1" => c.d1 = f,
                "s0" => c.s0 = f,
                "s1" => c.s1 = f,
                _ => web_sys::console::warn_1(&format!("forest: unknown option {k}").into()),
            }
        }
        c.fade = c.fade.max(c.dist);
        c
    }
}

// ------------------------------------------------------------------------------- GPU records

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VariantInfo {
    center_radius: [f32; 4],
    frame: [f32; 4],
    atlas: [f32; 4],
    res: [f32; 4],
    trans: [f32; 4],
    leaf_tint: [f32; 4],
    bark_tint: [f32; 4],
    trans_tint: [f32; 4],
    bmin: [f32; 4],
    bmax: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForestU {
    jit: [f32; 4],
    hand: [f32; 4],
    lod: [f32; 4],
    mode: [u32; 4],
    shadow: [f32; 4],
    thin: [f32; 4],
}

const MAX_VARIANTS: usize = 16;
const TRANS_GAIN: f32 = 8.0;

fn pack_yaw_scale(yaw: f32, scale: f32) -> u32 {
    let turn = (yaw / std::f32::consts::TAU).rem_euclid(1.0);
    let y = ((turn * 65536.0).round() as u32) & 0xFFFF;
    let s = ((scale / 4.0).clamp(0.0, 1.0) * 65535.0).round() as u32;
    y | s << 16
}

use crate::now;

// ------------------------------------------------------------------------------- the march's plants

/// A square of ground and its plants (tm_march.rs's quadtree): one run of the instance buffer,
/// which is in Morton order of the finest cells.
#[derive(Clone, Copy)]
struct Node {
    first: u32,
    count: u32,
    lo: Vec3,
    hi: Vec3,
    /// the farthest a plant of it can be from the camera and still be the march's (m)
    reach: f32,
}

const EMPTY: Node = Node { first: 0, count: 0, lo: Vec3::splat(f32::MAX), hi: Vec3::splat(f32::MIN), reach: 0.0 };
const CELL: f32 = 128.0;
const BOX_NEAR: f32 = 192.0;

fn morton(x: u32, z: u32) -> u32 {
    let spread = |v: u32| {
        let mut v = v & 0xFFFF;
        v = (v | v << 8) & 0x00FF00FF;
        v = (v | v << 4) & 0x0F0F0F0F;
        v = (v | v << 2) & 0x33333333;
        (v | v << 1) & 0x55555555
    };
    spread(x) | spread(z) << 1
}

#[derive(Clone, Copy)]
struct Draw {
    first: u32,
    count: u32,
    near: f32,
}

struct Quadtree {
    levels: Vec<Vec<Node>>,
}

impl Quadtree {
    /// The plants sorted into cells: the instance records in that order, and each one's number in
    /// the pack's order. `reach_of(variant, scale)`: how far away the march may still draw it.
    fn build(world: &World, reach_of: impl Fn(usize, f32) -> f32) -> (Quadtree, Vec<Instance>, Vec<u32>) {
        let (upright, tilted) = (world.scene.upright(), world.scene.tilted());
        let half = world.scene.forest_radius + 64.0;
        let grid = ((2.0 * half / CELL).ceil() as u32).next_power_of_two().max(2);
        let origin = -(grid as f32) * CELL * 0.5;
        let cell_of = |p: &[f32; 3]| {
            let c = |v: f32| (((v - origin) / CELL) as i32).clamp(0, grid as i32 - 1) as u32;
            morton(c(p[0]), c(p[2]))
        };
        let cells = (grid * grid) as usize;
        let mut start = vec![0u32; cells + 1];
        for p in upright {
            start[cell_of(&p.pos) as usize + 1] += 1;
        }
        for p in tilted {
            start[cell_of(&p.pos) as usize + 1] += 1;
        }
        for k in 0..cells {
            start[k + 1] += start[k];
        }
        let total = start[cells] as usize;
        let mut leaves: Vec<Node> = (0..cells).map(|k| Node { first: start[k], ..EMPTY }).collect();
        let mut inst = vec![Instance::zeroed(); total];
        let mut plant = vec![0u32; total];
        let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let mut put = |pos: [f32; 3], scale: f32, yaw: f32, data: u32, tilt: [i16; 2], number: u32| {
            let vi = variant_of(data);
            let v = &world.variants[vi];
            let node = &mut leaves[cell_of(&pos) as usize];
            let at = (node.first + node.count) as usize;
            let width = world.scene.width_scale(number as usize, scale);
            let size = if world.scene.has_widths() { [width, scale] } else { [0.0; 2] };
            inst[at] = Instance { pos, yaw_scale: pack_yaw_scale(yaw, scale), data, tilt, size };
            plant[at] = number;
            node.count += 1;
            let p = Vec3::from(pos);
            let extent = scale.max(width);
            let r = (v.radius + v.center.length()) * extent;
            node.lo = node.lo.min(p - r);
            node.hi = node.hi.max(p + r);
            node.reach = node.reach.max(reach_of(vi, extent) + r);
        };
        for (k, p) in upright.iter().enumerate() {
            put(p.pos, p.scale, p.yaw, p.data, [0, 0], k as u32);
        }
        for (k, p) in tilted.iter().enumerate() {
            put(p.pos, p.scale, p.yaw, p.data, [q(p.up_x), q(p.up_z)], (upright.len() + k) as u32);
        }
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let below = levels.last().unwrap();
            let up: Vec<Node> = below
                .chunks_exact(4)
                .map(|c| {
                    let mut n = Node { first: c[0].first, ..EMPTY };
                    for k in c.iter().filter(|k| k.count > 0) {
                        n.count += k.count;
                        n.lo = n.lo.min(k.lo);
                        n.hi = n.hi.max(k.hi);
                        n.reach = n.reach.max(k.reach);
                    }
                    n
                })
                .collect();
            levels.push(up);
        }
        (Quadtree { levels }, inst, plant)
    }

    /// The runs of plants the march may draw this frame, nearest first.
    fn select(&self, frame: &FrameInfo, out: &mut Vec<Draw>) {
        out.clear();
        self.visit(self.levels.len() - 1, 0, frame, out);
        out.sort_by(|a, b| a.near.total_cmp(&b.near));
    }

    fn visit(&self, level: usize, code: usize, frame: &FrameInfo, out: &mut Vec<Draw>) {
        let n = &self.levels[level][code];
        if n.count == 0 || !frame.box_visible(n.lo, n.hi) {
            return;
        }
        let cam = frame.cam.pos;
        let near = (n.lo - cam).max(cam - n.hi).max(Vec3::ZERO).length();
        if near > n.reach {
            return;
        }
        let size = CELL * (1u32 << level) as f32;
        if level == 0 || size <= 0.5 * near {
            out.push(Draw { first: n.first, count: n.count, near });
            return;
        }
        for k in 0..4 {
            self.visit(level - 1, code * 4 + k, frame, out);
        }
    }
}

// ------------------------------------------------------------------------------ the technique

struct Canopy {
    height: wgpu::TextureView,
    hazel: wgpu::TextureView,
    dens0: wgpu::TextureView,
    dens1: wgpu::TextureView,
    tables: wgpu::Buffer,
    cu: wgpu::Buffer,
    megabytes: f64,
}

/// Technique `canopy`'s shading data (t5_canopy.rs Canopy::new, the same code): the canopy
/// height map and its pyramid of maxima, the hazel's map, the stand's density maps and the crown
/// tables cut at this run's sun, and its uniform block with its default switches.
fn canopy_data(ctx: &Ctx, world: &World, cfg: &Config) -> Canopy {
    let nvar = world.variants.len();
    let pgmaps = world.scene.has_widths();
    let tabs = if pgmaps { generated_crowns(world.variants) } else { parse_tables() };
    assert!(tabs.crowns.len() == nvar, "t5_canopy_tables.bin was made for another pack");
    let radius = world.scene.forest_radius;
    let is_tree = |v: usize| world.variants[v].kind == KIND_TREE;
    let persistent = |v: usize| is_tree(v) && world.variants[v].cull <= 0.0;
    let mut megabytes = 0.0;

    // (the height maps are only walked where shadows are not traced: with the whole forest
    // traced, the default, they are never read, and a small one stands in for them; the stand's
    // density maps, which the ground's sky light reads, keep their full size below)
    let traced_all = cfg.shadow == 2 && cfg.dist >= 2.0 * radius + 1000.0;
    let full = if pgmaps { 1024 } else if radius > 5000.0 { 8192 } else { 4096 };
    let n = if traced_all { 256 } else { full };
    let half = radius + 60.0;
    let origin = -half;
    let cell = 2.0 * half / n as f32;
    let base = world.terrain.height_at(0.0, 0.0);
    let hm = build_height(world, &tabs.crowns, n, origin, cell, base, 1.0, persistent);
    const LEVELS: usize = 7;
    let height_tex = texture(ctx, "forest canopy height map", n as u32, LEVELS as u32, wgpu::TextureFormat::Rgba16Float);
    upload_rgba16(ctx, &height_tex, 0, n, &hm.data);
    megabytes += (n * n * 8) as f64 * 4.0 / 3.0 / 1e6;
    {
        let mut prev: Vec<[f32; 4]> = hm.data.iter().map(|t| [t[0], if t[3] > 0.0 { t[1] } else { 0.0 }, 0.0, t[3]]).collect();
        let mut pn = n;
        for level in 1..LEVELS {
            let m = pn / 2;
            let mut next = vec![[0.0f32; 4]; m * m];
            for j in 0..m {
                for i in 0..m {
                    let mut ground = f32::MIN;
                    let mut top = f32::MIN;
                    for (dj, di) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let t = prev[(j * 2 + dj) * pn + i * 2 + di];
                        ground = ground.max(t[0]);
                        top = top.max(t[0] + t[1]);
                    }
                    next[j * m + i] = [ground, top - ground + 0.05, 0.0, 1.0];
                }
            }
            upload_rgba16(ctx, &height_tex, level as u32, m, &next);
            prev = next;
            pn = m;
        }
    }
    let top_all = hm.top.max(base) + 1.0;
    drop(hm);

    let hn = n / 2;
    let hcell = 2.0 * half / hn as f32;
    let hz = build_height(world, &tabs.crowns, hn, origin, hcell, base, 1.0, |v| is_tree(v) && world.variants[v].cull > 0.0);
    let hazel_tex = texture(ctx, "forest canopy hazel map", hn as u32, 1, wgpu::TextureFormat::Rgba16Float);
    upload_rgba16(ctx, &hazel_tex, 0, hn, &hz.data);
    megabytes += (hn * hn * 8) as f64 / 1e6;
    drop(hz);
    let tree_cull = world.variants.iter().filter(|v| v.kind == KIND_TREE).map(|v| v.cull).fold(0.0f32, f32::max);

    let dn = (full / 8).max(64);
    let dcell = 2.0 * half / dn as f32;
    let mut slots = vec![-1i32; nvar];
    let mut next_slot = 0;
    for (v, s) in slots.iter_mut().enumerate() {
        if persistent(v) {
            *s = next_slot.min(4);
            next_slot += 1;
        }
    }
    let mut dens0 = vec![[0.0f32; 4]; dn * dn];
    let mut dens1 = vec![[0.0f32; 4]; dn * dn];
    let (mut sum_top, mut sum_side) = (0.0f64, 0.0f64);
    for (i, p) in world.scene.upright()[..world.scene.trees].iter().enumerate() {
        let v = variant_of(p.data);
        if !persistent(v) {
            continue;
        }
        let c = tabs.crowns[v];
        let width = world.scene.width_scale(i, p.scale);
        let (a_top, a_side) = (c.a_top * width * width, c.a_side * width * p.scale);
        sum_top += a_top as f64;
        sum_side += a_side as f64;
        let ground = world.terrain.height_at(p.pos[0], p.pos[2]);
        let h = (p.pos[1] - ground + c.h * p.scale).max(0.5);
        let (gx, gz) = ((p.pos[0] - origin) / dcell - 0.5, (p.pos[2] - origin) / dcell - 0.5);
        let (i0, j0) = (gx.floor(), gz.floor());
        let (fx, fz) = (gx - i0, gz - j0);
        for (di, dj, w) in [(0, 0, (1.0 - fx) * (1.0 - fz)), (1, 0, fx * (1.0 - fz)), (0, 1, (1.0 - fx) * fz), (1, 1, fx * fz)] {
            let (i, j) = (i0 as isize + di, j0 as isize + dj);
            if i < 0 || j < 0 || i >= dn as isize || j >= dn as isize {
                continue;
            }
            let k = j as usize * dn + i as usize;
            let w = w / (dcell * dcell);
            dens0[k][0] += a_top * w;
            dens0[k][1] += a_side * w;
            dens0[k][2] += a_top * w * h;
            dens0[k][3] += a_top * w * c.b * p.scale;
            if (0..4).contains(&slots[v]) {
                dens1[k][slots[v] as usize] += a_top * w;
            }
        }
    }
    for (a, b) in dens0.iter().zip(dens1.iter_mut()) {
        let w = a[0].max(1e-6);
        *b = [b[0] / w, b[1] / w, b[2] / w, b[3] / w];
    }
    let dens0_tex = texture(ctx, "forest canopy stand", dn as u32, 1, wgpu::TextureFormat::Rgba16Float);
    let dens1_tex = texture(ctx, "forest canopy stand shares", dn as u32, 1, wgpu::TextureFormat::Rgba16Float);
    upload_rgba16(ctx, &dens0_tex, 0, dn, &dens0);
    upload_rgba16(ctx, &dens1_tex, 0, dn, &dens1);
    megabytes += (dn * dn * 16) as f64 / 1e6;
    let mean_ratio = if sum_top > 0.0 { (sum_side / sum_top) as f32 } else { 1.0 };

    let sun = ctx.light.sun_dir;
    let sun_zen = sun.y.clamp(-1.0, 1.0).acos();
    let (si, sf) = axis(&tabs.sun_zen, sun_zen);
    let (nv, na) = (tabs.nv, tabs.na);
    let mut table: Vec<[f32; 4]> = Vec::new();
    for v in 0..nvar {
        table.extend(tabs.view[v].chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]));
        let row = nv * na * 4;
        let (a, b) = (&tabs.direct[v][si * row..(si + 1) * row], &tabs.direct[v][(si + 1) * row..(si + 2) * row]);
        table.extend(a.chunks_exact(4).zip(b.chunks_exact(4)).map(|(x, y)| [x[0] + (y[0] - x[0]) * sf, x[1] + (y[1] - x[1]) * sf, x[2] + (y[2] - x[2]) * sf, x[3] + (y[3] - x[3]) * sf]));
    }
    for v in 0..16 {
        table.push(world.variants.get(v).map_or([0.0; 4], |x| [x.class(), x.impostor_trans[0], x.impostor_trans[1], x.impostor_trans[2]]));
    }
    let lit_offset = table.len();
    let (cover_axis, sun_axis, view_axis, az_axis, lit) = if pgmaps {
        let horizon = std::f32::consts::FRAC_PI_2;
        (vec![0.0, 1.0], vec![0.0, horizon], vec![0.0, horizon],
         vec![0.0, std::f32::consts::PI], vec![1.0; 16])
    } else {
        let (nc, ns2, nv2, np) = (u32_at(GOLIT, 8), u32_at(GOLIT, 12), u32_at(GOLIT, 16), u32_at(GOLIT, 20));
        (f32s(GOLIT, 24, nc), f32s(GOLIT, 24 + nc * 4, ns2),
         f32s(GOLIT, 24 + (nc + ns2) * 4, nv2), f32s(GOLIT, 24 + (nc + ns2 + nv2) * 4, np),
         f32s(GOLIT, 24 + (nc + ns2 + nv2 + np) * 4, nc * ns2 * nv2 * np))
    };
    let (nc, ns2, nv2, np) = (cover_axis.len(), sun_axis.len(), view_axis.len(), az_axis.len());
    let sun_zen_p = (mean_ratio * sun_zen.tan().min(50.0)).atan();
    let (li, lf) = axis(&sun_axis, sun_zen_p);
    for k in 0..8 {
        table.push([*cover_axis.get(k).unwrap_or(&1e9), *view_axis.get(k).unwrap_or(&1e9), *az_axis.get(k).unwrap_or(&1e9), 0.0]);
    }
    for c in 0..nc {
        for v in 0..nv2 {
            for p in 0..np {
                let at = |s: usize| lit[((c * ns2 + s) * nv2 + v) * np + p];
                table.push([at(li) + (at(li + 1) - at(li)) * lf, 0.0, 0.0, 0.0]);
            }
        }
    }
    let tables = ctx.buffer_with("forest canopy tables", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&table));

    // (t5_canopy.rs Config::default: shadow 2, law 0, hier 1, ramp 2.5 - 4.5 km, far 2, lit 4,
    // col 1, hazel 1, own 0.1, litk 0.15; s0, s1 and the sky light from this technique's switches;
    // thinning off: the reference forest is not thinned)
    let mut cu = CanopyU::zeroed();
    cu.map = [origin, cell, n as f32, (LEVELS - 1) as f32];
    cu.hazel = [hcell, hn as f32, tree_cull, base];
    cu.dens = [dcell, dn as f32, mean_ratio, top_all];
    cu.opt0 = [2.0, 0.0, 0.0, 1.0];
    cu.opt1 = [if cfg.thin { 2.0 } else { 0.0 }, cfg.d0, cfg.d1, 2.0];
    cu.opt2 = [4.0, 1.0, cfg.s0, cfg.s1];
    cu.opt3 = [cfg.gnd as f32, 0.0, 1.0, 0.1];
    let lh = Vec3::new(sun.x, 0.0, sun.z).length().max(1e-5);
    cu.sun = [lh / sun.y.max(1e-3), sun.x / lh, sun.z / lh, 0.15];
    cu.tab = [nv as f32, na as f32, lit_offset as f32, nvar as f32];
    cu.tab2 = [nc as f32, nv2 as f32, np as f32, 0.0];
    for v in 0..nvar {
        let c = tabs.crowns[v];
        cu.vars[v] = [c.a_top, c.a_side, c.h, c.b, c.r, world.variants[v].cull, if persistent(v) { 1.0 } else { 0.0 }, slots[v] as f32];
    }
    let cu_buf = ctx.buffer_with("forest canopy uniforms", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&cu));
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    Canopy { height: v(&height_tex), hazel: v(&hazel_tex), dens0: v(&dens0_tex), dens1: v(&dens1_tex), tables, cu: cu_buf, megabytes }
}

/// A section of another technique's WGSL, from the line holding `from` up to the line holding
/// `to` (not included): the lighting pass takes technique `shadows`' and `canopy`'s functions
/// as they are written there.
fn section(src: &str, from: &str, to: &str) -> String {
    let a = src.find(from).unwrap_or_else(|| panic!("forest: no '{from}' in the source"));
    let b = a + src[a..].find(to).unwrap_or_else(|| panic!("forest: no '{to}' after '{from}'"));
    src[a..b].to_string()
}

pub struct Forest {
    cfg: Config,
    temporal: Temporal,
    fu_buf: wgpu::Buffer,
    fu: ForestU,
    g_views: Vec<wgpu::TextureView>,
    meshes: near::Meshes,
    // the march
    tree: Quadtree,
    march_instances: wgpu::Buffer,
    march_plants: wgpu::Buffer,
    march_box: wgpu::RenderPipeline,
    march_rect: wgpu::RenderPipeline,
    march_bind: wgpu::BindGroup,
    depth_copy: wgpu::Texture,
    draws: Vec<Draw>,
    // the far field
    far: Far,
    far_gbuf: wgpu::RenderPipeline,
    // lighting
    light: wgpu::RenderPipeline,
    light_binds: [wgpu::BindGroup; 3],
    // counters
    marched: u32,
    passes: u32,
    facts: Vec<(String, f64)>,
}

impl Forest {
    fn new(ctx: &Ctx, world: &World) -> Self {
        let d = &ctx.device;
        let mut cfg = Config::from_page();
        if world.scene.has_widths() {
            // Trace actual stems. Inventory closure supplies the ground's diffuse canopy shade.
            cfg.gnd = 0;
            cfg.ns = cfg.ns.min(4);
        }
        web_sys::console::log_1(&format!("forest: {cfg:?}").into());
        assert!(world.variants.len() <= MAX_VARIANTS, "the forest's variant table holds {MAX_VARIANTS}");
        let mut facts: Vec<(String, f64)> = Vec::new();
        let (w, h) = (ctx.targets.width, ctx.targets.height);
        let pixel_angle = 2.0 * (ctx.fov_y_deg.to_radians() * 0.5).tan() / h as f32;
        let storage = wgpu::BufferUsages::STORAGE;

        // ---- the canopy first: its height map is the largest thing built in memory
        let t0 = now();
        let canopy = canopy_data(ctx, world, &cfg);
        facts.push(("canopy build ms".into(), now() - t0));
        facts.push(("canopy gpu megabytes".into(), canopy.megabytes));

        // ---- the far field (technique `far`, its defaults but the desktop's white noise, no
        // stand-in for the nearer trees, no jitter of its own: the temporal pass moves the picture)
        let t0 = now();
        let thin = if cfg.thin { format!(",thin:prefix,sched:ramp,tbase:{},tnear:{}", cfg.d0, cfg.d1) } else { String::new() };
        let mut far = Far::with_text(ctx, world, &format!("mid:0,noise:white,jit:0,hand:{},xf:{}{thin}", cfg.hand, cfg.xf));
        far.skip_resolve = true;
        facts.push(("far build ms".into(), now() - t0));
        let far_capable = far.far_capable.clone();
        let [hand, xf] = far.handover();
        let quant = far.quant;

        // ---- the march's plants: every plant, in cells; each the march's while it is at least
        // the handover size (or, for a variant the far field never has, until its draw distance)
        let t0 = now();
        let reach_of = |vi: usize, scale: f32| {
            let v = &world.variants[vi];
            if far_capable[vi] {
                // (a little over: the far field judges the size from its quantised scale)
                1.02 * 2.0 * v.frame_half[0] * (scale + quant[1]) / (hand * (1.0 - xf) * pixel_angle)
            } else if v.cull > 0.0 {
                v.cull
            } else {
                f32::MAX
            }
        };
        let (tree, inst, plants) = Quadtree::build(world, reach_of);
        facts.push(("march sort ms".into(), now() - t0));
        let march_instances = ctx.buffer_with("forest plants", wgpu::BufferUsages::VERTEX | storage, bytemuck::cast_slice(&inst));
        let march_plants = ctx.buffer_with("forest plant numbers", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&plants));
        drop(plants);

        // ---- the shadows' grid, over the same records (technique `shadows`, CPU build)
        let t0 = now();
        let g = Grid::build(&plant_boxes(&inst, world.variants), 8.0);
        facts.push(("grid build ms".into(), now() - t0));
        facts.push(("grid megabytes".into(), (g.start.len() * 4 + g.items.len() * 4 + g.hmax.len() * 4) as f64 / 1e6));
        drop(inst);
        let mut params = Params::zeroed();
        params.grid = [g.min[0], g.min[1], g.cell, g.top];
        params.dims[0] = g.levels;
        params.dims[1] = 0;
        for k in 0..8 {
            params.level_off[k / 4][k % 4] = g.level_off[k];
            params.level_n[k / 4][k % 4] = g.level_n[k];
        }
        let cell_start = ctx.buffer_with("forest grid cell starts", storage, bytemuck::cast_slice(&g.start));
        let cell_items = ctx.buffer_with("forest grid tree references", storage, bytemuck::cast_slice(&g.items));
        let cell_hmax = ctx.buffer_with("forest grid cell tops", storage, bytemuck::cast_slice(&g.hmax));
        drop(g);

        // ---- per variant
        let fu_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("forest uniform"), size: std::mem::size_of::<ForestU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (rows, first_row, row_count) = super::tm_march::frame_bounds(world);
        // (the meshes are loaded before the variant table: it carries their species numbers)
        let shared = include_str!("forest/shared.wgsl");
        let info_tmp = ctx.buffer_with("forest variants", wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, &[0u8; MAX_VARIANTS * std::mem::size_of::<VariantInfo>()]);
        let meshes = near::Meshes::new(ctx, world, &info_tmp, &fu_buf, &format!("{shared}\n{}", include_str!("forest/mesh.wgsl")));
        let mut infos = [VariantInfo::zeroed(); MAX_VARIANTS];
        for (i, (v, a)) in world.variants.iter().zip(&world.atlases.places).enumerate() {
            let (bright, tb) = meshes.species[i];
            infos[i] = VariantInfo {
                center_radius: [v.center.x, v.center.y, v.center.z, v.radius],
                frame: [v.frame_half[0], v.frame_half[1], v.cull, v.class()],
                atlas: [a.uv_scale[0], a.uv_scale[1], v.grid as f32, a.mips as f32],
                res: [a.res[0], a.res[1], a.layer as f32, v.lod_scale.max(1e-3)],
                trans: [v.impostor_trans[0], v.impostor_trans[1], v.impostor_trans[2], if v.alpha_cards { 1.0 } else { 0.0 }],
                leaf_tint: [v.leaf_tint[0], v.leaf_tint[1], v.leaf_tint[2], bright],
                bark_tint: [v.bark_tint[0], v.bark_tint[1], v.bark_tint[2], if meshes.has_mesh[i] && cfg.lod > 0.0 { 1.0 } else { 0.0 }],
                trans_tint: [2.0 * TRANS_GAIN * v.trans_tint[0], 2.0 * TRANS_GAIN * v.trans_tint[1], 2.0 * TRANS_GAIN * v.trans_tint[2], 0.33 / tb],
                bmin: [v.bmin.x, v.bmin.y, v.bmin.z, first_row[i] as f32],
                bmax: [v.bmax.x, v.bmax.y, v.bmax.z, if far_capable[i] { 1.0 } else { 0.0 }],
            };
        }
        ctx.queue.write_buffer(&info_tmp, 0, bytemuck::cast_slice(&infos));
        let info_buf = info_tmp;
        facts.push(("mesh load ms".into(), meshes.load_ms));
        facts.push(("mesh megabytes".into(), meshes.megabytes));

        // ---- the G-buffer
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
        let g_views: Vec<wgpu::TextureView> = G_FORMATS.iter().enumerate().map(|(k, &f)| target(&format!("forest g{k}"), f)).collect();
        let g_targets: Vec<Option<wgpu::ColorTargetState>> = G_FORMATS.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })).collect();

        // ---- the march's pipeline
        let bounds_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("forest march frame bounds"),
            size: wgpu::Extent3d { width: 288, height: row_count, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &bounds_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&rows),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(288 * 16), rows_per_image: Some(row_count) },
            wgpu::Extent3d { width: 288, height: row_count, depth_or_array_layers: 1 },
        );
        let bounds_view = bounds_tex.create_view(&Default::default());
        let depth_copy = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("forest depth before"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_copy_view = depth_copy.create_view(&Default::default());
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let uni = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let sto = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let tex = |binding: u32, ty: wgpu::TextureSampleType, dim: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: ty, view_dimension: dim, multisampled: false }, count: None };
        let smp = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let filt = wgpu::TextureSampleType::Float { filterable: true };
        let raw = wgpu::TextureSampleType::Float { filterable: false };
        let depth_ty = wgpu::TextureSampleType::Depth;
        let d2 = wgpu::TextureViewDimension::D2;
        let d2a = wgpu::TextureViewDimension::D2Array;
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let a = world.atlases;
        let march_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest march"),
            entries: &[uni(0), uni(1), uni(2), tex(3, filt, d2a), tex(4, filt, d2a), tex(5, filt, d2a), tex(6, filt, d2a), smp(7), tex(8, raw, d2), tex(9, depth_ty, d2)],
        });
        let march_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("forest march"),
            layout: &march_layout,
            entries: &[
                buf(0, &ctx.frame_buffer),
                buf(1, &info_buf),
                buf(2, &fu_buf),
                view(3, &a.albedo),
                view(4, &a.normal),
                view(5, &a.depth),
                view(6, &a.vis),
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                view(8, &bounds_view),
                view(9, &depth_copy_view),
            ],
        });
        let march_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("forest march"), bind_group_layouts: &[Some(&march_layout)], immediate_size: 0 });
        let march_module = ctx.shader("forest march", &format!("{shared}\n{}", include_str!("forest/march.wgsl")));
        let march_pipe = |vs: &str, boxes: bool| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("forest march"),
                layout: Some(&march_pl),
                vertex: wgpu::VertexState {
                    module: &march_module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Uint32, 3 => Snorm16x2, 5 => Float32x2] }),
                        Some(wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![4 => Uint32] }),
                    ],
                },
                primitive: wgpu::PrimitiveState {
                    topology: if boxes { wgpu::PrimitiveTopology::TriangleList } else { wgpu::PrimitiveTopology::TriangleStrip },
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: if boxes { Some(wgpu::Face::Front) } else { None },
                    ..Default::default()
                },
                depth_stencil: Some(ctx.depth_state()),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &march_module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &g_targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let march_box = march_pipe("vs_box", true);
        let march_rect = march_pipe("vs_rect", false);

        // ---- the far field's resolve into the G-buffer
        let far_module = ctx.shader("forest far", &format!("{}{}\n{}", far.header, include_str!("tf_far_core.wgsl"), include_str!("forest/far_gbuf.wgsl")));
        let far_gbuf = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("forest far"),
            layout: Some(&far.pl_draw),
            vertex: wgpu::VertexState { module: &far_module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Always), ..ctx.depth_state() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &far_module, entry_point: Some("fs_gbuf"), compilation_options: Default::default(), targets: &g_targets }),
            multiview_mask: None,
            cache: None,
        });

        // ---- the lighting pass: the terrain as technique `shadows` reads it
        let terrain = world.terrain;
        let n = terrain.n;
        let mut nrm = vec![0u8; n * n * 4];
        let mut hd = vec![0f32; n * n * 2];
        for j in 0..n {
            for i in 0..n {
                let k = j * n + i;
                let (il, ir, jd, ju) = (i.saturating_sub(1), (i + 1).min(n - 1), j.saturating_sub(1), (j + 1).min(n - 1));
                let elevation = |index| {
                    let height: f32 = terrain.heights[index];
                    if height.is_finite() { height } else if terrain.heights[k].is_finite() { terrain.heights[k] } else { 0.0 }
                };
                let dx = (elevation(j * n + ir) - elevation(j * n + il)) / (terrain.xs[ir] - terrain.xs[il]).max(1e-3);
                let dz = (elevation(ju * n + i) - elevation(jd * n + i)) / (terrain.xs[ju] - terrain.xs[jd]).max(1e-3);
                let nv = Vec3::new(-dx, 1.0, -dz).normalize();
                let q8 = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                nrm[k * 4..k * 4 + 4].copy_from_slice(&[q8(nv.x), q8(nv.y), q8(nv.z), q8(terrain.bank[k] as f32 / 255.0)]);
                hd[k * 2] = elevation(k);
                hd[k * 2 + 1] = terrain.depth[k];
            }
        }
        let grid_tex = |label: &str, format: wgpu::TextureFormat, texel: u32, data: &[u8], side: u32| {
            let size = wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 };
            let t = d.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * texel), rows_per_image: Some(side) },
                size,
            );
            t.create_view(&Default::default())
        };
        let terr_nrm = grid_tex("forest terrain normals", wgpu::TextureFormat::Rgba8Snorm, 4, &nrm, n as u32);
        let terr_hd = grid_tex("forest terrain heights", wgpu::TextureFormat::Rg32Float, 8, bytemuck::cast_slice(&hd), n as u32);
        drop((nrm, hd));
        const LUT_STEP: f32 = 2.0;
        let lut_n = (2.0 * terrain.half / LUT_STEP).ceil() as usize + 1;
        let lut: Vec<u32> = (0..lut_n)
            .map(|k| {
                let x = -terrain.half + k as f32 * LUT_STEP;
                (terrain.xs.partition_point(|&c| c <= x).clamp(1, n - 1) - 1) as u32
            })
            .collect();
        params.terr = [terrain.half, LUT_STEP, n as f32, lut_n as f32];
        params.opt = [cfg.fade, terrain.heights.iter().zip(&terrain.depth).map(|(h, w)| h + w).fold(f32::MIN, f32::max) + 1.0, 1e4, 0.0];
        let params_buf = ctx.buffer_with("forest shadow params", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&params));
        let terr_xs = ctx.buffer_with("forest terrain coordinates", storage, bytemuck::cast_slice(&terrain.xs));
        let terr_lut = ctx.buffer_with("forest terrain index table", storage, bytemuck::cast_slice(&lut));
        let res = world.scene.far_res as u32;
        let far_mask = grid_tex("forest far mask", wgpu::TextureFormat::Rgba8Unorm, 4, world.scene.far_mask(), res);
        let lin = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("forest linear"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });

        let l0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest light 0"),
            entries: &[uni(0), uni(1), uni(2), uni(3), uni(4), tex(5, depth_ty, d2), tex(6, raw, d2), tex(7, raw, d2), tex(8, raw, d2), tex(9, wgpu::TextureSampleType::Uint, d2), tex(10, filt, d2a), smp(11), sto(12)],
        });
        let l1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest light 1"),
            entries: &[sto(0), sto(1), sto(2), tex(3, filt, d2), tex(4, raw, d2), sto(5), sto(6), tex(7, filt, d2), smp(8)],
        });
        let l2 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forest light 2"),
            entries: &[tex(0, raw, d2), tex(1, raw, d2), tex(2, filt, d2), tex(3, filt, d2), smp(4), sto(5)],
        });
        let light_binds = [
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("forest light 0"),
                layout: &l0,
                entries: &[
                    buf(0, &ctx.frame_buffer),
                    buf(1, &info_buf),
                    buf(2, &fu_buf),
                    buf(3, &params_buf),
                    buf(4, &canopy.cu),
                    view(5, &ctx.targets.depth_view),
                    view(6, &g_views[0]),
                    view(7, &g_views[1]),
                    view(8, &g_views[2]),
                    view(9, &g_views[3]),
                    view(10, &a.depth),
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                    buf(12, &march_instances),
                ],
            }),
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("forest light 1"),
                layout: &l1,
                entries: &[buf(0, &cell_start), buf(1, &cell_items), buf(2, &cell_hmax), view(3, &terr_nrm), view(4, &terr_hd), buf(5, &terr_xs), buf(6, &terr_lut), view(7, &far_mask), wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&lin) }],
            }),
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("forest light 2"),
                layout: &l2,
                entries: &[view(0, &canopy.height), view(1, &canopy.hazel), view(2, &canopy.dens0), view(3, &canopy.dens1), wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin) }, buf(5, &canopy.tables)],
            }),
        ];
        let resolve_src = include_str!("shadows/resolve.wgsl");
        let shade_src = include_str!("t5_canopy_shade.wgsl");
        let shadow_fns = section(resolve_src, "// ------------------------------------------------------------------ the desktop's shadow march", "// ------------------------------------------------------------------ the BVH");
        let ground_fns = section(resolve_src, "// ------------------------------------------------------------------ the terrain, as env.wgsl lights it", "// Experiment (OPT_MISS 3)");
        let canopy_fns = section(shade_src, "// ------------------------------------------------------------------ the canopy height map", "// ------------------------------------------------------------------ the pass")
            .replace("struct Far {", "struct FarForest {")
            .replace("-> Far {", "-> FarForest {")
            .replace("var f: Far;", "var f: FarForest;");
        let light_src = format!(
            "{shared}\n{}\n{}\n{}\n{shadow_fns}\n{ground_fns}\n{canopy_fns}",
            include_str!("t5_canopy_common.wgsl"),
            include_str!("canopy_go.wgsl"),
            include_str!("forest/light.wgsl").replace("const OPT_NS: u32 = 16u;", &format!("const OPT_NS: u32 = {}u;", cfg.ns))
        );
        let light_module = ctx.shader("forest light", &light_src);
        let light_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("forest light"), bind_group_layouts: &[Some(&l0), Some(&l1), Some(&l2)], immediate_size: 0 });
        let light = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("forest light"),
            layout: Some(&light_pl),
            vertex: wgpu::VertexState { module: &light_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &light_module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None,
            cache: None,
        });

        let mut temporal = Temporal::new(ctx);
        temporal.enabled = cfg.taa;
        temporal.jitter = cfg.taa;
        let fu = ForestU {
            jit: [0.0; 4],
            hand: [hand, xf, quant[0], quant[1]],
            // (t5_near.rs Settings: blue-noise leaves, the desktop's per-frame dissolve, the occlusion borrowed from the bake)
            lod: [cfg.lod, cfg.band, 0.0, 0.5],
            mode: [3, 1, 1 | 4, u32::from(world.scene.has_widths())],
            shadow: [cfg.dist, cfg.fade, cfg.gnd as f32, cfg.shadow as f32],
            thin: [if cfg.thin { 1.0 } else { 0.0 }, cfg.d0, cfg.d1, 0.0],
        };
        Forest {
            cfg,
            temporal,
            fu_buf,
            fu,
            g_views,
            meshes,
            tree,
            march_instances,
            march_plants,
            march_box,
            march_rect,
            march_bind,
            depth_copy,
            draws: Vec::new(),
            far,
            far_gbuf,
            light,
            light_binds,
            marched: 0,
            passes: 0,
            facts,
        }
    }
}

impl Technique for Forest {
    fn render(&mut self, ctx: &Ctx, world: &World, frame: &FrameInfo, enc: &mut wgpu::CommandEncoder) {
        // ---- the temporal pass moves the whole picture by this frame's offset
        let j = self.temporal.begin(ctx, frame);
        // (a point at pixel q appears at q + (j.x, -j.y): this frame's ray through a pixel centre
        // p is the unmoved ray through p + (-j.x, j.y))
        self.fu.jit = [-j.x, j.y, 0.0, 0.0];
        ctx.queue.write_buffer(&self.fu_buf, 0, bytemuck::bytes_of(&self.fu));
        if frame.still == 0 {
            self.meshes.gather(ctx, world, frame, self.cfg.lod, self.cfg.band, self.cfg.k);
        }
        self.tree.select(frame, &mut self.draws);

        // ---- the near band: meshes (this pass also clears the G-buffer)
        {
            let clear = |v| Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forest meshes"),
                color_attachments: &[clear(&self.g_views[0]), clear(&self.g_views[1]), clear(&self.g_views[2]), clear(&self.g_views[3])],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("meshes"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.meshes.draw(&mut pass);
        }

        // ---- the middle band: the march, nearest first, in groups that each see the depth of
        // what was drawn before them (tm_march.rs's slabs)
        let load = |v| Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } });
        let groups = self.cfg.slabs as usize;
        let n = self.draws.len();
        let edges: Vec<usize> = if groups > 1 && n > 1 {
            let (d0, d1) = (self.draws[0].near.max(CELL * 0.5), self.draws[n - 1].near.max(CELL));
            (0..=groups)
                .map(|g| {
                    if g == 0 {
                        0
                    } else if g == groups {
                        n
                    } else {
                        let edge = d0 * (d1 / d0).powf(g as f32 / groups as f32);
                        self.draws.partition_point(|x| x.near < edge)
                    }
                })
                .collect()
        } else {
            vec![0, n]
        };
        self.marched = 0;
        self.passes = 0;
        let size = wgpu::Extent3d { width: ctx.targets.width, height: ctx.targets.height, depth_or_array_layers: 1 };
        for g in 0..edges.len() - 1 {
            let run = &self.draws[edges[g]..edges[g + 1]];
            if run.is_empty() {
                continue;
            }
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo { texture: &ctx.targets.depth, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyTextureInfo { texture: &self.depth_copy, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                size,
            );
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forest march"),
                color_attachments: &[load(&self.g_views[0]), load(&self.g_views[1]), load(&self.g_views[2]), load(&self.g_views[3])],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("march"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.march_bind, &[]);
            pass.set_vertex_buffer(0, self.march_instances.slice(..));
            pass.set_vertex_buffer(1, self.march_plants.slice(..));
            let mut boxes_now = None;
            for dr in run {
                let as_box = dr.near < BOX_NEAR;
                if boxes_now != Some(as_box) {
                    pass.set_pipeline(if as_box { &self.march_box } else { &self.march_rect });
                    boxes_now = Some(as_box);
                }
                pass.draw(0..if as_box { 36 } else { 4 }, dr.first..dr.first + dr.count);
                self.marched += dr.count;
            }
            self.passes += 1;
        }

        // ---- the far band: technique `far`'s culling and rasteriser (its depth starts from the
        // frame's depth so far: what the meshes and the march hide costs nothing), then its
        // resolve into the G-buffer
        self.far.render(ctx, world, frame, enc);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forest far resolve"),
                color_attachments: &[load(&self.g_views[0]), load(&self.g_views[1]), load(&self.g_views[2]), load(&self.g_views[3])],
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("far gbuffer"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.far_gbuf);
            pass.set_bind_group(0, &self.far.bind0, &[]);
            pass.set_bind_group(1, &self.far.bind_draw[0], &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- light every pixel once, with its shadow
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forest light"),
                color_attachments: &[Some(ctx.hdr_attachment())],
                depth_stencil_attachment: None,
                timestamp_writes: ctx.timer.render("light"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.light);
            for (k, b) in self.light_binds.iter().enumerate() {
                pass.set_bind_group(k as u32, b, &[]);
            }
            pass.draw(0..3, 0..1);
        }

        self.temporal.resolve(ctx, frame, enc);
    }

    fn stats(&self) -> Vec<(String, f64)> {
        let mut s = vec![("instances marched".into(), self.marched as f64), ("march draws".into(), self.draws.len() as f64), ("march passes".into(), self.passes as f64)];
        s.extend(self.meshes.stats());
        s.extend(self.far.stats());
        s.extend(self.facts.iter().cloned());
        s
    }
}
