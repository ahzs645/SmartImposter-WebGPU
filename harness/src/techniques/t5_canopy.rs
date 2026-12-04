//! Technique "canopy": the forest that is too far to resolve.
//!
//! Three things, each of which can be switched for an experiment (`&canopy=key-value_key-value`
//! in the page's address, see `Config`):
//!
//! * **Far shadows from a canopy height map.** Every tree's crown is splatted as a spheroid into
//!   a height field over the forest (ground, canopy top, canopy bottom, extinction), with a
//!   pyramid of maxima over it. A ray towards the sun walks the pyramid: shadows of crowns on the
//!   ground and on other crowns, and of hills, at a cost that does not depend on the tree count.
//! * **A geometric-optical model of the stand** for the trees that are not drawn: per pixel the
//!   share of sunlit crown, shaded crown, sunlit ground and shaded ground (canopy_go.wgsl), from
//!   a map of the crowns' covered area per square metre of ground, with the crowns' colour from
//!   a table measured off the impostor atlases (web/canopy-study/crowns.py).
//! * **Thinning.** Trees are sorted by a random rank within tiles; a tile draws the first share
//!   of its trees that its distance keeps, and the model shades the ground for the rest.
//!
//! Two passes: the drawn plants into a G-buffer (t5_canopy_trees.wgsl: the baseline's quads and
//! texel lookup), then one full-screen pass that lights every pixel once (t5_canopy_shade.wgsl).
//! The study behind the numbers is web/canopy-study/REPORT.md.

use super::{Entry, Technique, World};
use crate::gpu::{Ctx, FrameInfo, HDR_FORMAT};
use crate::pack::{variant_of, KIND_TREE};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub const ENTRY: Entry = Entry {
    name: "canopy",
    about: "far forest: canopy height map shadows (maximum mipmaps), geometric-optical model for thinned and sub-pixel trees",
    atlas_skip_levels: 0,
    keep_atlas_files: false,
    create: |ctx, world| Box::new(Canopy::new(ctx, world)),
};

/// The experiment switches, from `&canopy=shadow-2_thin-2_d0-2500` in the page's address.
#[derive(Clone, Copy, Debug)]
struct Config {
    /// 0 none (the harness's cover shade), 1 height field, 2 height field with crowns that let light through
    shadow: f32,
    /// the gap law's parameter: 0 exponential, 1 linear, between: (1 - g x)^(1/g), below 0 clumped
    law: f32,
    /// 1 = descend the maximum mipmaps, 0 = walk level 0 texel by texel
    hier: f32,
    /// height map resolution (0: 4096, or 8192 for forests over 5 km in radius)
    res: f32,
    /// 0 every tree drawn, 1 the desktop globe's thinning curve, 2 a ramp from d0 to d1
    thin: f32,
    d0: f32,
    d1: f32,
    /// the ground where trees are left out: 0 as the harness has it, 1 the desktop's flat tint, 2 the model
    far: f32,
    /// sunlit share of the crowns: 0 all of it, 1 Li-sparse, 2 Li-dense, 3 the counted table (opaque spheres), 4 porous crowns (fitted)
    lit: f32,
    /// crown colour: 0 one flat colour, 1 the table measured off the atlases
    col: f32,
    /// marched shadows hand over to the model between these distances (m)
    s0: f32,
    s1: f32,
    /// ground sky light: 0 the harness's (by cover), 1 the canopy's gap fraction
    gnd: f32,
    /// 1: the four proportions as a picture (r sunlit crown, g shaded crown, b sunlit ground)
    show: f32,
    /// shadows of the plants with a draw distance (hazel)
    hazel: f32,
    /// scales the crowns' extinction (1 = fitted to the atlases' coverage from above)
    dense: f32,
    /// 1: a plant's shadow ray starts past its own crown (the desktop skips the tree's own instance)
    own: f32,
    /// lit mode 4: the neighbours' extinction of sunlight per crown crossed (fitted: 0.39)
    litk: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config { shadow: 2.0, law: 0.0, hier: 1.0, res: 0.0, thin: 2.0, d0: 2500.0, d1: 4500.0, far: 2.0, lit: 4.0, col: 1.0, s0: 1200.0, s1: 3000.0, gnd: 1.0, show: 0.0, hazel: 1.0, dense: 1.0, own: 0.1, litk: 0.15 }
    }
}

impl Config {
    fn from_url() -> Self {
        let mut c = Config::default();
        let search = js_sys::Reflect::get(&js_sys::global(), &"location".into())
            .ok()
            .and_then(|l| js_sys::Reflect::get(&l, &"search".into()).ok())
            .and_then(|s| s.as_string())
            .unwrap_or_default();
        let Some(arg) = search.trim_start_matches('?').split('&').find_map(|kv| kv.strip_prefix("canopy=")) else { return c };
        for item in arg.split('_') {
            let Some((k, v)) = item.split_once('-') else { continue };
            // (a value may itself be negative: "law--0.5")
            let Ok(v) = v.parse::<f32>() else { continue };
            match k {
                "shadow" => c.shadow = v,
                "law" => c.law = v,
                "hier" => c.hier = v,
                "res" => c.res = v,
                "thin" => c.thin = v,
                "d0" => c.d0 = v,
                "d1" => c.d1 = v,
                "far" => c.far = v,
                "lit" => c.lit = v,
                "col" => c.col = v,
                "s0" => c.s0 = v,
                "s1" => c.s1 = v,
                "gnd" => c.gnd = v,
                "show" => c.show = v,
                "hazel" => c.hazel = v,
                "dense" => c.dense = v,
                "own" => c.own = v,
                "litk" => c.litk = v,
                _ => {}
            }
        }
        c
    }
}

// ------------------------------------------------------------------------------ the tables

// The benchmark fits these tables to its demo plants. The PGMaps build uses
// the dimensions of its own generated plants and excludes both baked tables.
#[cfg(not(feature = "pgmaps"))]
pub(crate) const TABLES: &[u8] = include_bytes!("t5_canopy_tables.bin");
#[cfg(not(feature = "pgmaps"))]
pub(crate) const GOLIT: &[u8] = include_bytes!("t5_canopy_golit.bin");
#[cfg(feature = "pgmaps")]
pub(crate) const TABLES: &[u8] = &[];
#[cfg(feature = "pgmaps")]
pub(crate) const GOLIT: &[u8] = &[];

pub(crate) fn generated_crowns(variants: &[crate::pack::Variant]) -> CrownTables {
    let crowns = variants.iter().map(|plant| {
        let r = (0.5 * (plant.bmax.x - plant.bmin.x).max(plant.bmax.z - plant.bmin.z)).max(0.01);
        let b = (plant.height * 0.34).max(0.01);
        Crown {
            a_top: std::f32::consts::PI * r * r * 0.6,
            a_side: std::f32::consts::PI * r * b * 0.6,
            h: plant.height - b,
            b, r,
            sigma: 1.2 / b,
        }
    }).collect();
    CrownTables {
        crowns, nv: 2, ns: 2, na: 2,
        sun_zen: vec![0.0, std::f32::consts::FRAC_PI_2],
        view: vec![vec![0.0; 8]; variants.len()],
        direct: vec![vec![0.0; 32]; variants.len()],
    }
}

pub(crate) fn f32s(b: &[u8], o: usize, n: usize) -> Vec<f32> {
    b[o..o + n * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
pub(crate) fn u32_at(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize
}

/// A variant's crown, from web/canopy-study/crowns.py (at scale 1).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Crown {
    pub(crate) a_top: f32,
    pub(crate) a_side: f32,
    pub(crate) h: f32,
    pub(crate) b: f32,
    pub(crate) r: f32,
    /// extinction inside the crown's spheroid (1/m): fitted so that the spheroid lets through from
    /// above what the atlas's coverage says
    pub(crate) sigma: f32,
}

pub(crate) struct CrownTables {
    pub(crate) crowns: Vec<Crown>,
    pub(crate) nv: usize,
    pub(crate) ns: usize,
    pub(crate) na: usize,
    pub(crate) sun_zen: Vec<f32>,
    /// per variant: view table [nv][4], then direct [ns][nv][na][4]
    pub(crate) view: Vec<Vec<f32>>,
    pub(crate) direct: Vec<Vec<f32>>,
}

pub(crate) fn parse_tables() -> CrownTables {
    let b = TABLES;
    assert!(&b[..4] == b"SICT", "t5_canopy_tables.bin");
    let (n, nv, ns, na) = (u32_at(b, 8), u32_at(b, 12), u32_at(b, 16), u32_at(b, 20));
    let mut o = 24 + nv * 4;
    let sun_zen = f32s(b, o, ns);
    o += (ns + na) * 4;
    let (mut crowns, mut view, mut direct) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let h = f32s(b, o, 8);
        o += 32;
        // h: a_top, a_side, centre height, half height, r of the opaque spheroid, b of it, envelope r, envelope b
        let (r, bb) = (h[6].max(0.05), h[3].max(0.05));
        // the spheroid of extinction sigma lets a share 2 (1 - e^-c (1 + c)) / c^2 of vertical
        // light through, c = 2 b sigma: solve for the atlas's covered share of its disc
        let want = (h[0] / (std::f32::consts::PI * r * r)).clamp(0.02, 0.97);
        let through = |c: f32| 2.0 * (1.0 - (-c).exp() * (1.0 + c)) / (c * c);
        let (mut lo, mut hi) = (1e-3f32, 60.0f32);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if 1.0 - through(mid) < want {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        crowns.push(Crown { a_top: h[0], a_side: h[1], h: h[2], b: bb, r, sigma: 0.5 * (lo + hi) / (2.0 * bb) });
        view.push(f32s(b, o, nv * 4));
        o += nv * 16;
        direct.push(f32s(b, o, ns * nv * na * 4));
        o += 2 * ns * nv * na * 16;
    }
    CrownTables { crowns, nv, ns, na, sun_zen, view, direct }
}

/// Where a value sits on an axis: the lower index and the fraction to the next.
pub(crate) fn axis(values: &[f32], x: f32) -> (usize, f32) {
    let mut i = 0;
    for k in 0..values.len() - 1 {
        if x >= values[k] {
            i = k;
        }
    }
    (i, ((x - values[i]) / (values[i + 1] - values[i])).clamp(0.0, 1.0))
}

// ------------------------------------------------------------------------------ half floats

fn f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32 - 127 + 15;
    let man = x & 0x7F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7BFF; // (the largest finite value: nothing here is infinite)
    }
    let h = ((exp as u32) << 10) | (man >> 13);
    sign | (h + ((man >> 12) & 1)) as u16
}

// ------------------------------------------------------------------------------ GPU records

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    pos: [f32; 3],
    yaw_scale: u32,
    data: u32,
    tilt: [i16; 2],
    /// thinning rank, 0..65535: the tree is drawn while (rank + 0.5) / 65536 is under the kept share
    rank: u32,
}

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
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CanopyU {
    pub(crate) map: [f32; 4],
    pub(crate) hazel: [f32; 4],
    pub(crate) dens: [f32; 4],
    pub(crate) opt0: [f32; 4],
    pub(crate) opt1: [f32; 4],
    pub(crate) opt2: [f32; 4],
    pub(crate) opt3: [f32; 4],
    pub(crate) sun: [f32; 4],
    pub(crate) tab: [f32; 4],
    pub(crate) tab2: [f32; 4],
    pub(crate) vars: [[f32; 8]; 16],
}

const MAX_VARIANTS: usize = 64;

struct Tile {
    lo: Vec3,
    hi: Vec3,
    first: u32,
    /// trees that are always drawn (thinned by rank), then the plants with a draw distance
    persistent: u32,
    culled: u32,
}

pub struct Canopy {
    cfg: Config,
    trees: wgpu::RenderPipeline,
    trees_bind: wgpu::BindGroup,
    shade: wgpu::RenderPipeline,
    shade_bind: wgpu::BindGroup,
    instances: wgpu::Buffer,
    tiles: Vec<Tile>,
    g_views: [wgpu::TextureView; 3],
    max_cull: f32,
    drawn: u32,
    draws: u32,
    map_res: u32,
    map_cell: f32,
    build_ms: f64,
}

fn pack_yaw_scale(yaw: f32, scale: f32) -> u32 {
    let turn = (yaw / std::f32::consts::TAU).rem_euclid(1.0);
    let y = ((turn * 65536.0).round() as u32) & 0xFFFF;
    let s = ((scale / 4.0).clamp(0.0, 1.0) * 65535.0).round() as u32;
    y | s << 16
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn now() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
}

/// A height map: per texel [ground - base, canopy top over ground, canopy bottom over ground,
/// extinction], row by row along z.
pub(crate) struct HeightMap {
    pub(crate) n: usize,
    pub(crate) cell: f32,
    pub(crate) data: Vec<[f32; 4]>,
    pub(crate) top: f32,
}

/// Splat the crowns of the trees that pass `take` into a height map of n x n texels of `cell`
/// metres whose corner is at (origin, origin).
pub(crate) fn build_height(world: &World, crowns: &[Crown], n: usize, origin: f32, cell: f32, base: f32, dense: f32, take: impl Fn(usize) -> bool) -> HeightMap {
    let mut data = vec![[0.0f32; 4]; n * n];
    for j in 0..n {
        let z = origin + (j as f32 + 0.5) * cell;
        for i in 0..n {
            data[j * n + i][0] = world.terrain.height_at(origin + (i as f32 + 0.5) * cell, z) - base;
        }
    }
    let mut top = f32::MIN;
    for (i, p) in world.scene.upright()[..world.scene.trees].iter().enumerate() {
        let v = variant_of(p.data);
        if !take(v) {
            continue;
        }
        let c = crowns[v];
        let (r, b, hc) = (c.r * world.scene.width_scale(i, p.scale), c.b * p.scale, p.pos[1] + c.h * p.scale);
        let sigma = c.sigma / p.scale * dense;
        let (gx, gz) = ((p.pos[0] - origin) / cell, (p.pos[2] - origin) / cell);
        if r < 0.75 * cell {
            // smaller than a texel: into the texel it stands in, its extinction thinned to the
            // texel's area (the crown lets through from above what it did)
            let (i, j) = (gx.floor() as isize, gz.floor() as isize);
            if i < 0 || j < 0 || i >= n as isize || j >= n as isize {
                continue;
            }
            let t = &mut data[j as usize * n + i as usize];
            let ground = base + t[0];
            let share = (std::f32::consts::PI * r * r / (cell * cell)).min(1.0);
            let (hi, lo) = (hc + b - ground, (hc - b - ground).max(0.0));
            if t[3] == 0.0 {
                *t = [t[0], hi, lo, sigma * share];
            } else {
                *t = [t[0], t[1].max(hi), t[2].min(lo), t[3] + sigma * share];
            }
            top = top.max(hc + b);
            continue;
        }
        let rt = r / cell;
        let (i0, i1) = (((gx - rt).floor().max(0.0)) as usize, ((gx + rt).ceil().min(n as f32 - 1.0)) as usize);
        let (j0, j1) = (((gz - rt).floor().max(0.0)) as usize, ((gz + rt).ceil().min(n as f32 - 1.0)) as usize);
        if gx + rt < 0.0 || gz + rt < 0.0 {
            continue;
        }
        for j in j0..=j1.min(n - 1) {
            for i in i0..=i1.min(n - 1) {
                let (dx, dz) = ((i as f32 + 0.5 - gx) / rt, (j as f32 + 0.5 - gz) / rt);
                let d2 = dx * dx + dz * dz;
                if d2 >= 1.0 {
                    continue;
                }
                let u = (1.0 - d2).sqrt();
                let t = &mut data[j * n + i];
                let ground = base + t[0];
                let (hi, lo) = (hc + b * u - ground, (hc - b * u - ground).max(0.0));
                if t[3] == 0.0 {
                    *t = [t[0], hi, lo, sigma];
                } else {
                    *t = [t[0], t[1].max(hi), t[2].min(lo), t[3].max(sigma)];
                }
            }
        }
        top = top.max(hc + b);
    }
    HeightMap { n, cell, data, top }
}

pub(crate) fn upload_rgba16(ctx: &Ctx, tex: &wgpu::Texture, level: u32, n: usize, data: &[[f32; 4]]) {
    // (in bands: one write of hundreds of megabytes can fail in the browser)
    let rows = ((16usize << 20) / (n * 8)).max(1);
    let mut buf: Vec<u16> = Vec::with_capacity(rows * n * 4);
    for (k, band) in data.chunks(rows * n).enumerate() {
        buf.clear();
        buf.extend(band.iter().flat_map(|t| t.iter().map(|&v| f16(v))));
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: level, origin: wgpu::Origin3d { x: 0, y: (k * rows) as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&buf),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n as u32 * 8), rows_per_image: None },
            wgpu::Extent3d { width: n as u32, height: (band.len() / n) as u32, depth_or_array_layers: 1 },
        );
    }
}

pub(crate) fn texture(ctx: &Ctx, label: &str, n: u32, levels: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

impl Canopy {
    fn new(ctx: &Ctx, world: &World) -> Self {
        let t_start = now();
        let d = &ctx.device;
        let cfg = Config::from_url();
        let nvar = world.variants.len();
        assert!(nvar <= 16, "the canopy technique's tables hold 16 variants");
        let tabs = parse_tables();
        assert!(tabs.crowns.len() == nvar, "t5_canopy_tables.bin was made for another pack: run web/canopy-study/crowns.py");
        let radius = world.scene.forest_radius;
        let is_tree = |v: usize| world.variants[v].kind == KIND_TREE;
        let persistent = |v: usize| is_tree(v) && world.variants[v].cull <= 0.0;

        // ---- the height maps
        let n = if cfg.res >= 256.0 { cfg.res as usize } else if radius > 5000.0 { 8192 } else { 4096 };
        let half = radius + 60.0;
        let origin = -half;
        let cell = 2.0 * half / n as f32;
        let base = world.terrain.height_at(0.0, 0.0);
        let hm = build_height(world, &tabs.crowns, n, origin, cell, base, cfg.dense, persistent);
        const LEVELS: usize = 7;
        let height_tex = texture(ctx, "canopy height map", n as u32, LEVELS as u32, wgpu::TextureFormat::Rgba16Float);
        upload_rgba16(ctx, &height_tex, 0, n, &hm.data);
        {
            // the pyramid of maxima: r highest ground, g highest canopy top over that ground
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
                        // (rounded up, so that the half float never undercuts the true maximum)
                        next[j * m + i] = [ground, top - ground + 0.05, 0.0, 1.0];
                    }
                }
                upload_rgba16(ctx, &height_tex, level as u32, m, &next);
                prev = next;
                pn = m;
            }
        }
        let top_all = hm.top.max(base) + 1.0;
        let (map_res, map_cell) = (n as u32, cell);
        drop(hm);

        // the plants with a draw distance that are trees (hazel): their own, coarser map
        let hn = n / 2;
        let hcell = 2.0 * half / hn as f32;
        let hz = build_height(world, &tabs.crowns, hn, origin, hcell, base, cfg.dense, |v| is_tree(v) && world.variants[v].cull > 0.0);
        let hazel_tex = texture(ctx, "canopy hazel map", hn as u32, 1, wgpu::TextureFormat::Rgba16Float);
        upload_rgba16(ctx, &hazel_tex, 0, hn, &hz.data);
        drop(hz);
        let max_cull = world.variants.iter().map(|v| v.cull).fold(0.0f32, f32::max);
        let tree_cull = world.variants.iter().filter(|v| v.kind == KIND_TREE).map(|v| v.cull).fold(0.0f32, f32::max);

        // ---- the stand: covered crown area per square metre of ground, and whose crowns they are
        let dn = (n / 8).max(64);
        let dcell = 2.0 * half / dn as f32;
        let mut slots = vec![-1i32; nvar];
        let mut next_slot = 0;
        for v in 0..nvar {
            if persistent(v) {
                slots[v] = next_slot.min(4);
                next_slot += 1;
            }
        }
        let mut dens0 = vec![[0.0f32; 4]; dn * dn];
        let mut dens1 = vec![[0.0f32; 4]; dn * dn];
        let (mut sum_top, mut sum_side) = (0.0f64, 0.0f64);
        for p in &world.scene.upright()[..world.scene.trees] {
            let v = variant_of(p.data);
            if !persistent(v) {
                continue;
            }
            let c = tabs.crowns[v];
            let s2 = p.scale * p.scale;
            let (a_top, a_side) = (c.a_top * s2, c.a_side * s2);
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
        let dens0_tex = texture(ctx, "canopy stand", dn as u32, 1, wgpu::TextureFormat::Rgba16Float);
        let dens1_tex = texture(ctx, "canopy stand shares", dn as u32, 1, wgpu::TextureFormat::Rgba16Float);
        upload_rgba16(ctx, &dens0_tex, 0, dn, &dens0);
        upload_rgba16(ctx, &dens1_tex, 0, dn, &dens1);
        let mean_ratio = if sum_top > 0.0 { (sum_side / sum_top) as f32 } else { 1.0 };

        // ---- the tables, cut at this run's sun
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
        let (nc, ns2, nv2, np) = (u32_at(GOLIT, 8), u32_at(GOLIT, 12), u32_at(GOLIT, 16), u32_at(GOLIT, 20));
        let cover_axis = f32s(GOLIT, 24, nc);
        let sun_axis = f32s(GOLIT, 24 + nc * 4, ns2);
        let view_axis = f32s(GOLIT, 24 + (nc + ns2) * 4, nv2);
        let az_axis = f32s(GOLIT, 24 + (nc + ns2 + nv2) * 4, np);
        let lit = f32s(GOLIT, 24 + (nc + ns2 + nv2 + np) * 4, nc * ns2 * nv2 * np);
        // (the table's angles are after stretching the crowns to spheres: tan t' = (b / r) tan t)
        let sun_zen_p = (mean_ratio * sun_zen.tan().min(50.0)).atan();
        let (li, lf) = axis(&sun_axis, sun_zen_p);
        assert!(nc <= 8 && nv2 <= 8 && np <= 8);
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
        let table_buf = ctx.buffer_with("canopy tables", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&table));

        // ---- the terrain's vertex data, for the ground's shading in pass 2
        let tn = world.terrain.n;
        let mut nrm = vec![0u8; tn * tn * 4];
        for j in 0..tn {
            for i in 0..tn {
                let k = j * tn + i;
                let t = world.terrain;
                let (il, ir, jd, ju) = (i.saturating_sub(1), (i + 1).min(tn - 1), j.saturating_sub(1), (j + 1).min(tn - 1));
                // (env.rs: the mesh's vertex normals, in the same four signed bytes)
                let dx = (t.heights[j * tn + ir] - t.heights[j * tn + il]) / (t.xs[ir] - t.xs[il]).max(1e-3);
                let dz = (t.heights[ju * tn + i] - t.heights[jd * tn + i]) / (t.xs[ju] - t.xs[jd]).max(1e-3);
                let nn = Vec3::new(-dx, 1.0, -dz).normalize();
                let q = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                nrm[k * 4..k * 4 + 4].copy_from_slice(&[q(nn.x), q(nn.y), q(nn.z), q(t.bank[k] as f32 / 255.0)]);
            }
        }
        let nrm_tex = texture(ctx, "canopy terrain normals", tn as u32, 1, wgpu::TextureFormat::Rgba8Snorm);
        let whole = wgpu::Extent3d { width: tn as u32, height: tn as u32, depth_or_array_layers: 1 };
        fn copy(tex: &wgpu::Texture) -> wgpu::TexelCopyTextureInfo<'_> {
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }
        }
        ctx.queue.write_texture(copy(&nrm_tex), &nrm, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(tn as u32 * 4), rows_per_image: None }, whole);
        let water_tex = texture(ctx, "canopy terrain water", tn as u32, 1, wgpu::TextureFormat::R32Float);
        ctx.queue.write_texture(copy(&water_tex), bytemuck::cast_slice(&world.terrain.depth), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(tn as u32 * 4), rows_per_image: None }, whole);
        let xs_buf = ctx.buffer_with("canopy terrain grid", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&world.terrain.xs));
        let far_res = world.scene.far_res as u32;
        let mask_tex = texture(ctx, "canopy far mask", far_res, 1, wgpu::TextureFormat::Rgba8Unorm);
        ctx.queue.write_texture(
            copy(&mask_tex),
            world.scene.far_mask(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(far_res * 4), rows_per_image: None },
            wgpu::Extent3d { width: far_res, height: far_res, depth_or_array_layers: 1 },
        );

        // ---- the uniform block
        let mut cu = CanopyU::zeroed();
        cu.map = [origin, cell, n as f32, (LEVELS - 1) as f32];
        cu.hazel = [hcell, hn as f32, tree_cull, base];
        cu.dens = [dcell, dn as f32, mean_ratio, top_all];
        cu.opt0 = [cfg.shadow, 0.0, cfg.law, cfg.hier];
        cu.opt1 = [cfg.thin, cfg.d0, cfg.d1, cfg.far];
        cu.opt2 = [cfg.lit, cfg.col, cfg.s0, cfg.s1];
        cu.opt3 = [cfg.gnd, cfg.show, cfg.hazel, cfg.own];
        let lh = Vec3::new(sun.x, 0.0, sun.z).length().max(1e-5);
        cu.sun = [lh / sun.y.max(1e-3), sun.x / lh, sun.z / lh, cfg.litk];
        cu.tab = [nv as f32, na as f32, lit_offset as f32, nvar as f32];
        cu.tab2 = [nc as f32, nv2 as f32, np as f32, 0.0];
        for v in 0..nvar {
            let c = tabs.crowns[v];
            cu.vars[v] = [c.a_top, c.a_side, c.h, c.b, c.r, world.variants[v].cull, if persistent(v) { 1.0 } else { 0.0 }, slots[v] as f32];
        }
        let cu_buf = ctx.buffer_with("canopy uniforms", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&cu));

        // ---- every plant, sorted into tiles; within a tile the always-drawn trees first, by rank
        let (upright, tilted) = (world.scene.upright(), world.scene.tilted());
        let total = upright.len() + tilted.len();
        const SIDE: usize = 28;
        let tile_size = 2.0 * half / SIDE as f32;
        let tile_of = |x: f32, z: f32| -> u64 {
            let i = (((x - origin) / tile_size) as isize).clamp(0, SIDE as isize - 1) as u64;
            let j = (((z - origin) / tile_size) as isize).clamp(0, SIDE as isize - 1) as u64;
            j * SIDE as u64 + i
        };
        // key: tile (10 bits) | culled (1) | rank (16) | index (32)
        let mut keys: Vec<u64> = Vec::with_capacity(total);
        for (k, p) in upright.iter().enumerate() {
            let v = variant_of(p.data);
            let rank = (hash(k as u32 ^ 0x9e37_79b9) >> 16) as u64;
            let culled = !persistent(v) as u64;
            keys.push(tile_of(p.pos[0], p.pos[2]) << 49 | culled << 48 | rank << 32 | k as u64);
        }
        for (k, p) in tilted.iter().enumerate() {
            keys.push(tile_of(p.pos[0], p.pos[2]) << 49 | 1 << 48 | (upright.len() + k) as u64);
        }
        keys.sort_unstable();
        let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let mut inst: Vec<Instance> = Vec::with_capacity(total);
        let mut tiles: Vec<Tile> = Vec::new();
        let mut current = u64::MAX;
        for key in &keys {
            let (tile, culled, rank, k) = (key >> 49, (key >> 48) & 1, ((key >> 32) & 0xFFFF) as u32, (key & 0xFFFF_FFFF) as usize);
            if tile != current {
                current = tile;
                tiles.push(Tile { lo: Vec3::splat(f32::MAX), hi: Vec3::splat(f32::MIN), first: inst.len() as u32, persistent: 0, culled: 0 });
            }
            let t = tiles.last_mut().unwrap();
            let (pos, yaw_scale, data, tilt) = if k < upright.len() {
                let p = &upright[k];
                (p.pos, pack_yaw_scale(p.yaw, p.scale), p.data, [0, 0])
            } else {
                let p = &tilted[k - upright.len()];
                (p.pos, pack_yaw_scale(p.yaw, p.scale), p.data, [q(p.up_x), q(p.up_z)])
            };
            let v = &world.variants[variant_of(data)];
            let reach = v.radius * 1.2 + v.center.length() * 1.2;
            let pv = Vec3::from(pos);
            t.lo = t.lo.min(pv - Vec3::splat(reach));
            t.hi = t.hi.max(pv + Vec3::new(reach, v.height * 1.3 + reach, reach));
            if culled == 0 {
                t.persistent += 1;
            } else {
                t.culled += 1;
            }
            inst.push(Instance { pos, yaw_scale, data, tilt, rank });
        }
        drop(keys);
        let instances = ctx.buffer_with("canopy instances", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&inst));
        drop(inst);

        let mut infos = [VariantInfo::zeroed(); MAX_VARIANTS];
        for (i, (v, a)) in world.variants.iter().zip(&world.atlases.places).enumerate() {
            infos[i] = VariantInfo {
                center_radius: [v.center.x, v.center.y, v.center.z, v.radius],
                frame: [v.frame_half[0], v.frame_half[1], v.cull, v.class()],
                atlas: [a.uv_scale[0], a.uv_scale[1], v.grid as f32, a.mips as f32],
                res: [a.res[0], a.res[1], a.layer as f32, 0.0],
                trans: [v.impostor_trans[0], v.impostor_trans[1], v.impostor_trans[2], 0.0],
            };
        }
        let info_buf = ctx.buffer_with("canopy variants", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&infos));

        // ---- the G-buffer
        let (w, h) = (ctx.targets.width, ctx.targets.height);
        let g_formats = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float];
        let g_views = g_formats.map(|format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("canopy g-buffer"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        });

        // ---- pass 1: the drawn plants
        let tex_array = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let trees_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canopy trees"),
            entries: &[
                uniform(0, vf),
                uniform(1, vf),
                tex_array(2),
                tex_array(3),
                tex_array(4),
                tex_array(5),
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                uniform(7, vf),
            ],
        });
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let a = world.atlases;
        let trees_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("canopy trees"),
            layout: &trees_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: info_buf.as_entire_binding() },
                view(2, &a.albedo),
                view(3, &a.normal),
                view(4, &a.depth),
                view(5, &a.vis),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&a.sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: cu_buf.as_entire_binding() },
            ],
        });
        let common = include_str!("t5_canopy_common.wgsl");
        let trees_module = ctx.shader("canopy trees", &format!("{common}\n{}", include_str!("t5_canopy_trees.wgsl")));
        let trees_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("canopy trees"), bind_group_layouts: &[Some(&trees_layout)], immediate_size: 0 });
        let g_targets = g_formats.map(|format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL }));
        let trees = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("canopy trees"),
            layout: Some(&trees_pl),
            vertex: wgpu::VertexState {
                module: &trees_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Instance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Uint32, 3 => Snorm16x2, 4 => Uint32],
                })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(ctx.depth_state()),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &trees_module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &g_targets }),
            multiview_mask: None,
            cache: None,
        });

        // ---- pass 2: light every pixel
        let tex2d = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let fr = wgpu::ShaderStages::FRAGMENT;
        let shade_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canopy shade"),
            entries: &[
                uniform(0, fr),
                uniform(1, fr),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fr,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                tex2d(3, false),
                tex2d(4, false),
                tex2d(5, false),
                tex2d(6, false),
                tex2d(7, false),
                tex2d(8, true),
                tex2d(9, true),
                tex2d(10, true),
                tex2d(11, false),
                tex2d(12, false),
                storage(13),
                storage(14),
                wgpu::BindGroupLayoutEntry { binding: 15, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let lin = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("canopy linear"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let dv = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (hv, zv, d0v, d1v, mv, nv_, wv) = (dv(&height_tex), dv(&hazel_tex), dv(&dens0_tex), dv(&dens1_tex), dv(&mask_tex), dv(&nrm_tex), dv(&water_tex));
        let shade_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("canopy shade"),
            layout: &shade_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cu_buf.as_entire_binding() },
                view(2, &ctx.targets.depth_view),
                view(3, &g_views[0]),
                view(4, &g_views[1]),
                view(5, &g_views[2]),
                view(6, &hv),
                view(7, &zv),
                view(8, &d0v),
                view(9, &d1v),
                view(10, &mv),
                view(11, &nv_),
                view(12, &wv),
                wgpu::BindGroupEntry { binding: 13, resource: xs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&lin) },
            ],
        });
        let shade_module = ctx.shader("canopy shade", &format!("{common}\n{}\n{}", include_str!("canopy_go.wgsl"), include_str!("t5_canopy_shade.wgsl")));
        let shade_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("canopy shade"), bind_group_layouts: &[Some(&shade_layout)], immediate_size: 0 });
        let shade = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("canopy shade"),
            layout: Some(&shade_pl),
            vertex: wgpu::VertexState { module: &shade_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shade_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Canopy { cfg, trees, trees_bind, shade, shade_bind, instances, tiles, g_views, max_cull, drawn: 0, draws: 0, map_res, map_cell, build_ms: now() - t_start }
    }

    /// The share of a tile's always-drawn trees that its nearest point keeps (t5_canopy_common.wgsl canopy_keep).
    fn keep(&self, d: f32) -> f32 {
        let c = &self.cfg;
        if c.thin < 0.5 {
            1.0
        } else if c.thin < 1.5 {
            let s = ((d - 3000.0) / 3000.0).clamp(0.0, 1.0);
            let levels = (d / 2443.4).log2().max(0.0) * (s * s * (3.0 - 2.0 * s));
            (-2.0 * levels).exp2()
        } else {
            let s = ((d - c.d0) / (c.d1 - c.d0).max(1e-3)).clamp(0.0, 1.0);
            1.0 - s * s * (3.0 - 2.0 * s)
        }
    }
}

impl Technique for Canopy {
    fn render(&mut self, ctx: &Ctx, _world: &World, frame: &FrameInfo, enc: &mut wgpu::CommandEncoder) {
        {
            fn clear(v: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
                Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })
            }
            let attachments = [clear(&self.g_views[0]), clear(&self.g_views[1]), clear(&self.g_views[2])];
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("canopy trees"),
                color_attachments: &attachments,
                depth_stencil_attachment: Some(ctx.depth_attachment()),
                timestamp_writes: ctx.timer.render("plants"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.trees);
            pass.set_bind_group(0, &self.trees_bind, &[]);
            pass.set_vertex_buffer(0, self.instances.slice(..));
            let (mut drawn, mut draws) = (0u32, 0u32);
            let mut run: Option<(u32, u32)> = None;
            let cam = frame.cam.pos;
            for t in &self.tiles {
                let mut count = 0;
                if frame.box_visible(t.lo, t.hi) {
                    let near = cam.clamp(t.lo, t.hi).distance(cam);
                    count = (self.keep(near) * t.persistent as f32).ceil() as u32;
                    if near < self.max_cull && count == t.persistent {
                        count += t.culled;
                    }
                }
                let whole = count == t.persistent + t.culled;
                match &mut run {
                    Some(r) if count > 0 && r.0 + r.1 == t.first => r.1 += count,
                    _ => {
                        if let Some((first, n)) = run.take() {
                            pass.draw(0..4, first..first + n);
                            drawn += n;
                            draws += 1;
                        }
                        if count > 0 {
                            run = Some((t.first, count));
                        }
                    }
                }
                if !whole {
                    if let Some((first, n)) = run.take() {
                        pass.draw(0..4, first..first + n);
                        drawn += n;
                        draws += 1;
                    }
                }
            }
            if let Some((first, n)) = run {
                pass.draw(0..4, first..first + n);
                drawn += n;
                draws += 1;
            }
            self.drawn = drawn;
            self.draws = draws;
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("canopy shade"),
            color_attachments: &[Some(ctx.hdr_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: ctx.timer.render("shade"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.shade);
        pass.set_bind_group(0, &self.shade_bind, &[]);
        pass.draw(0..3, 0..1);
    }

    fn stats(&self) -> Vec<(String, f64)> {
        vec![
            ("instances drawn".into(), self.drawn as f64),
            ("draw calls".into(), self.draws as f64 + 1.0),
            ("height map texels per side".into(), self.map_res as f64),
            ("height map cell m".into(), self.map_cell as f64),
            ("build ms".into(), self.build_ms),
        ]
    }
}
