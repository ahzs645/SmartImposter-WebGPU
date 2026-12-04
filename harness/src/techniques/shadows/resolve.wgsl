// Sun shadows, pass 2: one full-screen pass that, for every pixel of the G-buffer and of the
// harness's terrain, traces the desktop engine's shadow ray towards the sun through a software
// structure and lights the pixel with the result.
//
// The desktop (main.rgen traceShadow, impostor.rint) sends one ray from the surface to the sun;
// the ray-tracing hardware finds the trees whose boxes it crosses, and each of them marches the
// ray, from the sun's side, through the baked depth of one of the three atlas frames around the
// sun's direction, deciding at every leaf layer whether the layer's coverage stops it. Here the
// trees along the ray come from a 2.5D grid over the terrain (or a BVH), and the march is the
// same code.
//
// The technique's Rust side puts constants in front of this file (OPT_*).

struct VariantInfo {
    center_radius: vec4f,
    frame: vec4f,         // xy half the frame (m), z draw distance (0: none), w species class
    atlas: vec4f,         // xy uv scale in the layer, z frames per side, w levels
    res: vec4f,           // xy texels per frame at level 0, z layer
    trans: vec4f,
    bmin: vec4f,
    bmax: vec4f,
}

struct Params {
    grid: vec4f,               // xy the grid's corner (world x, z), z cell size at level 0 (m), w the highest tree top (m)
    dims: vec4u,               // x levels, y level the walk starts at, z BVH nodes, w -
    level_off: array<vec4u, 2>, // where each level's heights start in cell_hmax
    level_n: array<vec4u, 2>,   // cells per side of each level
    opt: vec4f,                // x traced shadows up to this distance from the camera (m), y -, z the ray's length (m), w -
    terr: vec4f,               // x half the terrain's size, y the index table's step, z vertices per side, w table entries
    csm: vec4f,                // x cascades, y map size (texels), z depth bias (m), w -
    cascades: array<mat4x4f, 4>, // world (camera relative) -> a cascade's clip space
    cascade_far: vec4f,        // each cascade's far distance from the camera (m)
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 64>;
@group(0) @binding(2) var<uniform> P: Params;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var g_albedo: texture_2d<f32>;
@group(0) @binding(5) var g_normal: texture_2d<f32>;
@group(0) @binding(6) var g_vis: texture_2d<f32>;
@group(0) @binding(7) var g_id: texture_2d<u32>;
@group(0) @binding(8) var atlas_depth: texture_2d_array<f32>;
@group(0) @binding(9) var atlas_sampler: sampler;
@group(0) @binding(10) var<storage, read> inst: array<u32>;

@group(1) @binding(0) var<storage, read> cell_start: array<u32>;
@group(1) @binding(1) var<storage, read> cell_items: array<u32>;
@group(1) @binding(2) var<storage, read> cell_hmax: array<f32>;
@group(1) @binding(3) var<storage, read> bvh: array<vec4u>;
@group(1) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 16>;
@group(1) @binding(5) var csm_tex: texture_depth_2d_array;
@group(1) @binding(6) var csm_sampler: sampler_comparison;

@group(2) @binding(0) var far_mask: texture_2d<f32>;
@group(2) @binding(1) var mask_sampler: sampler;
@group(2) @binding(2) var terr_nrm: texture_2d<f32>;
@group(2) @binding(3) var terr_hd: texture_2d<f32>;
@group(2) @binding(4) var<storage, read> terr_xs: array<f32>;
@group(2) @binding(5) var<storage, read> terr_lut: array<u32>;
@group(2) @binding(6) var history: texture_2d<f32>;

// impostor.rint
const SHELL: f32 = 0.12;
const LAYER: f32 = 0.12;
const PHI: f32 = 0.6180339887;

var<private> px_seed: u32;
var<private> n_iters: u32;   // steps of the walk through the structure
var<private> n_leaves: u32;  // cells (or BVH leaves) whose trees were looked at
var<private> n_refs: u32;    // tree references read
var<private> n_boxes: u32;   // trees whose box the ray crosses, entered in this cell
var<private> n_marches: u32; // frames marched
var<private> n_reads: u32;   // atlas texels read by the marches
var<private> self_tree: u32;  // experiment (OPT_SELF): the pixel's own plant + 1, left out of its shadow ray
var<private> n_missed: u32;  // 1: the camera march of the pixel's plant found no surface

fn rand(tree: u32, channel: u32) -> f32 {
    return rnd01(px_seed ^ pcg(tree * 97u + channel));
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4f(p, 0.0, 1.0);
}

// ------------------------------------------------------------------ the desktop's shadow march

fn in_frame(uv: vec2f) -> bool { return all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)); }

// The depth atlas at frame `cell`, uv in the frame: x height (-1..1, 1 nearest the frame's
// viewer), y coverage.
fn frame_texel(info: VariantInfo, pad: vec2f, cell: vec2f, uv: vec2f, level: f32) -> vec2f {
    n_reads += 1u;
    let at = (cell + clamp(uv, pad, vec2f(1.0) - pad)) / info.atlas.z * info.atlas.xy;
    let dz = textureSampleLevel(atlas_depth, atlas_sampler, at, i32(info.res.z), level).rg;
    return vec2f(dz.x * 2.0 - 1.0, dz.y);
}

// Of the OPT_NS coverage thresholds still alive, those that a layer of coverage `cov` lets
// through. The desktop draws one threshold per pixel, frame and tree, mix(0.03, 0.97, random),
// and moves it by the golden ratio at every further layer; here OPT_NS of them, evenly spread
// from one random offset, go through the same march together (the march's path does not depend
// on the threshold, only where it ends). OPT_NS = 1 is the desktop's single sample.
fn thin(alive_in: u32, cov: f32, layer_no: u32, u0: f32) -> u32 {
    var alive = alive_in;
    for (var i = 0u; i < OPT_NS; i++) {
        var thr = mix(0.03, 0.97, fract(u0 + f32(i) / f32(OPT_NS)));
        if (layer_no > 0u) { thr = fract(thr + f32(layer_no) * PHI); }
        if (cov > thr) { alive &= ~(1u << i); }
    }
    return alive;
}

// impostor.rint marchFrame as a shadow ray uses it (frontOnly, layered): the ray o + d t,
// t in [t0, t1], in plant space, running from the sun's side into the crown. Returns the share
// of the thresholds that reach the far end (1: the light gets through, 0: blocked).
fn march_frame(info: VariantInfo, cell: vec2f, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, u0: f32) -> f32 {
    n_marches += 1u;
    let f = frame_dir(cell, info.atlas.z);
    let b = frame_basis(f);
    let s = 0.5 / info.frame.xy;
    let R = info.center_radius.w;
    let q0 = o - info.center_radius.xyz;
    let A = vec3f(dot(q0, b.r) * s.x + 0.5, dot(q0, b.u) * s.y + 0.5, dot(q0, f) / R);
    let B = vec3f(dot(d, b.r) * s.x, dot(d, b.u) * s.y, dot(d, f) / R);
    let level = floor(lod + 0.5);
    let pad = exp2(lod) * 0.5 / info.res.xy;
    let steps = clamp(i32(ceil(abs(B.z) * (t1 - t0) / (0.8 * SHELL))), 6, 40);
    let dt = (t1 - t0) / f32(steps);
    var t_prev = t0;
    var inside = false;
    var next_z = -1e9;
    var alive = 0xFFFFFFFFu >> (32u - OPT_NS);
    var layer_no = 0u;
    for (var i = 0; i <= steps; i++) {
        let t = t0 + dt * f32(i);
        let S = A + B * t;
        var dz = vec2f(0.0);
        var sol = false;
        if (in_frame(S.xy)) {
            dz = frame_texel(info, pad, cell, S.xy, level);
            sol = dz.y > 0.02 && S.z <= dz.x;
        }
        if (inside && sol && S.z <= next_z) {
            // another leaf layer deeper in the crown: its own coverage test
            layer_no += 1u;
            alive = thin(alive, dz.y, layer_no, u0);
            if (alive == 0u) { return 0.0; }
            next_z = S.z - LAYER;
            continue;
        }
        if (inside || i == 0) {
            inside = sol;
            if (sol && i == 0) { next_z = S.z - LAYER; }
            t_prev = t;
            continue;
        }
        if (sol) {
            var lo = t_prev;
            var hi = t;
            for (var k = 0; k < 6; k++) {
                let mid = 0.5 * (lo + hi);
                let Sm = A + B * mid;
                var sm = false;
                if (in_frame(Sm.xy)) {
                    let m = frame_texel(info, pad, cell, Sm.xy, level);
                    sm = m.y > 0.02 && Sm.z <= m.x;
                }
                if (sm) { hi = mid; } else { lo = mid; }
            }
            let Sc = A + B * hi;
            var cov = 0.0;
            if (in_frame(Sc.xy)) { cov = frame_texel(info, pad, cell, Sc.xy, level).y; }
            alive = thin(alive, cov, layer_no, u0);
            if (alive == 0u) { return 0.0; }
            inside = true;
            next_z = Sc.z - LAYER;
        }
        t_prev = t;
    }
    return f32(countOneBits(alive)) / f32(OPT_NS);
}

// "Projected, not marched": the frame is used as a shadow map. The receiver is dropped onto the
// frame along the frame's own axis and compared with the baked depth there; one texel read.
// OPT_PROJECT 1: one leaf layer; 2: as many layers as the depth behind the surface holds.
fn project_frame(info: VariantInfo, cell: vec2f, o: vec3f, lod: f32) -> f32 {
    n_marches += 1u;
    let f = frame_dir(cell, info.atlas.z);
    let b = frame_basis(f);
    let s = 0.5 / info.frame.xy;
    let q0 = o - info.center_radius.xyz;
    let S = vec3f(dot(q0, b.r) * s.x + 0.5, dot(q0, b.u) * s.y + 0.5, dot(q0, f) / info.center_radius.w);
    if (!in_frame(S.xy)) { return 1.0; }
    let dz = frame_texel(info, exp2(lod) * 0.5 / info.res.xy, cell, S.xy, floor(lod + 0.5));
    if (dz.y <= 0.02 || S.z > dz.x) { return 1.0; }
    // (a threshold between 0.03 and 0.97 is under the coverage this often)
    let stop = clamp((dz.y - 0.03) / 0.94, 0.0, 1.0);
    if (OPT_PROJECT == 2u) {
        return pow(1.0 - stop, 1.0 + floor((dz.x - S.z) / LAYER));
    }
    return 1.0 - stop;
}

fn arc(n: vec3f, v: vec3f) -> vec3f {
    let a = vec3f(n.z, 0.0, -n.x);
    return v * n.y + cross(a, v) + a * (dot(a, v) / (1.0 + n.y));
}

// How much of the sun plant `ti` lets through to the point `o` (world), 0..1. The plant counts
// only if the ray enters its box at t in [t_lo, t_hi): a plant is listed in every cell its box
// overlaps, and this is what makes it count once.
struct Plant {
    pos: vec3f,
    scale: vec3f,
    rot: mat3x3f,
    data: u32,
}

// Plant `ti`'s record: where it stands and how it is turned (the G-buffer pass's own unpacking).
fn plant(ti: u32) -> Plant {
    let k = ti * 8u;
    let packed = inst[k + 3u];
    let tilt_bits = inst[k + 5u];
    let yaw = f32(packed & 0xFFFFu) * (2.0 * PI / 65536.0);
    let c = cos(yaw);
    let s = sin(yaw);
    var x_axis = vec3f(c, 0.0, -s);
    var y_axis = vec3f(0.0, 1.0, 0.0);
    var z_axis = vec3f(s, 0.0, c);
    if (tilt_bits != 0u) {
        let tx = max(f32(i32(tilt_bits << 16u) >> 16u) / 32767.0, -1.0);
        let tz = max(f32(i32(tilt_bits) >> 16u) / 32767.0, -1.0);
        let n = vec3f(tx, sqrt(max(1.0 - tx * tx - tz * tz, 0.0)), tz);
        x_axis = arc(n, x_axis);
        y_axis = n;
        z_axis = arc(n, z_axis);
    }
    var p: Plant;
    p.pos = vec3f(bitcast<f32>(inst[k]), bitcast<f32>(inst[k + 1u]), bitcast<f32>(inst[k + 2u]));
    let scale = f32(packed >> 16u) * (4.0 / 65535.0);
    let size = vec2f(bitcast<f32>(inst[k + 6u]), bitcast<f32>(inst[k + 7u]));
    p.scale = select(vec3f(scale), size.xyx, size.x > 0.0);
    p.rot = mat3x3f(x_axis, y_axis, z_axis);
    p.data = inst[k + 4u];
    return p;
}

struct Frames {
    cells: array<vec2f, 3>,
    w: vec3f,
}

// The three atlas frames around direction `v` (plant space, from the plant outwards) and their
// sharpened weights (impostor.rint pickFrame).
fn frames_around(v: vec3f, n_frames: f32) -> Frames {
    let gp = hemi_oct_encode(v) * (n_frames - 1.0);
    let base = min(floor(gp), vec2f(n_frames - 2.0));
    let fr = gp - base;
    var f: Frames;
    if (fr.x + fr.y < 1.0) {
        f.cells = array<vec2f, 3>(base, base + vec2f(1.0, 0.0), base + vec2f(0.0, 1.0));
        f.w = vec3f(1.0 - fr.x - fr.y, fr.x, fr.y);
    } else {
        f.cells = array<vec2f, 3>(base + vec2f(1.0, 1.0), base + vec2f(1.0, 0.0), base + vec2f(0.0, 1.0));
        f.w = vec3f(fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x);
    }
    f.w = f.w * f.w;
    f.w = f.w * f.w;
    f.w = f.w / (f.w.x + f.w.y + f.w.z);
    return f;
}

// impostor.rint marchFrame as a camera ray uses it (frontOnly, a shell of SHELL behind the
// surface, one coverage decision per crossing): where the ray o + d t, t in [t0, t1], meets the
// frame's baked surface. Returns t, or -1 for a ray that gets through.
fn march_surface(info: VariantInfo, cell: vec2f, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, thr: f32) -> f32 {
    let f = frame_dir(cell, info.atlas.z);
    let b = frame_basis(f);
    let s = 0.5 / info.frame.xy;
    let R = info.center_radius.w;
    let q0 = o - info.center_radius.xyz;
    let A = vec3f(dot(q0, b.r) * s.x + 0.5, dot(q0, b.u) * s.y + 0.5, dot(q0, f) / R);
    let B = vec3f(dot(d, b.r) * s.x, dot(d, b.u) * s.y, dot(d, f) / R);
    let level = floor(lod + 0.5);
    let pad = exp2(lod) * 0.5 / info.res.xy;
    let steps = clamp(i32(ceil(abs(B.z) * (t1 - t0) / (0.8 * SHELL))), 6, 40);
    let dt = (t1 - t0) / f32(steps);
    var t_prev = t0;
    var inside = false;
    for (var i = 0; i <= steps; i++) {
        let t = t0 + dt * f32(i);
        let S = A + B * t;
        var sol = false;
        if (in_frame(S.xy)) {
            let dz = frame_texel(info, pad, cell, S.xy, level);
            sol = dz.y > 0.02 && S.z <= dz.x && S.z >= dz.x - SHELL;
        }
        if (inside || i == 0) {
            inside = sol;
            t_prev = t;
            continue;
        }
        if (sol) {
            var lo = t_prev;
            var hi = t;
            for (var k = 0; k < 6; k++) {
                let mid = 0.5 * (lo + hi);
                let Sm = A + B * mid;
                var sm = false;
                if (in_frame(Sm.xy)) {
                    let m = frame_texel(info, pad, cell, Sm.xy, level);
                    sm = m.y > 0.02 && Sm.z <= m.x && Sm.z >= m.x - SHELL;
                }
                if (sm) { hi = mid; } else { lo = mid; }
            }
            let Sc = A + B * hi;
            var cov = 0.0;
            if (in_frame(Sc.xy)) { cov = frame_texel(info, pad, cell, Sc.xy, level).y; }
            if (cov > thr) { return hi; }
            inside = true;
        }
        t_prev = t;
    }
    return -1.0;
}

// Where the desktop's camera ray through this pixel meets plant `ti`: its own march of the
// frame facing the camera (the baseline's two parallax steps only estimate that point, and a
// shadow ray that starts a hand's width off is in or out of the crown's own shade). `d` is the
// unit view ray. Returns the distance from the camera, or -1 where the march finds nothing.
fn surface_distance(ti: u32, d: vec3f, random: bool) -> f32 {
    let p = plant(ti);
    let info = variants[p.data & 0xFFu];
    let op = ((frame.cam_pos.xyz - p.pos) * p.rot) / p.scale;
    var dp = (d * p.rot) / p.scale;
    dp = select(dp, vec3f(1e-9), abs(dp) < vec3f(1e-9));
    let inv = 1.0 / dp;
    let ta = (info.bmin.xyz - op) * inv;
    let tb = (info.bmax.xyz - op) * inv;
    let tmn = min(ta, tb);
    let tmx = max(ta, tb);
    let t0 = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
    let t1 = min(min(tmx.x, tmx.y), tmx.z);
    if (t0 >= t1) { return -1.0; }
    let texel = 2.0 * info.frame.x * max(p.scale.x, p.scale.y) / info.res.x;
    let lod = clamp(log2(max(t0 * frame.cam_up.w / texel, 1e-6)) - 0.75, 0.0, info.atlas.w - 1.0);
    let fr = frames_around(-normalize(dp), info.atlas.z);
    var pick = 0;
    var thr = 0.5;
    if (random) {
        // the desktop's own draw: one frame by weight, one threshold
        let xi = rand(ti, 3u);
        pick = 2;
        if (xi < fr.w.x) { pick = 0; } else if (xi < fr.w.x + fr.w.y) { pick = 1; }
        thr = mix(0.03, 0.97, rand(ti, 9u));
    } else {
        if (fr.w.y > fr.w.x && fr.w.y >= fr.w.z) { pick = 1; }
        if (fr.w.z > fr.w.x && fr.w.z > fr.w.y) { pick = 2; }
    }
    return march_surface(info, fr.cells[pick], op, dp, t0, t1, lod, thr);
}

fn tree_vis(ti: u32, o: vec3f, t_lo: f32, t_hi: f32) -> f32 {
    n_refs += 1u;
    if (OPT_SELF && ti + 1u == self_tree) { return 1.0; }
    let pl = plant(ti);
    let pos = pl.pos;
    let scale = pl.scale;
    let rot = pl.rot;
    let info = variants[pl.data & 0xFFu];
    if (gap_hides(frame, pos, (info.bmax.x - info.bmin.x) * scale.x * 0.5)) { return 1.0; }
    let L = frame.sun_dir.xyz;
    // plant space, not normalised: t is the world's
    let op = ((o - pos) * rot) / scale;
    var dp = (L * rot) / scale;
    dp = select(dp, vec3f(1e-9), abs(dp) < vec3f(1e-9));
    let inv = 1.0 / dp;
    let ta = (info.bmin.xyz - op) * inv;
    let tb = (info.bmax.xyz - op) * inv;
    let tmn = min(ta, tb);
    let tmx = max(ta, tb);
    let t0 = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
    let t1 = min(min(min(tmx.x, tmx.y), tmx.z), P.opt.z);
    if (t0 >= t1 || t0 < t_lo || t0 >= t_hi) { return 1.0; }
    n_boxes += 1u;

    // small plants dissolve over the last fifth of their draw distance (from the camera)
    var present = 1.0;
    let cull = info.frame.z;
    if (cull > 0.0) {
        let centre = pos + rot * (info.center_radius.xyz * scale);
        present = 1.0 - smoothstep(cull * 0.8, cull, distance(frame.cam_pos.xyz, centre));
        if (present <= 0.0) { return 1.0; }
    }

    // the atlas level: one finer than the pixel's footprint where the ray enters the box
    let dist = distance(o + L * t0, frame.cam_pos.xyz);
    let texel = 2.0 * info.frame.x * max(scale.x, scale.y) / info.res.x;
    let lod = clamp(log2(max(dist * frame.cam_up.w / texel, 1e-6)) - 1.0, 0.0, info.atlas.w - 1.0);

    // the three frames around the direction to the sun (pickFrame)
    let around = frames_around(normalize(dp), info.atlas.z);
    let cells = around.cells;
    let w = around.w;

    if (OPT_PROJECT != 0u) {
        // the frame nearest the sun's direction
        var best = 0;
        if (w.y > w.x && w.y >= w.z) { best = 1; }
        if (w.z > w.x && w.z > w.y) { best = 2; }
        return 1.0 - present * (1.0 - project_frame(info, cells[best], op, lod));
    }

    let u0 = rand(ti, 7u);
    var through = 0.0;
    if (OPT_FRAMES3) {
        // every frame, by its weight (under a thousandth: left out, and the rest made whole)
        var sum = 0.0;
        for (var f = 0; f < 3; f++) {
            if (w[f] < 0.001) { continue; }
            sum += w[f];
            through += w[f] * march_frame(info, cells[f], op, -dp, -t1, -t0, lod, u0);
        }
        through /= sum;
    } else {
        // one frame, chosen by its weight (the desktop's choice, per pixel, frame and tree)
        let xi = rand(ti, 4u);
        var pick = 2;
        if (xi < w.x) { pick = 0; } else if (xi < w.x + w.y) { pick = 1; }
        through = march_frame(info, cells[pick], op, -dp, -t1, -t0, lod, u0);
    }
    if (OPT_NS == 1u && !OPT_FRAMES3) {
        // the desktop's single sample: the plant is there or not, the ray gets through or not
        if (rand(ti, 3u) >= present) { return 1.0; }
        return through;
    }
    return 1.0 - present * (1.0 - through);
}

// ------------------------------------------------------------------ the 2.5D grid

// The share of the sun that reaches `o`: a walk over the grid's cells under the ray, on a
// pyramid of the highest tree top per cell (each level 4 x 4 of the one below). The ray only
// climbs, so a block whose tops are all under the ray where it enters is skipped whole, at the
// coarsest level that allows it; an empty block has no top and is always skipped.
fn trace_grid(o: vec3f) -> f32 {
    let L = frame.sun_dir.xyz;
    let n0 = f32(P.level_n[0].x);
    let gmin = P.grid.xy;
    let gmax = gmin + vec2f(n0 * P.grid.z);
    var dxz = L.xz;
    dxz = select(dxz, vec2f(1e-9), abs(dxz) < vec2f(1e-9));
    let inv = 1.0 / dxz;
    // the part of the ray over the grid
    let ga = (gmin - o.xz) * inv;
    let gb = (gmax - o.xz) * inv;
    var t = max(max(min(ga.x, gb.x), min(ga.y, gb.y)), 0.0);
    var t_end = min(min(max(ga.x, gb.x), max(ga.y, gb.y)), P.opt.z);
    if (OPT_HMAX >= 1u) {
        // above the highest tree top of the whole forest nothing is left to meet
        t_end = min(t_end, (P.grid.w - o.y) / L.y);
    }
    let top = P.dims.x - 1u;
    var level = select(0u, min(P.dims.y, top), OPT_HMAX >= 2u);
    var vis = 1.0;
    // (a millimetre along the ray: which side of a cell's edge the walk is on)
    let eps = 1e-3;
    for (var it = 0; it < 4096; it++) {
        if (t >= t_end || vis <= 0.0) { break; }
        n_iters += 1u;
        let size = P.grid.z * f32(1u << (2u * level));
        let n = P.level_n[level / 4u][level % 4u];
        let q = (o.xz + dxz * (t + eps) - gmin) / size;
        let c = vec2u(clamp(vec2i(floor(q)), vec2i(0), vec2i(i32(n) - 1)));
        let lo = gmin + vec2f(c) * size;
        let edge = select(lo, lo + vec2f(size), dxz > vec2f(0.0));
        let te = (edge - o.xz) * inv;
        let t_exit = max(min(te.x, te.y), t + eps);
        let ci = c.y * n + c.x;
        if (OPT_HMAX >= 1u) {
            let h = cell_hmax[P.level_off[level / 4u][level % 4u] + ci];
            if (o.y + L.y * t > h) {
                t = t_exit;
                if (OPT_HMAX >= 2u && level < top) { level += 1u; }
                continue;
            }
        }
        if (level > 0u) {
            level -= 1u;
            continue;
        }
        n_leaves += 1u;
        // (built on the GPU, a cell stores both ends of its stretch of the list)
        let first = cell_start[select(ci, ci * 2u, OPT_PAIRS)];
        let last = cell_start[select(ci, ci * 2u, OPT_PAIRS) + 1u];
        // (a reference's top byte: how far its plant's top is under the cell's, in quarter
        // metres, rounded down: a plant wholly under the ray is passed over without being read)
        let y_in = o.y + L.y * t - 0.01;
        let h0 = cell_hmax[ci];
        for (var k = first; k < last; k++) {
            let item = cell_items[k];
            if (OPT_HBYTE && y_in > h0 - f32(item >> 24u) * 0.25) { continue; }
            vis *= tree_vis(item & 0xFFFFFFu, o, t, t_exit);
            if (vis <= 0.0) { break; }
        }
        t = t_exit;
    }
    return vis;
}

// ------------------------------------------------------------------ the BVH

// A linear BVH over the plants' boxes, nodes in depth-first order, two vec4f each:
// (box min, skip) and (box max, leaf): `skip` is the node to go to when the ray misses this one
// (or has done its leaf), `leaf` is count << 27 | first item for a leaf (0: an inner node, whose
// first child is the next node). A shadow ray wants every plant along it, in any order, so the
// walk needs no stack.
fn trace_bvh(o: vec3f) -> f32 {
    let L = frame.sun_dir.xyz;
    var d = L;
    d = select(d, vec3f(1e-9), abs(d) < vec3f(1e-9));
    let inv = 1.0 / d;
    var vis = 1.0;
    var i = 0u;
    let count = P.dims.z;
    for (var it = 0; it < 4096; it++) {
        if (i >= count || vis <= 0.0) { break; }
        n_iters += 1u;
        let a = bvh[i * 2u];
        let b = bvh[i * 2u + 1u];
        let ta = (bitcast<vec3f>(a.xyz) - o) * inv;
        let tb = (bitcast<vec3f>(b.xyz) - o) * inv;
        let tmn = min(ta, tb);
        let tmx = max(ta, tb);
        let t0 = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
        let t1 = min(min(min(tmx.x, tmx.y), tmx.z), P.opt.z);
        if (t0 > t1) {
            i = a.w;
            continue;
        }
        let leaf = b.w;
        if (leaf == 0u) {
            i += 1u;
            continue;
        }
        n_leaves += 1u;
        let first = leaf & 0x7FFFFFFu;
        let n = leaf >> 27u;
        for (var k = first; k < first + n; k++) {
            vis *= tree_vis(cell_items[k] & 0xFFFFFFu, o, -1.0, 1e30);
        }
        i = a.w;
    }
    return vis;
}

// ------------------------------------------------------------------ cascaded shadow maps

// The control: the impostors rasterised from the sun into cascades (csm.wgsl), each texel the
// baked depth of the frame facing the sun; here the usual lookup, 2 x 2 comparisons filtered.
fn trace_csm(o: vec3f, cam_dist: f32) -> f32 {
    let n = u32(P.csm.x);
    var c = n;
    for (var k = 0u; k < n; k++) {
        if (cam_dist < P.cascade_far[k]) {
            c = k;
            break;
        }
    }
    if (c >= n) { return 1.0; }
    let clip = P.cascades[c] * vec4f(o - frame.cam_pos.xyz, 1.0);
    let uv = vec2f(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 1.0; }
    // (reverse Z in the map too: 1 nearest the sun; lit when nothing is nearer)
    return textureSampleCompareLevel(csm_tex, csm_sampler, uv, c, clip.z + P.csm.z);
}

fn sun_visibility(o: vec3f, cam_dist: f32) -> f32 {
    if (OPT_STRUCT == 1u) { return trace_grid(o); }
    if (OPT_STRUCT == 2u) { return trace_bvh(o); }
    if (OPT_STRUCT == 4u) { return trace_csm(o, cam_dist); }
    return 1.0;
}

// ------------------------------------------------------------------ the terrain, as env.wgsl lights it

// Vertex index and place between it and the next along one axis of the terrain's graded grid.
fn terr_index(x: f32) -> vec2f {
    let n = u32(P.terr.z);
    let k = u32(clamp((x + P.terr.x) / P.terr.y, 0.0, P.terr.w - 1.0));
    var i = terr_lut[k];
    if (i + 2u < n && terr_xs[i + 1u] <= x) { i += 1u; }
    let x0 = terr_xs[i];
    let x1 = terr_xs[i + 1u];
    return vec2f(f32(i), clamp((x - x0) / (x1 - x0), 0.0, 1.0));
}

struct Ground {
    nrm: vec3f,
    water: f32,
}

// The terrain mesh's interpolated vertex normal and water depth at (x, z): what env.wgsl's
// fragment stage receives, worked out again on the mesh's own triangles.
fn ground_at(xz: vec2f) -> Ground {
    let a = terr_index(xz.x);
    let b = terr_index(xz.y);
    let i = vec2i(i32(a.x), i32(b.x));
    let u = a.y;
    let v = b.y;
    var n: vec4f;
    var w: f32;
    if (u + v <= 1.0) {
        let n00 = textureLoad(terr_nrm, i, 0);
        let n10 = textureLoad(terr_nrm, i + vec2i(1, 0), 0);
        let n01 = textureLoad(terr_nrm, i + vec2i(0, 1), 0);
        let w00 = textureLoad(terr_hd, i, 0).g;
        let w10 = textureLoad(terr_hd, i + vec2i(1, 0), 0).g;
        let w01 = textureLoad(terr_hd, i + vec2i(0, 1), 0).g;
        n = n00 + (n10 - n00) * u + (n01 - n00) * v;
        w = w00 + (w10 - w00) * u + (w01 - w00) * v;
    } else {
        let n11 = textureLoad(terr_nrm, i + vec2i(1, 1), 0);
        let n10 = textureLoad(terr_nrm, i + vec2i(1, 0), 0);
        let n01 = textureLoad(terr_nrm, i + vec2i(0, 1), 0);
        let w11 = textureLoad(terr_hd, i + vec2i(1, 1), 0).g;
        let w10 = textureLoad(terr_hd, i + vec2i(1, 0), 0).g;
        let w01 = textureLoad(terr_hd, i + vec2i(0, 1), 0).g;
        n = n11 + (n01 - n11) * (1.0 - u) + (n10 - n11) * (1.0 - v);
        w = w11 + (w01 - w11) * (1.0 - u) + (w10 - w11) * (1.0 - v);
    }
    return Ground(n.xyz, w);
}

// The ground's height at (x, z) on the mesh's triangles (pack.rs Terrain::height_at, water
// surface included).
fn ground_height(xz: vec2f) -> f32 {
    let a = terr_index(xz.x);
    let b = terr_index(xz.y);
    let i = vec2i(i32(a.x), i32(b.x));
    let u = a.y;
    let v = b.y;
    var r: f32;
    if (u + v <= 1.0) {
        let h00 = textureLoad(terr_hd, i, 0);
        let h10 = textureLoad(terr_hd, i + vec2i(1, 0), 0);
        let h01 = textureLoad(terr_hd, i + vec2i(0, 1), 0);
        let s00 = h00.r + h00.g;
        let s10 = h10.r + h10.g;
        let s01 = h01.r + h01.g;
        r = s00 + (s10 - s00) * u + (s01 - s00) * v;
    } else {
        let h11 = textureLoad(terr_hd, i + vec2i(1, 1), 0);
        let h10 = textureLoad(terr_hd, i + vec2i(1, 0), 0);
        let h01 = textureLoad(terr_hd, i + vec2i(0, 1), 0);
        let s11 = h11.r + h11.g;
        let s10 = h10.r + h10.g;
        let s01 = h01.r + h01.g;
        r = s11 + (s01 - s11) * (1.0 - u) + (s10 - s11) * (1.0 - v);
    }
    return r;
}

// Experiment (OPT_MISS 3): a camera ray that the desktop's march of the pixel's own plant lets
// through goes on, through the grid, to the next plant whose march stops it, or to the ground.
// Returns the point it ends at (w = 1), or w = 0 when it finds nothing within `reach`.
fn continue_view(d: vec3f, t_from: f32, skip: u32, reach: f32) -> vec4f {
    let o = frame.cam_pos.xyz;
    let n0 = f32(P.level_n[0].x);
    let gmin = P.grid.xy;
    var dxz = d.xz;
    dxz = select(dxz, vec2f(1e-9), abs(dxz) < vec2f(1e-9));
    let inv = 1.0 / dxz;
    let size = P.grid.z;
    var t = t_from;
    let t_end = t_from + reach;
    var best = 1e30;
    for (var it = 0; it < 256; it++) {
        if (t >= min(t_end, best)) { break; }
        let q = (o.xz + dxz * (t + 1e-3) - gmin) / size;
        let c = vec2i(floor(q));
        if (any(c < vec2i(0)) || any(c >= vec2i(i32(n0)))) { break; }
        let lo = gmin + vec2f(c) * size;
        let edge = select(lo, lo + vec2f(size), dxz > vec2f(0.0));
        let te = (edge - o.xz) * inv;
        let t_exit = max(min(te.x, te.y), t + 1e-3);
        // the ground under the ray in this cell
        let y_in = o.y + d.y * t;
        let y_out = o.y + d.y * t_exit;
        let gy = ground_height(o.xz + d.xz * t_exit);
        if (y_out <= gy) {
            // (between entry and exit: a few steps of the secant)
            var a = t;
            var b = t_exit;
            for (var k = 0; k < 8; k++) {
                let m = 0.5 * (a + b);
                let pm = o + d * m;
                if (pm.y <= ground_height(pm.xz)) { b = m; } else { a = m; }
            }
            best = min(best, b);
        }
        let ci = u32(c.y) * u32(n0) + u32(c.x);
        if (min(y_in, y_out) <= cell_hmax[ci]) {
            let first = cell_start[select(ci, ci * 2u, OPT_PAIRS)];
            let last = cell_start[select(ci, ci * 2u, OPT_PAIRS) + 1u];
            for (var k = first; k < last; k++) {
                let ti = cell_items[k] & 0xFFFFFFu;
                if (ti == skip) { continue; }
                let h = surface_distance(ti, d, true);
                if (h > t_from && h < best) { best = h; }
            }
        }
        t = t_exit;
    }
    if (best >= 1e29) { return vec4f(0.0); }
    return vec4f(o + d * best, 1.0);
}

// The terrain's own shadow (the desktop's shadow ray meets the ground's triangles too): the ray
// to the sun stepped against the height field, steps growing with distance (2 m, then 3% of
// the distance), with a bisection at the first step under the ground. Ends above the highest
// ground. 1: lit, 0: behind a hill.
fn terrain_vis(o: vec3f) -> f32 {
    let L = frame.sun_dir.xyz;
    var t_prev = 0.0;
    var t = 2.0;
    for (var i = 0; i < 160; i++) {
        let p = o + L * t;
        if (p.y > P.opt.y || t > 30000.0) { return 1.0; }
        if (p.y < ground_height(p.xz)) { return 0.0; }
        t_prev = t;
        t += max(2.0, t * 0.03);
    }
    return 1.0;
}

struct Lit {
    @location(0) colour: vec4f,
    @location(1) shadow: vec4f, // x the share of the sun that reaches the pixel, kept for the next frame
}

@fragment
fn fs(@builtin(position) fc: vec4f) -> Lit {
    let px = vec2i(fc.xy);
    let depth = textureLoad(depth_tex, px, 0);
    if (depth <= 0.0) { discard; }
    px_seed = hash2(vec2u(px)) ^ pcg(frame.counters.x * 9781u + 17u);
    n_iters = 0u;
    n_leaves = 0u;
    n_refs = 0u;
    n_boxes = 0u;
    n_marches = 0u;
    n_reads = 0u;
    n_missed = 0u;
    self_tree = 0u;

    // the pixel's point in the world, from the depth buffer (reverse Z, infinite far plane)
    let ndc = vec2f(fc.x * frame.size.z * 2.0 - 1.0, 1.0 - fc.y * frame.size.w * 2.0);
    let th = frame.cam_pos.w;
    let dir = frame.cam_fwd.xyz + frame.cam_right.xyz * (ndc.x * th * frame.cam_right.w) + frame.cam_up.xyz * (ndc.y * th);
    let rel = dir * (frame.cam_fwd.w / depth);
    let t = length(rel);
    let d = rel / t;
    let world = frame.cam_pos.xyz + rel;
    let L = frame.sun_dir.xyz;
    let id = textureLoad(g_id, px, 0).r;
    let traced = t <= P.opt.x && OPT_STRUCT != 0u && OPT_STRUCT != 3u;
    let still = frame.counters.y;
    let old = textureLoad(history, px, 0).r;
    // Averaging over still frames (OPT_ACC): each frame's ray starts somewhere else within the
    // pixel's footprint on the surface, so the average is the shadow over the pixel, as the
    // desktop's jittered frames make it.
    var jit = vec2f(0.0);
    if (OPT_ACC && OPT_JITTER) { jit = vec2f(rnd01(px_seed ^ 0x51u), rnd01(px_seed ^ 0xA7u)) - 0.5; }

    var out: Lit;
    if (id == 0u) {
        // ---- the ground (env.wgsl fs_terrain, with the traced shadow in place of its stand-in)
        let g = ground_at(world.xz);
        let n = normalize(g.nrm);
        let E = sun_color(frame);
        let m = textureSampleLevel(far_mask, mask_sampler, world.xz / (2.0 * frame.params.w) + 0.5, 0.0);
        let r2 = dot(world.xz, world.xz);
        let alt = world.y + r2 / (2.0 * 6371000.0);
        let slope = 1.0 - n.y;
        var alb = mix(vec3f(0.095, 0.145, 0.035), vec3f(0.21, 0.18, 0.08), m.b * 0.7);
        alb = mix(alb, vec3f(0.07, 0.12, 0.03), m.g * 0.5);
        alb = mix(alb, vec3f(0.085, 0.07, 0.04), smoothstep(0.15, 0.6, m.r));
        alb = mix(alb, vec3f(0.035, 0.065, 0.02), m.a);
        alb = mix(alb, vec3f(0.20, 0.19, 0.18), max(smoothstep(0.3, 0.55, slope), smoothstep(1250.0, 1450.0, alt)));
        alb = mix(alb, vec3f(0.85), smoothstep(1650.0, 1800.0, alt) * (1.0 - smoothstep(0.45, 0.75, slope)));
        let cover = m.r;
        let ndl = dot(n, L);
        // (the harness's stand-in: darker under the mask's canopy cover)
        var sun = 1.0 - 0.8 * cover;
        if (traced) {
            sun = 0.0;
            if (ndl > 0.0) {
                // (main.rgen: off the surface on the sun's side, by what the distance allows)
                // (the jittered pixel's ray, met with the ground's plane here)
                let dir_j = dir + frame.cam_right.xyz * (jit.x * 2.0 * frame.size.z * th * frame.cam_right.w) - frame.cam_up.xyz * (jit.y * 2.0 * frame.size.w * th);
                let slant = dot(dir_j, n);
                var at = world;
                if (abs(slant) > 0.05 * length(dir_j)) { at = frame.cam_pos.xyz + dir_j * (dot(rel, n) / slant); }
                let so = at + n * (min(0.003, t * 2e-3) + t * 1.5e-4 + 1.5e-5);
                sun = sun_visibility(so, t);
                if (OPT_TERRAIN && sun > 0.0) { sun *= terrain_vis(so); }
                if (OPT_ACC && still > 0u) { sun = mix(old, sun, 1.0 / f32(still + 1u)); }
            }
        }
        out.shadow = vec4f(sun, 0.0, 0.0, 1.0);
        var sh = sun;
        if (traced && frame.counters.w == 5u && ndl <= 0.0) { sh = 0.0; }
        let ao = 1.0 - 0.6 * cover;
        let sky_up = vec3f(0.13, 0.20, 0.36);
        let ground = vec3f(0.05, 0.06, 0.035);
        var col = alb / PI * E * max(ndl, 0.0) * sh + alb * mix(ground, sky_up, n.y * 0.5 + 0.5) * ao;
        if (g.water > 0.02) {
            let up = vec3f(0.0, 1.0, 0.0);
            let cosv = max(dot(-d, up), 0.0);
            let F = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
            let deep = vec3f(0.02, 0.045, 0.05) * (E.g * max(L.y, 0.0) / PI + 0.2);
            let shallow = smoothstep(0.02, 0.6, g.water);
            col = mix(col, mix(deep, sky_color(frame, reflect(d, up)), F), shallow);
        }
        if (frame.counters.w != 0u) {
            out.colour = vec4f(debug_view(frame, n, alb, ao, sh, col), 1.0);
        } else {
            out.colour = vec4f(apply_haze(frame, col, d, t), 1.0);
        }
    } else {
        // ---- a plant's texel
        let ti = id - 1u;
        self_tree = id;
        let data = inst[ti * 8u + 4u];
        let info = variants[data & 0xFFu];
        var tx: Texel;
        tx.albedo_ao = textureLoad(g_albedo, px, 0);
        let nb = textureLoad(g_normal, px, 0);
        tx.normal = nb.xyz;
        tx.vis = textureLoad(g_vis, px, 0);
        var look: PlantLook;
        look.seed = (data >> 8u) & 0x1FFFu;
        look.dry = f32((data >> 21u) & 15u) / 15.0;
        look.species_class = info.frame.w;
        look.trans = info.trans.rgb;
        var sun = 1.0;
        if (traced) {
            // (shade_plant uses the sun only on what faces it, and on leaves)
            let alb = tx.albedo_ao.rgb * tx.albedo_ao.rgb;
            let leafy = look.species_class > 0.5 || smoothstep(0.85, 1.0, alb.g / max(alb.r, 1e-4)) > 0.5;
            let n_dir = select(tx.normal, -tx.normal, dot(tx.normal, d) > 0.0);
            sun = 0.0;
            if (dot(n_dir, L) > 0.0 || (leafy && look.species_class < 1.5)) {
                // (main.rgen: an impostor's shadow ray starts a little towards the sun)
                var at = world + d * nb.w;
                if (OPT_POS != 0u) {
                    // the point the desktop's camera ray would have hit on this plant
                    let dir_j = normalize(dir + frame.cam_right.xyz * (jit.x * 2.0 * frame.size.z * th * frame.cam_right.w) - frame.cam_up.xyz * (jit.y * 2.0 * frame.size.w * th));
                    // (the desktop's random draw only while the camera stands still and frames are averaged;
                    // a moving camera's single frame takes the frame nearest the view)
                    let hit = surface_distance(ti, dir_j, OPT_POS == 2u && still > 0u);
                    if (hit > 0.0) {
                        at = frame.cam_pos.xyz + dir_j * hit;
                    } else {
                        n_missed = 1u;
                        if (OPT_MISS == 3u) {
                            let behind = continue_view(dir_j, t, ti, 400.0);
                            if (behind.w > 0.5) { at = behind.xyz; }
                        }
                    }
                } else {
                    at += (frame.cam_right.xyz * jit.x - frame.cam_up.xyz * jit.y) * (t * frame.cam_up.w);
                }
                let so = at + L * (0.05 + t * 2e-4);
                sun = sun_visibility(so, t);
                // (experiment: a pixel whose plant the desktop's ray would have passed through
                // shows what is behind it there; OPT_MISS 1 calls that dark, 2 leaves the frame out)
                if (OPT_TERRAIN && sun > 0.0) { sun *= terrain_vis(so); }
                if (n_missed == 1u && OPT_MISS == 1u) { sun = 0.0; }
                if (n_missed == 1u && OPT_MISS == 2u && still > 0u) { sun = old; }
                if (OPT_ACC && still > 0u) { sun = mix(old, sun, 1.0 / f32(still + 1u)); }
            }
        }
        out.shadow = vec4f(sun, 0.0, 0.0, 1.0);
        out.colour = vec4f(shade_plant(frame, tx, look, sun, d, t), 1.0);
    }

    // debug view 1: what the pixel is (the desktop's LOD view's colours, unlit)
    if (frame.counters.w == 1u) { out.colour = vec4f(select(vec3f(0.95, 0.22, 0.20), vec3f(0.45), id == 0u), 1.0); }
    if (OPT_COUNT) {
        atomicAdd(&counters[0], 1u);
        atomicAdd(&counters[1], n_iters);
        atomicAdd(&counters[2], n_leaves);
        atomicAdd(&counters[3], n_refs);
        atomicAdd(&counters[4], n_boxes);
        atomicAdd(&counters[5], n_marches);
        atomicAdd(&counters[6], n_reads);
        atomicMax(&counters[7], n_iters);
        atomicMax(&counters[8], n_boxes);
        if (n_iters > 0u || OPT_STRUCT == 4u) { atomicAdd(&counters[9], 1u); }
        atomicAdd(&counters[10], n_missed);
        if (id != 0u) { atomicAdd(&counters[11], 1u); }
        // debug view 6: the walk's steps per ray, as a picture (white = 64)
        if (frame.counters.w == 6u) { out.colour = vec4f(vec3f(f32(n_iters) / 64.0, f32(n_boxes) / 8.0, f32(n_reads) / 256.0), 1.0); }
    }
    return out;
}
