// The far field (tf_far.rs): what every pass of the technique shares. The tree records and how
// they are unpacked, a tree as the camera sees it this frame, the test of one screen sample
// against one tree, and the colour of a sample.
//
// tf_far.rs puts a block of `const` lines in front of this file (REC, EST, COL, NOISE, THIN, ...):
// one build of the shaders per experiment, so nothing an experiment switches off costs time.
//
// The estimator. The desktop sends one ray through a jittered point of every pixel; where the
// ray meets a tree's box it picks one of the three baked views round the view direction by
// chance, marches that view's depth, and where it crosses foliage of coverage c it is stopped
// with probability c. Here the same is done from the tree's side: a far tree is the rectangle
// of its view, every pixel whose sample point (pixel + this frame's jitter) falls inside it
// looks the view's texel up at the coarsest level (the desktop's level for a tree this small),
// and is covered with the same probability. A tree smaller than a pixel then holds a sample
// point with probability equal to its area, and a pixel's average over many frames is the
// area-weighted mix of crowns and ground the desktop converges to. What is left out is in
// web/RESULTS-far.md.

struct VariantInfo {
    center_radius: vec4f, // the frames' centre in plant space, w the plant's radius
    frame: vec4f,         // xy half the width and height of a frame (m), z draw distance (0: none), w species class
    atlas: vec4f,         // xy uv scale of this variant's atlas in its layer, z frames per side, w levels
    res: vec4f,           // xy texels per frame at level 0, z layer, w 1 if the variant has far records
    trans: vec4f,         // rgb mean leaf transmission per unit of albedo
}

struct TileInfo {
    base: u32,     // first record
    count: u32,    // records
    y0: f32,       // lowest tree base (m)
    yscale: f32,   // metres per step of a record's height
    lo: f32,       // the box of the tile's trees: lowest base, highest top
    hi: f32,
    far_min: f32,  // nearer than this no tree of the tile is in the far field
    wmax: f32,     // the widest crown frame of the tile (m)
}

struct FarU {
    jitter: vec4f,   // xy this frame's sample position in the pixel; z handover size (px of crown width); w half width of the handover band (fraction)
    grid: vec4f,     // x tile size (m), y world x and z of the first tile's corner, z tiles per side, w records in all
    thin: vec4f,     // x THIN_BASE (m; SCHED 1: the crown width in pixels under which trees thin), y THIN_NEAR (m), z fade fraction of the kept prefix, w contrast strength
    quant: vec4f,    // x smallest scale, y scale step, z yaw bins of the radiance table, w mean table entries (vec4s) before the radiance table
    misc: vec4u,     // x the frame's random number, y -, z tiles, w -
    planes: array<vec4f, 5>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 64>;
@group(0) @binding(2) var<uniform> far: FarU;
@group(0) @binding(3) var<storage, read> tiles: array<TileInfo>;
@group(0) @binding(4) var<storage, read> records: array<u32>;
@group(0) @binding(5) var atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(6) var atlas_normal: texture_2d_array<f32>;
@group(0) @binding(7) var atlas_depth: texture_2d_array<f32>;
@group(0) @binding(8) var atlas_vis: texture_2d_array<f32>;
@group(0) @binding(9) var atlas_sampler: sampler;
@group(0) @binding(10) var<storage, read> tables: array<vec4f>;
@group(0) @binding(11) var<storage, read> tile_heights: array<f32>;

const TILE_RANK_BITS: u32 = 13u;
const TILE_RANK_MASK: u32 = 8191u;
const HGRID: u32 = 17u;

// ------------------------------------------------------------------------------- records

struct Tree {
    pos: vec3f,
    scale: f32,
    yaw: f32,
    vid: u32,
    seed: u32,
    width: f32,
}

// The look word of the 16 and 8 byte records: variant 6 bits, tint seed 13, scale 6, yaw 7.
fn unpack_look(w: u32, t: ptr<function, Tree>) {
    (*t).vid = w & 63u;
    (*t).seed = (w >> 6u) & 0x1FFFu;
    (*t).scale = far.quant.x + f32((w >> 19u) & 63u) * far.quant.y;
    (*t).yaw = (f32(w >> 25u) + 0.5) * (2.0 * PI / 128.0);
}

// Record `i` of the buffer. `tile` is only read by the records that are stored relative to
// their tile (8 and 4 bytes).
fn load_record(tile: u32, i: u32) -> Tree {
    var t: Tree;
    if (REC >= 24u) {
        let o = i * (REC / 4u);
        t.pos = vec3f(bitcast<f32>(records[o]), bitcast<f32>(records[o + 1u]), bitcast<f32>(records[o + 2u]));
        t.scale = bitcast<f32>(records[o + 3u]);
        t.yaw = bitcast<f32>(records[o + 4u]);
        let d = records[o + 5u];
        t.vid = d & 0xFFu;
        t.seed = (d >> 8u) & 0x1FFFu;
    } else if (REC == 16u) {
        let o = i * 4u;
        t.pos = vec3f(bitcast<f32>(records[o]), bitcast<f32>(records[o + 1u]), bitcast<f32>(records[o + 2u]));
        unpack_look(records[o + 3u], &t);
    } else if (REC == 8u) {
        let o = i * 2u;
        let w = records[o];
        let ti = tiles[tile];
        let side = u32(far.grid.z);
        let corner = far.grid.y + vec2f(f32(tile % side), f32(tile / side)) * far.grid.x;
        let step = far.grid.x / 2048.0;
        t.pos = vec3f(corner.x + (f32(w & 2047u) + 0.5) * step, ti.y0 + f32(w >> 22u) * ti.yscale, corner.y + (f32((w >> 11u) & 2047u) + 0.5) * step);
        unpack_look(records[o + 1u], &t);
    } else {
        // 4 bytes: x 9, z 9, variant 3, scale 3, yaw 4, hue 2, brightness 2; the height from
        // the tile's 17 x 17 grid of ground heights
        let w = records[i];
        let side = u32(far.grid.z);
        let corner = far.grid.y + vec2f(f32(tile % side), f32(tile / side)) * far.grid.x;
        let u = vec2f(f32(w & 511u) + 0.5, f32((w >> 9u) & 511u) + 0.5) / 512.0;
        let g = u * f32(HGRID - 1u);
        let g0 = min(vec2u(g), vec2u(HGRID - 2u));
        let fr = g - vec2f(g0);
        let o = tile * HGRID * HGRID + g0.y * HGRID + g0.x;
        let h = mix(mix(tile_heights[o], tile_heights[o + 1u], fr.x), mix(tile_heights[o + HGRID], tile_heights[o + HGRID + 1u], fr.x), fr.y);
        t.pos = vec3f(corner.x + u.x * far.grid.x, h, corner.y + u.y * far.grid.x);
        t.vid = (w >> 18u) & 7u;
        t.scale = far.quant.x + f32((w >> 21u) & 7u) * far.quant.y;
        t.yaw = (f32((w >> 24u) & 15u) + 0.5) * (2.0 * PI / 16.0);
        t.seed = max((((w >> 28u) & 3u) * 21u) | (((w >> 30u) * 42u) << 6u), 1u);
    }
    t.width = t.scale;
    if (REC == 32u) { t.width = bitcast<f32>(records[i * 8u + 6u]); }
    return t;
}

// The scale a record of this format holds for a plant of scale `s` (the nearer band's renderer
// asks, so that both sides judge a tree's size from the same number).
fn far_scale(s: f32) -> f32 {
    if (REC >= 24u) { return s; }
    let top = select(63.0, 7.0, REC == 4u);
    return far.quant.x + clamp(floor((s - far.quant.x) / far.quant.y + 0.5), 0.0, top) * far.quant.y;
}

// ------------------------------------------------------------------------------- randomness

fn ign(p: vec2u) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * f32(p.x) + 0.00583715 * f32(p.y)));
}

// A number in [0, 1) for (pixel, frame, tree, channel). NOISE 0: the desktop's white noise
// (rt.glsl lodRand). 1: the same without the frame, so a still camera shows a still picture.
// 2: a golden-ratio sequence over the frames from a random start per (pixel, tree): the same
// uniform distribution, evenly spread in time. 3: the same with the start laid out over the
// pixels as interleaved gradient noise, turned per tree so trees stay independent.
fn rand(p: vec2u, key: u32, channel: u32) -> f32 {
    let f = far.misc.x;
    if (NOISE == 0u) { return rnd01(hash2(p) ^ pcg(f * 2654435761u + key * 97u + channel)); }
    if (NOISE == 1u) { return rnd01(hash2(p) ^ pcg(key * 97u + channel)); }
    if (NOISE == 2u) { return fract(rnd01(hash2(p) ^ pcg(key * 97u + channel)) + f32(f & 1023u) * 0.61803399); }
    return fract(ign(p) + rnd01(pcg(key * 97u + channel)) + f32(f & 1023u) * 0.61803399);
}

// ------------------------------------------------------------------------------- thinning

// rt.glsl thinLevels: the tree density the desktop's globe aims for at distance d, as levels of
// thinning (each level a quarter of the trees).
// SCHED 1 thins by size instead: a tree under far.thin.x pixels wide is kept in proportion to
// its area, so that only trees whose shape cannot be seen are ever dropped.
fn thin_levels(d: f32, wpx: f32) -> f32 {
    if (SCHED == 1u) { return max(log2(far.thin.x / wpx), 0.0); }
    // SCHED 2 (technique `forest`): technique `canopy`'s ramp, all kept before far.thin.x, none after far.thin.y
    if (SCHED == 2u) { return -0.5 * log2(max(1.0 - smoothstep(far.thin.x, far.thin.y, d), 1e-6)); }
    return max(log2(d / far.thin.x), 0.0) * smoothstep(0.5 * far.thin.y, far.thin.y, d);
}

struct Keep {
    area: f32,  // the tree's area is multiplied by this (0: not drawn)
    prob: f32,  // and each of its samples is kept with this probability
    u: f32,     // the share of the tile's trees kept at this distance
}

// What thinning does to tree `rank` of `count` in its tile's order, `dist` metres away.
fn thin_keep(dist: f32, wpx: f32, rank: u32, count: u32, thin: bool) -> Keep {
    var k = Keep(1.0, 1.0, 1.0);
    if (THIN == 0u || !thin) { return k; }
    let L = thin_levels(dist, wpx);
    let u = exp2(-2.0 * L);
    k.u = u;
    let x = (f32(rank) + 0.5) / f32(count);
    if (THIN == 2u) {
        // the desktop: the tile of whole level floor(L) holds a 1 / 4^level subset, and each of
        // its trees is then kept by chance per (pixel, frame) down to the density at its distance
        let level = floor(L);
        if (x >= exp2(-2.0 * level)) { k.area = 0.0; }
        k.prob = exp2(-2.0 * (L - level));
        return k;
    }
    // a prefix of the tile's order: the first u of the trees, the last of them fading out over
    // a band that keeps the kept weight at exactly u
    let t = min(far.thin.z, (1.0 - u) / max(u, 1e-6));
    let a = u * (1.0 - t);
    let b = u * (1.0 + t);
    var f = 1.0;
    if (x >= b) { f = 0.0; } else if (x > a) { f = (b - x) / max(b - a, 1e-6); }
    if (FADE == 2u) { f = select(0.0, 1.0, x < u); }
    if (FADE == 1u) { k.prob = f; f = select(0.0, 1.0, f > 0.0); }
    k.area = f;
    if (COMP && f > 0.0) { k.area = f / u; }
    return k;
}

// ------------------------------------------------------------------------------- a tree in view

struct TreeView {
    ok: bool,          // in front of the camera, in the far field, kept
    vid: u32,
    cs: vec2f,         // cos and sin of the yaw
    rel: vec3f,        // the frames' centre, relative to the camera
    dist: f32,
    wpx: f32,          // width of the crown's frame in pixels
    rv: vec3f,         // the view rectangle's axes, plant space, unit
    uv: vec3f,
    rw: vec3f,         // the same in the world, half the rectangle long
    uw: vec3f,
    c_px: vec2f,       // the centre on screen (pixels)
    inv: vec4f,        // pixels from the centre -> the rectangle's (a, b) in [-1, 1]
    bound: vec2f,      // half the rectangle's bounding box (pixels)
    zc: vec2f,         // clip z and w of the centre, and their change along a, b and height
    za: vec2f,
    zb: vec2f,
    zh: vec2f,
    base: vec2f,       // the three views round the view direction: first cell, which triangle, weights
    tri: f32,
    wts: vec3f,
    lod: f32,
    prob: f32,         // each sample is kept with this probability (thinning by chance)
    u: f32,            // thinning: the share of trees kept here
    area_px: f32,      // the rectangle's area in pixels
    is_far: bool,      // smaller than the handover size
}

fn to_world(cs: vec2f, p: vec3f) -> vec3f {
    return vec3f(cs.x * p.x + cs.y * p.z, p.y, -cs.y * p.x + cs.x * p.z);
}
fn to_plant(cs: vec2f, p: vec3f) -> vec3f {
    return vec3f(cs.x * p.x - cs.y * p.z, p.y, cs.y * p.x + cs.x * p.z);
}

fn clip_to_px(c: vec4f) -> vec2f {
    let n = c.xy / c.w;
    return vec2f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5) * frame.size.xy;
}

// Is a tree of this crown width (pixels) in the far field? Trees change hands one by one over
// a band round the handover size (each at its own size, from its tint seed, which the nearer
// band's renderer has too), so there is no line on the ground where they all switch.
fn in_far_field(wpx: f32, seed: u32) -> bool {
    let h = rnd01(seed * 7919u + 11u);
    return wpx < far.jitter.z * (1.0 + far.jitter.w * (2.0 * h - 1.0));
}

// A plant with a draw distance dissolves over the last fifth of it, plant by plant.
fn dissolved(cull: f32, dist: f32, seed: u32) -> bool {
    return cull > 0.0 && rnd01(seed * 7919u + 3u) >= 1.0 - smoothstep(cull * 0.8, cull, dist);
}

// `thin`: whether thinning applies (the far field's records have a rank in their tile).
fn tree_view(t: Tree, rank: u32, count: u32, thin: bool) -> TreeView {
    var v: TreeView;
    v.ok = false;
    v.vid = t.vid;
    let info = variants[t.vid];
    let cs = vec2f(cos(t.yaw), sin(t.yaw));
    v.cs = cs;
    let scale = vec3f(t.width, t.scale, t.width);
    if (gap_hides(frame, t.pos, info.frame.x * t.width)) { return v; }
    let extent = max(t.width, t.scale);
    let rel = t.pos + to_world(cs, info.center_radius.xyz * scale) - frame.cam_pos.xyz;
    let dist = length(rel);
    v.rel = rel;
    v.dist = dist;
    v.wpx = 2.0 * info.frame.x * extent / (dist * frame.cam_up.w);
    v.is_far = in_far_field(v.wpx, t.seed);
    let cc = frame.view_proj * vec4f(rel, 1.0);
    if (cc.w <= 1.0) { return v; }
    if (dissolved(info.frame.z, dist, t.seed)) { return v; }
    let keep = thin_keep(dist, v.wpx, rank, count, thin);
    if (keep.area <= 0.0) { return v; }
    v.prob = keep.prob;
    v.u = keep.u;

    let vp = normalize(to_plant(cs, -rel) / scale);
    let b = frame_basis(vp);
    v.rv = b.r;
    v.uv = b.u;
    let half = info.frame.xy * sqrt(keep.area);
    let rw = to_world(cs, b.r * scale) * half.x;
    let uw = to_world(cs, b.u * scale) * half.y;
    v.rw = rw;
    v.uw = uw;
    let ca = frame.view_proj * vec4f(rel + rw, 1.0);
    let cb = frame.view_proj * vec4f(rel + uw, 1.0);
    let ch = frame.view_proj * vec4f(-rel / dist * (info.center_radius.w * extent), 0.0);
    v.c_px = clip_to_px(cc);
    let ex = clip_to_px(ca) - v.c_px;
    let ey = clip_to_px(cb) - v.c_px;
    let det = ex.x * ey.y - ex.y * ey.x;
    if (abs(det) < 1e-12) { return v; }
    v.inv = vec4f(ey.y, -ey.x, -ex.y, ex.x) / det;
    v.bound = abs(ex) + abs(ey);
    v.area_px = 4.0 * abs(det);
    v.zc = cc.zw;
    v.za = ca.zw - cc.zw;
    v.zb = cb.zw - cc.zw;
    v.zh = ch.zw;

    // the three views round the view direction (impostor.rint pickFrame), weights sharpened
    let n = info.atlas.z;
    let gp = hemi_oct_encode(vp) * (n - 1.0);
    let base = min(floor(gp), vec2f(n - 2.0));
    let fr = gp - base;
    var w: vec3f;
    v.tri = 0.0;
    if (fr.x + fr.y < 1.0) {
        w = vec3f(1.0 - fr.x - fr.y, fr.x, fr.y);
    } else {
        v.tri = 1.0;
        w = vec3f(fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x);
    }
    w = w * w;
    w = w * w;
    v.wts = w / (w.x + w.y + w.z);
    v.base = base;

    // the desktop's level: 0.75 finer than the pixel's footprint, no finer than the atlas has
    let texel = 2.0 * info.frame.x * extent / info.res.x;
    v.lod = clamp(log2(max(dist * frame.cam_up.w / texel, 1e-6)) - 0.75, 0.0, info.atlas.w - 1.0);
    v.ok = true;
    return v;
}

fn view_cell(v: TreeView, k: u32) -> vec2f {
    if (v.tri < 0.5) {
        if (k == 0u) { return v.base; }
        if (k == 1u) { return v.base + vec2f(1.0, 0.0); }
        return v.base + vec2f(0.0, 1.0);
    }
    if (k == 0u) { return v.base + vec2f(1.0, 1.0); }
    if (k == 1u) { return v.base + vec2f(1.0, 0.0); }
    return v.base + vec2f(0.0, 1.0);
}

// One of the three views, by chance with its weight (VIEW 0, the desktop), or always the
// nearest (VIEW 1).
fn pick_cell(v: TreeView, xi: f32) -> vec2f {
    if (VIEW == 1u) {
        if (v.wts.x >= v.wts.y && v.wts.x >= v.wts.z) { return view_cell(v, 0u); }
        if (v.wts.y >= v.wts.z) { return view_cell(v, 1u); }
        return view_cell(v, 2u);
    }
    if (xi < v.wts.x) { return view_cell(v, 0u); }
    if (xi < v.wts.x + v.wts.y) { return view_cell(v, 1u); }
    return view_cell(v, 2u);
}

fn atlas_at(info: VariantInfo, cell: vec2f, uv: vec2f, lod: f32) -> vec2f {
    let pad = exp2(lod) * 0.5 / info.res.xy;
    return (cell + clamp(uv, pad, 1.0 - pad)) / info.atlas.z * info.atlas.xy;
}

struct Hit {
    ok: bool,
    depth: f32,    // reverse Z, as the frame's depth buffer has it
    cell: vec2f,
    uv: vec2f,
    ab: vec2f,
    h: f32,
}

// The sample point of pixel `p` against the tree: inside its rectangle, on foliage, and let
// through by neither coverage nor thinning? `key` names the tree for the random numbers.
fn eval_sample(v: TreeView, p: vec2i, key: u32) -> Hit {
    var hit: Hit;
    hit.ok = false;
    let info = variants[v.vid];
    let pu = vec2u(p);
    if (EST == 2u) {
        // a bare point: the pixel of the centre, always (the rasterisers' timing runs)
        hit.ab = vec2f(0.0);
        hit.uv = vec2f(0.5);
        hit.cell = pick_cell(v, 0.0);
        hit.h = 0.0;
        hit.depth = v.zc.x / v.zc.y;
        hit.ok = true;
        return hit;
    }
    if (EST == 1u) {
        // a point written with probability area x mean coverage (the survey's proposal): the
        // pixel of the centre, once per frame and tree
        hit.ab = vec2f(0.0);
        hit.uv = vec2f(0.5);
        hit.cell = pick_cell(v, rand(vec2u(0u), key, 3u));
        hit.h = 0.0;
        hit.depth = v.zc.x / v.zc.y;
        let cell_index = u32(hit.cell.y) * u32(info.atlas.z) + u32(hit.cell.x);
        let cover = tables[(v.vid * 144u + cell_index) * 4u + 1u].w;
        hit.ok = rand(vec2u(0u), key, 7u) < min(v.area_px * cover * v.prob, 1.0);
        return hit;
    }
    let d = vec2f(p) + far.jitter.xy - v.c_px;
    let ab = vec2f(v.inv.x * d.x + v.inv.y * d.y, v.inv.z * d.x + v.inv.w * d.y);
    hit.ab = ab;
    if (any(abs(ab) > vec2f(1.0))) { return hit; }
    let cell = pick_cell(v, rand(pu, key, 3u));
    hit.cell = cell;
    let f = frame_dir(cell, info.atlas.z);
    let b = frame_basis(f);
    // the point of the view rectangle, in the plant's own metres, seen in the chosen view
    let q = v.rv * (ab.x * info.frame.x) + v.uv * (ab.y * info.frame.y);
    let s = 0.5 / info.frame.xy;
    var uv = vec2f(dot(q, b.r) * s.x, dot(q, b.u) * s.y) + 0.5;
    let march_lod = floor(v.lod + 0.5);
    if (PARALLAX > 0) {
        // (the baseline's two steps of depth parallax from the rectangle's plane)
        let vdir = -normalize(cross(v.rv, v.uv));
        let A = vec3f(uv, dot(q, f) / info.center_radius.w);
        let B = vec3f(dot(vdir, b.r) * s.x, dot(vdir, b.u) * s.y, min(dot(vdir, f) / info.center_radius.w, -0.05 / info.center_radius.w));
        for (var it = 0; it < PARALLAX; it++) {
            let hh = textureSampleLevel(atlas_depth, atlas_sampler, atlas_at(info, cell, uv, v.lod), i32(info.res.z), march_lod).r * 2.0 - 1.0;
            uv = A.xy + B.xy * ((hh - A.z) / B.z);
        }
    }
    hit.uv = uv;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return hit; }
    let dz = textureSampleLevel(atlas_depth, atlas_sampler, atlas_at(info, cell, uv, v.lod), i32(info.res.z), march_lod).rg;
    hit.h = dz.r * 2.0 - 1.0;
    let z = v.zc + v.za * ab.x + v.zb * ab.y + v.zh * hit.h;
    hit.depth = z.x / z.y;
    // (impostor.rint: foliage at all, and then stopped with probability = coverage)
    if (dz.g <= 0.02 || dz.g <= mix(0.03, 0.97, rand(pu, key, 7u))) { return hit; }
    if (v.prob < 1.0 && rand(pu, key, 5u) >= v.prob) { return hit; }
    hit.ok = true;
    return hit;
}

// The pixels whose sample points can fall in the tree's rectangle: lo..hi inclusive, clipped
// to the screen (hi < lo: none).
struct Span { lo: vec2i, hi: vec2i }
fn pixel_span(v: TreeView) -> Span {
    if (EST != 0u) {
        let c = vec2i(floor(v.c_px));
        if (any(c < vec2i(0)) || any(c >= vec2i(frame.size.xy))) { return Span(vec2i(1), vec2i(0)); }
        return Span(c, c);
    }
    let lo = vec2i(ceil(v.c_px - v.bound - far.jitter.xy));
    let hi = vec2i(floor(v.c_px + v.bound - far.jitter.xy));
    return Span(max(lo, vec2i(0)), min(min(hi, vec2i(frame.size.xy) - 1), lo + vec2i(MAX_SPAN - 1)));
}

// ------------------------------------------------------------------------------- colour

fn flat_colour(vid: u32) -> vec3f {
    let h = f32(vid) * 0.61803399;
    return 0.06 + 0.1 * vec3f(fract(h), fract(h + 0.33), fract(h + 0.67));
}

// The desktop's lighting of the texel the sample met (impostor.rint's reads, impostor.rchit and
// main.rgen's lighting in common.wgsl shade_plant). No shadows: sun_vis is 1.
fn colour_texel(t: Tree, v: TreeView, hit: Hit) -> vec3f {
    let info = variants[v.vid];
    let at = atlas_at(info, hit.cell, hit.uv, v.lod);
    let layer = i32(info.res.z);
    var tx: Texel;
    tx.albedo_ao = textureSampleLevel(atlas_albedo, atlas_sampler, at, layer, v.lod);
    let n = oct_decode(textureSampleLevel(atlas_normal, atlas_sampler, at, layer, v.lod).rg * 2.0 - 1.0);
    tx.normal = normalize(to_world(v.cs, n / vec3f(t.width, t.scale, t.width)));
    tx.vis = textureSampleLevel(atlas_vis, atlas_sampler, at, layer, clamp(v.lod - 1.0, 0.0, max(info.atlas.w - 2.0, 0.0)));
    var look: PlantLook;
    look.seed = t.seed;
    look.dry = 0.0;
    look.species_class = info.frame.w;
    look.trans = info.trans.rgb;
    let d = v.rel / v.dist;
    return shade_plant(frame, tx, look, 1.0, d, v.dist);
}

// COL 1: one more level of the atlas, the view's mean texel, lit once.
fn colour_mean(t: Tree, v: TreeView, hit: Hit) -> vec3f {
    let info = variants[v.vid];
    let o = (v.vid * 144u + u32(hit.cell.y) * u32(info.atlas.z) + u32(hit.cell.x)) * 4u;
    var tx: Texel;
    tx.albedo_ao = tables[o];
    tx.normal = normalize(to_world(v.cs, tables[o + 1u].xyz / vec3f(t.width, t.scale, t.width)));
    tx.vis = tables[o + 2u];
    var look: PlantLook;
    look.seed = t.seed;
    look.dry = 0.0;
    look.species_class = info.frame.w;
    look.trans = info.trans.rgb;
    return shade_plant(frame, tx, look, 1.0, v.rel / v.dist, v.dist);
}

// COL 2: the view's mean lit colour from a table over (variant, view, the sun's direction round
// the tree), as a part that does not take the tree's tint and a part that does.
fn colour_table(t: Tree, v: TreeView, hit: Hit) -> vec3f {
    let info = variants[v.vid];
    let bins = u32(far.quant.z);
    let cell_index = u32(hit.cell.y) * u32(info.atlas.z) + u32(hit.cell.x);
    let y = fract(t.yaw / (2.0 * PI)) * f32(bins);
    let k0 = u32(y) % bins;
    let k1 = (k0 + 1u) % bins;
    let o = u32(far.quant.w) + (v.vid * 144u + cell_index) * bins * 2u;
    let fy = fract(y);
    let a = mix(tables[o + k0 * 2u], tables[o + k1 * 2u], fy);
    let b = mix(tables[o + k0 * 2u + 1u], tables[o + k1 * 2u + 1u], fy);
    var tint = tree_tint(t.seed, 1.0);
    if (CONTRAST) {
        // stochastic simplification's contrast term: fewer, larger trees in a pixel raise the
        // variance of its colour by 1 / u; pull each tree's tint to the mean by sqrt(u)
        let mean_tint = vec3f(1.005, 1.015, 0.635) * 0.95;
        tint = mix(mean_tint, tint, mix(1.0, sqrt(v.u), far.thin.w));
    }
    return apply_haze(frame, a.rgb + tint * b.rgb, v.rel / v.dist, v.dist);
}

fn colour_of(t: Tree, v: TreeView, hit: Hit) -> vec3f {
    if (COL == 3u) { return flat_colour(v.vid); }
    if (COL == 2u && frame.counters.w == 0u) { return colour_table(t, v, hit); }
    if (COL == 1u) { return colour_mean(t, v, hit); }
    return colour_texel(t, v, hit);
}

// ------------------------------------------------------------------------------- packing

// Linear colour in 32 bits (9 bits a channel, a shared 5 bit exponent), never 0.
fn pack_rgb9e5(c_in: vec3f) -> u32 {
    let c = clamp(c_in, vec3f(0.0), vec3f(65000.0));
    let m = max(max(c.r, c.g), max(c.b, 1e-6));
    let e = clamp(ceil(log2(m)) + 16.0, 0.0, 31.0);
    let s = exp2(e - 16.0 - 9.0);
    let q = min(vec3u(c / s + 0.5), vec3u(511u));
    return q.r | (q.g << 9u) | (q.b << 18u) | (u32(e) << 27u) | 1u;
}
fn unpack_rgb9e5(w: u32) -> vec3f {
    let s = exp2(f32(w >> 27u) - 16.0 - 9.0);
    return vec3f(f32(w & 511u), f32((w >> 9u) & 511u), f32((w >> 18u) & 511u)) * s;
}
