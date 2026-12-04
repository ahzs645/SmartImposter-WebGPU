// Technique "forest", the middle band: technique `march` (tm_march.wgsl) as it is, the desktop's
// parallax octahedral march of a rasterised box, with four changes:
//   - it writes the G-buffer (shared.wgsl) instead of a lit colour; the lighting pass lights it,
//     with its shadow;
//   - it takes every plant the far field does not (the far field's own test, in_far_field), and
//     leaves the plants inside the mesh distance to the meshes by the desktop's dissolve (channel 1
//     of the plant's random numbers, the same number the mesh pass uses);
//   - the frame's sub-pixel offset is the temporal pass's (already in frame.view_proj);
//   - its random numbers are keyed by the plant's number in the pack, and the frame number.
// Always on: the frame-bounds skip and the depth slabs (both picture-neutral, RESULTS-march.md).

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 16>;
@group(0) @binding(2) var<uniform> fu: ForestU;
@group(0) @binding(3) var atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var atlas_normal: texture_2d_array<f32>;
@group(0) @binding(5) var atlas_depth: texture_2d_array<f32>;
@group(0) @binding(6) var atlas_vis: texture_2d_array<f32>;
@group(0) @binding(7) var atlas_sampler: sampler;
@group(0) @binding(8) var bounds: texture_2d<f32>;
@group(0) @binding(9) var depth_before: texture_depth_2d;

const LOD_BIAS: f32 = -0.75;

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) origin: vec3f,
    @location(1) @interpolate(flat) x_axis: vec3f,
    @location(2) @interpolate(flat) y_axis: vec3f,
    @location(3) @interpolate(flat) z_axis: vec3f,
    @location(4) @interpolate(flat) ids: vec3u,      // variant, plant data, plant number (pack order)
    @location(5) @interpolate(flat) misc: vec4f,     // scale, distance to the centre, the mesh's share, -
}

fn arc(n: vec3f, v: vec3f) -> vec3f {
    let a = vec3f(n.z, 0.0, -n.x);
    return v * n.y + cross(a, v) + a * (dot(a, v) / (1.0 + n.y));
}

struct Placed { rot: mat3x3f, scale: vec3f }
fn place(packed: u32, tilt: vec2f, size: vec2f) -> Placed {
    let yaw = f32(packed & 0xFFFFu) * (2.0 * PI / 65536.0);
    let scale = f32(packed >> 16u) * (4.0 / 65535.0);
    let c = cos(yaw);
    let s = sin(yaw);
    var x_axis = vec3f(c, 0.0, -s);
    var y_axis = vec3f(0.0, 1.0, 0.0);
    var z_axis = vec3f(s, 0.0, c);
    if (tilt.x != 0.0 || tilt.y != 0.0) {
        let n = vec3f(tilt.x, sqrt(max(1.0 - dot(tilt, tilt), 0.0)), tilt.y);
        x_axis = arc(n, x_axis);
        y_axis = n;
        z_axis = arc(n, z_axis);
    }
    return Placed(mat3x3f(x_axis, y_axis, z_axis), select(vec3f(scale), size.xyx, size.x > 0.0));
}

fn box_corner(vi: u32) -> vec3f {
    let face = vi / 6u;
    let k = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u)[vi % 6u];
    let axis = face / 2u;
    let positive = (face & 1u) == 1u;
    var uv = array<vec2f, 4>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0))[k];
    if (!positive) { uv = uv.yx; }
    var c = vec3f(select(0.0, 1.0, positive));
    c[(axis + 1u) % 3u] = uv.x;
    c[(axis + 2u) % 3u] = uv.y;
    return c;
}

struct PlantIn {
    @builtin(vertex_index) vi: u32,
    @location(0) pos: vec3f,
    @location(1) packed: u32,
    @location(2) data: u32,
    @location(3) tilt: vec2f,
    @location(4) plant: u32,
    @location(5) size: vec2f,
}

fn plant_out(p: PlantIn) -> VsOut {
    let vid = p.data & 0xFFu;
    let info = variants[vid];
    let pl = place(p.packed, p.tilt, p.size);
    let cam = frame.cam_pos.xyz;
    let center_w = p.pos + pl.rot * (info.center_radius.xyz * pl.scale);
    let dist = distance(cam, center_w);
    var o: VsOut;
    o.origin = ((cam - p.pos) * pl.rot) / pl.scale;
    o.x_axis = pl.rot[0];
    o.y_axis = pl.rot[1];
    o.z_axis = pl.rot[2];
    o.ids = vec3u(vid, p.data, p.plant);
    var gone = gap_hides(frame, p.pos, (info.bmax.x - info.bmin.x) * pl.scale.x * 0.5);
    // the far field's tree (its test, on the scale its record holds)
    if (info.bmax.w > 0.5) {
        let wq = 2.0 * info.frame.x * far_scale(max(pl.scale.x, pl.scale.y)) / (dist * frame.cam_up.w);
        gone = gone || in_far_field(wq, (p.data >> 8u) & 0x1FFFu);
    }
    // the mesh's share of the plant's pixels (rt.glsl meshFade); all of them: no box
    var fade = 0.0;
    if (info.bark_tint.w > 0.5 && fu.lod.x > 0.0) { fade = band_fade(fu.lod.x, fu.lod.y, dist / info.res.w); }
    gone = gone || fade >= 1.0;
    let cull = info.frame.z;
    gone = gone || (cull > 0.0 && dist >= cull);
    // (switch `thin`) technique `canopy`'s thinning: a tree the far field could have is kept
    // with the ramp's share at its distance; the lighting pass's model fills in for the rest
    if (fu.thin.x > 0.5 && info.bmax.w > 0.5) {
        gone = gone || rnd01(pcg(p.plant * 7919u + 5u)) >= 1.0 - smoothstep(fu.thin.y, fu.thin.z, dist);
    }
    o.misc = vec4f(pl.scale.x, dist, fade, pl.scale.y);
    o.clip = vec4f(0.0, 0.0, 0.0, select(1.0, 0.0, gone));
    return o;
}

@vertex
fn vs_box(p: PlantIn) -> VsOut {
    var o = plant_out(p);
    if (o.clip.w == 0.0) {
        o.clip = vec4f(2.0, 2.0, 2.0, 1.0);
        return o;
    }
    let info = variants[o.ids.x];
    let q = mix(info.bmin.xyz, info.bmax.xyz, box_corner(p.vi));
    let rot = mat3x3f(o.x_axis, o.y_axis, o.z_axis);
    o.clip = frame.view_proj * vec4f(p.pos + rot * (q * o.misc.xwx) - frame.cam_pos.xyz, 1.0);
    return o;
}

@vertex
fn vs_rect(p: PlantIn) -> VsOut {
    var o = plant_out(p);
    if (o.clip.w == 0.0) {
        o.clip = vec4f(2.0, 2.0, 2.0, 1.0);
        return o;
    }
    let info = variants[o.ids.x];
    let scale = o.misc.xwx;
    let corner = vec2f(f32(p.vi & 1u), f32(p.vi >> 1u)) * 2.0 - 1.0;
    let half = 0.5 * (info.bmax.xyz - info.bmin.xyz) * scale;
    let mid = 0.5 * (info.bmax.xyz + info.bmin.xyz) * scale;
    let to_cam = o.origin * scale - mid;
    let dist = length(to_cam);
    let v = to_cam / dist;
    let depth = dot(abs(v), half);
    if (dist - depth < 0.3 * dist) {
        o.clip = vec4f(corner, 0.5, 1.0);
        return o;
    }
    let b = frame_basis(v);
    let grow = dist / (dist - depth);
    let ext = vec2f(dot(abs(b.r), half), dot(abs(b.u), half)) * grow + vec2f(1.5 * frame.cam_up.w * dist);
    let q = mid + b.r * (corner.x * ext.x) + b.u * (corner.y * ext.y);
    let rot = mat3x3f(o.x_axis, o.y_axis, o.z_axis);
    o.clip = frame.view_proj * vec4f(p.pos + rot * q - frame.cam_pos.xyz, 1.0);
    return o;
}

// ------------------------------------------------------------------------ the march (impostor.rint)

struct Ctx {
    layer: i32,
    n: f32,
    res: vec2f,
    uv_scale: vec2f,
    lod: f32,
    march_lod: f32,
    thr: f32,
}

fn atlas_uv(m: Ctx, cell: vec2f, uv: vec2f) -> vec2f {
    let pad = exp2(m.lod) * 0.5 / m.res;
    return (cell + clamp(uv, pad, 1.0 - pad)) / m.n * m.uv_scale;
}
fn in_frame(uv: vec2f) -> bool { return all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)); }

const SHELL: f32 = 0.12;

fn solid(m: Ctx, cell: vec2f, s: vec3f) -> bool {
    if (!in_frame(s.xy)) { return false; }
    let dz = textureSampleLevel(atlas_depth, atlas_sampler, atlas_uv(m, cell, s.xy), m.layer, m.march_lod).rg;
    let h = dz.x * 2.0 - 1.0;
    return dz.y > 0.02 && s.z <= h && s.z >= h - SHELL;
}
fn coverage_at(m: Ctx, cell: vec2f, uv: vec2f) -> f32 {
    if (!in_frame(uv)) { return 0.0; }
    return textureSampleLevel(atlas_depth, atlas_sampler, atlas_uv(m, cell, uv), m.layer, m.march_lod).g;
}

struct Hit { hit: bool, t: f32, uv: vec2f }
struct FrameBox { lo: vec3f, hi: vec3f }
fn frame_box(first_row: f32, m: Ctx, cell: vec2f) -> FrameBox {
    let at = vec2i(2 * i32(cell.y * m.n + cell.x), i32(first_row + m.march_lod));
    let a = textureLoad(bounds, at, 0);
    let b = textureLoad(bounds, at + vec2i(1, 0), 0);
    return FrameBox(vec3f(a.xy, b.x - SHELL), vec3f(a.zw, b.y));
}

fn march_frame(info: VariantInfo, m: Ctx, cell: vec2f, o: vec3f, d: vec3f, t0: f32, t1: f32) -> Hit {
    let f = frame_dir(cell, m.n);
    let b = frame_basis(f);
    let s = 0.5 / info.frame.xy;
    let radius = info.center_radius.w;
    let q0 = o - info.center_radius.xyz;
    let A = vec3f(dot(q0, b.r) * s.x + 0.5, dot(q0, b.u) * s.y + 0.5, dot(q0, f) / radius);
    let B = vec3f(dot(d, b.r) * s.x, dot(d, b.u) * s.y, dot(d, f) / radius);
    let depth_span = abs(B.z) * (t1 - t0);
    let steps = clamp(i32(ceil(depth_span / (0.8 * SHELL))), 6, 40);
    let dt = (t1 - t0) / f32(steps);
    var i_first = 0;
    var i_last = steps;
    {
        let fb = frame_box(info.bmin.w, m, cell);
        var near = t0;
        var far = t1;
        for (var k = 0; k < 3; k++) {
            if (abs(B[k]) < 1e-9) {
                if (A[k] + B[k] * t0 < fb.lo[k] || A[k] + B[k] * t0 > fb.hi[k]) { return Hit(false, 0.0, vec2f(0.0)); }
            } else {
                let ta = (fb.lo[k] - A[k]) / B[k];
                let tb = (fb.hi[k] - A[k]) / B[k];
                near = max(near, min(ta, tb));
                far = min(far, max(ta, tb));
            }
        }
        if (!(near <= far)) { return Hit(false, 0.0, vec2f(0.0)); }
        i_first = max(i32(floor((near - t0) / dt)) - 1, 0);
        i_last = min(i32(ceil((far - t0) / dt)) + 1, steps);
    }
    var t_prev = t0 + dt * f32(max(i_first - 1, 0));
    var inside = false;
    for (var i = i_first; i <= i_last; i++) {
        let t = t0 + dt * f32(i);
        let sol = solid(m, cell, A + B * t);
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
                if (solid(m, cell, A + B * mid)) { hi = mid; } else { lo = mid; }
            }
            let sc = A + B * hi;
            if (coverage_at(m, cell, sc.xy) > m.thr) { return Hit(true, hi, sc.xy); }
            inside = true;
        }
        t_prev = t;
    }
    return Hit(false, 0.0, vec2f(0.0));
}

fn pick_frame(n: f32, v: vec3f, xi: f32) -> vec2f {
    let gp = hemi_oct_encode(v) * (n - 1.0);
    let base = min(floor(gp), vec2f(n - 2.0));
    let fr = gp - base;
    var c0 = base;
    var w = vec3f(1.0 - fr.x - fr.y, fr.x, fr.y);
    if (fr.x + fr.y >= 1.0) {
        c0 = base + vec2f(1.0, 1.0);
        w = vec3f(fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x);
    }
    w = w * w;
    w = w * w;
    w = w / (w.x + w.y + w.z);
    if (xi < w.x) { return c0; }
    if (xi < w.x + w.y) { return base + vec2f(1.0, 0.0); }
    return base + vec2f(0.0, 1.0);
}

fn depth_of(dir: vec3f, t: f32) -> f32 {
    return frame.cam_fwd.w / max(t * dot(dir, frame.cam_fwd.xyz), 1e-6);
}

struct MarchOut {
    @location(0) a: vec4f,
    @location(1) n: vec4f,
    @location(2) v: vec4f,
    @location(3) id: vec2u,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs(v: VsOut) -> MarchOut {
    let info = variants[v.ids.x];
    let px = vec2u(v.clip.xy);
    let plant = v.ids.z;
    let scale = v.misc.xwx;
    let rot = mat3x3f(v.x_axis, v.y_axis, v.z_axis);

    let dir = normalize(ray_through(v.clip.xy + fu.jit.xy));
    let o = v.origin;
    let d = (dir * rot) / scale;
    let inv = 1.0 / d;
    let ta = (info.bmin.xyz - o) * inv;
    let tb = (info.bmax.xyz - o) * inv;
    let tmn = min(ta, tb);
    let tmx = max(ta, tb);
    let t0 = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
    let t1 = min(min(tmx.x, tmx.y), tmx.z);
    if (!(t0 < t1)) { discard; }
    // already hidden by what was drawn before this group of draws
    if (depth_of(dir, t0) < textureLoad(depth_before, vec2i(px), 0)) { discard; }
    // the mesh copy shows here (the mesh pass's own test, the same number)
    if (v.misc.z > 0.0 && plant_lod_rand(px, plant, 1u) < v.misc.z) { discard; }
    let xi = plant_lod_rand(px, plant, 3u);
    let cull = info.frame.z;
    if (cull > 0.0 && xi >= 1.0 - smoothstep(cull * 0.8, cull, v.misc.y)) { discard; }

    var m: Ctx;
    m.layer = i32(info.res.z);
    m.n = info.atlas.z;
    m.res = info.res.xy;
    m.uv_scale = info.atlas.xy;
    let texel = 2.0 * info.frame.x * max(scale.x, scale.y) / m.res.x;
    let lod_exact = log2(max(t0 * frame.cam_up.w / texel, 1e-6));
    m.lod = clamp(lod_exact + LOD_BIAS, 0.0, info.atlas.w - 1.0);
    m.march_lod = floor(m.lod + 0.5);
    m.thr = mix(0.03, 0.97, rnd01(hash2(px) ^ pcg(frame.counters.x * 7919u + plant * 104729u)));

    let cell = pick_frame(m.n, -normalize(d), xi);
    let h = march_frame(info, m, cell, o, d, t0, t1);
    if (!h.hit) { discard; }

    let auv = atlas_uv(m, cell, h.uv);
    var out: MarchOut;
    out.a = textureSampleLevel(atlas_albedo, atlas_sampler, auv, m.layer, m.lod);
    out.n = vec4f(normalize(rot * (oct_decode(textureSampleLevel(atlas_normal, atlas_sampler, auv, m.layer, m.lod).rg * 2.0 - 1.0) / scale)), 0.0);
    out.v = textureSampleLevel(atlas_vis, atlas_sampler, auv, m.layer, clamp(m.lod - 1.0, 0.0, max(info.atlas.w - 2.0, 0.0)));
    out.id = vec2u(v.ids.y, KIND_IMPOSTOR | (BAND_MARCH << 4u));
    out.depth = depth_of(dir, h.t);
    return out;
}
