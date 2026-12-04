// Technique "forest", the near band: technique `near`'s meshes (t5_near.wgsl, its mesh part as
// it is: materials, leaf modes, the dissolve against the impostor copy, the occlusion borrowed
// from the impostor bake), writing the G-buffer (shared.wgsl) instead of lighting the pixel: the
// lighting pass lights it with the desktop's triangle-hit lighting and the traced sun shadow.

const LEAF_TEST: u32 = 0u;
const LEAF_A2C: u32 = 1u;
const LEAF_HASHED: u32 = 2u;
const LEAF_BLUE: u32 = 3u;
const LEAF_WHITE: u32 = 4u;
const DISSOLVE_HARD: u32 = 0u;
const DISSOLVE_FRAME: u32 = 1u;
const DISSOLVE_STILL: u32 = 2u;
const FLAG_BAKED_AO: u32 = 1u;
const FLAG_FALLING_CUTOFF: u32 = 2u;
const FLAG_HASH_TIME: u32 = 4u;

struct PartRec { m0: vec4f, m1: vec4f, m2: vec4f }
struct TreeRec {
    pos: vec3f,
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

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 16>;
@group(0) @binding(2) var atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(3) var atlas_normal: texture_2d_array<f32>;
@group(0) @binding(4) var atlas_depth: texture_2d_array<f32>;
@group(0) @binding(5) var atlas_vis: texture_2d_array<f32>;
@group(0) @binding(6) var atlas_sampler: sampler;
@group(0) @binding(7) var<uniform> fu: ForestU;
@group(0) @binding(8) var<storage, read> parts: array<PartRec>;
@group(0) @binding(9) var<storage, read> trees: array<TreeRec>;
@group(0) @binding(10) var blue_noise: texture_2d<f32>;

@group(1) @binding(0) var foliage_ca: texture_2d<f32>;
@group(1) @binding(1) var foliage_nt: texture_2d<f32>;
@group(1) @binding(2) var bark_c: texture_2d<f32>;
@group(1) @binding(3) var bark_nah: texture_2d<f32>;
@group(1) @binding(4) var mat_sampler: sampler;

// ---------------------------------------------------------------- shared
// v turned by the rotation that takes +y to the unit vector n.
fn arc(n: vec3f, v: vec3f) -> vec3f {
    let a = vec3f(n.z, 0.0, -n.x);
    return v * n.y + cross(a, v) + a * (dot(a, v) / (1.0 + n.y));
}

fn plant_rot(yaw: f32, tilt: vec2f) -> mat3x3f {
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
    return mat3x3f(x_axis, y_axis, z_axis);
}


// rt.glsl lodRand: one number per (pixel, frame, plant, channel).
fn lod_rand(px: vec2u, plant: u32, channel: u32) -> f32 { return plant_lod_rand(px, plant, channel); }

// Does the mesh copy of a plant show at this pixel? (the impostor copy shows where it does not)
fn mesh_wins(px: vec2u, plant: u32, fade: f32) -> bool {
    if (fu.mode.y == DISSOLVE_HARD) { return fade >= 0.5; }
    return lod_rand(px, plant, 1u) < fade;
}

// Hashed alpha testing (Wyman and McGuire, I3D 2017, listing 1): a threshold fixed to the
// surface at about a pixel's scale, blended between two octaves so it does not swim.
fn hash2d(v: vec2f) -> f32 { return fract(1.0e4 * sin(17.0 * v.x + 0.1 * v.y) * (0.1 + abs(sin(13.0 * v.y + v.x)))); }
fn hash3d(v: vec3f) -> f32 { return hash2d(vec2f(hash2d(v.xy), v.z)); }
fn hashed_threshold(p: vec3f, dx: vec3f, dy: vec3f) -> f32 {
    let max_deriv = max(length(dx), length(dy));
    let pix_scale = 1.0 / max(max_deriv, 1e-8);
    let lg = log2(pix_scale);
    let s = vec2f(exp2(floor(lg)), exp2(ceil(lg)));
    let a2 = vec2f(hash3d(floor(s.x * p)), hash3d(floor(s.y * p)));
    let lerp_f = fract(lg);
    let x = (1.0 - lerp_f) * a2.x + lerp_f * a2.y;
    let a = min(lerp_f, 1.0 - lerp_f);
    let cases = vec3f(x * x / (2.0 * a * (1.0 - a)), (x - 0.5 * a) / (1.0 - a), 1.0 - ((1.0 - x) * (1.0 - x) / (2.0 * a * (1.0 - a))));
    var t = cases.z;
    if (x < 1.0 - a) { t = select(cases.y, cases.x, x < a); }
    return clamp(t, 1.0e-6, 1.0);
}

// The threshold an opacity is tested against at this pixel, by the leaf mode. `channel` keeps
// the numbers of different tests apart; `p`, `dx`, `dy` are a surface position and its screen
// derivatives (the hashed mode).
fn leaf_threshold(px: vec2u, channel: u32, p: vec3f, dx: vec3f, dy: vec3f) -> f32 {
    let mode = fu.mode.x;
    let time = f32(frame.counters.x % 4096u) * 0.61803398875;
    if (mode == LEAF_HASHED) {
        let t = hashed_threshold(p, dx, dy);
        if ((fu.mode.z & FLAG_HASH_TIME) != 0u) { return clamp(fract(t + time), 1.0e-6, 1.0); }
        return t;
    }
    if (mode == LEAF_BLUE) {
        // (each test its own shift of the tile, so two tests at a pixel are not the same number)
        let at = (px + vec2u(channel * 23u, channel * 41u)) & vec2u(63u);
        let b = textureLoad(blue_noise, at, 0).r;
        return clamp(fract(b + time) * (255.0 / 256.0) + 0.5 / 256.0, 1.0e-6, 1.0);
    }
    if (mode == LEAF_WHITE) {
        return max(rnd01(hash2(px) ^ pcg(frame.counters.x * 747796405u + channel * 7919u + 13u)), 1.0e-6);
    }
    return fu.lod.w;
}

// ---------------------------------------------------------------- meshes
struct MeshIn {
    @location(0) pos: vec3f,
    @location(1) packed: vec4u,  // normal (octahedral x, y), flags (bit 7 leaf, bits 0..5 the leaf's number), cover
    @location(2) uv: vec2f,
    @location(3) inst: vec2u,    // the plant's slot in `trees`, the part in `parts`
    @builtin(instance_index) index: u32,
}

struct MeshOut {
    @builtin(position) clip: vec4f,
    @location(0) rel: vec3f,                          // world position - camera
    @location(1) normal: vec3f,                       // world
    @location(2) uv: vec2f,
    @location(3) p_plant: vec3f,                      // plant space (metres at scale 1)
    @location(4) cover: f32,
    @location(5) @interpolate(flat) ids: vec4u,       // vertex flags, plant data, plant number, part within the plant
    @location(6) @interpolate(flat) fade: f32,
    @location(7) @interpolate(flat) view_plant: vec3f, // unit vector from the plant's centre to the camera, plant space
    @location(8) @interpolate(flat) scale_dist: vec2f, // the plant's scale, the camera's distance to its centre
    @location(9) @interpolate(flat) index: u32,        // the part instance's number in this frame's list
}

@vertex
fn vs_mesh(v: MeshIn) -> MeshOut {
    let tree = trees[v.inst.x];
    let part = parts[v.inst.y];
    let vid = tree.data & 0xFFu;
    let info = variants[vid];
    let p4 = vec4f(v.pos, 1.0);
    let p_plant = vec3f(dot(part.m0, p4), dot(part.m1, p4), dot(part.m2, p4));
    let n_obj = oct_decode((vec2f(v.packed.xy) - 128.0) / 127.0);
    let n_plant = vec3f(dot(part.m0.xyz, n_obj), dot(part.m1.xyz, n_obj), dot(part.m2.xyz, n_obj));
    let rot = plant_rot(tree.yaw, vec2f(tree.up_x, tree.up_z));
    let dimensions = vec3f(tree.width, tree.scale, tree.width);
    let world = tree.pos + rot * (p_plant * dimensions);
    let centre_w = tree.pos + rot * (info.center_radius.xyz * dimensions);
    let to_cam = frame.cam_pos.xyz - centre_w;
    let dist = length(to_cam);
    var o: MeshOut;
    o.clip = frame.view_proj * vec4f(world - frame.cam_pos.xyz, 1.0);
    o.rel = world - frame.cam_pos.xyz;
    o.normal = rot * normalize(n_plant / dimensions);
    o.uv = v.uv;
    o.p_plant = p_plant;
    o.cover = f32(v.packed.w) / 255.0;
    o.ids = vec4u(v.packed.z, tree.data, tree.plant, v.inst.y - tree.first_part);
    o.fade = tree.fade;
    o.view_plant = normalize((to_cam * rot) / dimensions);
    o.scale_dist = vec2f(max(tree.width, tree.scale), dist);
    o.index = v.index;
    return o;
}

// Unreal material tints are around 0.5 = neutral; applied at reduced strength (tri.rchit ueTint).
fn ue_tint(t: vec3f) -> vec3f { return mix(vec3f(1.0), clamp(t * 2.0, vec3f(0.0), vec3f(2.0)), 0.6); }

struct MeshFrag {
    @location(0) color: vec4f,
}

// The occlusion the impostor bake holds for the point `p` of the plant, read from the atlas
// frame nearest the view direction. The desktop traces this for a mesh; a rasteriser has no rays,
// and the bake is the same plant's own traced occlusion, so mesh and impostor agree at the handover.
fn baked_occlusion(info: VariantInfo, p: vec3f, view_plant: vec3f, scale: f32, dist: f32) -> f32 {
    let nf = info.atlas.z;
    let cell = clamp(round(hemi_oct_encode(view_plant) * (nf - 1.0)), vec2f(0.0), vec2f(nf - 1.0));
    let f = frame_dir(cell, nf);
    let b = frame_basis(f);
    let q = p - info.center_radius.xyz;
    let s = 0.5 / info.frame.xy;
    let uv = vec2f(dot(q, b.r) * s.x + 0.5, dot(q, b.u) * s.y + 0.5);
    let texel = 2.0 * info.frame.x * scale / info.res.x;
    // (a level and a half coarser than the pixel: occlusion is smooth, and the mesh's own leaves
    // do not stand exactly where the bake's texels are)
    let lod = clamp(log2(max(dist * frame.cam_up.w / texel, 1e-6)) + 1.5, 0.0, info.atlas.w - 1.0);
    let pad = exp2(lod) * 0.5 / info.res.xy;
    let at = (cell + clamp(uv, pad, 1.0 - pad)) / nf * info.atlas.xy;
    let layer = i32(info.res.z);
    let cov = textureSampleLevel(atlas_depth, atlas_sampler, at, layer, lod).g;
    let a = textureSampleLevel(atlas_albedo, atlas_sampler, at, layer, lod).a;
    let vis = textureSampleLevel(atlas_vis, atlas_sampler, at, layer, clamp(lod - 1.0, 0.0, max(info.atlas.w - 2.0, 0.0)));
    let sky_vis = clamp(vis.x + (2.0 / 3.0) * (vis.z - 0.5) * 3.0, 0.0, 1.0);
    return mix(1.0, a * mix(0.7, 1.0, sky_vis), smoothstep(0.1, 0.5, cov));
}

// tri.rchit's material and main.rgen's lighting of a triangle hit. Returns the colour and the
// surface's opacity (a card's cover, a grass card's texture alpha).
struct MeshMat { albedo: vec3f, ao: f32, n: vec3f, trans: vec3f, flags: f32, opacity: f32 }
fn mesh_color(v: MeshOut) -> MeshMat {
    let flags = v.ids.x;
    let data = v.ids.y;
    let vid = data & 0xFFu;
    let info = variants[vid];
    let leaf = (flags & 128u) != 0u;
    let leaf_id = flags & 63u;
    let seed = (data >> 8u) & 0x1FFFu;
    let dry = f32((data >> 21u) & 15u) / 15.0;

    // (textures are read before anything branches: derivatives need uniform control flow)
    let ca = textureSample(foliage_ca, mat_sampler, v.uv);
    let nt = textureSample(foliage_nt, mat_sampler, v.uv);
    let bc = textureSample(bark_c, mat_sampler, v.uv);
    let bn = textureSample(bark_nah, mat_sampler, v.uv);
    let dpx = dpdx(v.rel);
    let dpy = dpdy(v.rel);
    let dux = dpdx(v.uv);
    let duy = dpdy(v.uv);

    let t = length(v.rel);
    let d = v.rel / t;
    var n = normalize(v.normal);
    var ng = normalize(cross(dpx, dpy));
    if (dot(ng, d) > 0.0) { ng = -ng; }
    // (the side by the modelled normal, not by winding: a card stands for a leaf either way round)
    let underside = leaf && dot(n, d) > 0.0;

    // tangent frame from the uv gradients (image space, v down)
    let det = dux.x * duy.y - dux.y * duy.x;
    let r = select(0.0, 1.0 / det, abs(det) > 1e-14);
    var T = (dpx * duy.y - dpy * dux.y) * r;
    var B = (dpy * dux.x - dpx * duy.x) * r;
    T = normalize(T - n * dot(n, T) + 1e-9);
    B = normalize(B - n * dot(n, B) + 1e-9);

    var albedo: vec3f;
    var trans = vec3f(0.0);
    var ao = 1.0;
    var glossy = false;
    var opacity = v.cover;
    var nrm_tex: vec3f;
    if (leaf) {
        // subtle per-leaf variation on top of the texture
        let inst_id = v.ids.w + (v.ids.z & 0xFFFFFFu) * 2053u;
        let lr = pcg(leaf_id * 7919u + inst_id * 104729u + 17u);
        let h1 = f32(lr & 0xFFFFu) / 65535.0;
        let h2 = f32(lr >> 16u) / 65535.0;
        let hue = mix(vec3f(1.06, 1.0, 0.88), vec3f(0.94, 1.0, 1.08), h1) * mix(0.88, 1.12, h2);
        albedo = ca.rgb * ue_tint(info.leaf_tint.rgb) * info.leaf_tint.w * hue * tree_tint(seed, 1.0);
        albedo = dry_tint(albedo, dry);
        if (underside) { albedo *= vec3f(1.18, 1.15, 1.25); }
        trans = albedo * info.trans_tint.rgb * (nt.b * info.trans_tint.w);
        glossy = !underside;
        nrm_tex = nt.rgb;
        if (info.trans.w > 0.5) { opacity *= ca.a; }
    } else {
        albedo = bc.rgb * ue_tint(info.bark_tint.rgb);
        nrm_tex = bn.rgb;
        ao = pow(bn.b, 1.5);
    }
    if (fu.mode.w != 0u) {
        let woody = select(f32(leaf_id) / 63.0, 0.0, leaf);
        let palette = mix(info.leaf_tint.rgb, info.bark_tint.rgb, woody);
        var detail = 0.88 + 0.24 * vnoise(v.p_plant.xz * 4.0 + vec2f(v.p_plant.y * 3.0));
        if (v.uv.x >= 0.0) {
            opacity = select(0.0, 1.0, ca.a >= 0.45);
            detail = 0.66 + 0.5 * ca.r / max(ca.a, 0.001);
        }
        albedo = palette * tree_tint(seed, select(0.0, 1.0, leaf)) * detail;
        ao = select(0.85, 0.95, leaf);
        trans = select(vec3f(0.0), albedo * info.trans.rgb, leaf);
        nrm_tex = vec3f(0.5, 0.5, 1.0);
        glossy = false;
    }
    // normal map (DirectX convention); the back of a leaf sees the mirrored bumps
    let xy = nrm_tex.rg * 2.0 - 1.0;
    let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    let nb = select(n, -n, underside);
    n = normalize(T * xy.x + B * xy.y + nb * z);
    if (underside) { n = -n; }

    // ---- main.rgen: the shading normal of a triangle hit; the light itself is the lighting pass's
    if (dot(n, ng) < 0.0) { n = -n; }
    let nv = dot(n, -d);
    if (nv < 0.03) { n = normalize(n - d * (0.03 - nv)); }
    if ((fu.mode.z & FLAG_BAKED_AO) != 0u) {
        ao *= baked_occlusion(info, v.p_plant, v.view_plant, v.scale_dist.x, v.scale_dist.y);
    }
    var m: MeshMat;
    m.albedo = albedo;
    m.ao = ao;
    m.n = n;
    m.trans = trans;
    m.flags = select(0.0, 1.0, leaf) + select(0.0, 2.0, glossy);
    m.opacity = opacity;
    return m;
}

// Is the fragment kept? Opacity against the leaf mode's threshold, and the dissolve. `dx`, `dy`:
// the screen derivatives of the plant-space position (taken before anything branches).
fn mesh_kept(v: MeshOut, opacity: f32, lod_tex: f32, dx: vec3f, dy: vec3f) -> bool {
    let px = vec2u(v.clip.xy);
    if (v.fade < 1.0 && !mesh_wins(px, v.ids.z, v.fade)) { return false; }
    if (fu.mode.x == LEAF_A2C) { return true; }
    var thr = leaf_threshold(px, 2u + (v.ids.z & 255u), v.p_plant, dx, dy);
    if (fu.mode.x == LEAF_TEST && (fu.mode.z & FLAG_FALLING_CUTOFF) != 0u) {
        // (tri.rahit: box-filtered levels thin the blades' coverage, so the cutoff falls with them)
        thr = mix(0.5, 0.25, clamp(lod_tex / 6.0, 0.0, 1.0));
    }
    return opacity >= thr;
}

fn texture_level(uv: vec2f) -> f32 {
    let dx = dpdx(uv) * 2048.0;
    let dy = dpdy(uv) * 2048.0;
    return 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-8));
}

@fragment
fn fs_mesh(v: MeshOut) -> GOut {
    let lod_tex = texture_level(v.uv);
    let dx = dpdx(v.p_plant);
    let dy = dpdy(v.p_plant);
    let c = mesh_color(v);
    if (!mesh_kept(v, c.opacity, lod_tex, dx, dy)) { discard; }
    var o: GOut;
    o.a = vec4f(c.albedo, c.ao);
    o.n = vec4f(c.n, 0.0);
    o.v = vec4f(c.trans, c.flags);
    o.id = vec2u(v.ids.y, KIND_MESH | (BAND_MESH << 4u));
    return o;
}
