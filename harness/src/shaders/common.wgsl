// Shared by every shader of the harness (Ctx::shader puts this file in front of the technique's
// own source). The `Frame` block's type, and the desktop engine's maths ported from its GLSL:
// hashing (shaders/shared.glsl), the octahedral mappings of the impostor atlases, the forest
// scene's sky, haze and tonemap (main.rgen, resolve.comp) and the plant lighting
// (impostor.rchit, main.rgen). A technique declares the binding itself:
//     @group(0) @binding(0) var<uniform> frame: Frame;

struct Frame {
    // (world position - cam_pos.xyz) -> clip. Reverse Z: 1 at the near plane, 0 at infinity.
    view_proj: mat4x4f,
    // last frame's, for (world position - prev_cam_pos.xyz)
    prev_view_proj: mat4x4f,
    cam_pos: vec4f,      // xyz world, w = tan(fov_y / 2)
    cam_right: vec4f,    // xyz, w = aspect
    cam_up: vec4f,       // xyz, w = angle one pixel covers (rad)
    cam_fwd: vec4f,      // xyz, w = near plane (m)
    prev_cam_pos: vec4f,
    sun_dir: vec4f,      // xyz towards the sun, w = its intensity
    params: vec4f,       // x exposure, y haze (1 = clear day), z radius of the grown forest (m), w half the terrain's size (m)
    size: vec4f,         // xy the picture's size in pixels, zw one over it
    counters: vec4u,     // frame number, frames still, scene plants, debug view
    viewing_gap: vec4f,  // x/z direction, half angle (radians), length (metres)
    weather: vec4f,      // cloud share, snow on the ground, extinction per metre, wind m/s
    style: vec4u,       // x: PGMaps scene
}

const PI: f32 = 3.14159265;

fn gap_hides(frame: Frame, position: vec3f, reach: f32) -> bool {
    if (frame.viewing_gap.w <= 0.0) { return false; }
    let offset = position.xz - frame.cam_pos.xz;
    let distance = length(offset);
    if (distance > frame.viewing_gap.w) { return false; }
    if (distance <= max(0.5, reach)) { return true; }
    let limit = frame.viewing_gap.z + asin(clamp(reach / distance, 0.0, 1.0));
    return dot(offset, frame.viewing_gap.xy) >= distance * cos(limit);
}

// ---------------------------------------------------------------- hashing / random
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn hash2(v: vec2u) -> u32 { return pcg(v.x ^ pcg(v.y + 0x9e3779b9u)); }
fn rnd01(s: u32) -> f32 { return f32(pcg(s)) * (1.0 / 4294967296.0); }
fn hashf(p: vec2f) -> f32 {
    let q = vec2u(vec2i(floor(p)) + vec2i(65536));
    return f32(hash2(q)) * (1.0 / 4294967295.0);
}
fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hashf(i);
    let b = hashf(i + vec2f(1.0, 0.0));
    let c = hashf(i + vec2f(0.0, 1.0));
    let d = hashf(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// ---------------------------------------------------------------- octahedral mappings
fn sign_nz(v: f32) -> f32 { return select(-1.0, 1.0, v >= 0.0); }

// Full sphere, y the pole; result in [-1, 1]^2 (the atlases' normals).
fn oct_encode(n_in: vec3f) -> vec2f {
    let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
    var p = n.xz;
    if (n.y < 0.0) { p = (1.0 - abs(p.yx)) * vec2f(sign_nz(p.x), sign_nz(p.y)); }
    return p;
}
fn oct_decode(e: vec2f) -> vec3f {
    var v = vec3f(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (v.y < 0.0) {
        let p = (1.0 - abs(v.zx)) * vec2f(sign_nz(v.x), sign_nz(v.z));
        v.x = p.x;
        v.z = p.y;
    }
    return normalize(v);
}

// The upper hemisphere (y up) to [0, 1]^2: the square's edges are the horizon, its centre is
// straight up. The impostor frames are views from the directions at the grid's vertices.
fn hemi_oct_encode(d_in: vec3f) -> vec2f {
    var d = d_in;
    d.y = max(d.y, 0.0);
    d = d / (abs(d.x) + d.y + abs(d.z));
    return vec2f(d.x + d.z, d.x - d.z) * 0.5 + 0.5;
}
fn hemi_oct_decode(uv: vec2f) -> vec3f {
    let o = uv * 2.0 - 1.0;
    let p = vec2f(o.x + o.y, o.x - o.y) * 0.5;
    return normalize(vec3f(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}

struct Basis { r: vec3f, u: vec3f }
// The orthographic camera of an impostor frame; `f` points from the plant to the viewer.
fn frame_basis(f: vec3f) -> Basis {
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(f.y) > 0.999);
    let r = normalize(cross(up, f));
    return Basis(r, cross(f, r));
}
// Direction of frame `cell` of an n x n atlas.
fn frame_dir(cell: vec2f, n: f32) -> vec3f { return hemi_oct_decode(cell / (n - 1.0)); }

// ---------------------------------------------------------------- sky, haze, tonemap
fn sun_color(frame: Frame) -> vec3f { return vec3f(1.0, 0.92, 0.80) * frame.sun_dir.w; }

fn cloud_fbm(p_in: vec2f) -> f32 {
    var p = p_in;
    var s = 0.0;
    var a = 0.5;
    for (var i = 0; i < 5; i++) {
        s += a * vnoise(p);
        p = p * 2.07 + vec2f(13.1, 7.7);
        a *= 0.5;
    }
    return s;
}

// The forest scene's sky with its painted fair-weather cumulus (main.rgen skyColor with the
// volumetric clouds off: what a reference picture is taken with).
fn sky_color(frame: Frame, d: vec3f) -> vec3f {
    let L = frame.sun_dir.xyz;
    let y = clamp(d.y, -1.0, 1.0);
    let zenith = vec3f(0.045, 0.14, 0.46);
    let horizon = vec3f(0.40, 0.56, 0.80);
    var c = mix(horizon, zenith, pow(max(y, 0.0), 0.5));
    if (y < 0.0) { c = horizon * mix(1.0, 0.85, clamp(-y * 4.0, 0.0, 1.0)); }
    let s = max(dot(d, L), 0.0);
    c += vec3f(1.0, 0.85, 0.62) * (0.15 * pow(s, 6.0) + 0.45 * pow(s, 64.0));
    if (y > 0.0) {
        let uv = d.xz / (y + 0.06) * 0.55;
        let n = cloud_fbm(uv * 1.3);
        let cover = smoothstep(0.52, 0.72, n) * smoothstep(0.0, 0.12, y);
        let shade = clamp((cloud_fbm(uv * 1.3 + L.xz * 0.06) - n) * 4.0 + 0.6, 0.0, 1.0);
        let cloud = mix(vec3f(0.55, 0.60, 0.68), vec3f(1.25, 1.22, 1.15), shade);
        c = mix(c, cloud, cover * 0.95);
    }
    if (dot(d, L) > 0.99995) { c += vec3f(60.0, 52.0, 40.0); }
    if (frame.style.x != 0u) {
        let haze_light = clamp(0.27 + 1.25 * L.y, 0.036, 1.0);
        let clear = mix(horizon, zenith, pow(max(y, 0.0), 0.5));
        let clouded = mix(vec3f(0.53, 0.61, 0.70), c, 0.4);
        c = mix(clear, clouded, frame.weather.x) * haze_light;
        if (dot(d, L) > 0.99995 && L.y > 0.0) {
            c += vec3f(60.0, 52.0, 40.0) * (1.0 - frame.weather.x);
        }
    }
    return c;
}

fn haze_color(frame: Frame, d: vec3f) -> vec3f {
    let s = max(dot(d, frame.sun_dir.xyz), 0.0);
    return vec3f(0.47, 0.58, 0.72) * 0.95 + vec3f(1.0, 0.85, 0.62) * (0.10 * pow(s, 4.0) + 0.25 * pow(s, 24.0));
}

// Aerial perspective over a surface `t` metres away along `d`: every lit surface ends with this.
fn apply_haze(frame: Frame, col: vec3f, d: vec3f, t: f32) -> vec3f {
    let beta = (vec3f(5.8e-6, 13.5e-6, 33.1e-6) + 2.0e-6) * frame.params.y;
    if (frame.style.x != 0u) {
        let transmittance = exp(-frame.weather.z * t);
        return mix(sky_color(frame, normalize(vec3f(d.x, 0.045, d.z))), col, transmittance);
    }
    let T = exp(-beta * t);
    return col * T + haze_color(frame, d) * (1.0 - T);
}

fn aces(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
// Linear radiance -> the picture's values (resolve.comp: exposure, ACES, gamma 2.2). A debug
// view is shown as it is.
fn display(frame: Frame, hdr: vec3f) -> vec3f {
    if (frame.counters.w != 0u) { return clamp(hdr, vec3f(0.0), vec3f(1.0)); }
    return pow(aces(hdr * frame.params.x), vec3f(1.0 / 2.2));
}

// The desktop's debug views (main.rgen, `--debug N`; ?debug=N here), for comparing one quantity
// at a time: 2 the shading normal, 3 albedo (sqrt x 1.4), 4 ambient occlusion, 5 the sun's
// visibility, 10 diffuse light only. They are neither hazed nor tonemapped.
fn debug_view(frame: Frame, n: vec3f, albedo: vec3f, ao: f32, sh: f32, diffuse: vec3f) -> vec3f {
    let mode = frame.counters.w;
    if (mode == 2u) { return n * 0.5 + 0.5; }
    if (mode == 3u) { return sqrt(albedo) * 1.4; }
    if (mode == 4u) { return vec3f(ao); }
    if (mode == 5u) { return vec3f(sh); }
    return diffuse;
}

// ---------------------------------------------------------------- plants
// Each tree's own shade of green from its seed (shared.glsl treeTint).
fn tree_tint(seed: u32, leafiness: f32) -> vec3f {
    if (seed == 0u) { return vec3f(1.0); }
    let h1 = f32(seed & 63u) / 63.0;
    let h2 = f32((seed >> 6u) & 127u) / 127.0;
    let leaf_t = mix(vec3f(0.76, 1.0, 0.72), vec3f(1.25, 1.03, 0.55), h1) * mix(0.64, 1.26, h2);
    return mix(vec3f(1.0), leaf_t, leafiness);
}

fn dry_tint(alb: vec3f, dry: f32) -> vec3f {
    let l = dot(alb, vec3f(0.30, 0.59, 0.11));
    let dusty = l * vec3f(1.06, 1.0, 0.80) * 1.12;
    return mix(alb, dusty, 0.62 * dry);
}

// What an impostor texel is, as the atlases store it.
struct Texel {
    albedo_ao: vec4f,  // albedo atlas: rgb = sqrt(albedo), a = baked occlusion
    normal: vec3f,     // unit normal in world space
    vis: vec4f,        // visibility atlas: x sky visibility a, y normal spread, z b.y / 3 + 0.5
}

// Per plant: what the desktop's PlantRec.data and ImpostorInfo give the shading.
struct PlantLook {
    seed: u32,       // tint seed (0 = none)
    dry: f32,        // dryness 0..1
    species_class: f32, // 0 woody plant, 1 foliage only (grass, ferns), 2 solid (rocks, logs)
    trans: vec3f,    // the variant's mean leaf transmission per unit of albedo (pack: impostor_trans)
}

// Sunlight, sky light and haze on an impostor texel: impostor.rchit and main.rgen's lighting of
// an impostor hit. `sun_vis` is the share of the sun that reaches the texel (1 = unshadowed: the
// desktop traces it; the harness has no shadows of its own). `d`: unit view ray, `t`: distance.
fn shade_plant(frame: Frame, tx: Texel, look: PlantLook, sun_vis: f32, d: vec3f, t: f32) -> vec3f {
    let alb = tx.albedo_ao.rgb * tx.albedo_ao.rgb;
    let solid = look.species_class > 1.5;
    let foliage_only = look.species_class > 0.5 && !solid;
    var leafiness = smoothstep(0.85, 1.0, alb.g / max(alb.r, 1e-4));
    if (solid) { leafiness = 0.0; }
    if (foliage_only) { leafiness = 1.0; }
    var albedo = alb * tree_tint(look.seed, leafiness);
    albedo = mix(albedo, dry_tint(albedo, look.dry), leafiness);

    let spread = clamp(tx.vis.y, 0.2, 1.0);
    // (an impostor's normal faces the viewer: main.rgen)
    let n_dir = select(tx.normal, -tx.normal, dot(tx.normal, d) > 0.0);
    let n = select(n_dir * spread, n_dir, foliage_only);
    let sky_vis = clamp(tx.vis.x + (2.0 / 3.0) * (tx.vis.z - 0.5) * 3.0, 0.0, 1.0);
    let ao = tx.albedo_ao.a * mix(0.7, 1.0, sky_vis);
    let leaf = leafiness > 0.5;
    let trans = albedo * look.trans * leafiness;

    let L = frame.sun_dir.xyz;
    let E = sun_color(frame);
    let ndl = dot(n, L);
    let ndl_dir = dot(n_dir, L);
    var sh = 0.0;
    if (ndl > 0.0 || leaf) { sh = sun_vis * select(1.0, spread, foliage_only); }
    var direct = albedo / PI * E * max(ndl, 0.0) * sh;
    if (leaf) {
        direct += trans * 2.0 / PI * E * (0.25 * (1.0 - ndl_dir)) * sh;
        // a crown of glossy leaves: a Fresnel sheen of the view / sun geometry
        let v_dh = max(dot(-d, normalize(L - d)), 0.0);
        let F = 0.04 + 0.96 * pow(1.0 - v_dh, 5.0);
        direct += E * (1.05 * F / (8.0 * PI)) * sh;
    }
    let sky_up = vec3f(0.13, 0.20, 0.36);
    let ground = vec3f(0.05, 0.06, 0.035);
    let amb = mix(ground, sky_up, n.y * 0.5 + 0.5);
    if (frame.counters.w != 0u) {
        return debug_view(frame, n, albedo, ao, sh, albedo / PI * E * max(ndl, 0.0) * sh + albedo * amb * ao);
    }
    return apply_haze(frame, direct + albedo * amb * ao, d, t);
}
