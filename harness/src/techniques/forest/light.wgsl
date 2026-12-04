// Technique "forest", the lighting pass: every pixel of the G-buffer and of the ground is lit once,
// with the sun's visibility:
//   - traced, out to fu.shadow.x metres from the camera: technique `shadows`' ray, the desktop's
//     layered shadow march of every tree along it, through the 2.5D grid (its functions are put
//     after this file by tz_forest.rs, taken from shadows/resolve.wgsl);
//   - beyond fu.shadow.y: technique `canopy`'s canopy height map walk, handing over to its
//     geometric-optical model's sunlit shares far away (from t5_canopy_shade.wgsl);
//   - between the two a linear cross-fade of the visibility.
// Plants marched, plants as far-field points and meshes are lit from the same G-buffer; the ground
// is env.wgsl's (the harness's stand-in) with the shadow in place of its stand-in shade.

struct Params {
    grid: vec4f,
    dims: vec4u,
    level_off: array<vec4u, 2>,
    level_n: array<vec4u, 2>,
    opt: vec4f,
    terr: vec4f,
    csm: vec4f,
    cascades: array<mat4x4f, 4>,
    cascade_far: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 16>;
@group(0) @binding(2) var<uniform> fu: ForestU;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<uniform> cu: CanopyU;
@group(0) @binding(5) var depth_tex: texture_depth_2d;
@group(0) @binding(6) var g0: texture_2d<f32>;
@group(0) @binding(7) var g1: texture_2d<f32>;
@group(0) @binding(8) var g2: texture_2d<f32>;
@group(0) @binding(9) var g3: texture_2d<u32>;
@group(0) @binding(10) var atlas_depth: texture_2d_array<f32>;
@group(0) @binding(11) var atlas_sampler: sampler;
@group(0) @binding(12) var<storage, read> inst: array<u32>;

@group(1) @binding(0) var<storage, read> cell_start: array<u32>;
@group(1) @binding(1) var<storage, read> cell_items: array<u32>;
@group(1) @binding(2) var<storage, read> cell_hmax: array<f32>;
@group(1) @binding(3) var terr_nrm: texture_2d<f32>;
@group(1) @binding(4) var terr_hd: texture_2d<f32>;
@group(1) @binding(5) var<storage, read> terr_xs: array<f32>;
@group(1) @binding(6) var<storage, read> terr_lut: array<u32>;
@group(1) @binding(7) var far_mask: texture_2d<f32>;
@group(1) @binding(8) var mask_sampler: sampler;

@group(2) @binding(0) var height_map: texture_2d<f32>;
@group(2) @binding(1) var hazel_map: texture_2d<f32>;
@group(2) @binding(2) var dens0: texture_2d<f32>;
@group(2) @binding(3) var dens1: texture_2d<f32>;
@group(2) @binding(4) var lin: sampler;
@group(2) @binding(5) var<storage, read> tables: array<vec4f>;

// (technique `shadows`' switches, at its defaults: one sun-facing frame per tree picked by chance,
// sixteen coverage thresholds per march, the pyramid of tree tops, the height byte)
const OPT_NS: u32 = 16u;
const OPT_FRAMES3: bool = false;
const OPT_PROJECT: u32 = 0u;
const OPT_HMAX: u32 = 2u;
const OPT_HBYTE: bool = true;
const OPT_PAIRS: bool = false;
// (`shadows`' later experiment of leaving the pixel's own tree out of its ray: off, as the desktop
// marches it; RESULTS-shadows.md. Declared so the copied tree_vis compiles unchanged.)
const OPT_SELF: bool = false;
var<private> self_tree: u32;
// impostor.rint
const SHELL: f32 = 0.12;
const LAYER: f32 = 0.12;
const PHI: f32 = 0.6180339887;

var<private> px_seed: u32;
var<private> n_iters: u32;
var<private> n_leaves: u32;
var<private> n_refs: u32;
var<private> n_boxes: u32;
var<private> n_marches: u32;
var<private> n_reads: u32;

fn rand(tree: u32, channel: u32) -> f32 {
    return rnd01(px_seed ^ pcg(tree * 97u + channel));
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4f(p, 0.0, 1.0);
}

// How far the traced shadow counts at distance t: 1 traced, 0 the canopy's.
fn traced_share(t: f32) -> f32 {
    if (fu.shadow.w < 1.5) { return 0.0; }
    return 1.0 - clamp((t - fu.shadow.x) / max(fu.shadow.y - fu.shadow.x, 1e-3), 0.0, 1.0);
}

struct Lit {
    @location(0) colour: vec4f,
}
// PGMaps supplies classified ground. Noise adds material variation within a class.
fn pgmaps_ground(world: vec3f, slope: f32, cover: f32, category: u32, age: f32) -> vec3f {
    var soil = vec3f(0.13, 0.105, 0.068);
    switch category {
        case 1u: { soil = vec3f(0.105, 0.136, 0.051); }
        case 2u: { soil = vec3f(0.085, 0.14, 0.039); }
        case 3u: { soil = vec3f(0.135, 0.173, 0.052); }
        case 4u: { soil = vec3f(0.21, 0.194, 0.173); }
        case 6u: { soil = mix(vec3f(0.24, 0.15, 0.071), vec3f(0.11, 0.155, 0.049), age); }
        case 7u: { soil = mix(vec3f(0.060, 0.046, 0.033), vec3f(0.135, 0.14, 0.055), age); }
        case 8u: { soil = vec3f(0.265, 0.229, 0.179); } // road
        default: {}
    }
    let texture = 0.8 + 0.29 * vnoise(world.xz * 0.55) + 0.11 * vnoise(world.xz * 4.7);
    let snow = frame.weather.y * (1.0 - smoothstep(0.12, 0.52, slope)) * (1.0 - 0.76 * cover);
    return mix(soil * texture, vec3f(0.69, 0.75, 0.79), snow);
}


@fragment
fn fs(@builtin(position) fc: vec4f) -> Lit {
    let px = vec2i(fc.xy);
    let depth = textureLoad(depth_tex, px, 0);
    if (depth <= 0.0) { discard; }
    px_seed = hash2(vec2u(px)) ^ pcg(frame.counters.x * 9781u + 17u);

    // the pixel's point, from the depth buffer, on this frame's (offset) ray
    let dir = ray_through(fc.xy + fu.jit.xy);
    let rel = dir * (frame.cam_fwd.w / depth);
    let t = length(rel);
    let d = rel / t;
    let world = frame.cam_pos.xyz + rel;
    let L = frame.sun_dir.xyz;
    let E = sun_color(frame);
    let id = textureLoad(g3, px, 0).xy;
    let kind = id.y & 15u;
    let w_trace = traced_share(t);
    let shadows_on = fu.shadow.w > 0.5;
    var out: Lit;

    if (kind == 0u) {
        // ---- the ground (env.wgsl fs_terrain; shadow and sky light as above)
        let g = ground_at(world.xz);
        let n = normalize(g.nrm);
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
        var cover = m.r;
        var water = g.water;
        if (fu.mode.w != 0u) {
            let size = vec2f(textureDimensions(far_mask));
            let texel = vec2i(clamp((world.xz / (2.0 * frame.params.w) + 0.5) * size, vec2f(0.0), size - 1.0));
            let material = textureLoad(far_mask, texel, 0);
            let category = u32(round(material.g * 255.0));
            cover = material.r;
            if (category == 5u || category == 8u || gap_hides(frame, world, 0.0)) { cover = 0.0; }
            if (category != 5u) { water = 0.0; }
            alb = pgmaps_ground(world, slope, cover, category, material.b);
        }
        let ndl = dot(n, L);
        let inside = r2 < frame.params.z * frame.params.z * 1.02;
        var sun = 1.0 - 0.8 * cover;
        var ao = 1.0 - 0.6 * cover;
        var crown_share = 0.0;
        var crown_col = vec3f(0.0);
        if (inside) {
            let kept = select(1.0, canopy_keep(cu.opt1, t), fu.thin.x > 0.5);
            let need_model = fu.shadow.z > 0.5 || fu.thin.x > 0.5 || (shadows_on && w_trace < 1.0);
            var ff: FarForest;
            if (need_model) { ff = far_forest(world, n, -d, 1.0 - kept); }
            if (fu.shadow.z > 0.5) { ao = ff.sky; }
            if (fu.thin.x > 0.5) {
                crown_share = ff.crown;
                crown_col = ff.colour * E + ff.ambient;
            }
            if (shadows_on) {
                sun = 0.0;
                if (ndl > 0.0) {
                    var s_trace = 1.0;
                    var s_canopy = 1.0;
                    if (w_trace > 0.0) {
                        // (main.rgen: off the surface on the sun's side, by what the distance allows)
                        let so = world + n * (min(0.003, t * 2e-3) + t * 1.5e-4 + 1.5e-5);
                        s_trace = trace_grid(so);
                    }
                    if (w_trace < 1.0) {
                        let o = world + L * (0.05 + t * 2e-4) + vec3f(0.0, 0.05, 0.0);
                        s_canopy = canopy_march(o, L) * hazel_march(o, L, t);
                        s_canopy = mix(s_canopy, ff.ground_sun, smoothstep(cu.opt2.z, cu.opt2.w, t));
                    }
                    sun = mix(s_canopy, s_trace, w_trace);
                }
            }
        }
        var sh = sun;
        if (shadows_on && frame.counters.w == 5u && ndl <= 0.0) { sh = 0.0; }
        let sky_up = vec3f(0.13, 0.20, 0.36);
        let ground = vec3f(0.05, 0.06, 0.035);
        var col = alb / PI * E * max(ndl, 0.0) * sh + alb * mix(ground, sky_up, n.y * 0.5 + 0.5) * ao;
        if (fu.mode.w != 0u && cover > 0.0) {
            // Inventory closure covers more of the view when the eye grazes the crown tops.
            // Individual impostors still provide depth and the silhouette of the skyline.
            let grazing = clamp(abs(dot(n, d)), 0.17, 1.0);
            crown_share = smoothstep(380.0, 1100.0, t) * (1.0 - pow(1.0 - cover, 1.0 / grazing));
            let texture = 0.62 + 0.54 * vnoise(world.xz * 0.31) + 0.24 * vnoise(world.xz * 0.095);
            let canopy = mix(vec3f(0.037, 0.064, 0.019) * texture, vec3f(0.29, 0.37, 0.31), 0.43 * frame.weather.y);
            crown_col = canopy * (sky_up + E / PI * (0.23 + 0.77 * max(ndl, 0.0)));
        }
        if (water > 0.02) {
            let up = vec3f(0.0, 1.0, 0.0);
            let cosv = max(dot(-d, up), 0.0);
            let F = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
            let deep = vec3f(0.02, 0.045, 0.05) * (E.g * max(L.y, 0.0) / PI + 0.2);
            let shallow = smoothstep(0.02, 0.6, water);
            var reflected_up = up;
            if (fu.mode.w != 0u) {
                let ripple = 0.009 * sqrt(frame.weather.w);
                reflected_up = normalize(up + vec3f(ripple * (vnoise(world.xz * 1.1) - 0.5), 0.0,
                    ripple * (vnoise(world.zx * 1.7) - 0.5)));
            }
            col = mix(col, mix(deep, sky_color(frame, reflect(d, reflected_up)), F), shallow);
            crown_share *= 1.0 - shallow;
        }
        col = mix(col, crown_col, crown_share);
        if (frame.counters.w != 0u) {
            out.colour = vec4f(debug_view(frame, n, alb, ao, sh, col), 1.0);
        } else {
            out.colour = vec4f(apply_haze(frame, col, d, t), 1.0);
        }
        if (frame.counters.w == 1u) { out.colour = vec4f(0.45, 0.45, 0.45, 1.0); }
        return out;
    }

    let a = textureLoad(g0, px, 0);
    let nb = textureLoad(g1, px, 0);
    let vb = textureLoad(g2, px, 0);
    let data = id.x;
    let vid = data & 0xFFu;
    let info = variants[vid];
    let band = id.y >> 4u;

    // ---- the sun's visibility at the plant's pixel
    // (does the light reach the texel at all? shade_plant and main.rgen use it only on what faces
    // the sun, and on leaves)
    var wants_sun = true;
    var n_dir: vec3f;
    if (kind == KIND_MESH) {
        n_dir = nb.xyz;
        wants_sun = dot(n_dir, L) > 0.0 || (vb.w > 0.5);
    } else {
        let alb = a.rgb * a.rgb;
        let leafy = info.frame.w > 0.5 || smoothstep(0.85, 1.0, alb.g / max(alb.r, 1e-4)) > 0.5;
        n_dir = select(nb.xyz, -nb.xyz, dot(nb.xyz, d) > 0.0);
        wants_sun = dot(n_dir, L) > 0.0 || (leafy && info.frame.w < 1.5);
    }
    var sun = 1.0;
    if (shadows_on && wants_sun) {
        var s_trace = 1.0;
        var s_canopy = 1.0;
        if (w_trace > 0.0) {
            var so: vec3f;
            if (kind == KIND_MESH) {
                // (main.rgen, a triangle hit: off the surface on the sun's side)
                let side = select(-1.0, 1.0, dot(n_dir, L) >= 0.0);
                so = world + n_dir * side * (min(0.003, t * 2e-3) + t * 1.5e-4 + 1.5e-5);
            } else {
                // (main.rgen, an impostor hit: a little towards the sun)
                so = world + L * (0.05 + t * 2e-4);
            }
            s_trace = trace_grid(so);
        }
        if (w_trace < 1.0) {
            // technique `canopy`'s plant shadow: the ray starts a tenth of the crown's width
            // towards the sun (its own crown is in the height map), and far away hands over to
            // the model's sunlit share of a crown in the stand
            let own = 2.0 * cu.vars[vid].b.x / max(length(L.xz), 0.25);
            let o = world + L * (0.05 + t * 2e-4 + own * cu.opt3.w);
            s_canopy = canopy_march(o, L) * hazel_march(o, L, t);
            let far = smoothstep(cu.opt2.z, cu.opt2.w, t);
            if (far > 0.0 && cu.vars[vid].b.z > 0.5) {
                let ff = far_forest(world, vec3f(0.0, 1.0, 0.0), -d, 1.0);
                s_canopy = mix(s_canopy, ff.crown_lit, far);
            }
        }
        sun = mix(s_canopy, s_trace, w_trace);
    }

    if (kind == KIND_MESH) {
        // ---- main.rgen's light of a triangle hit (t5_near.wgsl's, with the shadow)
        let albedo = a.rgb;
        let ao = a.a;
        let n = nb.xyz;
        let leaf = (u32(vb.w + 0.5) & 1u) != 0u;
        let glossy = (u32(vb.w + 0.5) & 2u) != 0u;
        let trans = vb.rgb;
        let ndl = dot(n, L);
        var sh = 0.0;
        if (ndl > 0.0 || leaf) { sh = sun; }
        var direct = albedo / PI * E * max(ndl, 0.0) * sh;
        if (leaf) { direct += trans * 2.0 / PI * E * max(-ndl, 0.0) * sh; }
        if (glossy && ndl > 0.0) {
            let V = -d;
            let H = normalize(L + V);
            let n_h = max(dot(n, H), 0.0);
            let n_v = max(dot(n, V), 1e-3);
            let al = 0.35 * 0.35;
            let a2 = al * al;
            let dd = n_h * n_h * (a2 - 1.0) + 1.0;
            let D = a2 / (PI * dd * dd);
            let F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
            let k = al * 0.5;
            let G = ndl / (ndl * (1.0 - k) + k) * n_v / (n_v * (1.0 - k) + k);
            direct += E * (D * F * G / (4.0 * n_v)) * sh;
        }
        let sky_up = vec3f(0.13, 0.20, 0.36);
        let ground = vec3f(0.05, 0.06, 0.035);
        let amb = mix(ground, sky_up, n.y * 0.5 + 0.5);
        if (frame.counters.w != 0u) {
            out.colour = vec4f(debug_view(frame, n, albedo, ao, sh, albedo / PI * E * max(ndl, 0.0) * sh + albedo * amb * ao), 1.0);
        } else {
            out.colour = vec4f(apply_haze(frame, direct + albedo * amb * ao, d, t), 1.0);
        }
    } else {
        // ---- an impostor texel (common.wgsl shade_plant, the desktop's)
        var tx: Texel;
        tx.albedo_ao = a;
        tx.normal = nb.xyz;
        tx.vis = vb;
        var look: PlantLook;
        look.seed = (data >> 8u) & 0x1FFFu;
        look.dry = f32((data >> 21u) & 15u) / 15.0;
        look.species_class = info.frame.w;
        look.trans = info.trans.rgb;
        out.colour = vec4f(shade_plant(frame, tx, look, sun, d, t), 1.0);
    }
    // debug view 1: what the pixel is (the desktop's LOD view's colours) ; 21: which band drew it
    if (frame.counters.w == 1u) { out.colour = vec4f(select(vec3f(0.95, 0.22, 0.20), vec3f(0.20, 0.85, 0.25), kind == KIND_MESH), 1.0); }
    if (frame.counters.w == 21u) { out.colour = vec4f(select(select(vec3f(0.1, 0.3, 1.0), vec3f(1.0, 0.8, 0.1), band == BAND_MARCH), vec3f(0.95, 0.2, 0.2), band == BAND_MESH), 1.0); }
    return out;
}
