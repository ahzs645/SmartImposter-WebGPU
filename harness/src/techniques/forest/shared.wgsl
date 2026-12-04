// Technique "forest": what every pass of it shares (tz_forest.rs puts this file after
// shaders/common.wgsl and before each pass's own file).
//
// The one G-buffer every band writes, and the one depth convention (the harness's reverse Z,
// infinite far plane, depth = near / distance along the view axis), so the lighting pass treats a
// mesh pixel, a marched impostor pixel and a far-field point the same way:
//
//   g0 rgba16f  impostor: the atlas's albedo texel (rgb sqrt(albedo), a baked occlusion)
//               mesh: linear albedo, a occlusion
//   g1 rgba16f  the texel's normal in the world (impostor: as baked, not yet turned to the viewer;
//               mesh: the final shading normal)
//   g2 rgba16f  impostor: the visibility atlas's texel; mesh: rgb leaf transmission, a flags
//               (1 leaf, 2 glossy leaf top)
//   g3 rg32uint x the plant's data word (variant, tint seed, dryness), y KIND_* | band << 4
//
// The random numbers: one per (pixel, frame, plant, channel), the desktop's rt.glsl lodRand, with
// the frame number from the Frame block and the plant's number in the pack's order. Channel 1 is
// the mesh <-> impostor dissolve (meshes and the march use the same number, so exactly one copy of
// a plant shows), 3 the draw-distance dissolve.

struct VariantInfo {
    center_radius: vec4f, // the frames' centre in plant space, w the plant's radius
    frame: vec4f,         // xy half the width and height of a frame (m), z draw distance (0: none), w species class
    atlas: vec4f,         // xy uv scale of this variant's atlas in its layer, z frames per side, w levels
    res: vec4f,           // xy texels per frame at level 0, z layer, w the mesh <-> impostor distance scale
    trans: vec4f,         // rgb an impostor texel's mean leaf transmission per unit of albedo, w 1 if alpha-tested cards
    leaf_tint: vec4f,     // rgb the species' leaf tint, w foliage brightness scale
    bark_tint: vec4f,     // rgb the bark tint, w 1 if the variant has meshes
    trans_tint: vec4f,    // rgb 2 x 8 x the translucency tint, w 0.33 / the translucency map's mean
    bmin: vec4f,          // the plant's box; w its first row in the march's bounds table
    bmax: vec4f,          // w 1 if the far field has records of this variant
}

struct ForestU {
    jit: vec4f,     // xy: where in the pixel this frame's ray goes, from its centre (pixels, x right, y down)
    hand: vec4f,    // x far-field handover (crown frame px), y its half band (fraction), z smallest scale, w scale step (the far records' quantisation)
    lod: vec4f,     // x mesh distance (m), y band (m), z -, w alpha cutoff
    mode: vec4u,    // x leaf mode, y dissolve mode, z flags, w -
    shadow: vec4f,  // x traced shadows to (m), y canopy shadows from (m), z ground sky light (0 stand-in, 1 the canopy's gap fraction), w shadows (0 none, 1 canopy only, 2 traced + canopy)
    thin: vec4f,    // x 1 = trees thinned and the model fills, y z the ramp (m), w -
}

const KIND_IMPOSTOR: u32 = 1u;
const KIND_MESH: u32 = 2u;
const BAND_MESH: u32 = 1u;
const BAND_MARCH: u32 = 2u;
const BAND_FAR: u32 = 3u;

struct GOut {
    @location(0) a: vec4f,
    @location(1) n: vec4f,
    @location(2) v: vec4f,
    @location(3) id: vec2u,
}

fn plant_lod_rand(px: vec2u, plant: u32, channel: u32) -> f32 {
    return rnd01(hash2(px) ^ pcg(frame.counters.x * 2654435761u + plant * 97u + channel));
}

// rt.glsl bandFade: 1 below the band, 0 above it (the mesh's share).
fn band_fade(centre: f32, width: f32, d: f32) -> f32 {
    let x = clamp((centre + 0.5 * width - d) / max(width, 1e-3), 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// The far field's own test (tf_far_core.wgsl in_far_field), judged from the scale its 8 byte
// record holds: the nearer bands leave a tree to it exactly when it takes the tree.
fn far_scale(s: f32) -> f32 {
    if (fu.mode.w != 0u) { return s; }
    return fu.hand.z + clamp(floor((s - fu.hand.z) / fu.hand.w + 0.5), 0.0, 63.0) * fu.hand.w;
}
fn in_far_field(wpx: f32, seed: u32) -> bool {
    let h = rnd01(seed * 7919u + 11u);
    return wpx < fu.hand.x * (1.0 + fu.hand.y * (2.0 * h - 1.0));
}

// The camera ray through pixel position `s` (pixels; this frame's offset already in it), not unit:
// its component along the view axis is 1.
fn ray_through(s: vec2f) -> vec3f {
    let ndc = vec2f(s.x * frame.size.z * 2.0 - 1.0, 1.0 - s.y * frame.size.w * 2.0);
    let th = frame.cam_pos.w;
    return frame.cam_fwd.xyz + frame.cam_right.xyz * (ndc.x * th * frame.cam_right.w) + frame.cam_up.xyz * (ndc.y * th);
}
