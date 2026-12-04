// Technique "forest", the far band's resolve: technique `far`'s visibility-buffer resolve
// (tf_far_draw.wgsl fs_resolve) writing the texel each pixel's tree won into the G-buffer
// (forest/shared.wgsl's layout) instead of lighting it, so the lighting pass shadows it too.
// tf_far_core.wgsl is in front of this file, with the far field's own constants and bindings.

struct PassU { mode: u32, a: u32, b: u32, c: u32 }
@group(1) @binding(0) var<uniform> pass_u: PassU;
@group(1) @binding(1) var<storage, read> depthbuf: array<u32>;
@group(1) @binding(2) var<storage, read> ids: array<u32>;

struct FarOut {
    @location(0) a: vec4f,
    @location(1) n: vec4f,
    @location(2) v: vec4f,
    @location(3) id: vec2u,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4f(p, 0.0, 1.0);
}

@fragment
fn fs_gbuf(@builtin(position) pos: vec4f) -> FarOut {
    let p = vec2i(pos.xy);
    let i = u32(p.y) * u32(frame.size.x) + u32(p.x);
    let id = ids[i];
    if (id == 0u) { discard; }
    let key = id - 1u;
    let tile = key >> TILE_RANK_BITS;
    let rank = key & TILE_RANK_MASK;
    let ti = tiles[tile];
    let t = load_record(tile, ti.base + rank);
    let v = tree_view(t, rank, ti.count, true);
    let hit = eval_sample(v, p, key);
    let info = variants[v.vid];
    let at = atlas_at(info, hit.cell, hit.uv, v.lod);
    let layer = i32(info.res.z);
    var o: FarOut;
    o.a = textureSampleLevel(atlas_albedo, atlas_sampler, at, layer, v.lod);
    let n = oct_decode(textureSampleLevel(atlas_normal, atlas_sampler, at, layer, v.lod).rg * 2.0 - 1.0);
    o.n = vec4f(normalize(to_world(v.cs, n / vec3f(t.width, t.scale, t.width))), 0.0);
    o.v = textureSampleLevel(atlas_vis, atlas_sampler, at, layer, clamp(v.lod - 1.0, 0.0, max(info.atlas.w - 2.0, 0.0)));
    // (the record keeps the variant and the tint seed; these scenes have no dryness)
    o.id = vec2u(v.vid | (t.seed << 8u), 1u | (3u << 4u));
    o.depth = bitcast<f32>(depthbuf[i]);
    return o;
}
