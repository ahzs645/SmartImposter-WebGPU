// The far field's compute passes (tf_far.rs): the point and micro-splat rasteriser, and the
// tile culling that feeds it. tf_far_core.wgsl is in front of this file.
//
// The rasteriser's work is one workgroup of 64 threads per item, an item being 64 consecutive
// records of one tile. Thread k of the item takes record k: unpacks it, sets the tree's view
// rectangle up, and tests each pixel sample in it. WGSL has only 32-bit atomics, so the nearest
// sample per pixel is found in two passes over the same items: the first keeps the largest
// depth (reverse Z) per pixel with atomicMax on the float's bits, in a buffer that starts as a
// copy of the frame's depth, so the terrain and the nearer trees hide points for free; the
// second runs the same code again and, where a sample's depth is the one that was kept, writes
// the tree (mode 1) or its colour (mode 2). Mode 3 is the one-pass alternative: an 8 bit depth
// and a 24 bit record index in one word.

struct PassU {
    mode: u32,  // 0 depth, 1 tree where the depth won, 2 colour where the depth won, 3 packed depth + index
    a: u32,
    b: u32,
    c: u32,
}

@group(1) @binding(0) var<uniform> pass_u: PassU;
@group(1) @binding(1) var<storage, read> items: array<u32>;
@group(1) @binding(2) var<storage, read> item_count: array<u32>;
@group(1) @binding(3) var<storage, read_write> depthbuf: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> ids: array<atomic<u32>>;
@group(1) @binding(5) var scene_depth: texture_depth_2d;

@compute @workgroup_size(64)
fn cs_raster(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
    let item_index = wg.y * 256u + wg.x;
    if (item_index >= item_count[0]) { return; }
    let item = items[item_index];
    let tile = item & 0xFFFFu;
    let rank = (item >> 16u) * 64u + li;
    let ti = tiles[tile];
    if (rank >= ti.count) { return; }
    var key = (tile << TILE_RANK_BITS) | rank;
    if (ID_GLOBAL) { key = ti.base + rank; }
    let t = load_record(tile, ti.base + rank);
    let v = tree_view(t, rank, ti.count, true);
    if (!v.ok || (!ALL && !v.is_far)) { return; }
    let span = pixel_span(v);
    let width = u32(frame.size.x);
    for (var y = span.lo.y; y <= span.hi.y; y++) {
        for (var x = span.lo.x; x <= span.hi.x; x++) {
            let p = vec2i(x, y);
            let hit = eval_sample(v, p, key);
            if (!hit.ok || hit.depth <= 0.0 || hit.depth >= 1.0) { continue; }
            let i = u32(y) * width + u32(x);
            let bits = bitcast<u32>(hit.depth);
            if (pass_u.mode == 0u) {
                atomicMax(&depthbuf[i], bits);
            } else if (pass_u.mode == 1u) {
                if (atomicLoad(&depthbuf[i]) == bits) { atomicMax(&ids[i], key + 1u); }
            } else if (pass_u.mode == 2u) {
                if (atomicLoad(&depthbuf[i]) == bits) { atomicStore(&ids[i], pack_rgb9e5(colour_of(t, v, hit))); }
            } else {
                if (hit.depth <= textureLoad(scene_depth, p, 0)) { continue; }
                // distance in 254 steps of 3% from 32 m to 65 km, nearer = larger
                let z = frame.cam_fwd.w / hit.depth;
                let dq = 255u - u32(clamp(log2(z / 32.0) / 11.0, 0.0, 1.0) * 254.0);
                atomicMax(&ids[i], (dq << 24u) | (key & 0xFFFFFFu));
            }
        }
    }
}

@compute @workgroup_size(16, 8)
fn cs_depth_from_texture(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(frame.size.xy);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let depth = textureLoad(scene_depth, vec2i(id.xy), 0);
    atomicStore(&depthbuf[id.y * size.x + id.x], bitcast<u32>(depth));
}
