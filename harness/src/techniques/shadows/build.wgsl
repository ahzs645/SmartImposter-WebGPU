// The 2.5D tree grid built on the GPU: a counting sort of the plants into the grid's cells in
// three compute passes (count, allot, fill) and one more per level of the pyramid of tree tops.
// Cells take their stretch of the reference list in whatever order they come to ask for it, so
// each cell stores where its stretch starts and ends.

struct VariantInfo {
    center_radius: vec4f,
    frame: vec4f,
    atlas: vec4f,
    res: vec4f,
    trans: vec4f,
    bmin: vec4f,
    bmax: vec4f,
}

struct Build {
    grid: vec4f,  // xy the grid's corner (world x, z), z cell size (m), w how far a footprint is widened (m)
    dims: vec4u,  // x cells per side at level 0, y plants, z -, w -
    lv: vec4u,    // the pyramid pass: x where the level below starts, y its cells per side, z where this one starts, w its cells per side
}

@group(0) @binding(0) var<uniform> B: Build;
@group(0) @binding(1) var<uniform> variants: array<VariantInfo, 64>;
@group(0) @binding(2) var<storage, read> inst: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tops: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> cursor: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> total: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> cell_start: array<u32>;
@group(0) @binding(8) var<storage, read_write> cell_items: array<u32>;
@group(0) @binding(9) var<storage, read_write> cell_hmax: array<f32>;

const NOTHING: f32 = -1.0e30;
// (tops are kept as the bits of a positive float, which order as integers do)
const LIFT: f32 = 20000.0;

struct Box {
    lo: vec3f,
    hi: vec3f,
}

// Plant i's box in the world (build.rs Boxes::get).
fn plant_box(i: u32) -> Box {
    let k = i * 8u;
    let pos = vec3f(bitcast<f32>(inst[k]), bitcast<f32>(inst[k + 1u]), bitcast<f32>(inst[k + 2u]));
    let packed = inst[k + 3u];
    let info = variants[inst[k + 4u] & 0xFFu];
    let scale = f32(packed >> 16u) * (4.0 / 65535.0);
    let size = vec2f(bitcast<f32>(inst[k + 6u]), bitcast<f32>(inst[k + 7u]));
    let width = select(scale, size.x, size.x > 0.0);
    let height = select(scale, size.y, size.y > 0.0);
    let m = B.grid.w;
    if (inst[k + 5u] != 0u) {
        let far = length(max(abs(info.bmin.xyz), abs(info.bmax.xyz))) * max(width, height) + m;
        return Box(pos - vec3f(far), pos + vec3f(far));
    }
    let yaw = f32(packed & 0xFFFFu) * (2.0 * PI / 65536.0);
    let c = cos(yaw);
    let s = sin(yaw);
    var lo = vec2f(1e30);
    var hi = vec2f(-1e30);
    for (var q = 0u; q < 4u; q++) {
        let px = select(info.bmin.x, info.bmax.x, (q & 1u) != 0u);
        let pz = select(info.bmin.z, info.bmax.z, (q & 2u) != 0u);
        let w = vec2f(c * px + s * pz, -s * px + c * pz);
        lo = min(lo, w);
        hi = max(hi, w);
    }
    return Box(vec3f(pos.x + lo.x * width - m, pos.y + info.bmin.y * height - m, pos.z + lo.y * width - m), vec3f(pos.x + hi.x * width + m, pos.y + info.bmax.y * height + m, pos.z + hi.y * width + m));
}

// The cells a box covers: xy the first, zw the last; z < x when it lies off the grid.
fn cells_of(b: Box) -> vec4i {
    let n = i32(B.dims.x);
    let a = vec2i(floor((b.lo.xz - B.grid.xy) / B.grid.z));
    let c = vec2i(floor((b.hi.xz - B.grid.xy) / B.grid.z));
    if (c.x < 0 || c.y < 0 || a.x >= n || a.y >= n) { return vec4i(0, 0, -1, -1); }
    return vec4i(max(a, vec2i(0)), min(c, vec2i(n - 1)));
}

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= B.dims.y) { return; }
    let b = plant_box(id.x);
    let r = cells_of(b);
    let top = bitcast<u32>(b.hi.y + LIFT);
    for (var z = r.y; z <= r.w; z++) {
        for (var x = r.x; x <= r.z; x++) {
            let c = u32(z) * B.dims.x + u32(x);
            atomicAdd(&counts[c], 1u);
            atomicMax(&tops[c], top);
        }
    }
}

@compute @workgroup_size(16, 16)
fn allot(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= B.dims.x || id.y >= B.dims.x) { return; }
    let c = id.y * B.dims.x + id.x;
    let n = atomicLoad(&counts[c]);
    var first = 0u;
    var h = NOTHING;
    if (n > 0u) {
        first = atomicAdd(&total[0], n);
        h = bitcast<f32>(atomicLoad(&tops[c])) - LIFT;
    }
    cell_start[c * 2u] = first;
    cell_start[c * 2u + 1u] = first + n;
    cell_hmax[c] = h;
}

@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= B.dims.y) { return; }
    let b = plant_box(id.x);
    let r = cells_of(b);
    for (var z = r.y; z <= r.w; z++) {
        for (var x = r.x; x <= r.z; x++) {
            let c = u32(z) * B.dims.x + u32(x);
            let slot = atomicAdd(&cursor[c], 1u);
            let under = u32(clamp(floor((cell_hmax[c] - b.hi.y) / 0.25), 0.0, 255.0));
            cell_items[cell_start[c * 2u] + slot] = id.x | (under << 24u);
        }
    }
}

@compute @workgroup_size(16, 16)
fn pyramid(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= B.lv.w || id.y >= B.lv.w) { return; }
    var h = NOTHING;
    for (var z = id.y * 4u; z < min(id.y * 4u + 4u, B.lv.y); z++) {
        for (var x = id.x * 4u; x < min(id.x * 4u + 4u, B.lv.y); x++) {
            h = max(h, cell_hmax[B.lv.x + z * B.lv.y + x]);
        }
    }
    cell_hmax[B.lv.z + id.y * B.lv.w + id.x] = h;
}
