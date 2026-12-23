// Build the 144 hemispherical views that SmartImposter's mesh handoff, ray march and far
// rasteriser share. Inputs are normalized, z-up PGMaps meshes and sRGB foliage/bark palettes.
import { createHash } from 'node:crypto'
import { promisify } from 'node:util'
import { brotliCompress, constants } from 'node:zlib'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

const squeeze = promisify(brotliCompress)
/** A file's name by its contents (`?v=`): the first 16 characters of its SHA-256. */
export const contentName = (bytes) => createHash('sha256').update(bytes).digest('hex').slice(0, 16)

const SIDE = 12
const LEVELS = 3
// (the renderer's tables: patches/0016-larger-tree-table.patch)
const MAX_MODELS = 96
const VOXEL_N = 20

const finite = (value) => typeof value === 'number' && Number.isFinite(value)
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x))
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (a) => {
  const length = Math.hypot(a[0], a[1], a[2])
  return length > 0 ? [a[0] / length, a[1] / length, a[2] / length] : [0, 1, 0]
}
const byte = (x) => Math.max(0, Math.min(255, Math.round(x * 255)))
const linear = (x) => x < 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4
const make = (magic, length) => {
  const buffer = Buffer.alloc(length)
  buffer.write(magic)
  buffer.writeUInt32LE(1, 4)
  return buffer
}
const uints = (out, at, values) => values.forEach((value, i) => out.writeUInt32LE(value, at + i * 4))
const floats = (out, at, values) => values.forEach((value, i) => out.writeFloatLE(value, at + i * 4))

// 14 evenly-spaced sphere ray directions for fast deterministic crown-space AO & sky visibility.
const AO_RAYS = [
  [0, 1, 0],
  [0, -1, 0],
  [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1],
  [1, 1, 1], [-1, 1, 1], [1, 1, -1], [-1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [1, -1, -1], [-1, -1, -1],
].map(unit)

function octahedral(x, y, z) {
  const den = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1
  let u = x / den, v = z / den
  if (y < 0) {
    const nu = (1 - Math.abs(v)) * (Math.sign(u) || 1)
    const nv = (1 - Math.abs(u)) * (Math.sign(v) || 1)
    u = nu
    v = nv
  }
  return [byte((u + 1) * 0.5), byte((v + 1) * 0.5)]
}

// A bough or leaf card split 2×2 (CARD_SPLIT), each part keeping its share of the spray picture and
// tilted about its own centre, so a close crown reads as many small sprays instead of one flat sheet.
// The parts overlap a little inside the card (never past its outer edge) so tilting opens no gaps,
// and the card's outline and texture are unchanged. Done in metres, so a tilt is a true angle.
const CARD_SPLIT = 2
const CARD_OVERLAP = 0.04
const CARD_TILT = [0.21, 0.45]
const CARD_LIFT = 0.05

function splitCards(mesh, seed) {
  const { px, py, pz, nx, ny, nz, bark, uvs, indices } = mesh
  let state = (seed * 0x9e3779b1) >>> 0
  const rand = () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const out = { px: [...px], py: [...py], pz: [...pz], nx: [...nx], ny: [...ny], nz: [...nz], bark: [...bark], uvs: [...uvs], indices: [] }
  const textured = (i) => uvs[i * 2] >= 0
  let split = 0
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [indices[t], indices[t + 1], indices[t + 2]]
    const d = indices[t + 5]
    // A card is two triangles (a b c) (a c d) over four textured corners.
    const card = t + 5 < indices.length && indices[t + 3] === a && indices[t + 4] === c
      && textured(a) && textured(b) && textured(c) && textured(d)
    if (!card) {
      out.indices.push(a, b, c)
      continue
    }
    t += 3
    split++
    const at = (arr, u, v) => (1 - u) * (1 - v) * arr[a] + u * (1 - v) * arr[b] + u * v * arr[c] + (1 - u) * v * arr[d]
    const at2 = (k, u, v) => (1 - u) * (1 - v) * uvs[a * 2 + k] + u * (1 - v) * uvs[b * 2 + k] + u * v * uvs[c * 2 + k] + (1 - u) * v * uvs[d * 2 + k]
    const e1 = [px[b] - px[a], py[b] - py[a], pz[b] - pz[a]]
    const e2 = [px[d] - px[a], py[d] - py[a], pz[d] - pz[a]]
    const normal = unit(cross(e1, e2))
    const size = Math.sqrt(Math.hypot(...e1) * Math.hypot(...e2))
    for (let j = 0; j < CARD_SPLIT; j++) for (let i = 0; i < CARD_SPLIT; i++) {
      const u0 = Math.max(0, i / CARD_SPLIT - CARD_OVERLAP), u1 = Math.min(1, (i + 1) / CARD_SPLIT + CARD_OVERLAP)
      const v0 = Math.max(0, j / CARD_SPLIT - CARD_OVERLAP), v1 = Math.min(1, (j + 1) / CARD_SPLIT + CARD_OVERLAP)
      const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2
      const centre = [at(px, cu, cv), at(py, cu, cv), at(pz, cu, cv)]
      // Rodrigues' rotation about an axis in the card's plane, then a small lift off it.
      const spin = rand() * Math.PI * 2
      const inPlane = unit(cross(normal, Math.abs(normal[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]))
      const other = cross(normal, inPlane)
      const axis = inPlane.map((x, k) => x * Math.cos(spin) + other[k] * Math.sin(spin))
      const angle = (CARD_TILT[0] + (CARD_TILT[1] - CARD_TILT[0]) * rand()) * (rand() < 0.5 ? -1 : 1)
      const cos = Math.cos(angle), sin = Math.sin(angle)
      const rotate = (v) => {
        const k = axis, dot = k[0] * v[0] + k[1] * v[1] + k[2] * v[2]
        const kv = cross(k, v)
        return [0, 1, 2].map((m) => v[m] * cos + kv[m] * sin + k[m] * dot * (1 - cos))
      }
      const lift = (rand() * 2 - 1) * CARD_LIFT * size
      const first = out.px.length
      for (const [u, v] of [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]) {
        const r = rotate([at(px, u, v) - centre[0], at(py, u, v) - centre[1], at(pz, u, v) - centre[2]])
        out.px.push(centre[0] + r[0] + normal[0] * lift)
        out.py.push(centre[1] + r[1] + normal[1] * lift)
        out.pz.push(centre[2] + r[2] + normal[2] * lift)
        const n = unit(rotate([at(nx, u, v), at(ny, u, v), at(nz, u, v)]))
        out.nx.push(n[0]); out.ny.push(n[1]); out.nz.push(n[2])
        out.bark.push(at(bark, u, v))
        out.uvs.push(at2(0, u, v), at2(1, u, v))
      }
      out.indices.push(first, first + 1, first + 2, first, first + 2, first + 3)
    }
  }
  if (!split) return null
  // Keep only the corners still drawn: each split card's own four are replaced.
  const remap = new Int32Array(out.px.length).fill(-1)
  const kept = { px: [], py: [], pz: [], nx: [], ny: [], nz: [], bark: [], uvs: [], indices: [] }
  for (const i of out.indices) {
    if (remap[i] < 0) {
      remap[i] = kept.px.length
      for (const key of ['px', 'py', 'pz', 'nx', 'ny', 'nz', 'bark']) kept[key].push(out[key][i])
      kept.uvs.push(out.uvs[i * 2], out.uvs[i * 2 + 1])
    }
    kept.indices.push(remap[i])
  }
  return kept
}

// The cards build draws each limb inside a crown as a four-sided tube in the crown's own shade
// (bark weight between 0 and 1, no texture). Up close it reads as a flat brown plank through the
// split sprays, so each limb is pulled toward its own axis: still a branch, a fraction as wide.
const LIMB_THIN = 0.4

export function thinLimbs(px, py, pz, bark, uvs, indices) {
  const limb = (i) => bark[i] > 0 && bark[i] < 1 && !(uvs && uvs[i * 2] >= 0)
  const parent = new Int32Array(px.length).map((_, i) => i)
  const find = (i) => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i }
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [indices[t], indices[t + 1], indices[t + 2]]
    if (limb(a) && limb(b) && limb(c)) { parent[find(b)] = find(a); parent[find(c)] = find(a) }
  }
  const groups = new Map()
  for (let i = 0; i < px.length; i++) if (limb(i)) {
    const r = find(i)
    if (!groups.has(r)) groups.set(r, [])
    groups.get(r).push(i)
  }
  let thinned = 0
  for (const members of groups.values()) {
    if (members.length < 6) continue
    const m = [0, 0, 0]
    for (const i of members) { m[0] += px[i]; m[1] += py[i]; m[2] += pz[i] }
    m.forEach((_, k) => { m[k] /= members.length })
    const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    for (const i of members) {
      const d = [px[i] - m[0], py[i] - m[1], pz[i] - m[2]]
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cov[r * 3 + c] += d[r] * d[c]
    }
    let axis = [1, 1, 1]
    for (let k = 0; k < 24; k++) axis = unit([0, 1, 2].map((r) => cov[r * 3] * axis[0] + cov[r * 3 + 1] * axis[1] + cov[r * 3 + 2] * axis[2]))
    let along = 0, across = 0
    for (const i of members) {
      const d = [px[i] - m[0], py[i] - m[1], pz[i] - m[2]]
      const s = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]
      along = Math.max(along, Math.abs(s))
      across = Math.max(across, Math.hypot(d[0] - axis[0] * s, d[1] - axis[1] * s, d[2] - axis[2] * s))
    }
    // Only a limb: something several times longer than it is wide.
    if (along < 3 * across) continue
    for (const i of members) {
      const d = [px[i] - m[0], py[i] - m[1], pz[i] - m[2]]
      const s = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]
      px[i] = m[0] + axis[0] * s + (d[0] - axis[0] * s) * LIMB_THIN
      py[i] = m[1] + axis[1] * s + (d[1] - axis[1] * s) * LIMB_THIN
      pz[i] = m[2] + axis[2] * s + (d[2] - axis[2] * s) * LIMB_THIN
    }
    thinned++
  }
  return thinned
}

function shape(model) {
  const { id, positions, normals, bark, indices, uvs } = model
  if (!/^\w+$/.test(id) || positions.length !== normals.length || positions.length !== bark.length * 3) {
    throw new Error('Invalid generated mesh for ' + id)
  }
  const kind = Number.isInteger(model.kind) && model.kind >= 0 && model.kind <= 4
    ? model.kind : (model.solid === true ? 4 : 0)
  const solid = model.solid === true || kind === 4
  const height = finite(model.height) && model.height > 0 ? model.height : 16
  const width = finite(model.width) && model.width > 0 ? model.width : 6
  const lodScale = finite(model.lodScale) && model.lodScale > 0 ? model.lodScale : 1
  const cull = finite(model.cull) && model.cull >= 0 ? model.cull : 0
  const texelScale = finite(model.texelScale) && model.texelScale > 0 ? model.texelScale : 1
  const resolution = model.atlasResolution === 32 ? 32 : 64
  const alphaCut = finite(model.alphaCut) && model.alphaCut > 0 && model.alphaCut < 1 ? model.alphaCut : 0.45

  let vcount = positions.length / 3
  let px = new Float32Array(vcount)
  let py = new Float32Array(vcount)
  let pz = new Float32Array(vcount)
  let nx = new Float32Array(vcount)
  let ny = new Float32Array(vcount)
  let nz = new Float32Array(vcount)
  let barkWeights = Float32Array.from(bark)
  let triangles = Uint32Array.from(indices)
  let texture = uvs ? Float32Array.from(uvs) : null
  for (let i = 0; i < vcount; i++) {
    px[i] = positions[i * 3] * width
    py[i] = positions[i * 3 + 2] * height
    pz[i] = -positions[i * 3 + 1] * width
    const d = unit([normals[i * 3] / width, normals[i * 3 + 2] / height, -normals[i * 3 + 1] / width])
    nx[i] = d[0]
    ny[i] = d[1]
    nz[i] = d[2]
  }
  // Trees and shrubs: grass, ferns and herbs keep their narrow blade cards whole.
  const split = texture && kind <= 1 && !solid
    ? splitCards({ px, py, pz, nx, ny, nz, bark: barkWeights, uvs: texture, indices: triangles }, [...id].reduce((h, ch) => Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0, 2166136261))
    : null
  if (split) {
    vcount = split.px.length
    ;[px, py, pz, nx, ny, nz, barkWeights, texture] = [split.px, split.py, split.pz, split.nx, split.ny, split.nz, split.bark, split.uvs]
      .map((values) => Float32Array.from(values))
    triangles = Uint32Array.from(split.indices)
  }
  if (texture && kind <= 1 && !solid) thinLimbs(px, py, pz, barkWeights, texture, triangles)
  const lo = [Infinity, Infinity, Infinity]
  const hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < vcount; i++) {
    const x = px[i], y = py[i], z = pz[i]
    if (x < lo[0]) lo[0] = x
    if (y < lo[1]) lo[1] = y
    if (z < lo[2]) lo[2] = z
    if (x > hi[0]) hi[0] = x
    if (y > hi[1]) hi[1] = y
    if (z > hi[2]) hi[2] = z
  }
  const centre = lo.map((v, i) => (v + hi[i]) * 0.5)
  const radius = Math.hypot(hi[0] - centre[0], hi[1] - centre[1], hi[2] - centre[2]) || 1e-3
  return {
    id, kind, solid, height, width, lodScale, cull, texelScale, resolution, alphaCut,
    vcount, px, py, pz, nx, ny, nz,
    bark: barkWeights,
    indices: triangles,
    uvs: texture,
    lo, hi, centre, radius,
    frame: radius * 1.014,
    foliage: model.palette.foliage.map(linear),
    wood: model.palette.bark.map(linear),
  }
}

// Fast 3D crown-space voxel occlusion field: computes per-voxel AO, upper-hemisphere visibility `va`,
// and vertical visibility slope `vb_y` (encoded as `vb.y / 3 + 0.5`, matching desktop `bake.rgen`).
function buildOcclusionGrid(p) {
  const N = VOXEL_N
  const total = N * N * N
  const occ = new Float32Array(total)
  const spanX = Math.max(p.hi[0] - p.lo[0], 1e-4)
  const spanY = Math.max(p.hi[1] - p.lo[1], 1e-4)
  const spanZ = Math.max(p.hi[2] - p.lo[2], 1e-4)
  const invX = (N - 1) / spanX
  const invY = (N - 1) / spanY
  const invZ = (N - 1) / spanZ
  const cellIndex = (x, y, z) => {
    const ix = clamp(Math.floor((x - p.lo[0]) * invX + 0.5), 0, N - 1)
    const iy = clamp(Math.floor((y - p.lo[1]) * invY + 0.5), 0, N - 1)
    const iz = clamp(Math.floor((z - p.lo[2]) * invZ + 0.5), 0, N - 1)
    return (iz * N + iy) * N + ix
  }
  const stamp = (x, y, z, weight) => {
    const k = cellIndex(x, y, z)
    occ[k] = Math.min(1, occ[k] + weight)
  }
  const idx = p.indices
  for (let i = 0; i < idx.length; i += 3) {
    const ia = idx[i], ib = idx[i + 1], ic = idx[i + 2]
    const ax = p.px[ia], ay = p.py[ia], az = p.pz[ia]
    const bx = p.px[ib], by = p.py[ib], bz = p.pz[ib]
    const cx = p.px[ic], cy = p.py[ic], cz = p.pz[ic]
    const ux = bx - ax, uy = by - ay, uz = bz - az
    const vx = cx - ax, vy = cy - ay, vz = cz - az
    const area2 = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    const woody = (p.bark[ia] + p.bark[ib] + p.bark[ic]) / 3
    // Optical density per triangle scaled to voxel cell area so solid trunks and dense foliage both occlude.
    const cellArea = ((spanX + spanY + spanZ) / (3 * N)) ** 2
    const w = clamp((0.5 * area2 / Math.max(cellArea, 1e-5)) * (p.solid ? 0.55 : (0.14 + 0.22 * woody)), 0.03, 0.55)
    stamp(ax, ay, az, w * 0.45)
    stamp(bx, by, bz, w * 0.45)
    stamp(cx, cy, cz, w * 0.45)
    stamp((ax + bx + cx) / 3, (ay + by + cy) / 3, (az + bz + cz) / 3, w)
  }

  const ao = new Float32Array(total).fill(1)
  const va = new Float32Array(total).fill(1)
  const vby = new Float32Array(total).fill(0.5)
  const decay = p.solid ? 0.55 : 0.42
  for (let iz = 0; iz < N; iz++) {
    for (let iy = 0; iy < N; iy++) {
      for (let ix = 0; ix < N; ix++) {
        const k = (iz * N + iy) * N + ix
        if (occ[k] === 0) continue
        let sumAll = 0
        let sumUp = 0
        let countUp = 0
        let sumBy = 0
        for (let r = 0; r < AO_RAYS.length; r++) {
          const ray = AO_RAYS[r]
          let tau = 0
          // Start 1.15 cells out so a voxel does not self-occlude.
          for (let step = 1; step < N; step++) {
            const sx = ix + ray[0] * (step + 0.15)
            const sy = iy + ray[1] * (step + 0.15)
            const sz = iz + ray[2] * (step + 0.15)
            if (sx < -0.5 || sy < -0.5 || sz < -0.5 || sx >= N - 0.5 || sy >= N - 0.5 || sz >= N - 0.5) break
            const d = occ[(Math.round(sz) * N + Math.round(sy)) * N + Math.round(sx)]
            if (d > 0) {
              tau += d * decay
              if (tau > 3.5) break
            }
          }
          // Ground bounce below the plant foot (y = 0) slightly darkens downward rays.
          if (ray[1] < -0.1) tau += 0.35 * (1 - iy / Math.max(N - 1, 1))
          const trans = Math.exp(-tau)
          sumAll += trans
          if (ray[1] >= 0) {
            sumUp += trans
            countUp++
          }
          sumBy += trans * ray[1]
        }
        const meanAll = sumAll / AO_RAYS.length
        const meanUp = sumUp / countUp
        const by = 3 * (sumBy / AO_RAYS.length)
        // Height bias inside the crown gives canopy tops crisp sky light and interiors depth.
        const topBias = 0.88 + 0.12 * (iy / Math.max(N - 1, 1))
        ao[k] = clamp((0.36 + 0.64 * meanAll) * topBias, 0.34, 1)
        va[k] = clamp(0.18 + 0.82 * meanUp, 0.15, 1)
        vby[k] = clamp(by / 3 + 0.5, 0, 1)
      }
    }
  }
  return { N, lo: p.lo, invX, invY, invZ, ao, va, vby }
}

function plantRecords(plants) {
  const result = make('SIPL', 16 + 256 * plants.length)
  uints(result, 8, [plants.length, 256])
  for (const [i, p] of plants.entries()) {
    const at = 16 + i * 256
    result.write(p.id, at, 64)
    result.write(p.id, at + 64, 48)
    uints(result, at + 112, [p.kind, 0])
    floats(result, at + 120, [p.height, p.lodScale, p.cull, p.texelScale, ...p.lo, ...p.hi, ...p.centre, p.radius, p.frame, p.frame])
    uints(result, at + 184, [SIDE, p.resolution, p.resolution, LEVELS, p.resolution])
    floats(result, at + 204, [...p.foliage, ...p.wood, 0.2, 0.29, 0.15, 0.08, 0.10, 0.035])
  }
  return result
}

function nearMesh(p) {
  const result = make('SINR', 136 + 24 * p.vcount + 4 * p.indices.length)
  uints(result, 8, [1, 1, 1, p.vcount, p.indices.length])
  floats(result, 28, [0.33, 1])
  uints(result, 40, [0, 1])
  floats(result, 48, [...p.centre, p.radius])
  uints(result, 64, [0, p.indices.length, 0])
  floats(result, 84, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1])
  for (let i = 0; i < p.vcount; i++) {
    const at = 136 + 24 * i
    floats(result, at, [p.px[i], p.py[i], p.pz[i]])
    // Never flag solid wood/rock/stump vertices as translucent green leaves.
    const material = (p.solid || p.bark[i] > 0) ? Math.round(p.bark[i] * 63) : (128 | (i & 63))
    const [ox, oz] = octahedral(p.nx[i], p.ny[i], p.nz[i])
    result[at + 12] = ox
    result[at + 13] = oz
    result[at + 14] = material
    result[at + 15] = 255
    floats(result, at + 16, p.uvs ? [p.uvs[i * 2], p.uvs[i * 2 + 1]] : [-1, -1])
  }
  uints(result, 136 + 24 * p.vcount, p.indices)
  return result
}

// Rasterise all 144 hemispherical views at 2x supersampling with barycentric normals, bark/leaf
// interpolation, voxel AO & sky visibility, then box-downsample to the target resolution so
// 3D normal averaging yields true per-texel normal spread (`|mean n|`).
function views(p, spray) {
  const grid = buildOcclusionGrid(p)
  const resolution = p.resolution * 2
  const size = SIDE * resolution
  const count = size * size
  const rgb = new Uint8Array(count * 3)
  const aoLeaf = new Uint8Array(count * 2) // [ao, leafShare]
  const visRB = new Uint8Array(count * 2)  // [va, vb.y / 3 + 0.5]
  const nrm = new Int8Array(count * 3)     // mean 3D normal * 127 (length = spread)
  const depthByte = new Uint8Array(count)
  const cov = new Uint8Array(count)
  const depth = new Float32Array(count).fill(-Infinity)

  const vcount = p.vcount
  const relX = new Float32Array(vcount)
  const relY = new Float32Array(vcount)
  const relZ = new Float32Array(vcount)
  const [cx0, cy0, cz0] = p.centre
  for (let i = 0; i < vcount; i++) {
    relX[i] = p.px[i] - cx0
    relY[i] = p.py[i] - cy0
    relZ[i] = p.pz[i] - cz0
  }
  const projX = new Float32Array(vcount)
  const projY = new Float32Array(vcount)
  const projZ = new Float32Array(vcount)

  const scale = resolution / (2 * p.frame)
  const invRad = 1 / p.radius
  const halfRes = resolution * 0.5
  const fr = p.foliage[0], fg = p.foliage[1], fb = p.foliage[2]
  const wr = p.wood[0], wg = p.wood[1], wb = p.wood[2]
  const uvs = p.uvs
  const sprayW = spray?.width ?? 0
  const sprayH = spray?.height ?? 0
  const sprayData = spray?.data
  const alphaCut = p.alphaCut
  const idx = p.indices
  const N = grid.N
  const [gLoX, gLoY, gLoZ] = grid.lo
  const gInvX = grid.invX, gInvY = grid.invY, gInvZ = grid.invZ
  const gAo = grid.ao, gVa = grid.va, gVby = grid.vby

  for (let fy = 0; fy < SIDE; fy++) {
    for (let fx = 0; fx < SIDE; fx++) {
      const ox = (fx + fy) / (SIDE - 1) - 1
      const oz = (fx - fy) / (SIDE - 1)
      const dir = unit([ox, 1 - Math.abs(ox) - Math.abs(oz), oz])
      const right = unit(cross(Math.abs(dir[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0], dir))
      const up = cross(dir, right)
      const rx = right[0], ry = right[1], rz = right[2]
      const ux = up[0], uy = up[1], uz = up[2]
      const dxv = dir[0], dyv = dir[1], dzv = dir[2]

      for (let i = 0; i < vcount; i++) {
        const vx = relX[i], vy = relY[i], vz = relZ[i]
        projX[i] = halfRes + (vx * rx + vy * ry + vz * rz) * scale
        projY[i] = halfRes + (vx * ux + vy * uy + vz * uz) * scale
        projZ[i] = (vx * dxv + vy * dyv + vz * dzv) * invRad
      }

      const baseRow = fy * resolution
      const baseCol = fx * resolution
      for (let i = 0; i < idx.length; i += 3) {
        const ia = idx[i], ib = idx[i + 1], ic = idx[i + 2]
        const ax = projX[ia], ay = projY[ia], az = projZ[ia]
        const bx = projX[ib], by = projY[ib], bz = projZ[ib]
        const cx = projX[ic], cy = projY[ic], cz = projZ[ic]
        const e1x = bx - ax, e1y = by - ay
        const e2x = cx - ax, e2y = cy - ay
        const area = e1x * e2y - e1y * e2x
        if (Math.abs(area) < 1e-8) continue
        const invArea = 1 / area
        const left = Math.max(0, Math.floor(Math.min(ax, bx, cx)))
        const rgt = Math.min(resolution - 1, Math.ceil(Math.max(ax, bx, cx)))
        const low = Math.max(0, Math.floor(Math.min(ay, by, cy)))
        const high = Math.min(resolution - 1, Math.ceil(Math.max(ay, by, cy)))

        const aUv = ia * 2, bUv = ib * 2, cUv = ic * 2
        const textured = Boolean(sprayData && uvs && uvs[aUv] >= 0)
        const ba = p.bark[ia], bb = p.bark[ib], bc = p.bark[ic]
        const nax = p.nx[ia], nay = p.ny[ia], naz = p.nz[ia]
        const nbx = p.nx[ib], nby = p.ny[ib], nbz = p.nz[ib]
        const ncx = p.nx[ic], ncy = p.ny[ic], ncz = p.nz[ic]
        const pax = p.px[ia], pay = p.py[ia], paz = p.pz[ia]
        const pbx = p.px[ib], pby = p.py[ib], pbz = p.pz[ib]
        const pcx = p.px[ic], pcy = p.py[ic], pcz = p.pz[ic]

        for (let j = low; j <= high; j++) {
          const pyOffset = j + 0.5 - ay
          const rowStart = (baseRow + j) * size + baseCol
          for (let k = left; k <= rgt; k++) {
            const pxOffset = k + 0.5 - ax
            const u = (pxOffset * e2y - pyOffset * e2x) * invArea
            const v = (e1x * pyOffset - e1y * pxOffset) * invArea
            if (u < 0 || v < 0 || u + v > 1) continue
            const h = az + u * (bz - az) + v * (cz - az)
            const texel = rowStart + k
            if (h <= depth[texel]) continue

            let lightGain = 1
            if (textured) {
              const tx = uvs[aUv] + u * (uvs[bUv] - uvs[aUv]) + v * (uvs[cUv] - uvs[aUv])
              const ty = uvs[aUv + 1] + u * (uvs[bUv + 1] - uvs[aUv + 1]) + v * (uvs[cUv + 1] - uvs[aUv + 1])
              const sx = clamp(Math.floor(tx * sprayW), 0, sprayW - 1)
              const sy = clamp(Math.floor(ty * sprayH), 0, sprayH - 1)
              const from = (sy * sprayW + sx) * 4
              const coverage = sprayData[from + 3] / 255
              if (coverage < alphaCut) continue
              lightGain = 0.66 + 0.5 * sprayData[from] / (255 * coverage)
            }

            depth[texel] = h
            const w0 = 1 - u - v
            const woody = w0 * ba + u * bb + v * bc
            const cr = (fr * (1 - woody) + wr * woody) * lightGain
            const cg = (fg * (1 - woody) + wg * woody) * lightGain
            const cb = (fb * (1 - woody) + wb * woody) * lightGain

            let ixn = w0 * nax + u * nbx + v * ncx
            let iyn = w0 * nay + u * nby + v * ncy
            let izn = w0 * naz + u * nbz + v * ncz
            const nLen = Math.hypot(ixn, iyn, izn) || 1
            ixn /= nLen
            iyn /= nLen
            izn /= nLen
            // Double-sided foliage normals orient toward the view ray (matching desktop bake.rgen).
            if (!p.solid && woody < 0.5 && (ixn * dxv + iyn * dyv + izn * dzv) < 0) {
              ixn = -ixn
              iyn = -iyn
              izn = -izn
            }

            const wx = w0 * pax + u * pbx + v * pcx
            const wy = w0 * pay + u * pby + v * pcy
            const wz = w0 * paz + u * pbz + v * pcz
            const gix = clamp(Math.floor((wx - gLoX) * gInvX + 0.5), 0, N - 1)
            const giy = clamp(Math.floor((wy - gLoY) * gInvY + 0.5), 0, N - 1)
            const giz = clamp(Math.floor((wz - gLoZ) * gInvZ + 0.5), 0, N - 1)
            const gk = (giz * N + giy) * N + gix

            const t3 = texel * 3
            rgb[t3] = byte(Math.sqrt(Math.max(0, cr)))
            rgb[t3 + 1] = byte(Math.sqrt(Math.max(0, cg)))
            rgb[t3 + 2] = byte(Math.sqrt(Math.max(0, cb)))

            const t2 = texel * 2
            aoLeaf[t2] = byte(gAo[gk])
            aoLeaf[t2 + 1] = p.solid ? 0 : byte(1 - woody)
            visRB[t2] = byte(gVa[gk])
            visRB[t2 + 1] = byte(gVby[gk])

            nrm[t3] = Math.round(clamp(ixn, -1, 1) * 127)
            nrm[t3 + 1] = Math.round(clamp(iyn, -1, 1) * 127)
            nrm[t3 + 2] = Math.round(clamp(izn, -1, 1) * 127)
            depthByte[texel] = byte((h + 1) * 0.5)
            cov[texel] = 255
          }
        }
      }
    }
  }
  return downsample({ size, rgb, aoLeaf, visRB, nrm, depthByte, cov })
}

function downsample(src) {
  const { size, rgb, aoLeaf, visRB, nrm, depthByte, cov } = src
  const side = size / 2
  const count = side * side
  const oRgb = new Uint8Array(count * 3)
  const oAoLeaf = new Uint8Array(count * 2)
  const oVisRB = new Uint8Array(count * 2)
  const oNrm = new Int8Array(count * 3)
  const oDepth = new Uint8Array(count)
  const oCov = new Uint8Array(count)

  for (let y = 0; y < side; y++) {
    const rowA = 2 * y * size
    const rowB = rowA + size
    const outRow = y * side
    for (let x = 0; x < side; x++) {
      const i0 = rowA + 2 * x
      const i1 = i0 + 1
      const i2 = rowB + 2 * x
      const i3 = i2 + 1
      const c0 = cov[i0], c1 = cov[i1], c2 = cov[i2], c3 = cov[i3]
      const w = c0 + c1 + c2 + c3
      if (!w) continue
      const out = outRow + x
      const invW = 1 / w
      const o3 = out * 3
      const a0 = i0 * 3, a1 = i1 * 3, a2 = i2 * 3, a3 = i3 * 3
      // Image 0 stores sqrt(linear albedo). Average reflected energy,
      // weighting by occupied area, then return to the atlas encoding.
      // This also applies to the first reduction from the supersampled bake.
      for (let channel = 0; channel < 3; channel++) {
        const energy = rgb[a0 + channel] ** 2 * c0 + rgb[a1 + channel] ** 2 * c1
          + rgb[a2 + channel] ** 2 * c2 + rgb[a3 + channel] ** 2 * c3
        oRgb[o3 + channel] = Math.round(Math.sqrt(energy * invW))
      }
      // Average 3D normal vectors directly so |mean n| preserves true normal spread across mips.
      oNrm[o3] = Math.round((nrm[a0] * c0 + nrm[a1] * c1 + nrm[a2] * c2 + nrm[a3] * c3) * invW)
      oNrm[o3 + 1] = Math.round((nrm[a0 + 1] * c0 + nrm[a1 + 1] * c1 + nrm[a2 + 1] * c2 + nrm[a3 + 1] * c3) * invW)
      oNrm[o3 + 2] = Math.round((nrm[a0 + 2] * c0 + nrm[a1 + 2] * c1 + nrm[a2 + 2] * c2 + nrm[a3 + 2] * c3) * invW)

      const o2 = out * 2
      const b0 = i0 * 2, b1 = i1 * 2, b2 = i2 * 2, b3 = i3 * 2
      oAoLeaf[o2] = Math.round((aoLeaf[b0] * c0 + aoLeaf[b1] * c1 + aoLeaf[b2] * c2 + aoLeaf[b3] * c3) * invW)
      oAoLeaf[o2 + 1] = Math.round((aoLeaf[b0 + 1] * c0 + aoLeaf[b1 + 1] * c1 + aoLeaf[b2 + 1] * c2 + aoLeaf[b3 + 1] * c3) * invW)
      oVisRB[o2] = Math.round((visRB[b0] * c0 + visRB[b1] * c1 + visRB[b2] * c2 + visRB[b3] * c3) * invW)
      oVisRB[o2 + 1] = Math.round((visRB[b0 + 1] * c0 + visRB[b1 + 1] * c1 + visRB[b2 + 1] * c2 + visRB[b3 + 1] * c3) * invW)

      oDepth[out] = Math.round((depthByte[i0] * c0 + depthByte[i1] * c1 + depthByte[i2] * c2 + depthByte[i3] * c3) * invW)
      oCov[out] = Math.round(w * 0.25)
    }
  }
  return { size: side, rgb: oRgb, aoLeaf: oAoLeaf, visRB: oVisRB, nrm: oNrm, depthByte: oDepth, cov: oCov }
}

function bc4(out, offset, values) {
  let low = 255, high = 0
  for (let i = 0; i < 16; i++) {
    const v = values[i]
    if (v < low) low = v
    if (v > high) high = v
  }
  out[offset] = high
  out[offset + 1] = low
  if (high === low) return
  const p0 = high, p1 = low
  const p2 = (6 * high + low) / 7
  const p3 = (5 * high + 2 * low) / 7
  const p4 = (4 * high + 3 * low) / 7
  const p5 = (3 * high + 4 * low) / 7
  const p6 = (2 * high + 5 * low) / 7
  const p7 = (high + 6 * low) / 7
  const palette = [p0, p1, p2, p3, p4, p5, p6, p7]
  let word = 0
  for (let i = 0; i < 16; i++) {
    const v = values[i]
    let nearest = 0
    let best = Math.abs(v - p0)
    for (let k = 1; k < 8; k++) {
      const d = Math.abs(v - palette[k])
      if (d < best) { best = d; nearest = k }
    }
    word |= nearest << ((i & 7) * 3)
    if (i === 7 || i === 15) {
      out.writeUIntLE(word, offset + (i === 7 ? 2 : 5), 3)
      word = 0
    }
  }
}

const rgb565 = (r, g, b) => (Math.round(r * 31 / 255) << 11) | (Math.round(g * 63 / 255) << 5) | Math.round(b * 31 / 255)
const from565 = (value) => [(value >> 11) * 255 / 31, ((value >> 5) & 63) * 255 / 63, (value & 31) * 255 / 31]

// General BC1 encoder over 16 [r, g, b] entries and an occupancy mask; chooses endpoints along
// the channel with widest spread so both albedo and multi-channel visibility blocks stay accurate.
function bc1Block(out, offset, blockRgb, occupiedMask) {
  let first = -1
  let minR = 255, maxR = 0, minG = 255, maxG = 0, minB = 255, maxB = 0
  for (let i = 0; i < 16; i++) {
    if (!occupiedMask[i]) continue
    if (first < 0) first = i
    const r = blockRgb[i * 3], g = blockRgb[i * 3 + 1], b = blockRgb[i * 3 + 2]
    if (r < minR) minR = r; if (r > maxR) maxR = r
    if (g < minG) minG = g; if (g > maxG) maxG = g
    if (b < minB) minB = b; if (b > maxB) maxB = b
  }
  if (first < 0) return
  const spanR = maxR - minR, spanG = maxG - minG, spanB = maxB - minB
  const axis = spanG >= spanR && spanG >= spanB ? 1 : (spanR >= spanB ? 0 : 2)
  let loIdx = first, hiIdx = first
  let loScore = Infinity, hiScore = -Infinity
  for (let i = 0; i < 16; i++) {
    if (!occupiedMask[i]) continue
    const s = blockRgb[i * 3 + axis] * 2 + (blockRgb[i * 3] + blockRgb[i * 3 + 1] + blockRgb[i * 3 + 2]) * 0.25
    if (s < loScore) { loScore = s; loIdx = i }
    if (s > hiScore) { hiScore = s; hiIdx = i }
  }
  let hi = rgb565(blockRgb[hiIdx * 3], blockRgb[hiIdx * 3 + 1], blockRgb[hiIdx * 3 + 2])
  let lo = rgb565(blockRgb[loIdx * 3], blockRgb[loIdx * 3 + 1], blockRgb[loIdx * 3 + 2])
  if (hi < lo) { const t = hi; hi = lo; lo = t }
  out.writeUInt16LE(hi, offset)
  out.writeUInt16LE(lo, offset + 2)
  if (hi === lo) return
  const a = from565(hi), b = from565(lo)
  const colours = [
    a,
    b,
    [(2 * a[0] + b[0]) / 3, (2 * a[1] + b[1]) / 3, (2 * a[2] + b[2]) / 3],
    [(2 * b[0] + a[0]) / 3, (2 * b[1] + a[1]) / 3, (2 * b[2] + a[2]) / 3],
  ]
  let word = 0
  for (let i = 0; i < 16; i++) {
    // Fill unused texels from an occupied endpoint so filtering does not add dark rims.
    const r = occupiedMask[i] ? blockRgb[i * 3] : a[0]
    const g = occupiedMask[i] ? blockRgb[i * 3 + 1] : a[1]
    const bl = occupiedMask[i] ? blockRgb[i * 3 + 2] : a[2]
    let nearest = 0
    let best = Infinity
    for (let k = 0; k < 4; k++) {
      const dr = colours[k][0] - r, dg = colours[k][1] - g, db = colours[k][2] - bl
      const d = dr * dr + dg * dg + db * db
      if (d < best) { best = d; nearest = k }
    }
    word |= nearest << (2 * i)
  }
  out.writeUInt32LE(word >>> 0, offset + 4)
}

function blocks(image, level) {
  const { size, rgb, aoLeaf, visRB, nrm, depthByte, cov } = level
  // All levels are multiples of one four-texel block, so BC bytes equal pixel count.
  const result = Buffer.alloc(size * size)
  let offset = 0
  const idx = new Int32Array(16)
  const occ = new Uint8Array(16)
  const valsA = new Uint8Array(16)
  const valsB = new Uint8Array(16)
  const blockRgb = new Uint8Array(48)

  for (let y = 0; y < size; y += 4) {
    for (let x = 0; x < size; x += 4) {
      let firstOcc = -1
      for (let i = 0; i < 16; i++) {
        const ti = (y + (i >> 2)) * size + x + (i & 3)
        idx[i] = ti
        const has = cov[ti] > 0 ? 1 : 0
        occ[i] = has
        if (has && firstOcc < 0) firstOcc = i
      }
      if (image === 0) {
        // Image 0 (BC3): RGB = sqrt(albedo), A = voxel AO
        const fillAo = firstOcc >= 0 ? aoLeaf[idx[firstOcc] * 2] : 220
        for (let i = 0; i < 16; i++) {
          const ti = idx[i]
          valsA[i] = occ[i] ? aoLeaf[ti * 2] : fillAo
          blockRgb[i * 3] = rgb[ti * 3]
          blockRgb[i * 3 + 1] = rgb[ti * 3 + 1]
          blockRgb[i * 3 + 2] = rgb[ti * 3 + 2]
        }
        bc4(result, offset, valsA)
        bc1Block(result, offset + 8, blockRgb, occ)
      } else if (image === 1) {
        // Image 1 (BC5): RG = octahedral encoded mean normal
        let fillU = 128, fillV = 128
        if (firstOcc >= 0) {
          const ti = idx[firstOcc] * 3
          const [u, v] = octahedral(nrm[ti], nrm[ti + 1], nrm[ti + 2])
          fillU = u
          fillV = v
        }
        for (let i = 0; i < 16; i++) {
          if (occ[i]) {
            const ti = idx[i] * 3
            const [u, v] = octahedral(nrm[ti], nrm[ti + 1], nrm[ti + 2])
            valsA[i] = u
            valsB[i] = v
          } else {
            valsA[i] = fillU
            valsB[i] = fillV
          }
        }
        bc4(result, offset, valsA)
        bc4(result, offset + 8, valsB)
      } else if (image === 2) {
        // Image 2 (BC5): R = depth, G = coverage
        const fillDepth = firstOcc >= 0 ? depthByte[idx[firstOcc]] : 128
        for (let i = 0; i < 16; i++) {
          const ti = idx[i]
          valsA[i] = occ[i] ? depthByte[ti] : fillDepth
          valsB[i] = cov[ti]
        }
        bc4(result, offset, valsA)
        bc4(result, offset + 8, valsB)
      } else {
        // Image 3 (BC3, half resolution):
        //   R = upper-hemisphere sky visibility `va`
        //   G = normal spread `|mean n|` (clamped to [0.25, 1.0])
        //   B = vertical visibility slope `b.y / 3 + 0.5`
        //   A = per-texel leaf share `1 - bark` (desktop 69ceae4 / 4033e56)
        if (firstOcc < 0) {
          result[offset] = 0
          result.writeUInt16LE((26 << 11) | (49 << 5) | 16, offset + 8)
        } else {
          const fillLeaf = aoLeaf[idx[firstOcc] * 2 + 1]
          for (let i = 0; i < 16; i++) {
            const ti = idx[i]
            valsA[i] = occ[i] ? aoLeaf[ti * 2 + 1] : fillLeaf
            if (occ[i]) {
              const spread = clamp(Math.hypot(nrm[ti * 3], nrm[ti * 3 + 1], nrm[ti * 3 + 2]) / 127, 0.25, 1)
              blockRgb[i * 3] = visRB[ti * 2]
              blockRgb[i * 3 + 1] = byte(spread)
              blockRgb[i * 3 + 2] = visRB[ti * 2 + 1]
            } else {
              blockRgb[i * 3] = 220
              blockRgb[i * 3 + 1] = 200
              blockRgb[i * 3 + 2] = 128
            }
          }
          bc4(result, offset, valsA)
          bc1Block(result, offset + 8, blockRgb, occ)
        }
      }
      offset += 16
    }
  }
  return result
}

function atlas(p, spray) {
  const records = []
  let level = views(p, spray)
  for (let i = 0; i < LEVELS; i++) {
    for (let image = 0; image < 3; image++) records.push({ image, level: i, size: level.size, bytes: blocks(image, level) })
    if (i > 0) records.push({ image: 3, level: i - 1, size: level.size, bytes: blocks(3, level) })
    if (i + 1 < LEVELS) level = downsample(level)
  }
  const header = make('SIAT', 32 + records.length * 32)
  uints(header, 8, [SIDE, p.resolution, p.resolution, LEVELS, records.length])
  let at = header.length
  for (const [i, part] of records.entries()) {
    const o = 32 + i * 32
    uints(header, o, [part.image, part.level, part.size, part.size])
    header.writeBigUInt64LE(BigInt(at), o + 16)
    header.writeBigUInt64LE(BigInt(part.bytes.length), o + 24)
    at += part.bytes.length
  }
  return Buffer.concat([header, ...records.map(({ bytes }) => bytes)])
}

export async function bakePack({ models, spray }, directory, version) {
  if (models.length < 1 || models.length > MAX_MODELS || new Set(models.map(({ id }) => id)).size !== models.length) {
    throw new Error(`The tree pack must have 1–${MAX_MODELS} unique models.`)
  }
  await mkdir(directory, { recursive: true })
  const plants = models.map(shape)
  const files = {}, contents = {}
  // Squeezed as far as Brotli goes (about 7% smaller than its middle setting, and no slower to open), several at a
  // time: a file takes seconds. `contents` is listed in the files' own order, whichever finished first.
  const packing = []
  const put = (name, bytes) => {
    files[name] = bytes.length
    contents[name] = ''
    packing.push(squeeze(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: constants.BROTLI_MAX_QUALITY,
      [constants.BROTLI_PARAM_SIZE_HINT]: bytes.length } }).then((packed) => {
      contents[name] = contentName(packed)
      return writeFile(join(directory, name + '.br'), packed)
    }))
  }
  put('plants.bin', plantRecords(plants))
  if (spray) {
    const bytes = make('SISP', 16 + spray.data.length)
    uints(bytes, 8, [spray.width, spray.height])
    bytes.set(spray.data, 16)
    put('spray.bin', bytes)
  }
  for (const [i, p] of plants.entries()) {
    const n = String(i).padStart(2, '0')
    put('atlas_' + n + '.bin', atlas(p, spray))
    put('near_' + n + '.bin', nearMesh(p))
  }
  await Promise.all(packing)
  await writeFile(join(directory, 'manifest.json'), JSON.stringify({
    version,
    variants: plants.map(({ id, kind, height, width, cull, lodScale }) => ({ id, kind, height, width, cull, lodScale })),
    files,
    contents,
  }) + '\n')
}

// The model's prepared shape and its 144 views, for trials that measure a candidate model's
// coverage against PGMaps' own (docs/forestry-visual-tools-trial/smartimposter-ez-tree-pine.md
// in PGMaps). The bake above is the only path to a published view.
export { shape, views, downsample }
