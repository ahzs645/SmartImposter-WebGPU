// Build the 144 hemispherical views that SmartImposter's mesh handoff, ray march and far
// rasteriser share. Inputs are normalized, z-up PGMaps meshes and sRGB foliage/bark palettes.
import { brotliCompressSync, constants } from 'node:zlib'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

const SIDE = 12
const RESOLUTION = 64
const LEVELS = 3
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (a) => {
  const length = Math.hypot(...a)
  return length > 0 ? a.map((x) => x / length) : [0, 1, 0]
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

function octahedral(normal) {
  const [x, y, z] = normal
  const den = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1
  let u = x / den, v = z / den
  if (y < 0) [u, v] = [(1 - Math.abs(v)) * (Math.sign(u) || 1), (1 - Math.abs(u)) * (Math.sign(v) || 1)]
  return [byte((u + 1) / 2), byte((v + 1) / 2)]
}

function shape(model) {
  const { id, positions, normals, bark, indices, uvs } = model
  if (!/^\w+$/.test(id) || positions.length !== normals.length || positions.length !== bark.length * 3) {
    throw new Error('Invalid generated mesh for ' + id)
  }
  const height = 16
  const width = 6
  const points = [], directions = []
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i += 3) {
    const point = [positions[i] * width, positions[i + 2] * height, -positions[i + 1] * width]
    points.push(point)
    directions.push(unit([normals[i] / width, normals[i + 2] / height, -normals[i + 1] / width]))
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], point[a])
      hi[a] = Math.max(hi[a], point[a])
    }
  }
  const centre = lo.map((v, i) => (v + hi[i]) * 0.5)
  const radius = Math.hypot(...hi.map((v, i) => v - centre[i]))
  return {
    id, bark, indices, uvs, height, width, points, directions, lo, hi, centre, radius,
    frame: radius * 1.014,
    foliage: model.palette.foliage.map(linear),
    wood: model.palette.bark.map(linear),
    solid: model.solid === true,
  }
}

function plantRecords(plants) {
  const result = make('SIPL', 16 + 256 * plants.length)
  uints(result, 8, [plants.length, 256])
  for (const [i, p] of plants.entries()) {
    const at = 16 + i * 256
    result.write(p.id, at, 64)
    result.write(p.id, at + 64, 48)
    uints(result, at + 112, [p.solid ? 4 : 0, 0])
    floats(result, at + 120, [p.height, 1, 0, 1, ...p.lo, ...p.hi, ...p.centre, p.radius, p.frame, p.frame])
    uints(result, at + 184, [SIDE, RESOLUTION, RESOLUTION, LEVELS, RESOLUTION])
    floats(result, at + 204, [...p.foliage, ...p.wood, 0.2, 0.29, 0.15, 0.08, 0.10, 0.035])
  }
  return result
}

function nearMesh(p) {
  const result = make('SINR', 136 + 24 * p.points.length + 4 * p.indices.length)
  uints(result, 8, [1, 1, 1, p.points.length, p.indices.length])
  floats(result, 28, [0.33, 1])
  uints(result, 40, [0, 1])
  floats(result, 48, [...p.centre, p.radius])
  uints(result, 64, [0, p.indices.length, 0])
  floats(result, 84, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1])
  for (const [i, point] of p.points.entries()) {
    const at = 136 + 24 * i
    floats(result, at, point)
    const material = p.bark[i] ? Math.round(p.bark[i] * 63) : 128 | (i & 63)
    result.set([...octahedral(p.directions[i]), material, 255], at + 12)
    floats(result, at + 16, p.uvs ? p.uvs.slice(i * 2, i * 2 + 2) : [-1, -1])
  }
  uints(result, 136 + 24 * p.points.length, p.indices)
  return result
}

// [sRGB-like sqrt(albedo), ambient occlusion, oct normal, signed depth, coverage].
const PIXEL = 8
function views(p, spray) {
  const resolution = p.uvs ? RESOLUTION * 2 : RESOLUTION
  const size = SIDE * resolution
  const channel = new Uint8Array(size ** 2 * PIXEL)
  const depth = new Float32Array(size ** 2).fill(-Infinity)
  const encodeTone = (rgb, light) => rgb.map((v) => byte(Math.sqrt(v * light)))
  const paintColours = Array.from({ length: 64 }, (_, index) => {
    const woody = index / 63
    return p.foliage.map((value, k) => value * (1 - woody) + p.wood[k] * woody)
  })
  const normal = p.directions.map(octahedral)
  const points = p.points.map((v) => v.map((n, i) => n - p.centre[i]))
  const scale = resolution / (2 * p.frame)
  for (let fy = 0; fy < SIDE; fy++) for (let fx = 0; fx < SIDE; fx++) {
    const x = (fx + fy) / (SIDE - 1) - 1
    const z = (fx - fy) / (SIDE - 1)
    const dir = unit([x, 1 - Math.abs(x) - Math.abs(z), z])
    const right = unit(cross(Math.abs(dir[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0], dir))
    const up = cross(dir, right)
    const projected = points.map((v) => [resolution / 2 + dot(v, right) * scale, resolution / 2 + dot(v, up) * scale, dot(v, dir) / p.radius])
    for (let i = 0; i < p.indices.length; i += 3) {
      const a = projected[p.indices[i]], b = projected[p.indices[i + 1]], c = projected[p.indices[i + 2]]
      const ax = b[0] - a[0], ay = b[1] - a[1], bx = c[0] - a[0], by = c[1] - a[1]
      const area = ax * by - ay * bx
      if (Math.abs(area) < 1e-8) continue
      const left = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]))), right = Math.min(resolution - 1, Math.ceil(Math.max(a[0], b[0], c[0])))
      const low = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]))), high = Math.min(resolution - 1, Math.ceil(Math.max(a[1], b[1], c[1])))
      const vertex = p.indices[i]
      const colour = paintColours[Math.round(p.bark[vertex] * 63)]
      const paint = encodeTone(colour, 1)
      const aUv = vertex * 2, bUv = p.indices[i + 1] * 2, cUv = p.indices[i + 2] * 2
      const textured = spray && p.uvs?.[aUv] >= 0
      const [nx, nz] = normal[vertex]
      for (let j = low; j <= high; j++) for (let k = left; k <= right; k++) {
        const dx = k + 0.5 - a[0], dy = j + 0.5 - a[1]
        const u = (dx * by - dy * bx) / area, v = (ax * dy - ay * dx) / area
        if (u < 0 || v < 0 || u + v > 1) continue
        const h = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        const texel = (fy * resolution + j) * size + fx * resolution + k
        if (h <= depth[texel]) continue
        let shaded = paint
        if (textured) {
          const tx = p.uvs[aUv] + u * (p.uvs[bUv] - p.uvs[aUv]) + v * (p.uvs[cUv] - p.uvs[aUv])
          const ty = p.uvs[aUv + 1] + u * (p.uvs[bUv + 1] - p.uvs[aUv + 1]) + v * (p.uvs[cUv + 1] - p.uvs[aUv + 1])
          const from = (Math.floor(ty * spray.height) * spray.width + Math.floor(tx * spray.width)) * 4
          const coverage = spray.data[from + 3] / 255
          if (coverage < 0.45) continue
          shaded = encodeTone(colour, 0.66 + 0.5 * spray.data[from] / (255 * coverage))
        }
        depth[texel] = h
        const at = texel * PIXEL
        channel[at] = shaded[0]
        channel[at + 1] = shaded[1]
        channel[at + 2] = shaded[2]
        channel[at + 3] = 245
        channel[at + 4] = nx
        channel[at + 5] = nz
        channel[at + 6] = byte((h + 1) * 0.5)
        channel[at + 7] = 255
      }
    }
  }
  return resolution === RESOLUTION ? { size, channel } : downsample({ size, channel })
}

function downsample({ size, channel }) {
  const side = size / 2
  const result = new Uint8Array(side ** 2 * PIXEL)
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
    const a = (2 * y * size + 2 * x) * PIXEL
    const b = a + PIXEL, c = a + size * PIXEL, d = c + PIXEL
    const ca = channel[a + 7], cb = channel[b + 7], cc = channel[c + 7], cd = channel[d + 7]
    const coverage = ca + cb + cc + cd
    if (!coverage) continue
    const at = (y * side + x) * PIXEL
    for (let k = 0; k < 7; k++) {
      result[at + k] = Math.round((channel[a + k] * ca + channel[b + k] * cb + channel[c + k] * cc + channel[d + k] * cd) / coverage)
    }
    result[at + 7] = Math.round(coverage / 4)
  }
  return { size: side, channel: result }
}

function bc4(out, offset, values) {
  const low = Math.min(...values), high = Math.max(...values)
  out[offset] = high
  out[offset + 1] = low
  if (high === low) return
  const palette = [high, low, ...Array.from({ length: 6 }, (_, i) => ((6 - i) * high + (i + 1) * low) / 7)]
  let word = 0
  for (let i = 0; i < 16; i++) {
    let nearest = 0
    for (let k = 1; k < palette.length; k++) {
      if (Math.abs(values[i] - palette[k]) < Math.abs(values[i] - palette[nearest])) nearest = k
    }
    word |= nearest << ((i % 8) * 3)
    if (i === 7 || i === 15) {
      out.writeUIntLE(word, offset + (i === 7 ? 2 : 5), 3)
      word = 0
    }
  }
}

const rgb565 = ([r, g, b]) => (Math.round(r * 31 / 255) << 11) | (Math.round(g * 63 / 255) << 5) | Math.round(b * 31 / 255)
const from565 = (value) => [(value >> 11) * 255 / 31, ((value >> 5) & 63) * 255 / 63, (value & 31) * 255 / 31]
function bc1(out, offset, channel, indices) {
  const pixelColour = (i) => [channel[i], channel[i + 1], channel[i + 2]]
  const usable = indices.filter((i) => channel[i + 7])
  if (!usable.length) return
  const score = (i) => channel[i + 1] * 1.4 - channel[i]
  const ends = usable.reduce(([a, b], p) => [score(p) < score(a) ? p : a, score(p) > score(b) ? p : b], [usable[0], usable[0]])
  const [hi, lo] = ends.map((i) => rgb565(pixelColour(i))).sort((a, b) => b - a)
  out.writeUInt16LE(hi, offset)
  out.writeUInt16LE(lo, offset + 2)
  if (hi === lo) return
  const a = from565(hi), b = from565(lo)
  const colours = [a, b, a.map((v, k) => (2 * v + b[k]) / 3), b.map((v, k) => (2 * v + a[k]) / 3)]
  let word = 0
  for (let i = 0; i < indices.length; i++) {
    // Fill unused colour from an occupied endpoint so filtering does not add black rims.
    const value = channel[indices[i] + 7] ? pixelColour(indices[i]) : a
    const distance = (c) => (c[0] - value[0]) ** 2 + (c[1] - value[1]) ** 2 + (c[2] - value[2]) ** 2
    let nearest = 0
    for (let k = 1; k < colours.length; k++) if (distance(colours[k]) < distance(colours[nearest])) nearest = k
    word |= nearest << (2 * i)
  }
  out.writeUInt32LE(word >>> 0, offset + 4)
}

function blocks(image, { size, channel }) {
  // All levels are multiples of one four-texel block, so BC bytes equal pixel count.
  const result = Buffer.alloc(size ** 2)
  let offset = 0
  const indices = new Array(16)
  const take = (k, fill = 0) => indices.map((i) => channel[i + 7] ? channel[i + k] : fill)
  for (let y = 0; y < size; y += 4) for (let x = 0; x < size; x += 4) {
    for (let i = 0; i < 16; i++) indices[i] = ((y + (i >> 2)) * size + x + (i % 4)) * PIXEL
    if (image === 0) {
      bc4(result, offset, take(3, 245))
      bc1(result, offset + 8, channel, indices)
    } else if (image === 3) {
      result[offset] = 255
      // Neutral sky visibility and a slightly diffuse average foliage normal.
      result.writeUInt16LE((29 << 11) | (49 << 5) | 16, offset + 8)
    } else if (image === 1) {
      bc4(result, offset, take(4, 128))
      bc4(result, offset + 8, take(5, 128))
    } else {
      const occupied = indices.find((index) => channel[index + 7])
      bc4(result, offset, take(6, occupied === undefined ? 128 : channel[occupied + 6]))
      bc4(result, offset + 8, indices.map((i) => channel[i + 7]))
    }
    offset += 16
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
  uints(header, 8, [SIDE, RESOLUTION, RESOLUTION, LEVELS, records.length])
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
  if (models.length < 1 || models.length > 16 || new Set(models.map(({ id }) => id)).size !== models.length) {
    throw new Error('The tree pack must have 1–16 unique models.')
  }
  await mkdir(directory, { recursive: true })
  const plants = models.map(shape)
  const files = {}
  const put = async (name, bytes) => {
    const packed = brotliCompressSync(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } })
    files[name] = bytes.length
    await writeFile(join(directory, name + '.br'), packed)
  }
  await put('plants.bin', plantRecords(plants))
  if (spray) {
    const bytes = make('SISP', 16 + spray.data.length)
    uints(bytes, 8, [spray.width, spray.height])
    bytes.set(spray.data, 16)
    await put('spray.bin', bytes)
  }
  for (const [i, p] of plants.entries()) {
    const n = String(i).padStart(2, '0')
    await put('atlas_' + n + '.bin', atlas(p, spray))
    await put('near_' + n + '.bin', nearMesh(p))
  }
  await writeFile(join(directory, 'manifest.json'), JSON.stringify({
    version,
    variants: plants.map(({ id, height, width }) => ({ id, height, width })),
    files,
  }) + '\n')
}
