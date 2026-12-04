// Scene v1 is in local east/north/absolute elevation. SmartImposter is east/up/south.
// Compile the renderer's binary inputs without retaining duplicate arrays or changing the source scene.
const FIELDS = ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone']
const MAX_COARSE_GRID = 240
const CORRIDOR_METRES = 480
const MAX_CORRIDOR_CELLS = 96_000
const MAX_STEMS = 500_000
const WATER_BANK_METRES = 0.5
const WATER_INTERIOR_METRES = 64
const WATER_INTERIOR_ADJUST_METRES = 4
const METRES_PER_DEGREE = 111_320

function numbers(value) {
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return value
  if (value?.$packed && ArrayBuffer.isView(value.data)) {
    const { data, nullValue, divisor = 1 } = value
    return Float64Array.from(data, (entry) => entry === nullValue ? NaN : entry / divisor)
  }
  return []
}
const finite = (value) => typeof value === 'number' && Number.isFinite(value)
const hash = (x, y, salt) => {
  const h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ salt
  const n = Math.imul(h ^ (h >>> 16), 0x85ebca6b)
  return (n ^ (n >>> 13)) >>> 0
}
const random = (x, y, salt) => hash(x, y, salt) / 4294967296
const lerp = (a, b, f) => a + (b - a) * f
const clamp = (n, min, max) => Math.min(max, Math.max(min, n))
const block = (magic, size, version = 1) => {
  const bytes = new Uint8Array(size)
  bytes.set(new TextEncoder().encode(magic))
  const view = new DataView(bytes.buffer)
  view.setUint32(4, version, true)
  return { bytes, view }
}

function readGrid(grid) {
  const { columns, rows, west, south, spacing } = grid
  const heights = numbers(grid.heights)
  if (!(columns >= 2 && rows >= 2 && finite(west) && finite(south) && spacing > 0 && heights.length === columns * rows)) {
    throw new Error('The renderer received an invalid terrain grid.')
  }
  const closure = numbers(grid.canopy)
  const cover = numbers(grid.cover)
  const cells = numbers(grid.stand?.cells)
  const records = grid.stand?.records ?? []
  const year = numbers(grid.burntYear)
  const east = west + spacing * (columns - 1)
  const north = south + spacing * (rows - 1)
  return { columns, rows, west, south, east, north, spacing, heights, closure, cover, cells, records, year }
}

function sample(grid, east, north, buffer = grid.heights) {
  const x = (east - grid.west) / grid.spacing, y = (north - grid.south) / grid.spacing
  if (x < -1e-6 || y < -1e-6 || x > grid.columns - 1 + 1e-6 || y > grid.rows - 1 + 1e-6) return NaN
  const col = clamp(Math.floor(x), 0, grid.columns - 2), row = clamp(Math.floor(y), 0, grid.rows - 2)
  const across = clamp(x - col, 0, 1), along = clamp(y - row, 0, 1)
  const o = row * grid.columns + col, r = grid.columns
  const top = buffer[o], right = buffer[o + 1], bottom = buffer[o + r], corner = buffer[o + r + 1]
  if ([top, right, bottom, corner].every(finite)) {
    return lerp(lerp(top, right, across), lerp(bottom, corner, across), along)
  }
  const nearest = buffer[(row + Number(along >= 0.5)) * r + col + Number(across >= 0.5)]
  return finite(nearest) ? nearest : NaN
}

function indexAt(grid, east, north) {
  const x = Math.round((east - grid.west) / grid.spacing), y = Math.round((north - grid.south) / grid.spacing)
  return x >= 0 && y >= 0 && x < grid.columns && y < grid.rows ? y * grid.columns + x : -1
}

function lowerBound(values, value) {
  let lo = 0, hi = values.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (values[mid] < value) lo = mid + 1
    else hi = mid
  }
  return lo
}

// Rasterise polygon rings together. Sorting crossing pairs keeps holes and avoids a
// per-pixel polygon test. Both coordinates follow the renderer, with south increasing.
function paint(axes, polygons, write) {
  for (const polygon of polygons) {
    const edges = []
    let from = Infinity, to = -Infinity
    for (const ring of polygon.rings ?? []) {
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [ax, ay] = ring[j], [bx, by] = ring[i]
        if (ay === by) continue
        const low = -Math.max(ay, by), high = -Math.min(ay, by)
        from = Math.min(from, low)
        to = Math.max(to, high)
        edges.push({ low, high, ax, ay, bx, by })
      }
    }
    if (!edges.length) continue
    const first = lowerBound(axes, from), last = lowerBound(axes, to)
    for (let j = first; j < last; j++) {
      const north = -axes[j], crossings = []
      for (const edge of edges) {
        if (axes[j] < edge.low || axes[j] >= edge.high) continue
        crossings.push(edge.ax + (edge.bx - edge.ax) * (north - edge.ay) / (edge.by - edge.ay))
      }
      crossings.sort((a, b) => a - b)
      for (let k = 0; k + 1 < crossings.length; k += 2) {
        const left = lowerBound(axes, crossings[k]), right = lowerBound(axes, crossings[k + 1])
        for (let i = left; i < right; i++) write(j * axes.length + i, polygon)
      }
    }
  }
}

function terrainAxes(grids) {
  const axes = [0]
  let half = 0
  for (const grid of grids) {
    const extent = Math.max(-grid.west, grid.east, -grid.south, grid.north)
    for (let x = half + grid.spacing; x < extent - 0.01; x += grid.spacing) axes.push(x)
    if (extent > half) {
      axes.push(extent)
      half = extent
    }
  }
  return Float32Array.from([...axes.slice(1).reverse().map((x) => -x), ...axes])
}

function terrainOf(scene, grids) {
  const axes = terrainAxes(grids)
  const size = axes.length, count = size ** 2, half = axes[size - 1]
  if (size < 3 || size > 2049 || half > 60010) throw new Error('The scene terrain exceeds the renderer’s grid limit.')
  const { bytes, view } = block('SITR', 32 + size * 4 + count * 9)
  view.setUint32(8, size, true)
  view.setFloat32(12, half, true)
  view.setFloat32(16, Math.max(-grids[0].west, grids[0].east), true)
  const heights = new Float32Array(bytes.buffer, 32 + size * 4, count)
  const water = new Float32Array(bytes.buffer, heights.byteOffset + count * 4, count)
  const banks = new Uint8Array(bytes.buffer, water.byteOffset + count * 4, count)
  const sourceHeight = (east, north) => {
    for (const grid of grids) {
      const h = sample(grid, east, north)
      if (finite(h)) return h
    }
    return NaN
  }
  for (let i = 0; i < size; i++) view.setFloat32(32 + i * 4, axes[i], true)
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) heights[j * size + i] = sourceHeight(axes[i], -axes[j])
  if (scene.water?.length) {
    const levels = new Float32Array(count).fill(NaN)
    paint(axes, scene.water, (index, polygon) => {
      if (finite(heights[index]) && finite(polygon.elevationMeters)) levels[index] = polygon.elevationMeters
    })
    const inside = axes.map((axis) => lowerBound(axes, axis - WATER_INTERIOR_METRES) - 1)
    const outside = axes.map((axis) => lowerBound(axes, axis + WATER_INTERIOR_METRES))
    for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
      const index = j * size + i, surface = levels[index]
      if (!finite(surface)) continue
      // A flat water surface can sit below the DEM in the middle of a lake.
      // Restrict the adjustment at generalized banks, where those posts can be dry ground.
      const west = inside[i], east = outside[i], north = inside[j], south = outside[j]
      const openWater = west >= 0 && east < size && north >= 0 && south < size
        && levels[j * size + west] === surface && levels[j * size + east] === surface
        && levels[north * size + i] === surface && levels[south * size + i] === surface
      const limit = openWater ? WATER_INTERIOR_ADJUST_METRES : WATER_BANK_METRES
      if (heights[index] - surface > limit) continue
      heights[index] = Math.min(heights[index], surface - 0.4)
      water[index] = surface - heights[index]
      banks[index] = 255
    }
  }
  return {
    bytes, half,
    coverage(east, north) {
      const south = -north
      if (Math.max(Math.abs(east), Math.abs(south)) > half) return NaN
      const i = clamp(lowerBound(axes, east) - 1, 0, size - 2)
      const j = clamp(lowerBound(axes, south) - 1, 0, size - 2)
      const u = (east - axes[i]) / (axes[i + 1] - axes[i])
      const v = (south - axes[j]) / (axes[j + 1] - axes[j])
      const top = j * size + i, bottom = top + size
      const ne = heights[top + 1], sw = heights[bottom]
      if (u + v <= 1) return heights[top] * (1 - u - v) + ne * u + sw * v
      return heights[bottom + 1] * (u + v - 1) + sw * (1 - u) + ne * (1 - v)
    },
  }
}

function maskOf(scene, grids, half) {
  // Cap the material texture at 1024². The mesh retains the actual DEM post spacing.
  const size = 1024
  const data = new Uint8Array(size ** 2 * 4)
  const axes = Float32Array.from({ length: size }, (_, i) => ((i + 0.5) / size * 2 - 1) * half)
  const ages = new Map((scene.fires ?? []).map((fire) => [fire.year, clamp(fire.yearsSinceFire / 20, 0, 1)]))
  const put = (i, category, age) => {
    data[i * 4 + 1] = category
    data[i * 4 + 2] = Math.round(255 * age)
  }
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    for (const grid of grids) {
      const index = indexAt(grid, axes[i], -axes[j])
      if (!finite(grid.heights[index])) continue
      const closure = grid.closure[index]
      const category = grid.cover[index]
      const k = j * size + i
      data[k * 4] = finite(closure) ? Math.round(clamp(closure, 0, 1) * 255) : 0
      put(k, finite(category) ? category : 0, ages.get(grid.year[index]) ?? 0)
      break
    }
  }
  paint(axes, scene.openings ?? [], (i, polygon) => put(i, 6, clamp((polygon.ageYears ?? 0) / 20, 0, 1)))
  paint(axes, (scene.roadScars ?? []).map(({ ring }) => ({ rings: [ring] })), (i) => put(i, 8, 0))
  paint(axes, scene.water ?? [], (i) => { put(i, 5, 0); data[i * 4] = 0 })
  return { size, data, half }
}

function maskIndex(mask, x, y) {
  return (clamp(Math.floor((0.5 - y / (2 * mask.half)) * mask.size), 0, mask.size - 1) * mask.size
    + clamp(Math.floor((0.5 + x / (2 * mask.half)) * mask.size), 0, mask.size - 1)) * 4
}

function speciesDrawing(byName, species, form) {
  if (form === 2 && byName.has('shrub')) return byName.get('shrub')
  if (form === 1 && byName.has(species + 'Young')) return byName.get(species + 'Young')
  return byName.get(species) ?? byName.get('spruce')
}

function treeYaw(east, north, origin) {
  const lng = Math.round((origin.lng + east / (METRES_PER_DEGREE * Math.cos(origin.lat * Math.PI / 180))) * 1e6)
  const lat = Math.round((origin.lat + north / METRES_PER_DEGREE) * 1e6)
  return random(lng, lat, 0x51ed) * 2 * Math.PI
}

function treesOf(table, byName, origin, terrain) {
  const { fields, species } = table
  const data = numbers(table.data)
  if (!Array.isArray(fields) || FIELDS.some((name, i) => fields[i] !== name) || data.length % fields.length !== 0) {
    throw new Error('SmartImposter could not read the scene’s tree records.')
  }
  const formIndex = fields.indexOf('form')
  const stems = []
  for (let o = 0; o < data.length; o += fields.length) {
    const [x, y, z, speciesId, height, width, tone] = [data[o], data[o + 1], data[o + 2], data[o + 3], data[o + 4], data[o + 5], data[o + 6]]
    const variant = speciesDrawing(byName, species[speciesId], formIndex < 0 ? 0 : data[o + formIndex])
    if (!variant || ![x, y, z, height, width].every(finite) || height <= 0 || width <= 0) continue
    const ground = terrain.coverage(x, y)
    // Keep the supplied elevation where the receiving DEM has no post.
    stems.push({ x, y, z: finite(ground) ? ground : z, height, width, tone, variant, yaw: treeYaw(x, y, origin) })
  }
  return stems
}

// A fixed set of denser fallback tiles around the route, independent of the current eye.
function routeTiles(route, size, half) {
  const tiles = new Map()
  const reach = CORRIDOR_METRES + size / Math.SQRT2
  const first = Math.floor(-half / size), last = Math.ceil(half / size) - 1
  for (let i = 1; i < route.length; i++) {
    const [x, y] = route[i - 1], [endX, endY] = route[i]
    const dx = endX - x, dy = endY - y
    const lengthSquared = dx * dx + dy * dy || 1
    const west = Math.max(first, Math.floor((Math.min(x, endX) - reach) / size))
    const east = Math.min(last, Math.floor((Math.max(x, endX) + reach) / size))
    const south = Math.max(first, Math.floor((Math.min(y, endY) - reach) / size))
    const north = Math.min(last, Math.floor((Math.max(y, endY) + reach) / size))
    for (let row = south; row <= north; row++) for (let col = west; col <= east; col++) {
      const rx = (col + 0.5) * size - x, ry = (row + 0.5) * size - y
      const along = clamp((rx * dx + ry * dy) / lengthSquared, 0, 1)
      if (Math.hypot(rx - along * dx, ry - along * dy) <= reach) tiles.set(col + '/' + row, [col, row])
    }
  }
  return tiles
}

function coarseForest(scene, grids, terrain, mask, byName) {
  const { half } = terrain
  const step = Math.max(14, Math.ceil(2 * half / MAX_COARSE_GRID))
  const trees = []
  const xOrigin = scene.origin.lng * METRES_PER_DEGREE * Math.cos(scene.origin.lat * Math.PI / 180)
  const yOrigin = scene.origin.lat * METRES_PER_DEGREE
  const radius = scene.liveTreeTiles ? 0 : (scene.treeRadiusMeters ?? 0)
  const spacing = scene.liveTreeTiles?.size ?? 256
  const nearby = routeTiles(scene.liveTreeTiles?.route ?? [], spacing, half)
  const place = (stride, west, south, east, north, inCorridor) => {
    const startX = Math.floor((xOrigin + west) / stride), startY = Math.floor((yOrigin + south) / stride)
    for (let row = startY; row * stride - yOrigin < north; row++) {
      for (let col = startX; col * stride - xOrigin < east; col++) {
        const x = (col + 0.16 + 0.68 * random(col, row, 13)) * stride - xOrigin
        const y = (row + 0.16 + 0.68 * random(col, row, 83)) * stride - yOrigin
        if (x < west || x >= east || y < south || y >= north) continue
        const tile = Math.floor(x / spacing) + '/' + Math.floor(y / spacing)
        if (nearby.has(tile) !== inCorridor) continue
        if (Math.hypot(x, y) < radius) continue
        const k = maskIndex(mask, x, y), closure = mask.data[k] / 255, cover = mask.data[k + 1]
        if (cover === 5 || cover === 8 || closure <= 0.01 || random(col, row, 941) > Math.sqrt(closure)) continue
        const z = terrain.coverage(x, y)
        if (!finite(z)) continue
        let record
        for (const grid of grids) {
          const index = indexAt(grid, x, y)
          if (!finite(grid.heights[index])) continue
          record = grid.records[grid.cells[index]]
          break
        }
        let seed = random(col, row, 1591)
        const component = record?.species.find(({ share }) => (seed -= share) <= 0)
        const species = component?.species ?? (random(col, row, 1319) < 0.65 ? 'spruce' : 'pine')
        const height = (component?.heightMeters ?? record?.heightMeters ?? 17) * (0.85 + 0.3 * random(col, row, 554))
        const variant = speciesDrawing(byName, species, height < 7 ? 1 : 0)
        if (!variant || height <= 0) continue
        const ratio = scene.species?.[species]?.crownRatio ?? 0.35
        const width = height * ratio
        trees.push({ x, y, z, height, width, variant, yaw: treeYaw(x, y, scene.origin), tone: seed, tile })
      }
    }
  }
  place(step, -half, -half, half, half, false)
  const denseStep = Math.min(step, Math.max(10, Math.ceil(spacing * Math.sqrt(nearby.size / MAX_CORRIDOR_CELLS))))
  for (const [col, row] of nearby.values()) {
    place(denseStep, Math.max(-half, col * spacing), Math.max(-half, row * spacing),
      Math.min(half, (col + 1) * spacing), Math.min(half, (row + 1) * spacing), true)
  }
  return trees
}

export function prepareScene(scene, variants) {
  if (scene?.format !== 'pgmaps-forest-scene' || scene.version !== 1 || !scene.origin || !scene.terrain || !scene.trees) {
    throw new Error('Select a PGMaps forest scene (version 1).')
  }
  const grids = [scene.terrain, scene.farTerrain, scene.skylineTerrain].filter(Boolean).map(readGrid)
  const terrain = terrainOf(scene, grids)
  const mask = maskOf(scene, grids, terrain.half)
  const byName = new Map(variants.map((variant, index) => [variant.id, { ...variant, index }]))
  const detailed = treesOf(scene.trees, byName, scene.origin, terrain)
  const coarse = coarseForest(scene, grids, terrain, mask, byName)
  return {
    scene, terrain, detailed, coarse, mask,
    tileTrees(data, fields, species) {
      return treesOf({ data, fields, species }, byName, scene.origin, terrain)
    },
  }
}

export function encodeForest(prepared, tiles = new Map()) {
  const { mask, terrain, coarse, detailed } = prepared
  const trees = detailed.concat(coarse.filter((stem) => !tiles.has(stem.tile)))
  for (const stems of tiles.values()) for (const stem of stems) trees.push(stem)
  if (trees.length > MAX_STEMS) throw new RangeError('This preview exceeds the 500,000-stem worker budget.')
  const count = trees.length
  const { bytes, view } = block('SISC', 48 + count * 28 + mask.data.length, 2)
  view.setUint32(8, count, true)
  view.setUint32(12, count, true)
  view.setFloat32(20, terrain.half * Math.SQRT2, true)
  view.setUint32(24, 24, true)
  view.setUint32(28, 32, true)
  view.setUint32(32, mask.size, true)
  const widthAt = 48 + count * 24 + mask.data.length
  for (const [i, stem] of trees.entries()) {
    const off = 48 + i * 24
    const turn = Math.floor(stem.yaw / (Math.PI * 2) * 65536) * (Math.PI * 2 / 65536)
    view.setFloat32(off, stem.x, true)
    view.setFloat32(off + 4, stem.z, true)
    view.setFloat32(off + 8, -stem.y, true)
    view.setFloat32(off + 12, stem.height / stem.variant.height, true)
    view.setFloat32(off + 16, turn, true)
    const seed = (hash(Math.round(stem.x), Math.round(stem.y), 101) & 0x1fff) || 1
    view.setUint32(off + 20, stem.variant.index | (seed << 8), true)
    view.setFloat32(widthAt + i * 4, stem.width / stem.variant.width, true)
  }
  bytes.set(mask.data, 48 + count * 24)
  return { bytes, count, detailed: detailed.length + [...tiles.values()].reduce((sum, stems) => sum + stems.length, 0) }
}
