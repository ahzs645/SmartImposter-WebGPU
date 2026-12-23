import assert from 'node:assert/strict'
import { test } from 'node:test'
import { exampleScene } from './example.mjs'
import { applyTileUpdates, encodeInstanceUpdate, encodeForest, lightFor, prepareScene, regionOf, speciesVariants } from './scene.mjs'

const variant = { id: 'spruce', width: 6, height: 16 }
const fields = ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone']
const terrain = {
  west: -10, south: -10, spacing: 10, columns: 3, rows: 3,
  heights: [100, 110, 120, 200, 210, 220, 300, 310, 320],
  canopy: Array(9).fill(0),
}
const smallScene = () => ({
  format: 'pgmaps-forest-scene', version: 1,
  origin: { lng: -122.7, lat: 54, elevationMeters: 210 },
  terrain,
  trees: { fields, species: ['spruce'], data: [0, 10, 310, 0, 25, 12, 0.8], count: 1 },
  treeRadiusMeters: 10,
})

test('seat the stem in east/up/south with independent height and width', () => {
  const scene = smallScene()
  const prepared = prepareScene(scene, [variant])
  const { bytes, count } = encodeForest(prepared)
  const terrainView = new DataView(prepared.terrain.bytes.buffer)
  const forest = new DataView(bytes.buffer)
  assert.equal(count, 1)
  assert.equal(terrainView.getFloat32(44, true), 300)  // north is the first row
  assert.equal(forest.getUint32(4, true), 2)
  assert.equal(forest.getFloat32(48, true), 0)
  assert.equal(forest.getFloat32(52, true), 310)
  assert.equal(forest.getFloat32(56, true), -10)
  assert.equal(forest.getFloat32(60, true), 25 / 16)
  assert.equal(forest.getFloat32(bytes.length - 4, true), 12 / 6)
})

test('narrow and plain packages compile to the same forest and ground', () => {
  const scene = smallScene()
  const packed = {
    ...scene,
    terrain: { ...terrain, heights: { $packed: 'int16', data: Int16Array.from(terrain.heights), nullValue: -32768 } },
    trees: { ...scene.trees, data: Float64Array.from(scene.trees.data) },
  }
  const plain = prepareScene(scene, [variant])
  const unpacked = prepareScene(packed, [variant])
  assert.deepEqual(plain.terrain.bytes, unpacked.terrain.bytes)
  assert.deepEqual(encodeForest(plain).bytes, encodeForest(unpacked).bytes)
})

test('a resident tile replaces its own coarse trees until eviction', () => {
  const src = exampleScene()
  src.liveTreeTiles = { size: 256, generation: 7 }
  const world = prepareScene(src, [variant])
  const tile = new Map([['0/0', world.tileTrees([5, 5, 190, 0, 16, 6, 0.5], fields, ['spruce'])]])
  const before = encodeForest(world)
  const after = encodeForest(world, tile)
  const coarseReplaced = world.coarse.filter((stem) => stem.tile === '0/0').length
  assert(coarseReplaced > 0)
  assert.equal(after.count, before.count - coarseReplaced + 1)
  assert.equal(after.detailed, before.detailed + 1)
  assert.deepEqual(encodeForest(world).bytes, before.bytes)
})

test('the coarse roadside forest is dense and fixed as the camera moves', () => {
  const src = exampleScene()
  const sparse = { size: 256, generation: 1 }
  const corridor = { ...sparse, route: [[400, -1000], [400, 1000]] }
  const before = prepareScene({ ...src, liveTreeTiles: sparse }, [variant])
  const after = prepareScene({ ...src, liveTreeTiles: corridor }, [variant])
  // Both hold the tile's crown closure; the corridor in more trees nearer their own crown width.
  const stems = (world) => world.coarse.filter(({ tile }) => tile === '2/0')
  const crownArea = (world) => stems(world).reduce((sum, { width }) => sum + Math.PI * width * width / 4, 0)
  const meanWidth = (world) => stems(world).reduce((sum, { width }) => sum + width, 0) / stems(world).length
  assert(stems(after).length > 1.2 * stems(before).length)
  assert(meanWidth(after) < 0.9 * meanWidth(before))
  assert(Math.abs(crownArea(after) / crownArea(before) - 1) < 0.1)
  const moved = prepareScene({ ...src, liveTreeTiles: corridor, camera: { position: [199, 200, 300] } }, [variant])
  assert.deepEqual(encodeForest(after).bytes, encodeForest(moved).bytes)
})

test('a water boundary cannot carve away high ground', () => {
  const src = smallScene()
  src.water = [{ elevationMeters: 108, rings: [[[-12, -12], [12, -12], [12, 12], [-12, 12]]] }]
  const { terrain } = prepareScene(src, [variant])
  assert.equal(terrain.coverage(-10, -10), 100)
  assert.equal(terrain.coverage(0, -10), 110)
  assert.equal(terrain.coverage(0, 0), 210)
  const view = new DataView(terrain.bytes.buffer)
  assert.equal(view.getFloat32(44 + 9 * 4 + 6 * 4, true), 8)
})

test('a lake can sit just below its DEM without flooding its banks', () => {
  const src = smallScene()
  src.terrain = { west: -100, south: -100, spacing: 10, columns: 21, rows: 21, heights: Array(21 ** 2).fill(102) }
  src.water = [{ elevationMeters: 100, rings: [[[-90, -90], [90, -90], [90, 90], [-90, 90]]] }]
  const { terrain } = prepareScene(src, [variant])
  assert(terrain.coverage(0, 0) < 100)
  assert.equal(terrain.coverage(80, 0), 102)
})

test('partitions upright trees, debris/stumps/snags, and tilted lying stems in SISC v2', () => {
  const variants = [
    { id: 'spruce', kind: 0, width: 6, height: 16 },
    { id: 'spruce_v1', kind: 0, width: 6, height: 16 },
    { id: 'debris', kind: 4, width: 1.5, height: 1 },
    { id: 'stump', kind: 4, width: 0.45, height: 0.45 },
    { id: 'log', kind: 4, width: 0.42, height: 12 },
    { id: 'felled', kind: 0, width: 4.5, height: 16 },
    { id: 'snag', kind: 4, width: 1.4, height: 10 },
  ]
  const src = smallScene()
  // Add a second tree so variant 0/1 selection can trigger across stems.
  src.trees = {
    fields,
    species: ['spruce'],
    data: [0, 10, 310, 0, 25, 12, 0.8, 3, -5, 180, 0, 20, 8, 0.6],
    count: 2,
  }
  src.debris = { fields: ['x', 'y', 'z', 'footprint'], count: 1, data: [-4, 2, 220, 2.2] }
  src.treated = {
    fields: ['x', 'y', 'z', 'kind', 'length', 'diameter', 'heading'],
    kinds: ['stump', 'felled', 'log', 'snag'],
    count: 4,
    data: [
      1, 1, 210, 0, 0.5, 0.4, 0,      // stump (upright non-tree)
      2, 2, 210, 1, 14, 0.35, 45,     // felled (tilted)
      -2, -2, 210, 2, 10, 0.3, 90,    // log (tilted east)
      4, 4, 210, 3, 9, 0.4, 0,        // snag (upright non-tree)
    ],
  }
  const prepared = prepareScene(src, variants)
  const encoded = encodeForest(prepared)
  const view = new DataView(encoded.bytes.buffer)
  assert.equal(encoded.trees, 2)
  assert.equal(encoded.upright, 5) // 2 trees + 1 debris + 1 stump + 1 snag
  assert.equal(encoded.tilted, 2)  // 1 felled + 1 log
  assert.equal(encoded.count, 7)
  assert.equal(view.getUint32(8, true), 2)
  assert.equal(view.getUint32(12, true), 5)
  assert.equal(view.getUint32(16, true), 2)
  // Verify tilted records carry non-zero up_x / up_z vectors and finite positive widths.
  const tiltedStart = 48 + 5 * 24
  const logOff = tiltedStart + 32 // second tilted record is the east-pointing log (heading 90°)
  assert(view.getFloat32(logOff + 20, true) > 0.7, 'east-pointing log should have positive up_x')
  assert(Math.abs(view.getFloat32(logOff + 24, true)) < 0.05, 'east-pointing log should have ~0 up_z')
  assert.equal(view.getUint32(tiltedStart + 28, true) & 255, 5, 'felled variant in the Rust data slot')
  assert.equal(view.getUint32(logOff + 28, true) & 255, 4, 'log variant in the Rust data slot')
  const widthStart = tiltedStart + 2 * 32 + prepared.mask.data.length
  assert.equal(encoded.bytes.length, widthStart + 7 * 4)
  for (let i = 0; i < 7; i++) {
    const w = view.getFloat32(widthStart + i * 4, true)
    assert(Number.isFinite(w) && w > 0)
  }
})

test('converts stems in recent wildfire burns to charred snags and scatters cutblock/understory flora', () => {
  const variants = [
    { id: 'spruce', kind: 0, width: 6, height: 16 },
    { id: 'burntSnag', kind: 4, width: 2.2, height: 16 },
    { id: 'fireweed', kind: 2, width: 0.9, height: 1.5 },
    { id: 'coniferSeedling', kind: 1, width: 1.2, height: 2.0 },
    { id: 'boulder', kind: 4, width: 2.0, height: 1.2 },
  ]
  const src = smallScene()
  src.terrain = {
    west: -40, south: -40, spacing: 10, columns: 9, rows: 9,
    heights: Array(81).fill(200),
    canopy: Array(81).fill(0.4),
    cover: Array(81).fill(7),
    burntYear: Array(81).fill(2023),
  }
  src.fires = [{ year: 2023, yearsSinceFire: 3 }]
  src.trees = {
    fields,
    species: ['spruce'],
    data: Array.from({ length: 12 }, (_, i) => [i * 3 - 18, 0, 200, 0, 20, 6, 0.5]).flat(),
    count: 12,
  }
  const prepared = prepareScene(src, variants)
  assert(prepared.detailed.length > 0 && prepared.detailed.every((s) => s.variant.id === 'burntSnag'))
  assert(prepared.props.some((p) => p.variant.id === 'fireweed' || p.variant.id === 'coniferSeedling'))
})

test('the VIA mirror leaves the selected wind available for Photo match under the same sky', () => {
  const env = { windMs: 5, visibilityKm: 1000, cloudCover: 0.25, exposureStops: -0.5 }
  const photo = lightFor({ ...env, look: 'photo' })
  assert.equal(photo.wind, 5)
  assert.equal(photo.viaLook, false)
  assert.equal(photo.extinction, 0)
  assert.deepEqual(lightFor({ ...env, look: 'via' }), { ...photo, viaLook: true, wind: 0 })
  assert.deepEqual(lightFor(env), photo)
  assert.equal(lightFor({ windMs: 0, look: 'photo' }).wind, 0)
  assert.equal(lightFor({ windMs: -1 }).wind, 0)
  assert.equal(lightFor({ windMs: 40 }).wind, 20)
  assert.equal(lightFor({ windMs: NaN }).wind, 1)
})

test('changing the look leaves terrain, water, stand dimensions and positions identical', () => {
  const scene = exampleScene()
  const prepare = (look) => prepareScene({ ...scene, environment: { look, windMs: 2 } }, [variant])
  const via = prepare('via'), photo = prepare('photo')
  assert.deepEqual(via.terrain.bytes, photo.terrain.bytes)
  assert.deepEqual(encodeForest(via).bytes, encodeForest(photo).bytes)
})

test('exposure adapts to a low or clouded sun by day and returns to night exposure after dusk', () => {
  const at = (elevationDegrees, cloudCover = 0.25) => lightFor({ sunPosition: { azimuthDegrees: 180, elevationDegrees }, cloudCover })
  // The light on level ground, exposed: a 17° winter sun is dimmer than a 38° summer sun, not black.
  const shown = ({ intensity, exposure, sun }) => exposure * (intensity * Math.sin(sun.drawnElevation * Math.PI / 180) + 0.6)
  const summer = at(38), winter = at(17.3), overcast = at(38, 0.9)
  assert(summer.exposure >= 1.6 && winter.exposure > summer.exposure && overcast.exposure > summer.exposure)
  assert.equal(at(38, 0).exposure, 1.6)
  assert(shown(winter) < shown(summer) && shown(winter) > 0.7 * shown(summer))
  assert(shown(overcast) < shown(summer))
  assert.equal(at(-10).exposure, 1.35)
  assert.equal(lightFor({ sunPosition: { azimuthDegrees: 0, elevationDegrees: 38 }, exposureStops: 1 }).exposure, 2 * at(38).exposure)
})

test('reads the region’s dryness from the stand’s species and the coast from the crest', () => {
  const grid = (records) => ({ cells: Float64Array.from([0, 0, 1, -1]), records })
  const interior = regionOf({ origin: { lng: -115.8, lat: 49.5 } }, [grid([
    { species: [{ species: 'ponderosaPine', share: 0.5 }, { species: 'douglasFir', share: 0.5 }] },
    { species: [{ species: 'westernLarch', share: 1 }] },
  ])])
  const wetBelt = regionOf({ origin: { lng: -118.2, lat: 51 } }, [grid([
    { species: [{ species: 'westernRedcedar', share: 0.6 }, { species: 'hemlock', share: 0.4 }] },
    { species: [{ species: 'spruce', share: 1 }] },
  ])])
  const island = regionOf({ origin: { lng: -124.6, lat: 49.3 } }, [grid([
    { species: [{ species: 'douglasFir', share: 1 }] },
    { species: [{ species: 'douglasFir', share: 1 }] },
  ])])
  assert(!interior.coastal && interior.dryness > 0.8)
  assert(!wetBelt.coastal && wetBelt.dryness < 0.45)
  assert(island.coastal && island.dryness <= 0.25)
  assert.equal(regionOf({ origin: { lng: -122.7, lat: 54 } }, [{ cells: [], records: [] }]).dryness, 0.7)
})

test('lays a grass carpet on open ground along the drive, clear of the road and within the budget', () => {
  const variants = [
    { id: 'spruce', kind: 0, width: 6, height: 16 },
    { id: 'dryGrass', kind: 3, width: 3, height: 0.55 },
    { id: 'meadowGrass', kind: 3, width: 3, height: 0.6 },
  ]
  const side = 41
  const src = smallScene()
  src.origin = { lng: -115.8, lat: 49.5, elevationMeters: 900 }
  src.terrain = {
    west: -200, south: -200, spacing: 10, columns: side, rows: side,
    heights: Array(side * side).fill(900),
    canopy: Array(side * side).fill(0),
    cover: Array.from({ length: side * side }, (_, i) => (i % side < side / 2 ? 3 : 5)),
    stand: { cells: Array(side * side).fill(0), records: [{ species: [{ species: 'ponderosaPine', share: 1 }] }] },
  }
  src.trees = { fields, species: ['spruce'], data: [], count: 0 }
  src.liveTreeTiles = { generation: 1, size: 256, route: [[-150, -150], [-150, 150]] }
  const prepared = prepareScene(src, variants)
  const { grass } = prepared
  assert(grass.length > 1000)
  assert(grass.every((p) => p.variant.id === 'dryGrass' && p.x < 6))  // herb ground only (to its cell's edge); none on the lake
  const fromRoad = (p) => Math.hypot(p.x + 150, Math.max(0, Math.abs(p.y) - 150))
  assert(grass.every((p) => fromRoad(p) >= 5 && fromRoad(p) <= 170))      // the road the drive follows stays clear
  assert.equal(prepared.mask.data[3], Math.round(255 * prepared.region.dryness))
  const encoded = encodeForest(prepared)
  assert.equal(encoded.grass, grass.length)
  assert.equal(encoded.count, grass.length)
})

test('the coarse forest draws the inventory crown closure, cell by cell', () => {
  const side = 81
  const closures = [0.15, 0.45, 0.75]
  for (const height of [4, 18, 32]) {
    for (const closure of closures) {
      const src = smallScene()
      src.trees = { fields, species: ['spruce'], data: [], count: 0 }
      src.treeRadiusMeters = 0
      src.terrain = {
        west: -400, south: -400, spacing: 10, columns: side, rows: side,
        heights: Array(side * side).fill(500),
        canopy: Array(side * side).fill(closure),
        cover: Array(side * side).fill(0),
        stand: { cells: Array(side * side).fill(0), records: [{ heightMeters: height, species: [{ species: 'spruce', share: 1, heightMeters: height }] }] },
      }
      const { coarse } = prepareScene(src, [{ id: 'spruce', kind: 0, width: 6, height: 16 }, { id: 'spruceYoung', kind: 0, width: 3, height: 4 }])
      // Crowns as discs on a 0.5 m raster over a 200 m square well inside the terrain.
      const size = 400, cell = 0.5, covered = new Uint8Array(size * size)
      for (const { x, y, width } of coarse) {
        const r = width / 2
        for (let gy = Math.max(0, Math.floor((y - r + 100) / cell)); gy <= Math.min(size - 1, Math.floor((y + r + 100) / cell)); gy++) {
          for (let gx = Math.max(0, Math.floor((x - r + 100) / cell)); gx <= Math.min(size - 1, Math.floor((x + r + 100) / cell)); gx++) {
            const dx = gx * cell + cell / 2 - 100 - x, dy = gy * cell + cell / 2 - 100 - y
            if (dx * dx + dy * dy <= r * r) covered[gy * size + gx] = 1
          }
        }
      }
      const drawn = covered.reduce((sum, v) => sum + v, 0) / covered.length
      assert(Math.abs(drawn - closure) < 0.08, `height ${height} m, closure ${closure}: drew ${drawn.toFixed(3)}`)
    }
  }
})

test('mature drawings are stable through streaming and respect the species, form and crown dimensions', () => {
  const src = smallScene()
  const variants = ['spruce', 'spruce_v1', 'spruce_v2', 'spruceYoung', 'shrub'].map((id) => ({ ...variant, id }))
  const data = []
  for (let x = -9; x <= 9; x++) for (let y = -9; y <= 9; y++) data.push(x, y, 210, 0, 19, 4, 0.5, 0)
  data.push(0, 0, 210, 0, 4, 2, 0.5, 1, 0, 1, 210, 0, 2, 1, 0.5, 2)
  src.trees = { fields: [...fields, 'form'], species: ['spruce'], data, count: data.length / 8 }
  const world = prepareScene(src, variants)
  assert.deepEqual(world.tileTrees(data, src.trees.fields, src.trees.species), world.detailed)
  const mature = world.detailed.slice(0, -2)
  assert.deepEqual(new Set(mature.map((p) => p.variant.id)), new Set(['spruce', 'spruce_v1', 'spruce_v2']))
  assert(mature.every((p) => p.height === 19 && p.width === 4))
  assert.deepEqual(world.detailed.slice(-2).map((p) => p.variant.id), ['spruceYoung', 'shrub'])
  const pair = prepareScene(src, variants.filter((p) => p.id !== 'spruce_v2'))
  assert.deepEqual(new Set(pair.detailed.slice(0, -2).map((p) => p.variant.id)), new Set(['spruce', 'spruce_v1']))
})

test('understory follows a displaced eye or the route, avoiding the lake, road and cleared areas', () => {
  const src = smallScene()
  const variants = [variant, { id: 'huckleberry', kind: 1, width: 1.8, height: 1.3 }]
  const side = 101
  src.camera = { position: [530, 0, 901.6] }
  src.terrain = {
    west: -1000, south: -1000, spacing: 20, columns: side, rows: side,
    heights: Array(side ** 2).fill(900),
    canopy: Array(side ** 2).fill(0),
    cover: Array.from({ length: side ** 2 }, (_, i) => i % side >= 78 ? 5 : 0),
  }
  src.roadScars = [{ ring: [[480, -100], [500, -100], [500, 100], [480, 100], [480, -100]] }]
  src.openings = [{ rings: [[[420, 20], [570, 20], [570, 80], [420, 80], [420, 20]]], ageYears: 0 }]
  const a = prepareScene(src, variants)
  assert(a.understory.length > 50)
  assert(a.props.length > 0 && a.props.every((p) => Math.hypot(p.x - 530, p.y) <= 220))
  assert(a.understory.every((p) => Math.hypot(p.x - 530, p.y) <= 90 && Math.abs(p.z - 900) < 1e-6))
  assert(a.understory.every((p) => p.x < 551 && (p.x <= 481 || p.x >= 499) && (p.y < 21 || p.y > 79)))
  src.liveTreeTiles = { size: 256, generation: 1, route: [[-150, -150], [-150, 150]] }
  const b = prepareScene(src, variants)
  assert(b.understory.length > 100)
  assert(b.understory.every((p) => {
    const distance = Math.hypot(p.x + 150, Math.max(0, Math.abs(p.y) - 150))
    return distance >= 5 && distance <= 90
  }))
  assert(b.props.length + b.understory.length <= 45_000)
  src.camera.position[0] = -150
  assert.deepEqual(prepareScene(src, variants).understory, b.understory)
})

test('only rain wets bare ground, independent of cloud cover and lake wind', () => {
  const env = { cloudCover: 1, look: 'photo', windMs: 5 }
  const dry = lightFor({ ...env, weather: 'overcast' })
  assert.equal(dry.wetGround, false)
  assert.deepEqual(lightFor({ ...env, weather: 'rain' }), { ...dry, wetGround: true })
  assert.equal(lightFor({ ...env, weather: 'rain', ground: 'snow' }).wetGround, false)
  assert.equal(lightFor({ ...env, weather: 'snow' }).wetGround, false)
})

test('queued updates retain unrelated additions, skip retries and preserve the ground on eviction', () => {
  const world = prepareScene(smallScene(), [variant])
  const resident = new Map()
  const add = (x, width = 5) => ({
    fields, species: ['spruce'], add: [{ x, y: 0, data: [x, 0, 220, 0, 17, width, 0.8] }],
  })
  const pair = applyTileUpdates(world, resident, [add(1), add(2)])
  assert.equal(resident.size, 0)
  assert.equal(pair.size, 2)
  assert.equal(applyTileUpdates(world, pair, [add(1)]), pair)
  const next = applyTileUpdates(world, pair, [{ remove: ['1/0'] }, add(2, 7), add(3)])
  assert.deepEqual([...next.keys()], ['2/0', '3/0'])
  assert.equal(next.get('2/0')[0].width, 7)
  assert.equal(pair.get('2/0')[0].width, 5)
  for (const tiles of [resident, pair, next]) {
    const full = encodeForest(world, tiles)
    const update = encodeInstanceUpdate(world, tiles)
    const offset = 48 + full.upright * 24 + full.tilted * 32
    assert.equal(new DataView(update.bytes.buffer).getUint32(32, true), 0)
    assert.equal(full.bytes.length - update.bytes.length, world.mask.data.length)
    assert.deepEqual(update.bytes.subarray(0, 32), full.bytes.subarray(0, 32))
    assert.deepEqual(update.bytes.subarray(36, offset), full.bytes.subarray(36, offset))
    assert.deepEqual(update.bytes.subarray(offset), full.bytes.subarray(offset + world.mask.data.length))
  }
})

const cutVariants = [
  variant,
  { id: 'log', kind: 4, width: 0.42, height: 12 },
  { id: 'stump', kind: 4, width: 0.45, height: 0.45 },
  { id: 'debris', kind: 4, width: 4, height: 1.1 },
]
function freshCut() {
  const src = smallScene()
  const side = 101
  src.terrain = {
    west: -100, south: -100, spacing: 2, columns: side, rows: side,
    heights: Array.from({ length: side ** 2 }, (_, k) => 200 + (k % side) * 0.25),
    canopy: Array(side ** 2).fill(0),
    cover: Array(side ** 2).fill(0),
  }
  src.openings = [{
    rings: [
      [[-70, -70], [70, -70], [70, 70], [-70, 70]],
      [[-20, -20], [20, -20], [20, 20], [-20, 20]],
    ],
    retainedShare: 0, ageYears: 1,
  }]
  src.water = [{ rings: [[[-80, 45], [80, 45], [80, 85], [-80, 85]]] }]
  src.roadScars = [{ ring: [[32, -80], [42, -80], [42, 80], [32, 80]] }]
  src.liveTreeTiles = { route: [[0, -90], [0, 90]], size: 128 }
  return src
}

test('seats repeatable cutblock wood from the low end, respecting islands, water, roads and route clearance', () => {
  const input = freshCut()
  const prepared = prepareScene(input, cutVariants)
  const pieces = prepared.understory
  assert.deepEqual(pieces, prepareScene(input, cutVariants).understory)
  assert.deepEqual(new Set(pieces.map(p => p.variant.id)), new Set(['log', 'stump', 'debris']))
  const logs = pieces.filter(p => p.tilted)
  assert(logs.length > 10)
  const forest = encodeForest(prepared)
  assert.equal(forest.tilted, logs.length)
  assert.equal(forest.count, pieces.length + input.trees.count)
  const check = (x, y) => {
    assert(Math.abs(x) <= 70 && Math.abs(y) <= 70 && y < 45 && Math.abs(x) >= 5)
    assert(Math.max(Math.abs(x), Math.abs(y)) >= 20 && (x < 32 || x > 42))
  }
  for (const p of pieces) {
    check(p.x, p.y)
    const height = prepared.terrain.coverage(p.x, p.y)
    if (!p.tilted) {
      assert.equal(p.z, height)
      continue
    }
    const dx = p.upX * p.height, dy = -p.upZ * p.height
    assert(dx >= 0)
    assert(Math.abs(p.z - height - p.width * 0.42) < 1e-5)
    const rise = p.height * Math.sqrt(Math.max(0, 1 - p.upX ** 2 - p.upZ ** 2))
    assert(Math.abs(rise - dx * 0.125) < 1e-5)
    check(p.x + dx, p.y + dy)
  }
})

test('does not infer fresh wood from unknown, partial or older openings or duplicate supplied wood', () => {
  for (const changes of [{ retainedShare: null }, { retainedShare: 0.25 }, { ageYears: null }, { ageYears: 7 }]) {
    const src = freshCut()
    Object.assign(src.openings[0], changes)
    assert.deepEqual(prepareScene(src, cutVariants).understory, [])
  }
  const src = freshCut()
  src.debris = { fields: ['x', 'y', 'z', 'footprint'], count: 1, data: [-40, 0, 210, 2.2] }
  const withPile = prepareScene(src, cutVariants)
  assert.equal(withPile.props.filter(p => p.variant.id === 'debris').length, 1)
  assert(withPile.understory.length && withPile.understory.every(p => p.variant.id !== 'debris'))
  src.treated = { fields: ['x', 'y', 'z', 'kind', 'length', 'diameter', 'heading'],
    kinds: ['stump'], count: 1, data: [25, 0, 220, 0, 0.35, 0.5, 0] }
  assert.deepEqual(prepareScene(src, cutVariants).understory, [])
})

test('retains canopy closure and adds smaller regional clumps under the same budget', () => {
  const src = freshCut()
  src.openings = []
  src.terrain.canopy.fill(0.58)
  src.origin.lng = -128
  const variants = [variant, ...['swordFern','brackenFern','huckleberry','dryGrass'].map(id =>
    ({ id, width: 1.2, height: 1, kind: 2 }))]
  const wet = prepareScene(src, variants)
  assert(wet.understory.some(p => p.variant.id === 'swordFern' && p.height < 0.4))
  assert(wet.understory.every(p => p.variant.id !== 'dryGrass' && (p.y < 45.2 || p.y > 84.8 || Math.abs(p.x) > 79.8) && Math.hypot(p.x, Math.max(0, Math.abs(p.y) - 90)) >= 5))
  assert(wet.props.length + wet.understory.length <= 45000)
  assert(src.terrain.canopy.every(value => value === 0.58))
  src.origin.lng = -121
  const dry = prepareScene(src, variants)
  assert(dry.understory.some(p => p.variant.id === 'dryGrass' && p.height < 0.4))
  assert(dry.understory.every(p => !p.variant.id.endsWith('Fern')))
})

test('forest gains and ground colours are bounded, independent of the sun and reset together', () => {
  const floor = { litter: 0, moss: 0x365133, cut: 0x806042 }
  const base = lightFor()
  const tuned = lightFor({ forestLight: { canopyEV: 4, groundEV: -1, floor } })
  assert.deepEqual(tuned.forestLight, { canopyEV: 2, groundEV: -1, floor })
  assert.deepEqual(tuned.sun, base.sun)
  assert.deepEqual(lightFor({ forestLight: { canopyEV: NaN, floor: { ...floor, moss: -1 } } }).forestLight,
    { canopyEV: 0, groundEV: 0, floor: null })
})

test('the drawings a species may take are its own, its varieties and its young form', () => {
  const variants = ['pine', 'spruce', 'pineYoung', 'pine_v1', 'spruce_v1', 'pine_v2', 'shrub'].map((id) => ({ id }))
  assert.deepEqual(speciesVariants(variants, ['pine']), [0, 3, 5])
  assert.deepEqual(speciesVariants(variants, ['spruce', 'unknown'], ['pine']), [1, 2, 4])
  assert.deepEqual(speciesVariants(variants), [])
})

test('surveyed crowns are packed for the first trees, and a tree without one stays as it was', () => {
  const scene = smallScene()
  const plain = encodeForest(prepareScene(scene, [variant]))
  assert.equal(plain.shaped, 0)
  scene.trees.data.push(...scene.trees.data.slice(0, fields.length))
  scene.trees.data[fields.length] += 5
  scene.trees.count = 2
  scene.trees.profiles = new Float32Array(64)
  const second = scene.trees.profiles.subarray(32)
  second.fill(1)
  second[2] = 1.5 // north reaches further
  second[8 + 16 + 2] = 0.5 // and less of it at the top
  const forest = encodeForest(prepareScene(scene, [variant]))
  const view = new DataView(forest.bytes.buffer)
  assert.equal(forest.trees, 2)
  assert.equal(forest.shaped, 1)
  assert.deepEqual([view.getUint32(36, true), view.getUint32(40, true)], [32, 1])
  assert.equal(view.getFloat32(48, true), scene.trees.data[fields.length], 'the shaped tree is first')
  const crown = forest.bytes.subarray(-32)
  assert.equal(crown[0], 64)
  assert.equal(crown[2], 96)
  assert.equal(crown[8 + 2], 96)
  assert.equal(crown[16 + 2], 48)
  assert.equal(crown[24 + 2], 48, 'the tip follows the top height')
  scene.trees.crownTips = new Float32Array(16).fill(1)
  scene.trees.crownTips[8 + 2] = 2
  assert.equal(encodeForest(prepareScene(scene, [variant])).bytes.at(-32 + 24 + 2), 191, 'unless it has its own')
  scene.trees.crownTips = new Float32Array(8)
  assert.throws(() => prepareScene(scene, [variant]), /crown profiles/)
  delete scene.trees.crownTips
  scene.trees.species = ['snag']
  assert.equal(encodeForest(prepareScene(scene, [{ ...variant, id: 'snag' }])).shaped, 0)
  second[0] = NaN
  assert.throws(() => prepareScene(scene, [variant]), /crown profiles/)
})

test('a scene may name the drawing of a tree, and one not known is drawn as its species', () => {
  const scene = smallScene()
  const named = { ...variant, id: 'survey_1' }
  const drawn = () => new DataView(encodeForest(prepareScene(scene, [variant, named])).bytes.buffer)
  const before = drawn()
  scene.trees.drawingIds = ['survey_1', 'elsewhere']
  scene.trees.drawings = Uint8Array.of(1)
  const after = drawn()
  const changed = [...Array(6).keys()].filter((i) => before.getUint32(48 + i * 4, true) !== after.getUint32(48 + i * 4, true))
  assert.equal(changed.length > 0, true)
  scene.trees.drawings = Uint8Array.of(2)
  assert.deepEqual(new Uint8Array(drawn().buffer), new Uint8Array(before.buffer))
  scene.trees.drawings = Uint8Array.of(1, 1)
  assert.throws(() => prepareScene(scene, [variant, named]), /tree drawings/)
  assert.deepEqual(speciesVariants([variant, named], [], [], ['survey_1']), [1])
})
