import assert from 'node:assert/strict'
import { test } from 'node:test'
import { exampleScene } from './example.mjs'
import { encodeForest, prepareScene } from './scene.mjs'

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
  const count = (world) => world.coarse.filter(({ tile }) => tile === '2/0').length
  assert(count(after) > 1.5 * count(before))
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
  assert(view.getFloat32(logOff + 24, true) > 0.7, 'east-pointing log should have positive up_x')
  assert(Math.abs(view.getFloat32(logOff + 28, true)) < 0.05, 'east-pointing log should have ~0 up_z')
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
