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
