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
