import assert from 'node:assert/strict'
import { test } from 'node:test'
import { FrameQueue, LIVE_CAPABILITIES, MarkQueue, METER_KEY, ShapeQueue, framePoints, meterBoost, meterCap, frameLens, groomedSnowScene, groomedSnowTexture, liveLight,
  frameBared, frameLamps, partTransforms, readMeshes, readShape, rendererWork, shapeChange, skyStars, sceneVariants, loadPackFiles } from './live.mjs'
import { encodeForest, lightFor, nightLightOf, prepareScene } from './scene.mjs'
import { readFile } from 'node:fs/promises'

const camera = { position: [1, 2, 3], bearingDegrees: 90, pitchDegrees: -5, verticalFovDegrees: 58 }
const frame = (id, extra = {}) => ({ type: 'pgmaps-frame', id, camera, near: 0.3, ...extra })
const box = (extra = {}) => ({
  id: 'box',
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
  normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  colors: new Float32Array([1, 0, 0, 1, 0, 0, 1, 0, 0]),
  indices: new Uint32Array([0, 1, 2]),
  ...extra,
})

test('the worker lists every live capability exactly once', async () => {
  const source = await readFile(new URL('./pgmaps-engine.js', import.meta.url), 'utf8')
  const listed = JSON.parse(source.match(/\bconst\s+CAPABILITIES\s*=\s*(\[[\s\S]*?\])/)[1].replaceAll("'", '"'))
  for (const name of LIVE_CAPABILITIES) assert.equal(listed.filter((n) => n === name).length, 1, name)
  // the road view's own capabilities stay as they were, first and in order
  assert.deepEqual(listed.slice(0, 10), ['forest-light-v1', 'packed-arrays', 'packed-arrays-v2', 'stand-components-v1', 'stand-fields-v1',
    'live-tree-tiles-v1', 'tree-tile-route-v1', 'viewing-gap-v1', 'render-options-v1', 'bc-species-v1'])
})

test('frames skip to the newest, ignore late or repeated ids and restart with a new scene', () => {
  const q = new FrameQueue()
  assert.equal(q.take(), null)
  assert(q.offer(frame(1)))
  assert(q.offer(frame(2)))
  assert(q.offer(frame(4)))
  assert.equal(q.skipped, 2)
  assert.equal(q.take().id, 4)
  assert.equal(q.take(), null)
  assert(!q.offer(frame(3)), 'an older frame arriving late is not drawn')
  assert(!q.offer(frame(4)), 'nor one already seen')
  assert(q.offer(frame(5)))
  assert.equal(q.take().id, 5)
  q.reset()
  assert(q.offer(frame(1)), 'a new scene counts from 1 again')
  assert.equal(q.skipped, 0)
})

test('frames without a usable camera are refused', () => {
  const q = new FrameQueue()
  assert(!q.offer({ id: 1 }))
  assert(!q.offer({ id: 1, camera: { ...camera, position: [0, NaN, 0] } }))
  assert(!q.offer({ id: NaN, camera }))
  assert(!q.offer(null))
  const lens = frameLens(frame(1))
  assert.deepEqual(lens, { position: [1, 2, 3], bearingDegrees: 90, pitchDegrees: -5, rollDegrees: 0, verticalFovDegrees: 58 })
  // camera-roll-v1
  assert.equal(frameLens({ id: 1, camera: { ...camera, rollDegrees: 11.5 } }).rollDegrees, 11.5)
  assert.equal(frameLens({ id: 1, camera: { ...camera, rollDegrees: NaN } }).rollDegrees, 0)
  assert.notEqual(lens.position, camera.position)
})

test('moving parts are numbered in the order they appear among the meshes', () => {
  const { meshes, parts, vertices, triangles } = readMeshes([
    box({ id: 'house', instances: new Float32Array(32) }),
    box({ id: 'arm', moving: true }),
    box({ id: 'route', unlit: true }),
    box({ id: 'leg', moving: true, instances: new Float32Array(16), roughness: 0.2 }),
  ])
  assert.equal(parts, 2)
  assert.deepEqual(meshes.map((m) => m.part), [-1, 0, -1, 1])
  assert.deepEqual(meshes.map((m) => m.roughness), [0.9, 0.9, 0.9, 0.2])
  assert.deepEqual(meshes.map((m) => m.unlit), [false, false, true, false])
  // a moving part takes its place from the frames, never from instances
  assert.equal(meshes[3].instances.length, 0)
  assert.equal(meshes[0].instances.length, 32)
  assert.equal(vertices, 12)
  assert.equal(triangles, 2 + 1 + 1 + 1)
})

test('meshes that do not hold together are refused with their id', () => {
  assert.throws(() => readMeshes([box({ indices: new Uint32Array([0, 1, 3]) })]), /box: index 3/)
  assert.throws(() => readMeshes([box({ normals: new Float32Array(6) })]), /three numbers/)
  assert.throws(() => readMeshes([box({ instances: new Float32Array(15) })]), /16 numbers/)
  assert.throws(() => readMeshes([box({ indices: new Uint32Array([0, 1]) })]), /three to a triangle/)
  assert.throws(() => readMeshes({}), /meshes array/)
  // plain arrays (a page that did not use typed arrays) are accepted
  const { meshes } = readMeshes([{ ...box(), positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] }])
  assert(meshes[0].positions instanceof Float32Array && meshes[0].indices instanceof Uint32Array)
})

test('a mesh says what it is made of', () => {
  const patterns = { places: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 1]), table: new Float32Array([0, 1, 1, 0, 1, 0.4, 0.2, 1]) }
  const triangle = { positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], normals: [0, 0, 1, 0, 0, 1, 0, 0, 1], colors: new Array(9).fill(1), indices: [0, 1, 2] }
  const picture = { width: 2, height: 1, metres: 4, data: new Uint8Array(8) }
  const [bricks, paving, plain] = readMeshes([{ ...triangle, patterns }, { ...triangle, picture }, triangle]).meshes
  assert.deepEqual(bricks.patterns, patterns)
  assert.equal(paving.picture.metres, 4)
  assert.ok(!('patterns' in plain) && !('picture' in plain))
  assert.throws(() => readMeshes([{ ...triangle, id: 'wall', patterns: { ...patterns, places: patterns.places.slice(3) } }]), /wall: patterns.places/)
  assert.throws(() => readMeshes([{ ...triangle, id: 'wall', patterns: { ...patterns, table: patterns.table.slice(4) } }]), /wall: 1 names no row/)
  assert.throws(() => readMeshes([{ ...triangle, id: 'road', picture: { ...picture, width: 3 } }]), /road: a picture holds four bytes/)
})

test('a frame without a transform for a part leaves it all zeros, which is not drawn', () => {
  const t = partTransforms(new Float32Array(Array.from({ length: 16 }, (_, i) => i + 1)), 3)
  assert.equal(t.length, 48)
  assert.equal(t[15], 16)
  assert(t.subarray(16).every((v) => v === 0))
  assert.equal(partTransforms(undefined, 2).length, 32)
  assert(partTransforms([NaN, ...Array(15).fill(1)], 1)[0] === 0)
  assert.equal(partTransforms(new Float32Array(64), 2).length, 32)
  assert.equal(framePoints(new Float32Array(12)).length, 10)
  assert.equal(framePoints(undefined).length, 0)
})

test('groomed snow becomes a share and a doubled across-angle that filters either way along the line', () => {
  const runs = { west: -4, south: -2, spacing: 2, columns: 3, rows: 2, groomed: new Float32Array([0, 0.5, 1, 1, NaN, 2]),
    across: new Float32Array([NaN, 0, 90, 270, 10, 45]) }
  const t = groomedSnowTexture(runs)
  assert.deepEqual([t.west, t.south, t.spacing, t.columns, t.rows], [-4, -2, 2, 3, 2])
  const px = (i) => Array.from(t.rgba.subarray(i * 4, i * 4 + 4))
  assert.deepEqual(px(0), [0, 128, 128, 255])         // off the runs
  assert.deepEqual(px(1), [128, 255, 128, 255])       // across north: cos 0 = 1
  assert.deepEqual(px(2), [255, 0, 128, 255])         // across east: cos 180° = -1
  assert.deepEqual(px(3), px(2))                      // west and east are the same line
  assert.equal(px(4)[0], 0)                           // an unknown share is off the runs
  assert.equal(px(5)[0], 255)                         // shares are clamped to 1
  assert.deepEqual(px(5).slice(1, 3), [128, 255])     // 45°: sin 90° = 1
  assert.equal(groomedSnowTexture({ ...runs, groomed: new Float32Array(5) }), null)
  assert.equal(groomedSnowTexture({ ...runs, spacing: 0 }), null)
  assert.equal(groomedSnowTexture(undefined), null)
  // without across the grooves have no direction but the snow is still groomed
  assert.deepEqual(Array.from(groomedSnowTexture({ ...runs, across: undefined }).rgba.subarray(8, 12)), [255, 128, 128, 255])
})

test('generated ground plants are buried only under groomed snow', () => {
  const variants = [
    { id: 'spruce', kind: 0, width: 6, height: 16 },
    { id: 'dryGrass', kind: 3, width: 3, height: 0.55 },
    { id: 'meadowGrass', kind: 3, width: 3, height: 0.6 },
    { id: 'huckleberry', kind: 2, width: 1, height: 0.8 },
  ]
  const side = 41
  const scene = {
    format: 'pgmaps-forest-scene', version: 1,
    origin: { lng: -115.8, lat: 49.5, elevationMeters: 900 },
    terrain: { west: -200, south: -200, spacing: 10, columns: side, rows: side, heights: Array(side * side).fill(900), canopy: Array(side * side).fill(0) },
    trees: { fields: ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone'], species: ['spruce'], data: [0, 10, 900, 0, 20, 5, 0.5], count: 1 },
    camera: { position: [0, 0, 902], bearingDegrees: 0, pitchDegrees: 0, verticalFovDegrees: 58 },
    treeRadiusMeters: 200,
  }
  const runs = { west: -200, south: -200, spacing: 10, columns: side, rows: side, groomed: new Float32Array(side * side) }
  const plain = prepareScene(scene, variants)
  assert(plain.grass.length + plain.understory.length > 0, 'the road view grows its carpet here')
  assert.equal(groomedSnowScene(scene), false)
  for (const variant of [{ ...scene, snowRuns: runs }, { ...scene, environment: { ground: 'snow' } }]) {
    const same = prepareScene(variant, variants)
    assert.equal(same.grass.length, plain.grass.length)
    assert.deepEqual(encodeForest(same).bytes, encodeForest(plain).bytes)
  }
  const snowy = { ...scene, snowRuns: runs, environment: { ground: 'snow' } }
  assert(groomedSnowScene(snowy))
  const buried = prepareScene(snowy, variants)
  assert.equal(buried.grass.length + buried.understory.length + buried.props.length, 0)
  assert.equal(buried.detailed.length, 1, 'the scene’s own trees still stand')
  assert.equal(encodeForest(buried).count, 1)
})

const marksOf = (...values) => new Float32Array(values)

test('every frame message presses its marks in order, drawn or skipped', () => {
  const q = new MarkQueue()
  const frames = new FrameQueue()
  for (const [id, marks] of [[1, marksOf(0, 0, 1, 0, 0.05, 1)], [2, marksOf(1, 0, 2, 0, 0.05, 1)], [3, undefined], [4, marksOf(2, 0, 3, 0, 0.1, 0.5, 9)]]) {
    const f = frame(id, marks ? { marks } : {})
    q.push(f)
    frames.offer(f)
  }
  // only frame 4 is drawn; frames 1 and 2 were skipped but their marks still count, in order
  assert.equal(frames.take().id, 4)
  const { clear, marks } = q.take()
  assert.equal(clear, false)
  assert.deepEqual(marks, marksOf(0, 0, 1, 0, 0.05, 1, 1, 0, 2, 0, 0.05, 1, 2, 0, 3, 0, 0.1, 0.5))
  assert.equal(q.take().marks.length, 0, 'taken marks are pressed once')
  assert(!q.push(frame(4, { marks: marksOf(9, 9, 9, 9, 1, 1) })), 'a repeated id presses nothing twice')
  assert.equal(q.take().marks.length, 0)
})

test('clearMarks forgets what came before it, not what comes with or after it', () => {
  const q = new MarkQueue()
  q.push(frame(1, { marks: marksOf(0, 0, 1, 0, 0.05, 1) }))
  q.push(frame(2, { clearMarks: true, marks: marksOf(5, 5, 6, 5, 0.05, 1) }))
  q.push(frame(3, { marks: marksOf(6, 5, 7, 5, 0.05, 1) }))
  const { clear, marks } = q.take()
  assert.equal(clear, true)
  assert.deepEqual(marks, marksOf(5, 5, 6, 5, 0.05, 1, 6, 5, 7, 5, 0.05, 1))
  assert.equal(q.take().clear, false, 'a clear is passed on once')
})

test('a new scene starts marks and shapes afresh', () => {
  const q = new MarkQueue()
  q.push(frame(7, { marks: marksOf(0, 0, 1, 0, 0.05, 1) }))
  q.reset()
  assert.equal(q.take().marks.length, 0)
  assert(q.push(frame(1, { marks: marksOf(0, 0, 1, 0, 0.05, 1) })), 'ids count from 1 again')
  const shapes = new ShapeQueue()
  shapes.offer([{ id: 'flag', positions: new Float32Array(3) }])
  shapes.reset()
  assert.equal(shapes.take().length, 0)
})

test('shapes keep the newest for each mesh across skipped frames', () => {
  const q = new ShapeQueue()
  const a1 = { id: 'a', positions: new Float32Array(9) }, a2 = { id: 'a', positions: new Float32Array(9).fill(1) }
  const b1 = { id: 'b', positions: new Float32Array(3) }
  q.offer([a1, b1])
  q.offer([a2])
  q.offer(undefined)
  const taken = q.take()
  assert.deepEqual(taken.map((s) => s.id).sort(), ['a', 'b'])
  assert.equal(taken.find((s) => s.id === 'a'), a2)
  assert.equal(q.take().length, 0, 'a shape stays drawn without being sent again')
})

test('shapes find their mesh by id and are refused, with the reason, when they do not fit', () => {
  const { shapes, meshes } = readMeshes([box({ id: 'still' }), box({ id: 'flag', reshaped: true }), box({ id: 'cape', reshaped: true, moving: true })])
  assert.deepEqual([...shapes.keys()], ['flag', 'cape'])
  assert.equal(meshes[1].reshaped, true)
  const ok = readShape({ id: 'cape', positions: new Float32Array(9) }, shapes)
  assert.equal(ok.index, 2)
  assert.equal(ok.normals.length, 0, 'no normals: the engine works out flat ones')
  assert.equal(readShape({ id: 'flag', positions: new Float32Array(9), normals: new Float32Array(9) }, shapes).normals.length, 9)
  assert.match(readShape({ id: 'flag', positions: new Float32Array(12) }, shapes).error, /flag: a shape of 4 vertices for a mesh of 3/)
  assert.match(readShape({ id: 'flag', positions: new Float32Array(9), normals: new Float32Array(3) }, shapes).error, /1 normals for 3 vertices/)
  assert.match(readShape({ id: 'still', positions: new Float32Array(9) }, shapes).error, /no reshaped mesh "still"/)
  assert.match(readShape({ id: 'nothing', positions: new Float32Array(9) }, shapes).error, /no reshaped mesh/)
  assert.match(readShape({ id: 'flag', positions: new Float32Array([0, NaN, 0, 0, 0, 0, 0, 0, 0]) }, shapes).error, /not a finite number/)
  assert.match(readShape({ id: 'flag', positions: 'oops' }, shapes).error, /Float32Array/)
})

test('a road view without the new environment fields keeps its light exactly', () => {
  const env = { sunPosition: { azimuthDegrees: 180, elevationDegrees: 30 }, cloudCover: 0.4, ground: 'snow', weather: 'clear' }
  const road = lightFor(env)
  assert.deepEqual(lightFor(env, { live: false }), road)
  assert.equal(road.live, undefined)
  const extra = liveLight(env, road, false)
  assert.equal(extra.on, false, 'nothing turns the live light on')
  assert.deepEqual(extra, { on: false, canopySnow: 0, skyScale: 1, weather: 0, windEast: 0, windSouth: 0, cloudGrey: 0, skyDome: 1, sun: [1, 1, 1], sky: [1, 1, 1] })
})

test('canopySnow and the light colours are read, bounded, and turn the live light on', () => {
  const env = { canopySnow: 1.7, sunColour: [1.2, 0.9, 0.7], skyColour: [0.8, 0.9, 1.1] }
  const extra = liveLight(env, lightFor(env), false)
  assert.equal(extra.on, true)
  assert.equal(extra.canopySnow, 1)
  assert.deepEqual(extra.sun, [1.2, 0.9, 0.7])
  assert.deepEqual(extra.sky, [0.8, 0.9, 1.1])
  // malformed colours are ignored rather than half applied
  const bad = liveLight({ sunColour: [1, 1], skyColour: [1, -1, 1], canopySnow: 'heavy' }, lightFor({}), false)
  assert.deepEqual(bad, { on: false, canopySnow: 0, skyScale: 1, weather: 0, windEast: 0, windSouth: 0, cloudGrey: 0, skyDome: 1, sun: [1, 1, 1], sky: [1, 1, 1] })
})

test('a live scene is dark at night, loses its hard sun under cloud and wets meshes in rain', () => {
  const at = (elevationDegrees, extra = {}) => ({ sunPosition: { azimuthDegrees: 200, elevationDegrees }, cloudCover: 0, ...extra })
  const day = lightFor(at(35), { live: true })
  const dusk = lightFor(at(-4), { live: true })
  const night = lightFor(at(-25), { live: true })
  assert(day.intensity > 3 && day.live.skyScale === 1)
  assert.equal(dusk.intensity, 0)
  assert(dusk.live.skyScale < 0.6 && dusk.live.skyScale > night.live.skyScale)
  assert(night.live.skyScale < 0.02, 'night has only a trace of sky light')
  assert(lightFor(at(1), { live: true }).intensity < lightFor(at(4), { live: true }).intensity, 'the sun fades as it sets')
  const overcast = lightFor(at(35, { weather: 'overcast', cloudCover: 1 }), { live: true })
  assert.equal(overcast.intensity, 0, 'overcast: no direct sun, so no hard shadow')
  assert(overcast.live.skyScale > 1 && overcast.live.cloudGrey === 1, 'a brighter, greyer sky')
  // 'daylight' lifts a night clock to a lit sky, as it does for a road view
  assert(lightFor({ ...at(-25), sun: 'daylight' }, { live: true }).live.skyScale > 0.9)
  assert.equal(liveLight({ weather: 'rain' }, overcast, true).weather, 1)
  assert.equal(liveLight({ weather: 'snow' }, overcast, true).weather, 2)
  assert.equal(liveLight({ weather: 'rain' }, overcast, false).weather, 0, 'only a live scene weathers its meshes')
  const live = liveLight({ skyColour: [2, 1, 1], windMs: 6 }, overcast, true)
  assert(live.on && live.sky[0] === 2 && live.cloudGrey === 1, 'the page\'s sky colour and the cloud\'s grey both reach the shader')
  assert.equal(live.windEast, 6, 'falling snow and rain slant with the wind (from the west: no direction is sent)')
  assert(night.live.skyDome < 0.1 && day.live.skyDome === 1, 'the sky dome dims at night too')
})

test('auto exposure holds daylight to the horizon and lets twilight and night fall dark', () => {
  const at = (elevationDegrees, extra = {}) => ({ sunPosition: { azimuthDegrees: 200, elevationDegrees }, cloudCover: 0, exposure: 'auto', ...extra })
  const exposure = (el, extra) => lightFor(at(el, extra), { live: true }).exposure
  // sunlit snow facing the sun, times the exposure, stays just under white from a high sun to the horizon
  const lit = (el) => {
    const l = lightFor(at(el), { live: true })
    const facing = Math.max(0, Math.sin((el + 18) * Math.PI / 180))
    return 0.75 * (l.intensity / Math.PI * facing + 0.197 * l.live.skyScale) * l.exposure
  }
  for (const el of [60, 30, 8]) assert(Math.abs(lit(el) - 1) < 0.02, `daylight at ${el} degrees: ${lit(el)}`)
  // with the sun low the view lies in its long shadows: snow lit by the sky alone is shown daylit
  const aces = (x) => Math.min(1, Math.max(0, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)))
  const shade = (el) => {
    const l = lightFor(at(el), { live: true })
    const c = [0.13, 0.2, 0.36].map((v) => aces(0.75 * v * l.live.skyScale * l.exposure) ** (1 / 2.2))
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
  }
  assert(Math.abs(shade(3) - 0.73) < 0.01, `open shade at 3 degrees: ${shade(3)}`)
  // level snow in the sun (most of a view in daylight) is shown darker as the sun sinks, all the way down
  const level = (el) => {
    const l = lightFor(at(el), { live: true })
    const sun = Math.max(0, Math.sin(el * Math.PI / 180)) * l.intensity / Math.PI
    const c = [0.13, 0.2, 0.36].map((v, i) => aces(0.75 * (v * l.live.skyScale + [1, 0.92, 0.8][i] * sun) * l.exposure) ** (1 / 2.2))
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
  }
  const heights = [60, 30, 15, 8, 5, 3, 2, 1, 0, -1, -3, -6, -9, -12]
  heights.slice(1).forEach((el, i) => assert(level(el) <= level(heights[i]) + 1e-9, `brightness falls from ${heights[i]} to ${el} degrees`))
  assert.equal(exposure(-6), exposure(3), 'the exposure is held below 3 degrees')
  for (const [el, low, high] of [[0, 0.55, 0.7], [-3, 0.33, 0.5], [-6, 0.18, 0.32], [-12, 0, 0.08]]) {
    assert(shade(el) > low && shade(el) < high, `${el} degrees: ${shade(el)}`)
  }
  // the page's colours are light like any other: dimmer tints, a longer exposure
  assert(exposure(3, { sunColour: [1, 0.55, 0.29], skyColour: [0.55, 0.46, 0.83] }) > exposure(3))
  assert.equal(exposure(10, { exposureStops: 1 }), 2 * exposure(10))
  // without the field, or in a road view, exposure is as before
  assert.equal(lightFor({ ...at(3), exposure: undefined }, { live: true }).exposure, lightFor({ sunPosition: { azimuthDegrees: 200, elevationDegrees: 3 }, cloudCover: 0 }, { live: true }).exposure)
  assert.deepEqual(lightFor(at(3)), lightFor({ ...at(3), exposure: undefined }))
})

test('the meter raises the shaded view of a low sun to daylight, and leaves day, twilight and night alone', () => {
  // a view lit by the sky alone, its picture metered at a tenth of the key
  const dim = METER_KEY / 10
  assert.equal(meterBoost(dim, 1, 30), 1, 'a high sun: the exposure from the sun stands')
  assert.equal(meterBoost(dim, 1, 8), 1)
  assert.equal(meterBoost(dim, 1, 3), 3, 'the sun 3 degrees up: raised, at most 3 times')
  assert(meterBoost(dim, 1, 6) > 1 && meterBoost(dim, 1, 6) < 3)
  assert.equal(meterBoost(dim, 1, 0), 1, 'none at the horizon')
  assert.equal(meterBoost(dim, 1, -3), 1, 'twilight falls dark')
  assert.equal(meterBoost(dim, 1, -30), 1)
  assert.equal(meterBoost(METER_KEY * 2, 1, 3), 1, 'never lowered')
  assert.equal(meterBoost(METER_KEY / 2, 1, 3), 2, 'only as far as the key')
  assert.equal(meterBoost(NaN, 1, 3), 1, 'no reading yet: no change')
  for (let e = -5; e < 12; e += 0.25) assert(meterCap(e) >= 1 && meterCap(e) <= 3)
})

const moonAt = (sun, extra = {}) => ({ sunPosition: { azimuthDegrees: 300, elevationDegrees: sun }, cloudCover: 0, exposure: 'auto',
  nightLight: { elevationDegrees: 35, azimuthDegrees: 170, strength: 1 }, ...extra })

test('without nightLight, or in a road view, the night is exactly as before', () => {
  const plain = { sunPosition: { azimuthDegrees: 300, elevationDegrees: -30 }, cloudCover: 0, exposure: 'auto' }
  const live = lightFor(plain, { live: true })
  assert.equal(live.moon, undefined)
  assert.deepEqual(live.light, { azimuth: 300, elevation: -30 })
  for (const nightLight of [undefined, null, {}, { elevationDegrees: 35, azimuthDegrees: 170, strength: 0 }, { elevationDegrees: NaN, azimuthDegrees: 170, strength: 1 }]) {
    assert.deepEqual(lightFor({ ...plain, nightLight }, { live: true }), live, JSON.stringify(nightLight))
  }
  // a road view is never sent it, and would ignore it
  assert.deepEqual(lightFor({ ...plain, nightLight: { elevationDegrees: 35, azimuthDegrees: 170, strength: 1 } }), lightFor(plain))
  assert.equal(liveLight(plain, live, true).sun.join(), '1,1,1')
})

test('nightLight is read and bounded', () => {
  assert.deepEqual(nightLightOf({ elevationDegrees: 120, azimuthDegrees: 370, strength: 3 }), { elevationDegrees: 90, azimuthDegrees: 10, strength: 1 })
  assert.deepEqual(nightLightOf({ elevationDegrees: 20, azimuthDegrees: -90, strength: 0.4 }), { elevationDegrees: 20, azimuthDegrees: 270, strength: 0.4 })
  assert.equal(nightLightOf({ elevationDegrees: 20, azimuthDegrees: 10, strength: -1 }), null)
  assert.equal(nightLightOf({ elevationDegrees: 20, azimuthDegrees: 10 }), null)
  assert.equal(nightLightOf('moon'), null)
})

// the display luma of level snow lit by the sky and the moon (`moonElevation`), and of snow in the moon's shadow
const aces = (x) => Math.min(1, Math.max(0, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)))
function snowLumas(l, { skyColour = [1, 1, 1], moonElevation = 35, cloud = 0 } = {}) {
  const grey = [1.45, 1, 0.6].map((v) => 1 + (v - 1) * cloud * cloud)
  const shown = (moon) => {
    const c = [0.13, 0.2, 0.36].map((v, i) => aces(0.75 * (v * skyColour[i] * grey[i] * l.live.skyScale
      + moon * [0.7, 0.82, 1][i] * l.intensity / Math.PI * Math.sin(moonElevation * Math.PI / 180)) * l.exposure) ** (1 / 2.2))
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
  }
  return { lit: shown(l.moon?.up ? 1 : 0), shade: shown(0) }
}

test('the moon takes over once the sun is down, casts the light at strength and fades under cloud', () => {
  const day = lightFor(moonAt(10), { live: true })
  assert.equal(day.moon, undefined, 'nothing while the sun is up')
  assert.deepEqual(day.light, { azimuth: 300, elevation: 10 })
  assert.equal(lightFor(moonAt(0), { live: true }).moon, undefined, 'nor with the sun on the horizon')
  const night = lightFor(moonAt(-30), { live: true })
  assert(night.moon.up && night.intensity > 0)
  assert.deepEqual(night.light, { azimuth: 170, elevation: 35 }, 'the light comes from the moon')
  assert.equal(night.moon.strength, 1)
  assert.equal(lightFor(moonAt(-6), { live: true }).moon.strength, 1, 'all of it with the sun 6 degrees under')
  assert(Math.abs(lightFor(moonAt(-0.5), { live: true }).moon.strength - 0.5) < 1e-9, 'half way in, just under the horizon')
  // under cloud: no moon shadows, a glow instead
  const cloudy = lightFor(moonAt(-30, { weather: 'overcast', cloudCover: 1 }), { live: true })
  assert.equal(cloudy.intensity, 0)
  assert.equal(cloudy.moon.disc, 0)
  assert(cloudy.live.skyScale > lightFor({ ...moonAt(-30, { weather: 'overcast', cloudCover: 1 }), nightLight: undefined }, { live: true }).live.skyScale)
  assert(lightFor(moonAt(-30, { cloudCover: 0.5 }), { live: true }).intensity < night.intensity)
  // a moon below the horizon lights only the sky
  const set = lightFor(moonAt(-30, { nightLight: { elevationDegrees: -5, azimuthDegrees: 170, strength: 1 } }), { live: true })
  assert.equal(set.intensity, 0)
  assert(!set.moon.up && set.live.skyScale > 0.02)
  // its own cool colour while it lights the scene; the page's colours stay on the sun
  const tinted = liveLight({ ...moonAt(-30), sunColour: [1, 0.5, 0.2] }, night, true)
  assert(tinted.sun[2] > tinted.sun[0], 'blue-white')
})

test('a moonlit night shows its snow at set lumas, in proportion to the strength, whatever the moon height or sky colour', () => {
  for (const skyColour of [[1, 1, 1], [0.55, 0.65, 1]]) {
    for (const moonElevation of [25, 35, 44, 60]) {
      const nightLight = { elevationDegrees: moonElevation, azimuthDegrees: 170, strength: 1 }
      const full = snowLumas(lightFor(moonAt(-30, { skyColour, nightLight }), { live: true }), { skyColour, moonElevation })
      assert(Math.abs(full.lit - 0.57) < 0.01, `moonlit snow ${full.lit}`)
      assert(Math.abs(full.shade - 0.26) < 0.01, `snow in the moon's shadow ${full.shade}`)
      // the page's moon (0.85): moonlit snow about 125 of 255, its shadow about 55
      const page = snowLumas(lightFor(moonAt(-30, { skyColour, nightLight: { ...nightLight, strength: 0.85 } }), { live: true }), { skyColour, moonElevation })
      assert(Math.abs(page.lit * 255 - 123) < 3 && Math.abs(page.shade * 255 - 56) < 3, JSON.stringify(page))
      const weak = snowLumas(lightFor(moonAt(-30, { skyColour, nightLight: { ...nightLight, strength: 0.3 } }), { live: true }), { skyColour, moonElevation })
      assert(Math.abs(weak.lit / full.lit - 0.3) < 0.02, `a weak moon shows the snow in proportion: ${weak.lit / full.lit}`)
    }
    // full cloud: a shadowless glow, brighter than the clear night's shade
    const cloudy = snowLumas(lightFor(moonAt(-30, { skyColour, weather: 'overcast', cloudCover: 1, nightLight: { elevationDegrees: 44, azimuthDegrees: 170, strength: 0.85 } }), { live: true }), { skyColour, moonElevation: 44, cloud: 1 })
    assert(Math.abs(cloudy.lit - cloudy.shade) < 1e-6 && Math.abs(cloudy.lit * 255 - 63) < 3, JSON.stringify(cloudy))
  }
  // a moon lower than 20 degrees is metered as if 20 degrees up
  const low = lightFor(moonAt(-30, { nightLight: { elevationDegrees: 10, azimuthDegrees: 170, strength: 1 } }), { live: true })
  assert(Math.abs(snowLumas(low, { moonElevation: 20 }).lit - 0.57) < 0.01)
})

test('twilight falls to the moonlit night without dipping under it', () => {
  let last = Infinity
  const night = snowLumas(lightFor(moonAt(-30), { live: true }))
  for (let sun = 0; sun >= -30; sun -= 0.5) {
    const l = lightFor(moonAt(sun), { live: true })
    const { lit, shade } = snowLumas(l)
    assert(lit <= last + 1e-6, `brightness rises at ${sun}`)
    assert(lit >= night.lit - 1e-3 && shade >= night.shade - 1e-3, `under the moonlit night at ${sun}`)
    if (sun <= -9) assert(Math.abs(lit - night.lit) < 0.01, `at the night's level by -9 (${sun})`)
    last = lit
  }
  // twilight brighter than the moon keeps its own light: the moon adds none at -1
  assert.equal(lightFor(moonAt(-1), { live: true }).intensity, 0)
})

test('near trees that arrive are put in whatever else the picture does, metering its light included', () => {
  const nothing = { newScene: false, resize: false, shadersChanged: false, nearArrived: false }
  assert.equal(rendererWork(nothing), null)
  assert.equal(rendererWork({ ...nothing, nearArrived: true }), 'refresh')
  for (const key of ['newScene', 'resize', 'shadersChanged']) {
    assert.equal(rendererWork({ ...nothing, [key]: true }), 'start')
    assert.equal(rendererWork({ ...nothing, [key]: true, nearArrived: true }), 'start')
  }
  // a picture that meters its exposure is told nothing different: metering is no part of the question
  assert.equal(rendererWork({ ...nothing, nearArrived: true, metering: true }), 'refresh')
})

test('a live scene follows its lens without starting the renderer again', () => {
  const shape = { width: 1280, height: 720, fov: 58 }
  assert.equal(shapeChange(undefined, shape, true), 'size')
  assert.equal(shapeChange(shape, { ...shape }, true), null)
  assert.equal(shapeChange(shape, { ...shape, fov: 57.9 }, true), 'lens')
  assert.equal(shapeChange(shape, { ...shape, fov: 16 }, true), 'lens')
  assert.equal(shapeChange(shape, { ...shape, width: 1279, fov: 16 }, true), 'size')
  // a road view does as it always did
  assert.equal(shapeChange(shape, { ...shape, fov: 57.9 }, false), 'size')
})

test('a clear moonlit sky is a deep navy, in proportion to the moon and gone under cloud', () => {
  const at = (nightLight, cloudCover = 0, live = true) => lightFor({ sunPosition: { elevationDegrees: -25, azimuthDegrees: 320 }, exposure: 'auto', cloudCover, ...(nightLight ? { nightLight } : {}) }, { live })
  const moon = (strength) => ({ elevationDegrees: 40, azimuthDegrees: 140, strength })
  const aces = (x) => Math.min(1, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
  const clear = at(moon(0.85))
  const shown = clear.moonSky.slice(0, 3).map((c) => Math.round(255 * aces(c * clear.exposure) ** (1 / 2.2)))
  assert.deepEqual(shown, [0x04, 0x0a, 0x26])
  assert.ok(clear.moonSky[3] > 1, 'lifting towards the horizon')
  assert.ok(clear.live.skyDome < at().live.skyDome, 'in place of the night sky, not on top of it')
  assert.ok(Math.abs(at(moon(0.425)).moonSky[2] * 2 - clear.moonSky[2]) < 1e-9)
  assert.deepEqual(at(moon(0.85), 1).moonSky.slice(0, 3), [0, 0, 0])
  assert.equal(at(moon(0.85), 1).live.skyDome, at(undefined, 1).live.skyDome)
  assert.deepEqual(at().moonSky, [0, 0, 0, 1], 'none without a moon')
  assert.equal(at(moon(0.85), 0, false).moonSky, undefined, 'nor in a road view')
})

test('a frame carries at most four whole lamps; without the field there are none', () => {
  const lamp = [1, 2, 3, 0, 1, 0, 1, 0.9, 0.8, 1, 60, 28]
  assert.equal(frameLamps(undefined).length, 0)
  assert.equal(frameLamps(null).length, 0)
  assert.equal(frameLamps('lamp').length, 0)
  assert.deepEqual([...frameLamps(Float32Array.from(lamp))], [...Float32Array.from(lamp)])
  assert.equal(frameLamps([...lamp, 5, 6, 7]).length, 12)
  assert.equal(frameLamps(Float32Array.from(Array.from({ length: 6 }, () => lamp).flat())).length, 48)
})

test('bare places are whole and at most 32; a frame without the field says nothing of them', () => {
  const place = [10, 20, 1.5, 905, 1]
  assert.equal(frameBared(undefined), null)
  assert.equal(frameBared(null), null)
  assert.equal(frameBared([]).length, 0, 'an empty list clears them')
  assert.deepEqual([...frameBared([...place, 1, 2])], place)
  assert.equal(frameBared(Float32Array.from(Array.from({ length: 40 }, () => place).flat())).length, 160)
})

test('a lamp is the light of the night near it, and nothing by day', () => {
  const env = (elevationDegrees, more = {}) => ({ sunPosition: { elevationDegrees, azimuthDegrees: 200 }, exposure: 'auto', cloudCover: 0, ground: 'snow', ...more })
  const lamp = (e) => lightFor(e, { live: true })
  for (const elevation of [1, 5, 30]) assert.equal(lamp(env(elevation)).lampLight, 0)
  // coming in through dusk
  let last = 0
  for (const elevation of [0, -1, -2, -3, -4, -5, -6]) {
    const { lampLight, exposure } = lamp(env(elevation))
    assert.ok(lampLight * exposure > last)
    last = lampLight * exposure
  }
  assert.ok(lamp(env(0.5)).lampLight * lamp(env(0.5)).exposure < 0.1, 'too little before sunset to move the light meter')
  // and it shows the same whatever the night is exposed for; the page's own stops brighten it as the rest
  const clear = lamp(env(-20)), cloudy = lamp(env(-20, { cloudCover: 1 })), stops = lamp(env(-20, { exposureStops: 1 }))
  assert.ok(clear.exposure !== cloudy.exposure)
  assert.ok(Math.abs(clear.lampLight * clear.exposure - cloudy.lampLight * cloudy.exposure) < 1e-9)
  assert.ok(Math.abs(stops.lampLight - clear.lampLight) < 1e-9)
  // well above a full moon's on the same snow
  const moon = lamp(env(-20, { nightLight: { elevationDegrees: 40, azimuthDegrees: 100, strength: 1 } }))
  assert.ok(moon.lampLight > 3 * moon.intensity)
  assert.equal(lightFor(env(-20)).lampLight, undefined, 'a road view has no lamps')
})

test('stars are read whole, at most 2048, and come out from -4 to -12 degrees', () => {
  assert.equal(skyStars(undefined).length, 0)
  assert.equal(skyStars(new Float32Array(13)).length, 10)
  assert.equal(skyStars(new Float32Array(5 * 3000)).length, 5 * 2048)
  const light = (elevationDegrees) => lightFor({ sunPosition: { elevationDegrees, azimuthDegrees: 200 }, exposure: 'auto' }, { live: true })
  for (const elevation of [20, 0, -4]) assert.equal(light(elevation).starLight, 0)
  const shown = [-5, -7, -9, -12].map((e) => light(e).starLight * light(e).exposure)
  for (let i = 1; i < shown.length; i++) assert.ok(shown[i] > shown[i - 1])
  assert.ok(Math.abs(light(-12).starLight * light(-12).exposure - light(-40).starLight * light(-40).exposure) < 1e-9)
  assert.equal(lightFor({ sunPosition: { elevationDegrees: -30, azimuthDegrees: 0 } }).starLight, undefined, 'a road view draws none')
})

test('an unstreamed snow window needs just its own models, with pack indices preserved', () => {
  const variants = [{}, {}, {}, {}, {}]
  const stem = index => ({ variant: { index } })
  const prepared = { scene: { snowRuns: {}, environment: { ground: 'snow' } },
    detailed: [stem(4), stem(4)], coarse: [stem(2)], props: [stem(3)], understory: [], grass: [] }
  assert.deepEqual(sceneVariants(prepared, variants), [4, 2, 3])
  prepared.detailed = [stem(1)]
  assert.deepEqual(sceneVariants(prepared, variants), [1, 2, 3])
  prepared.scene.liveTreeTiles = {}
  assert.deepEqual(sceneVariants(prepared, variants), [0, 1, 2, 3, 4])
  prepared.scene = {}
  assert.deepEqual(sceneVariants(prepared, variants), [0, 1, 2, 3, 4])
})

test('model reads run in a bounded pool and account for every successful file', async () => {
  const seen = new Set(), progress = []
  let active = 0, peak = 0
  await loadPackFiles(Array.from({ length: 17 }, (_, i) => i), async i => {
    peak = Math.max(++active, peak)
    await Promise.resolve()
    seen.add(i)
    --active
  }, (done, total) => progress.push([done, total]))
  assert.equal(seen.size, 17)
  assert.equal(peak, 6)
  assert.deepEqual(progress.at(-1), [17, 17])
  await assert.rejects(loadPackFiles(['missing'], async () => { throw Error('missing') }, () => {}), /missing/)
})
