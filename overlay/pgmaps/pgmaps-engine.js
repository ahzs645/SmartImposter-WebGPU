import init, { Harness, take_errors, unbrotli } from './pkg/si_web_harness.js'
import { encodeForest, prepareScene } from './scene.mjs'

const ENGINE = 'smartimposter'
const CAPABILITIES = ['packed-arrays', 'packed-arrays-v2', 'stand-components-v1', 'stand-fields-v1',
  'live-tree-tiles-v1', 'tree-tile-route-v1', 'viewing-gap-v1', 'render-options-v1', 'bc-species-v1']
const TECHNIQUE = 'forest'
const MAX_PIXELS = 1_300_000
const SETTLE_SAMPLES = 16
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
const assetUrl = (name) => new URL('assets/' + name, import.meta.url)
const send = (type, data = {}, transfer = []) => self.postMessage({ type, engine: ENGINE, ...data }, transfer)
const trace = (stage, detail) => send('pgmaps-engine-trace', { stage, detail })

async function checkedFetch(resource) {
  const response = await fetch(resource)
  if (!response.ok) throw new Error('Could not load ' + resource.pathname.split('/').pop() + ' (' + response.status + ').')
  return response
}

async function loadAssets(harness) {
  const asset = await (await checkedFetch(assetUrl('manifest.json'))).json()
  const load = async (name) => {
    const bytes = new Uint8Array(await (await checkedFetch(assetUrl(name + '.br'))).arrayBuffer())
    const length = asset.files[name]
    // Servers that infer Content-Encoding from the extension hand fetch the already decoded bytes.
    const magic = {
      atlas: 'SIAT', near: 'SINR', plants: 'SIPL', spray: 'SISP',
    }[name.split(/[_.]/)[0]]
    if (bytes.length === length && String.fromCharCode(...bytes.subarray(0, 4)) === magic) return bytes
    try {
      return unbrotli(bytes, length)
    } catch (error) {
      throw new Error('Could not decode ' + name + ': ' + error, { cause: error })
    }
  }
  harness.load_plants(await load('plants.bin'), TECHNIQUE)
  const flatMaterial = Uint8Array.of(83, 73, 84, 88, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
  globalThis.siFiles = new Map()
  if (asset.files['spray.bin']) globalThis.siFiles.set('packs/pgmaps/spray.bin', await load('spray.bin'))
  // Two variants at a time keep the browser from holding every decompressed atlas on the JS heap.
  for (let group = 0; group < asset.variants.length; group += 2) {
    await Promise.all(asset.variants.slice(group, group + 2).map(async (variant, offset) => {
      const index = group + offset
      const tag = String(index).padStart(2, '0')
      const [atlas, mesh] = await Promise.all([load('atlas_' + tag + '.bin'), load('near_' + tag + '.bin')])
      harness.load_atlas(index, atlas)
      globalThis.siFiles.set('packs/pgmaps/near_' + tag + '.bin', mesh)
      globalThis.siFiles.set('packs/pgmaps/tex_' + variant.id + '.bin', flatMaterial)
    }))
  }
  return asset
}

function lightFor(env = {}) {
  const asked = env.sunPosition ?? { azimuthDegrees: 155, elevationDegrees: 35 }
  const drawnElevation = env.sun === 'daylight' ? Math.max(6, asked.elevationDegrees) : asked.elevationDegrees
  const cloud = env.cloudCover ?? 0.25
  const visibility = env.visibilityKm ?? 55
  const intensity = drawnElevation > 0 ? (0.9 + 3.7 * Math.sqrt(Math.sin(drawnElevation * Math.PI / 180))) * (1 - 0.72 * cloud) : 0
  const exposure = 1.35 * 2 ** (env.exposureStops ?? 0)
  const sun = { elevation: asked.elevationDegrees, azimuth: asked.azimuthDegrees, drawnElevation, drawnAzimuth: asked.azimuthDegrees, exposure }
  return {
    sun, intensity, exposure, cloud, snow: env.ground === 'snow' ? 1 : 0,
    extinction: visibility >= 1000 ? 0 : 3.912 / (Math.max(0.1, visibility) * 1000),
    wind: env.windMs ?? 1,
  }
}

let canvas, viewport, harness, assetPromise
let requestedScene, scene, camera, environment, appliedEnvironment
let asset, bufferedForest, frameShape, pendingTiles, tiles = new Map()
let revision = 0, renderedRevision = -1, samples = 0, lastFrameAt = -Infinity, lastStatsAt = 0
let frameTime = 0, frames = 0, gpuMs = 0
let resolutionScale = 1, maxFps = 0
let scheduled = false, rendering = false, failed = false

function schedule() {
  if (failed || scheduled || rendering || !harness || !camera || !requestedScene) return
  if (samples >= SETTLE_SAMPLES && renderedRevision === revision) return
  scheduled = true
  self.requestAnimationFrame((now) => {
    scheduled = false
    if (maxFps > 0 && now - lastFrameAt + 1 < 1000 / maxFps) {
      schedule()
      return
    }
    void draw(now).catch(reportError)
  })
}

function changed() {
  revision++
  samples = 0
  schedule()
}

function reportError(problem) {
  failed = true
  send('pgmaps-engine-error', { message: problem?.message ?? String(problem), fatal: true })
}

function shapeOf(lens) {
  const { width, height, pixelRatio } = viewport
  const aspect = lens.projection?.aspectRatio ?? width / height
  const cssWidth = Math.min(width, height * aspect)
  const cssHeight = cssWidth / aspect
  const scale = Math.min(pixelRatio * resolutionScale, Math.sqrt(MAX_PIXELS / (cssWidth * cssHeight)))
  return {
    width: Math.max(1, Math.round(cssWidth * scale)),
    height: Math.max(1, Math.round(cssHeight * scale)),
    fov: clamp(lens.verticalFovDegrees, 1, 175),
    cssWidth, cssHeight,
  }
}

function applyTiles(batch) {
  const next = new Map(tiles)
  for (const key of batch.remove ?? []) next.delete(key)
  for (const tile of batch.add ?? []) {
    const detail = scene.tileTrees(tile.data, batch.fields, batch.species)
    next.set(tile.x + '/' + tile.y, detail)
  }
  return next
}

async function draw(now) {
  rendering = true
  try {
    assetPromise ??= loadAssets(harness)
    asset = await assetPromise
    const serial = revision
    const lens = camera
    const shape = shapeOf(lens)
    const resize = !frameShape || frameShape.width !== shape.width || frameShape.height !== shape.height || frameShape.fov !== shape.fov
    const newScene = scene?.scene !== requestedScene
    if (newScene) {
      trace('prepare scene', { generation: requestedScene.liveTreeTiles?.generation })
      scene = prepareScene(requestedScene, asset.variants)
      tiles = new Map()
      bufferedForest = encodeForest(scene)
      harness.load_terrain(scene.terrain.bytes)
      harness.load_scene(bufferedForest.bytes)
      trace('prepared scene', { stems: bufferedForest.count })
    }

    let batch = pendingTiles?.generation === scene.scene.liveTreeTiles?.generation ? pendingTiles : null
    pendingTiles = null
    if (batch) {
      const next = applyTiles(batch)
      let forest
      try {
        forest = encodeForest(scene, next)
      } catch (error) {
        if (!(error instanceof RangeError)) throw error
        send('pgmaps-tree-tiles-applied', { generation: batch.generation, error: error.message })
        batch = null
      }
      if (forest) {
        if (resize || newScene) harness.load_scene(forest.bytes)
        else harness.update_forest(forest.bytes)
        tiles = next
        bufferedForest = forest
      }
    }
    if (resize) {
      canvas.width = shape.width
      canvas.height = shape.height
      harness.set_viewport(shape.width, shape.height, shape.fov)
    }
    const lighting = lightFor(environment ?? scene.scene.environment)
    if (appliedEnvironment !== environment || newScene) {
      harness.set_light(lighting.sun.drawnAzimuth, lighting.sun.drawnElevation, lighting.intensity, lighting.exposure, 1)
      harness.set_weather(lighting.cloud, lighting.snow, lighting.extinction, lighting.wind)
      appliedEnvironment = environment
    }
    if (newScene || resize) harness.start(TECHNIQUE)
    const gap = lens.viewingGap
    harness.set_viewing_gap(gap?.bearingDegrees ?? 0, gap?.halfAngleDegrees ?? 0, gap?.lengthMeters ?? 0)
    const [east, north, height] = lens.position
    const started = performance.now()
    harness.frame(east, height, -north, lens.bearingDegrees, clamp(lens.pitchDegrees, -89.99, 89.99))
    await harness.work_done()
    // Drain timestamp results even when the consumer does not need a stats message this frame.
    const span = JSON.parse(harness.gpu_span_names()).length + 2
    const timings = harness.take_gpu_samples()
    if (timings.length >= span) gpuMs = timings[timings.length - span + 1]
    const errors = take_errors()
    if (errors) throw new Error(errors)
    frameTime += performance.now() - started
    frames++
    lastFrameAt = now
    renderedRevision = serial
    if (revision === serial) samples++
    if (newScene || !frameShape || frameShape.cssWidth !== shape.cssWidth || frameShape.cssHeight !== shape.cssHeight) {
      send('pgmaps-engine-viewport', {
        left: (viewport.width - shape.cssWidth) / 2, top: (viewport.height - shape.cssHeight) / 2,
        width: shape.cssWidth, height: shape.cssHeight,
      })
    }
    frameShape = shape
    if (newScene) send('pgmaps-engine-ready', { generation: scene.scene.liveTreeTiles?.generation, version: asset.version })
    if (batch) send('pgmaps-tree-tiles-applied', { generation: batch.generation })
    if (newScene || batch || now - lastStatsAt >= 850) {
      const stats = JSON.parse(harness.stats())
      send('pgmaps-engine-stats', {
        drawn: stats['instances marched'], total: bufferedForest.count, detailed: bufferedForest.detailed,
        treeTiles: { count: tiles.size }, meshes: stats['mesh plants'], march: stats['instances marched'],
        far: stats['far items drawn (64 records each)'], farRecords: stats['far records'],
        gpuMs, frameMs: frameTime / frames,
        sun: lighting.sun, version: asset.version,
      })
      frames = frameTime = 0
      lastStatsAt = now
    }
  } finally {
    rendering = false
  }
  schedule()
}

async function receive(data) {
  switch (data?.type) {
    case 'pgmaps-worker-init': {
      canvas = data.canvas
      viewport = data.viewport
      canvas.width = 1
      canvas.height = 1
      await init()
      harness = await Harness.create_offscreen(canvas, 55)
      trace('WebGPU ready', JSON.parse(harness.adapter_info()))
      send('pgmaps-engine-hello', { accepts: CAPABILITIES })
      return
    }
    case 'pgmaps-worker-viewport':
      viewport = data.viewport
      break
    case 'pgmaps-scene':
      requestedScene = data.scene
      camera = requestedScene?.camera
      pendingTiles = null
      break
    case 'pgmaps-camera':
      camera = data
      break
    case 'pgmaps-environment':
      environment = data
      break
    case 'pgmaps-render-options':
      resolutionScale = clamp(data.options.resolutionScale ?? 1, 0.5, 1)
      maxFps = data.options.maxFps ?? 0
      break
    case 'pgmaps-tree-tiles':
      if (data.generation !== requestedScene?.liveTreeTiles?.generation) return
      pendingTiles = data
      break
    default:
      return
  }
  changed()
}

self.addEventListener('message', (event) => {
  if (!failed) void receive(event.data).catch(reportError)
})
