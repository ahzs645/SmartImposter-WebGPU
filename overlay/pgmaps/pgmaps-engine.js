import init, { Harness, take_errors, unbrotli } from './pkg/si_web_harness.js'
import { applyTileUpdates, encodeInstanceUpdate, encodeForest, lightFor, prepareScene } from './scene.mjs'

const ENGINE = 'smartimposter'
const CAPABILITIES = ['forest-light-v1', 'packed-arrays', 'packed-arrays-v2', 'stand-components-v1', 'stand-fields-v1',
  'live-tree-tiles-v1', 'tree-tile-route-v1', 'viewing-gap-v1', 'render-options-v1', 'bc-species-v1']
const TECHNIQUE = 'forest'
const MAX_PIXELS = 1_300_000
const options = new URL(import.meta.url).searchParams
const automatic = !options.has('full')
const IDLE_MS = 300
let moving = false, idleTimer
function resetMotion() {
  clearTimeout(idleTimer)
  moving = false
}
function samePose(a, b) {
  return a && b && a.position.every((v, i) => v === b.position[i]) &&
    a.bearingDegrees === b.bearingDegrees && a.pitchDegrees === b.pitchDegrees &&
    (a.rollDegrees ?? 0) === (b.rollDegrees ?? 0)
}
function move() {
  moving = true
  clearTimeout(idleTimer)
  idleTimer = setTimeout(() => {
    moving = false
    changed()
  }, IDLE_MS)
}
let loadNear, nearPromise, readyFiles, clearance
function needsNear(lens) {
  if (!globalThis.siDeferNear || readyFiles) return false
  if (requestedScene.liveTreeTiles || options.get('eager') === '1' || (options.has('fo') && options.get('fo') !== 'hand:4')) return true
  const [x, n, y] = lens.position
  if (clearance && Math.hypot(x - clearance.x, n - clearance.n, y - clearance.y) < clearance.free) return false
  // Leave a 40 m prefetch band. Recheck halfway through the remaining safe distance.
  const free = harness.mesh_clearance(x, y, -n) - 40
  clearance = { x, n, y, free: free / 2 }
  return free <= 0
}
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
  globalThis.siDeferNear = true
  async function variants(read) {
    // Limit concurrent decompression to two variants.
    for (let group = 0; group < asset.variants.length; group += 2) {
      await Promise.all(asset.variants.slice(group, group + 2).map((v, i) =>
        read(v, group + i, String(group + i).padStart(2, '0'))))
    }
  }
  loadNear = async () => {
    const files = new Map()
    if (asset.files['spray.bin']) files.set('packs/pgmaps/spray.bin', await load('spray.bin'))
    await variants(async (v, i, tag) => {
      files.set('packs/pgmaps/near_' + tag + '.bin', await load('near_' + tag + '.bin'))
      files.set('packs/pgmaps/tex_' + v.id + '.bin', flatMaterial)
    })
    return files
  }
  await variants(async (v, i, tag) => harness.load_atlas(i, await load('atlas_' + tag + '.bin')))
  return asset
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
  if (samples >= (moving ? 1 : SETTLE_SAMPLES) && renderedRevision === revision) return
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
    if (resize || newScene) harness.set_motion(false)
    if (newScene) {
      clearance = null
      trace('prepare scene', { generation: requestedScene.liveTreeTiles?.generation })
      scene = prepareScene(requestedScene, asset.variants)
      tiles = new Map()
      bufferedForest = encodeForest(scene)
      harness.load_terrain(scene.terrain.bytes)
      harness.load_scene(bufferedForest.bytes)
      trace('prepared scene', { stems: bufferedForest.count })
    }

    const batches = (pendingTiles ?? []).filter(b => b.generation === scene.scene.liveTreeTiles?.generation)
    pendingTiles = null
    let batchError
    if (batches.length) {
      const next = applyTileUpdates(scene, tiles, batches)
      if (next !== tiles) {
        let forest
        try {
          forest = resize || newScene ? encodeForest(scene, next) : encodeInstanceUpdate(scene, next)
        } catch (error) {
          if (!(error instanceof RangeError)) throw error
          batchError = error.message
        }
        if (forest) {
          if (resize || newScene) harness.load_scene(forest.bytes)
          else {
            harness.set_motion(false)
            harness.update_instances(forest.bytes)
          }
          tiles = next
          bufferedForest = forest
        }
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
      harness.set_weather(lighting.cloud, lighting.snow, lighting.extinction, lighting.wind, lighting.viaLook, lighting.wetGround)
      const { canopyEV, groundEV, floor } = lighting.forestLight
      harness.set_forest_light(canopyEV, groundEV, !!floor, floor?.litter ?? 0, floor?.moss ?? 0, floor?.cut ?? 0)
      appliedEnvironment = environment
    }
    // A drive starts with meshes. During descent from a static aerial
    // scene, keep drawing impostors until the complete set is ready.
    if (needsNear(lens)) {
      if (newScene) {
        nearPromise ??= loadNear()
        readyFiles = await nearPromise
      } else if (!nearPromise) {
        nearPromise = loadNear()
        nearPromise.then(files => {
          readyFiles = files
          changed()
        }).catch(reportError)
      }
    }
    const refresh = !!readyFiles
    if (refresh) {
      globalThis.siFiles = readyFiles
      globalThis.siDeferNear = false
      readyFiles = null
      harness.set_motion(false)
    }
    if (newScene) globalThis.siLiveTiles = !!scene.scene.liveTreeTiles
    if (newScene || resize) harness.start(TECHNIQUE)
    else if (refresh) harness.refresh_meshes()
    const inMotion = moving
    harness.set_motion(inMotion)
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
    for (const batch of batches) send('pgmaps-tree-tiles-applied', { generation: batch.generation, error: batchError })
    if (newScene || batches.length || samples === SETTLE_SAMPLES || now - lastStatsAt >= 850) {
      const stats = JSON.parse(harness.stats())
      send('pgmaps-engine-stats', {
        drawn: stats['instances marched'], total: bufferedForest.count, detailed: bufferedForest.detailed,
        marchCandidates: stats['march candidates'],
        residentUpdates: stats['resident forest updates'],
        treeTiles: { count: tiles.size }, meshes: stats['mesh plants'], march: stats['instances marched'],
        far: stats['far items drawn (64 records each)'], farRecords: stats['far records'],
        visibilityKm: (environment ?? scene.scene.environment)?.visibilityKm, moving: inMotion, nearLoaded: !globalThis.siDeferNear, samples,
        gpuMs, frameMs: frameTime / frames,
        sun: lighting.sun, forestLight: lighting.forestLight, version: asset.version,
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
      resetMotion()
      requestedScene = data.scene
      camera = requestedScene?.camera
      pendingTiles = null
      break
    case 'pgmaps-camera':
      if (samePose(camera, data)) {
        if (camera.verticalFovDegrees === data.verticalFovDegrees &&
          camera.projection?.aspectRatio === data.projection?.aspectRatio &&
          camera.viewingGap?.bearingDegrees === data.viewingGap?.bearingDegrees &&
          camera.viewingGap?.halfAngleDegrees === data.viewingGap?.halfAngleDegrees &&
          camera.viewingGap?.lengthMeters === data.viewingGap?.lengthMeters) return
      } else if (automatic) move()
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
      if (!requestedScene?.liveTreeTiles) return
      pendingTiles ??= []
      pendingTiles.push(data)
      break
    default:
      return
  }
  changed()
}

self.addEventListener('message', (event) => {
  if (!failed) void receive(event.data).catch(reportError)
})
