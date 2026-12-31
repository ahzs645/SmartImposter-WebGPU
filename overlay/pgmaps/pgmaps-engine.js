import init, { Harness, take_errors, unbrotli } from './pkg/si_web_harness.js'
import { applyTileUpdates, encodeInstanceUpdate, encodeForest, lightFor, prepareScene, speciesVariants } from './scene.mjs'
import { FrameQueue, LIVE_IDLE_MS, MarkQueue, ShapeQueue, frameBared, frameLamps, framePoints, frameLens, groomedSnowTexture, liveLight, meterBoost,
  partTransforms, readMeshes, readShape, rendererWork, shapeChange, skyStars, sceneVariants, loadPackFiles, groomedSnowScene } from './live.mjs'
import { PipelineStore, standInScene } from './pipelines.mjs'

const ENGINE = 'smartimposter'
const CAPABILITIES = ['forest-light-v1', 'packed-arrays', 'packed-arrays-v2', 'stand-components-v1', 'stand-fields-v1',
  'live-tree-tiles-v1', 'tree-tile-route-v1', 'viewing-gap-v1', 'render-options-v1', 'bc-species-v1',
  'live-frames-v1', 'scene-meshes-v1', 'snow-runs-v1', 'frame-points-v1', 'ground-marks-v1', 'mesh-shapes-v1',
  'canopy-snow-v1', 'light-colour-v1', 'auto-exposure-v1', 'night-light-v1',
  'frame-lamps-v1', 'sky-stars-v1', 'mesh-surfaces-v1', 'crown-profiles-v1',
  'crown-tips-v1', 'tree-drawings-v1', 'camera-roll-v1', 'bared-crowns-v1']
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
// Live scenes (live.mjs): while frames arrive each is drawn once at full size, with its moving
// parts and points; LIVE_IDLE_MS after the last one the view settles as a road view does.
const frames = new FrameQueue()
// Marks are pressed from every frame message, drawn or skipped; shapes stay until replaced.
const marks = new MarkQueue()
const shapes = new ShapeQueue()
let live = false, liveTimer, pendingMeshes = null, liveParts = 0, liveLoaded = false
let liveDrawn = 0, marksUsed = false, framed = false, reshapedMeshes = new Map()
// Once a scene is driven live (a frame or meshes), its light is the live scenes' own (scene.mjs
// lightFor): the sun sets, cloud takes it away and the sky's light dims at night.
let liveScene = false, appliedLive = null
// Where the snow has gone from the crowns, from the newest frame that said (drawn or skipped). A new scene has none.
let bared = new Float32Array(0)
// exposure: 'auto': the metered raise over the exposure worked out from the sun, eased frame by frame
let boost = 1
// A live frame's GPU work may still be running while the next frame is recorded (at most
// LIVE_IN_FLIGHT), so recording and drawing overlap; its answer goes out when the GPU is done.
const LIVE_IN_FLIGHT = 2
let inFlight = 0
function endLive() {
  clearTimeout(liveTimer)
  live = false
  frames.reset()
  marks.reset()
  shapes.reset()
  pendingMeshes = null
  liveScene = false
  bared = new Float32Array(0)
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
let nearPromise, nearReady = false, clearance
function needsNear(lens) {
  if (!globalThis.siDeferNear || nearReady) return false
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
// What each file holds, by its address within the build: build.mjs writes the first few here, and the manifest lists the
// models' own. A file asked for by its contents (`?v=`) never changes, so a kept copy is used without asking the server.
const CONTENTS = {}
function fileRequest(path, contents = CONTENTS[path]) {
  const url = new URL(path, import.meta.url)
  if (!contents) return new Request(url)
  url.searchParams.set('v', contents)
  return new Request(url, { cache: 'force-cache' })
}
const send = (type, data = {}, transfer = []) => self.postMessage({ type, engine: ENGINE, ...data }, transfer)
const trace = (stage, detail) => send('pgmaps-engine-trace', { stage, detail })

async function checkedFetch(request) {
  const response = await fetch(request)
  if (!response.ok) throw new Error('Could not load ' + new URL(request.url).pathname.split('/').pop() + ' (' + response.status + ').')
  return response
}

// What every scene needs is asked for as the worker starts, before the page hands over its canvas: a page may start the
// worker early for that. Without WebGPU nothing is fetched, and `receive` says why.
let wasmReady, firstFiles
if (navigator.gpu) {
  wasmReady = init({ module_or_path: checkedFetch(fileRequest('pkg/si_web_harness_bg.wasm')) })
  firstFiles = Promise.all([
    checkedFetch(fileRequest('assets/manifest.json')).then((response) => response.json()),
    checkedFetch(fileRequest('assets/plants.bin.br')).then((response) => response.arrayBuffer()),
  ])
  // Reported where they are awaited.
  wasmReady.catch(() => undefined)
  firstFiles.catch(() => undefined)
}
const pipelines = navigator.gpu && self.GPUDevice ? new PipelineStore(self) : null

const tag = i => String(i).padStart(2, '0')
const modelFile = async (asset, name) =>
  (await checkedFetch(fileRequest('assets/' + name + '.br', asset.contents?.[name]))).arrayBuffer()
/**
 * Model files asked for before the scene that uses them, by name; null for one that did not come (it is asked for again).
 * Only their download is ahead: Safari holds this worker up while it compiles shaders, and a download carries on.
 */
const earlyFiles = new Map()
async function fetchModelsEarly({ species, youngSpecies, drawings }) {
  if (!firstFiles || !Array.isArray(species)) return
  const [asset] = await firstFiles
  const names = speciesVariants(asset.variants, species, youngSpecies ?? [], drawings ?? [])
    .flatMap((i) => ['atlas_' + tag(i) + '.bin', 'near_' + tag(i) + '.bin'])
  for (const name of ['spray.bin', ...names]) {
    if (asset.files[name] && !earlyFiles.has(name)) earlyFiles.set(name, modelFile(asset, name).catch(() => null))
  }
}

async function loadAssets(harness) {
  const [asset, plants] = await firstFiles
  const load = async (name, given) => {
    const early = given ?? await earlyFiles.get(name)
    earlyFiles.delete(name)
    const bytes = new Uint8Array(early ?? await modelFile(asset, name))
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
  harness.load_plants(await load('plants.bin', plants), TECHNIQUE)
  const flatMaterial = Uint8Array.of(83, 73, 84, 88, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
  const files = globalThis.siFiles = new Map()
  globalThis.siDeferNear = true
  const loaded = new Set()
  async function prepare(indices, atlases, meshes) {
    const names = new Map()
    if (meshes && asset.files['spray.bin']) names.set('spray.bin', null)
    for (const i of indices) {
      if (atlases) names.set('atlas_' + tag(i) + '.bin', i)
      if (meshes) names.set('near_' + tag(i) + '.bin', i)
    }
    const missing = [...names.keys()].filter(name => !loaded.has(name))
    if (!missing.length) return
    const progress = (done, total) => trace('model files', { done, total })
    progress(0, missing.length)
    await loadPackFiles(missing, async name => {
      const bytes = await load(name)
      const index = names.get(name)
      if (name.startsWith('atlas_')) harness.load_atlas(index, bytes)
      else {
        files.set('packs/pgmaps/' + name, bytes)
        if (name.startsWith('near_')) files.set('packs/pgmaps/tex_' + asset.variants[index].id + '.bin', flatMaterial)
      }
      loaded.add(name)
    }, progress)
  }
  return { ...asset, prepare }
}

let canvas, viewport, harness, assetPromise
let requestedScene, scene, camera, environment, appliedEnvironment
let asset, bufferedForest, frameShape, pendingTiles, tiles = new Map()
let revision = 0, renderedRevision = -1, samples = 0, lastFrameAt = -Infinity, lastStatsAt = 0
let frameTime = 0, frameCount = 0, gpuMs = 0
let resolutionScale = 1, maxFps = 0
let scheduled = false, rendering = false, failed = false

function schedule() {
  if (failed || scheduled || rendering || inFlight >= LIVE_IN_FLIGHT || !harness || !camera || !requestedScene) return
  if (samples >= (moving || live ? 1 : SETTLE_SAMPLES) && renderedRevision === revision) return
  scheduled = true
  // A new scene starts with its files, which need no frame: Safari gives none while it compiles shaders, and the files
  // waited seconds for the last of them. The pause lets the messages sent with the scene (its meshes) arrive first.
  const next = scene?.scene === requestedScene ? (run) => self.requestAnimationFrame(run)
    : (run) => setTimeout(() => run(performance.now()), 8)
  next((now) => {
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

let warming
/**
 * Compiles what the first scene will be drawn with, all asked for at once (pipelines.mjs): as soon as the page says a
 * scene is coming (`pgmaps-warm`), else while its model files arrive.
 */
async function warmPipelines(live, sceneEnvironment) {
  if (!pipelines || options.has('nowarm')) return
  try {
    asset = await (assetPromise ??= loadAssets(harness))
    const extra = liveLight(sceneEnvironment ?? {}, lightFor(sceneEnvironment, { live }), live)
    const standIn = prepareScene(standInScene(), asset.variants)
    pipelines.gather(() => {
      harness.load_terrain(standIn.terrain.bytes)
      harness.load_scene(encodeForest(standIn).bytes)
      harness.set_live_shaders(extra.on, live)
      harness.start(TECHNIQUE)
    })
    trace('pipelines ready', { count: await pipelines.settled() })
  } catch (error) {
    // Only a head start: the scene's own start makes whatever is missing, and reports what is wrong with it.
    trace('pipelines not ready', { reason: String(error?.message ?? error) })
  }
}

async function draw(now) {
  rendering = true
  const begun = performance.now()
  try {
    assetPromise ??= loadAssets(harness)
    asset = await assetPromise
    // Nothing from the old scene is cleared while its replacement downloads.
    // Accept the newest camera, meshes and marks only after that wait.
    const newScene = scene?.scene !== requestedScene
    if (newScene) {
      const request = requestedScene
      trace('prepare scene', { generation: request.liveTreeTiles?.generation })
      const prepared = prepareScene(request, asset.variants)
      const indices = sceneVariants(prepared, asset.variants)
      const complete = !globalThis.siDeferNear || groomedSnowScene(request)
      if (nearPromise) await nearPromise
      if (request !== requestedScene) return
      const files = asset.prepare(indices, true, complete)
      warming ??= warmPipelines(liveScene, environment ?? request.environment)
      await files
      await warming
      await pipelines?.settled()
      if (request !== requestedScene) return
      if (complete) globalThis.siDeferNear = false
      scene = prepared
    }
    const serial = revision
    const liveFrame = frames.take()
    const lens = liveFrame ? frameLens(liveFrame) : camera
    const shape = shapeOf(lens)
    const change = shapeChange(frameShape, shape, !!liveFrame && !newScene)
    const resize = change === 'size'
    if (resize || newScene) harness.set_motion(false)
    if (newScene) {
      clearance = null
      tiles = new Map()
      bufferedForest = encodeForest(scene)
      harness.load_terrain(scene.terrain.bytes)
      harness.load_scene(bufferedForest.bytes)
      if (liveLoaded || marksUsed || framed) harness.live_clear()
      framed = false
      liveLoaded = false
      marksUsed = false
      liveParts = 0
      reshapedMeshes = new Map()
      const snow = groomedSnowTexture(requestedScene.snowRuns)
      if (snow) harness.set_groomed_snow(snow.columns, snow.rows, snow.west, snow.south, snow.spacing, snow.rgba)
      else harness.set_groomed_snow(0, 0, 0, 0, 1, new Uint8Array(0))
      trace('prepared scene', { stems: bufferedForest.count, groomedSnow: !!snow })
    }
    if (pendingMeshes) {
      const { meshes, parts, vertices, triangles, shapes: reshaped } = pendingMeshes
      pendingMeshes = null
      // (forgetting the meshes forgets the marks too: press them again below)
      if (liveLoaded || marksUsed) harness.live_clear()
      marksUsed = false
      for (const m of meshes) {
        harness.live_add_mesh(m.positions, m.normals, m.colors, m.indices, m.instances, m.moving, m.unlit, m.roughness, m.reshaped)
        if (m.patterns) harness.live_mesh_patterns(m.patterns.places, m.patterns.table)
        else if (m.picture) harness.live_mesh_picture(m.picture.width, m.picture.height, m.picture.data, m.picture.metres)
      }
      harness.live_commit()
      liveParts = parts
      liveLoaded = true
      reshapedMeshes = reshaped
      trace('scene meshes', { meshes: meshes.length, parts, vertices, triangles, reshaped: reshaped.size })
    }
    const pressed = marks.take()
    if (pressed.clear || pressed.marks.length) {
      harness.live_marks(pressed.clear, pressed.marks)
      marksUsed = true
    }
    for (const shape of shapes.take()) {
      const read = readShape(shape, reshapedMeshes)
      let refused = read.error
      if (!refused) {
        try { harness.live_shape(read.index, read.positions, read.normals) } catch (error) { refused = String(error?.message ?? error) }
      }
      if (refused) trace('shape refused', { id: shape?.id, reason: refused })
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
    } else if (change === 'lens') {
      // a live scene's lens may open and close with every frame
      harness.set_lens(shape.fov)
    }
    const env = environment ?? scene.scene.environment
    const lighting = lightFor(env, { live: liveScene })
    const extra = liveLight(env ?? {}, lighting, liveScene)
    // The live light is compiled into the shaders only while it is used: a road view's shaders stay
    // the same code as before it existed. Turning it on or off builds the renderer's passes again.
    const shadersChanged = harness.set_live_shaders(extra.on, liveScene)
    if (appliedEnvironment !== environment || newScene || appliedLive !== liveScene) {
      harness.set_light(lighting.light.azimuth, lighting.light.elevation, lighting.intensity, lighting.exposure, 1)
      // the moon is the light: the sky is still drawn from the sun
      if (lighting.moon?.up) harness.set_sky_sun(lighting.sun.drawnAzimuth, lighting.sun.drawnElevation, lighting.moon.disc)
      else harness.set_sky_sun(0, 0, 0)
      harness.set_moon_sky(...(lighting.moonSky ?? [0, 0, 0, 1]))
      harness.set_live_light(extra.on, extra.canopySnow, extra.skyScale, extra.weather, extra.windEast, extra.windSouth,
        extra.cloudGrey, extra.skyDome, ...extra.sun, ...extra.sky)
      harness.set_stars(liveScene ? skyStars(env?.stars) : new Float32Array(0))
      harness.set_star_light(lighting.starLight ?? 0)
      appliedLive = liveScene
      harness.set_weather(lighting.cloud, lighting.snow, lighting.extinction, lighting.wind, lighting.viaLook, lighting.wetGround)
      const { canopyEV, groundEV, floor } = lighting.forestLight
      harness.set_forest_light(canopyEV, groundEV, !!floor, floor?.litter ?? 0, floor?.moss ?? 0, floor?.cut ?? 0)
      appliedEnvironment = environment
    }
    // A drive starts with meshes. During descent from a static aerial
    // scene, keep drawing impostors until the complete set is ready.
    if (needsNear(lens)) {
      // Only standard scenes defer the full mesh set until the camera is near.
      const loadNear = () => asset.prepare(asset.variants.map((_, i) => i), false, true)
      if (newScene) {
        nearPromise ??= loadNear()
        await nearPromise
        nearReady = true
      } else if (!nearPromise) {
        nearPromise = loadNear()
        nearPromise.then(() => {
          nearReady = true
          changed()
        }).catch(reportError)
      }
    }
    const refresh = nearReady
    if (refresh) {
      globalThis.siDeferNear = false
      nearReady = false
      harness.set_motion(false)
    }
    if (newScene) globalThis.siLiveTiles = !!scene.scene.liveTreeTiles
    const work = rendererWork({ newScene, resize, shadersChanged, nearArrived: refresh })
    if (work === 'start') {
      const before = pipelines?.waited
      harness.start(TECHNIQUE)
      trace('started', { compiled: pipelines && pipelines.waited - before })
    }
    else if (work === 'refresh') harness.refresh_meshes()
    const metering = liveScene && env?.exposure === 'auto'
    harness.set_meter(metering)
    if (metering) {
      const wanted = meterBoost(harness.metered_light(), lighting.exposure, lighting.sun.drawnElevation)
      boost += (wanted - boost) * 0.12
      harness.set_exposure(lighting.exposure * boost)
    } else if (boost !== 1) {
      boost = 1
      harness.set_exposure(lighting.exposure)
    }
    const inMotion = moving && !live
    harness.set_motion(inMotion)
    if (liveFrame) {
      framed = true
      harness.live_frame(liveFrame.near ?? 0, partTransforms(liveFrame.transforms, liveParts), framePoints(liveFrame.points))
      harness.live_lamps(frameLamps(liveFrame.lamps), lighting.lampLight ?? 0)
      harness.live_bared(bared)
    }
    const gap = lens.viewingGap
    harness.set_viewing_gap(gap?.bearingDegrees ?? 0, gap?.halfAngleDegrees ?? 0, gap?.lengthMeters ?? 0)
    const [east, north, height] = lens.position
    const started = performance.now()
    harness.frame(east, height, -north, lens.bearingDegrees, clamp(lens.pitchDegrees, -89.99, 89.99), lens.rollDegrees || undefined)
    const finished = () => {
      // Drain timestamp results even when the consumer does not need a stats message this frame.
      const span = JSON.parse(harness.gpu_span_names()).length + 2
      const timings = harness.take_gpu_samples()
      if (timings.length >= span) gpuMs = timings[timings.length - span + 1]
      const errors = take_errors()
      if (errors) throw new Error(errors)
      if (liveFrame) {
        liveDrawn++
        send('pgmaps-engine-frame', { id: liveFrame.id, ms: performance.now() - begun })
      }
    }
    if (liveFrame && !newScene && !resize && !batches.length) {
      inFlight++
      harness.work_done().then(() => {
        inFlight--
        finished()
        schedule()
      }).catch(reportError)
    } else {
      await harness.work_done()
      finished()
    }
    frameTime += performance.now() - started
    frameCount++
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
    // What the first scene did not use is let go.
    if (newScene) earlyFiles.clear()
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
        gpuMs, frameMs: frameTime / frameCount,
        sun: lighting.sun, forestLight: lighting.forestLight, version: asset.version,
        // Only once a live scene has been driven, so a road view's stats keep their fields.
        ...(liveLoaded || liveDrawn ? { live: {
          frames: liveDrawn, skipped: frames.skipped, parts: liveParts, meshes: stats['live meshes'] ?? 0,
          shown: stats['live moving parts shown'] ?? 0, points: stats['live points'] ?? 0, shadowMap: !!stats['live shadow map'],
          marks: stats['live marks pressed'] ?? 0,
        } } : {}),
      })
      frameCount = frameTime = 0
      lastStatsAt = now
    }
  } finally {
    rendering = false
    if (scene?.scene !== requestedScene && !failed) schedule()
  }
  schedule()
}

let warmLive = null
function startWarm() {
  // A scene that is already here is warmed for as it is drawn.
  if (warmLive !== null && harness && !requestedScene) warming ??= warmPipelines(warmLive)
}

async function receive(data) {
  switch (data?.type) {
    case 'pgmaps-worker-init': {
      // WebViews can expose WebGPU on the page but omit it in dedicated workers.
      // Report that distinction before fetching and compiling the WASM module.
      if (!navigator.gpu) throw new Error('WebGPU is unavailable in background workers on this device.')
      canvas = data.canvas
      viewport = data.viewport
      canvas.width = 1
      canvas.height = 1
      await wasmReady
      const create = () => Harness.create_offscreen(canvas, 55)
      harness = await (pipelines && !options.has('nowarm') ? pipelines.gather(create) : create())
      trace('WebGPU ready', JSON.parse(harness.adapter_info()))
      send('pgmaps-engine-hello', { accepts: CAPABILITIES })
      startWarm()
      return
    }
    case 'pgmaps-warm':
      // Sent straight after the canvas, before there is a harness: started once there is one.
      warmLive = data.live === true
      fetchModelsEarly(data).catch(() => undefined)
      startWarm()
      return
    case 'pgmaps-worker-viewport':
      viewport = data.viewport
      break
    case 'pgmaps-scene':
      resetMotion()
      endLive()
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
    case 'pgmaps-frame':
      if (!requestedScene) return
      // marks and shapes count even when this frame's picture is never drawn
      if (marks.push(data)) {
        shapes.offer(data.shapes)
        bared = frameBared(data.bared) ?? bared
      }
      liveScene = true
      if (!frames.offer(data)) {
        changed()
        return
      }
      resetMotion()
      camera = frameLens(data)
      live = true
      clearTimeout(liveTimer)
      liveTimer = setTimeout(() => {
        live = false
        changed()
      }, LIVE_IDLE_MS)
      break
    case 'pgmaps-meshes':
      if (!requestedScene) return
      liveScene = true
      try {
        pendingMeshes = readMeshes(data.meshes)
      } catch (error) {
        send('pgmaps-engine-error', { message: error.message, fatal: false })
        return
      }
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
