// Live scenes (PGMaps docs/engine-live-scenes.md): a page drives the scene every frame with its own
// camera, solid meshes (some moving with each frame), soft points and, on snow, a groomed-snow grid.
// The pure parts of the worker's handling, kept apart from WebGPU so they can be tested in Node.

export const LIVE_CAPABILITIES = ['live-frames-v1', 'scene-meshes-v1', 'snow-runs-v1', 'frame-points-v1',
  'ground-marks-v1', 'mesh-shapes-v1', 'canopy-snow-v1', 'light-colour-v1', 'auto-exposure-v1', 'night-light-v1',
  'frame-lamps-v1', 'sky-stars-v1', 'mesh-surfaces-v1', 'camera-roll-v1', 'bared-crowns-v1']
/** Without a frame for this long the view may settle as a road view does. */
export const LIVE_IDLE_MS = 300
const DEFAULT_ROUGHNESS = 0.9
const finite = (value) => typeof value === 'number' && Number.isFinite(value)

function floats(value, name, id) {
  if (value instanceof Float32Array) return value
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return Float32Array.from(value)
  throw new TypeError(`Mesh ${id}: ${name} must be a Float32Array.`)
}

/**
 * The newest frame waiting to be drawn. A frame overtaken by a newer one before it is drawn is
 * skipped; the answer to the newer one answers it too. Ids count up within a scene, so an older id
 * arriving late is ignored, and a new scene starts the count again.
 */
export class FrameQueue {
  constructor() { this.reset() }
  reset() {
    this.pending = null
    this.newest = 0
    this.skipped = 0
  }
  /** Returns false for a frame that is not newer than one already seen. */
  offer(frame) {
    if (!frame || !Number.isFinite(frame.id) || frame.id <= this.newest || !validCamera(frame.camera)) return false
    if (this.pending) this.skipped++
    this.newest = frame.id
    this.pending = frame
    return true
  }
  take() {
    const frame = this.pending
    this.pending = null
    return frame
  }
}

function validCamera(camera) {
  return !!camera && Array.isArray(camera.position) && camera.position.length === 3 && camera.position.every(finite)
    && finite(camera.bearingDegrees) && finite(camera.pitchDegrees) && finite(camera.verticalFovDegrees)
}

/** A frame's camera as the worker's lens (the road view's `pgmaps-camera` fields). `rollDegrees` is `camera-roll-v1`: absent, level. */
export function frameLens(frame) {
  const { position, bearingDegrees, pitchDegrees, verticalFovDegrees } = frame.camera
  const { rollDegrees } = frame.camera
  return { position: [...position], bearingDegrees, pitchDegrees, rollDegrees: finite(rollDegrees) ? rollDegrees : 0, verticalFovDegrees }
}

/**
 * What the picture needs when its shape changes: 'size' a new viewport and the renderer started again,
 * 'lens' (only while live frames drive a scene that is already up) just the new field of view, or null.
 */
export function shapeChange(was, now, driven) {
  if (!was || was.width !== now.width || was.height !== now.height) return 'size'
  if (was.fov === now.fov) return null
  return driven ? 'lens' : 'size'
}

/**
 * What the renderer must do again before the next picture: 'start' all of it, 'refresh' only the near
 * trees (their models have just arrived), or null. Nothing else that changes in the same picture, such as
 * its exposure being metered, may take the place of either.
 */
export function rendererWork({ newScene, resize, shadersChanged, nearArrived }) {
  if (newScene || resize || shadersChanged) return 'start'
  return nearArrived ? 'refresh' : null
}

/** What a mesh is made of (`mesh-surfaces-v1`): `{ patterns }`, `{ picture }` or nothing for its colours alone. */
function readSurface(mesh, id, count) {
  if (mesh.patterns) {
    const places = floats(mesh.patterns.places, 'patterns.places', id)
    const table = floats(mesh.patterns.table, 'patterns.table', id)
    if (places.length !== count * 3) throw new RangeError(`Mesh ${id}: patterns.places needs three numbers for each vertex.`)
    if (!table.length || table.length % 4 !== 0) throw new RangeError(`Mesh ${id}: patterns.table holds four numbers a row.`)
    const rows = table.length / 4
    for (let i = 2; i < places.length; i += 3) {
      if (!(places[i] >= 0 && Math.round(places[i]) < rows)) throw new RangeError(`Mesh ${id}: ${places[i]} names no row of its patterns.`)
    }
    return { patterns: { places, table } }
  }
  if (mesh.picture) {
    const { width, height, metres, data } = mesh.picture
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || !(finite(metres) && metres > 0)) {
      throw new RangeError(`Mesh ${id}: a picture needs its size in pixels and in metres.`)
    }
    const bytes = data instanceof Uint8Array ? data : ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : null
    if (bytes?.length !== width * height * 4) throw new RangeError(`Mesh ${id}: a picture holds four bytes for each pixel.`)
    return { picture: { width, height, metres, data: bytes } }
  }
  return {}
}

/**
 * Check and number `pgmaps-meshes`. Moving parts are numbered in the order they appear; every
 * other mesh stands where its instances (16 numbers each) put it, or once where its positions
 * are. Returns the meshes ready for the harness and the count of moving parts.
 */
export function readMeshes(meshes) {
  if (!Array.isArray(meshes)) throw new TypeError('pgmaps-meshes needs a meshes array.')
  let parts = 0
  let vertices = 0
  let triangles = 0
  const out = meshes.map((mesh, index) => {
    const id = typeof mesh?.id === 'string' ? mesh.id : String(index)
    const positions = floats(mesh?.positions, 'positions', id)
    const normals = floats(mesh?.normals, 'normals', id)
    const colors = floats(mesh?.colors, 'colors', id)
    const indices = mesh?.indices instanceof Uint32Array ? mesh.indices : Uint32Array.from(mesh?.indices ?? [])
    if (positions.length % 3 !== 0 || normals.length !== positions.length || colors.length !== positions.length) {
      throw new RangeError(`Mesh ${id}: positions, normals and colors need three numbers for each vertex.`)
    }
    const count = positions.length / 3
    if (indices.length % 3 !== 0) throw new RangeError(`Mesh ${id}: indices come three to a triangle.`)
    for (const i of indices) if (i >= count) throw new RangeError(`Mesh ${id}: index ${i} names no vertex.`)
    const moving = mesh.moving === true
    const instances = moving || mesh.instances == null ? new Float32Array(0) : floats(mesh.instances, 'instances', id)
    if (instances.length % 16 !== 0) throw new RangeError(`Mesh ${id}: instances hold 16 numbers each.`)
    const roughness = finite(mesh.roughness) ? Math.min(1, Math.max(0, mesh.roughness)) : DEFAULT_ROUGHNESS
    vertices += count
    triangles += indices.length / 3 * (moving ? 1 : Math.max(1, instances.length / 16))
    return { id, positions, normals, colors, indices, instances, moving, unlit: mesh.unlit === true, roughness,
      part: moving ? parts++ : -1, reshaped: mesh.reshaped === true, ...readSurface(mesh, id, count) }
  })
  // reshaped meshes by id: their place among the meshes and their vertex count
  const shapes = new Map()
  out.forEach((mesh, index) => { if (mesh.reshaped) shapes.set(mesh.id, { index, vertices: mesh.positions.length / 3 }) })
  return { meshes: out, parts, vertices, triangles, shapes }
}

/**
 * Marks pressed into the ground (`ground-marks-v1`), six numbers each (start east, north, end east,
 * north, half width, depth). Every frame message presses its marks, in order, whether or not its
 * picture is drawn; `clearMarks` forgets the earlier ones first. The worker takes what has gathered
 * at each draw.
 */
export class MarkQueue {
  constructor() { this.reset() }
  reset() {
    this.parts = []
    this.length = 0
    this.clear = false
    this.newest = 0
  }
  /** One frame message. A repeated or older id presses nothing twice. */
  push(frame) {
    if (!frame || !Number.isFinite(frame.id) || frame.id <= this.newest) return false
    this.newest = frame.id
    if (frame.clearMarks === true) {
      this.parts = []
      this.length = 0
      this.clear = true
    }
    const marks = frame.marks
    if ((marks instanceof Float32Array || Array.isArray(marks)) && marks.length >= 6) {
      const whole = marks.length - marks.length % 6
      const part = marks instanceof Float32Array ? marks.subarray(0, whole) : Float32Array.from(marks.slice(0, whole))
      this.parts.push(part)
      this.length += whole
    }
    return true
  }
  /** What to press now: `clear` first, then `marks`, oldest first. */
  take() {
    const marks = new Float32Array(this.length)
    let at = 0
    for (const part of this.parts) { marks.set(part, at); at += part.length }
    const out = { clear: this.clear, marks }
    this.parts = []
    this.length = 0
    this.clear = false
    return out
  }
}

/**
 * New shapes for reshaped meshes (`mesh-shapes-v1`). A shape stays until the next one for that
 * mesh, so a frame that is skipped still leaves its shapes; the newest for each mesh wins.
 */
export class ShapeQueue {
  constructor() { this.pending = new Map() }
  reset() { this.pending.clear() }
  offer(shapes) {
    if (!Array.isArray(shapes)) return
    for (const shape of shapes) if (shape && typeof shape.id === 'string') this.pending.set(shape.id, shape)
  }
  take() {
    const out = [...this.pending.values()]
    this.pending.clear()
    return out
  }
}

/**
 * Check one shape against the reshaped meshes (`readMeshes(...).shapes`). Returns the mesh's index
 * and its positions and normals (empty: flat), or `{ error }` saying why it was refused.
 */
export function readShape(shape, reshaped) {
  const known = reshaped?.get(shape?.id)
  if (!known) return { error: `no reshaped mesh ${JSON.stringify(shape?.id)}` }
  let positions, normals
  try {
    positions = floats(shape.positions, 'positions', shape.id)
    normals = shape.normals == null ? new Float32Array(0) : floats(shape.normals, 'normals', shape.id)
  } catch (error) {
    return { error: error.message }
  }
  if (positions.length !== known.vertices * 3) {
    return { error: `mesh ${shape.id}: a shape of ${positions.length / 3} vertices for a mesh of ${known.vertices}` }
  }
  if (normals.length && normals.length !== positions.length) {
    return { error: `mesh ${shape.id}: ${normals.length / 3} normals for ${known.vertices} vertices` }
  }
  for (const v of positions) if (!Number.isFinite(v)) return { error: `mesh ${shape.id}: a position is not a finite number` }
  return { index: known.index, positions, normals }
}

const WEATHER_ON_MESHES = { rain: 1, snow: 2 }
const colour = (value) => Array.isArray(value) && value.length === 3 && value.every((v) => finite(v) && v >= 0) ? value : null

/**
 * The live fields of `pgmaps-environment` and the live lighting (`lightFor(env, { live: true })`)
 * as the harness's `set_live_light` takes them. `on` is false when there is neither a live scene
 * nor a live field: the road view's light, exactly.
 */
export function liveLight(env = {}, lighting, live) {
  const sun = colour(env.sunColour)
  const sky = colour(env.skyColour)
  const canopySnow = finite(env.canopySnow) ? Math.min(1, Math.max(0, env.canopySnow)) : 0
  const on = !!live || canopySnow > 0 || !!sun || !!sky
  const wind = finite(env.windMs) ? Math.min(30, Math.max(0, env.windMs)) : 0
  return {
    on,
    canopySnow,
    skyScale: live ? lighting?.live?.skyScale ?? 1 : 1,
    // rain on meshes and falling rain or snow: a live scene's weather
    weather: live ? WEATHER_ON_MESHES[env.weather] ?? 0 : 0,
    // no direction is sent with the wind: it blows from the west
    windEast: live ? wind : 0,
    windSouth: 0,
    cloudGrey: live ? lighting?.live?.cloudGrey ?? 0 : 0,
    skyDome: live ? lighting?.live?.skyDome ?? 1 : 1,
    // while the moon is the light it lights in its own colour; the page's colours stay on the sun
    sun: lighting?.moon?.up ? lighting.moon.tint : sun ?? [1, 1, 1],
    sky: sky ?? [1, 1, 1],
  }
}


/** A frame's transforms as 16 numbers for each moving part: missing ones are zeros (not drawn). */
export function partTransforms(transforms, parts) {
  const out = new Float32Array(parts * 16)
  if (transforms instanceof Float32Array || Array.isArray(transforms)) out.set(Array.prototype.slice.call(transforms, 0, parts * 16))
  for (let i = 0; i < out.length; i++) if (!Number.isFinite(out[i])) out[i] = 0
  return out
}

/** A frame's points (x, y, z, size, opacity each), whole points only. */
export function framePoints(points) {
  if (!(points instanceof Float32Array) && !Array.isArray(points)) return new Float32Array(0)
  const whole = points.length - points.length % 5
  return points instanceof Float32Array ? points.subarray(0, whole) : Float32Array.from(points.slice(0, whole))
}

/** At most this many lamps a frame, places bare of snow, and stars in a sky. */
export const MAX_LAMPS = 4
export const MAX_BARED = 32
export const MAX_STARS = 2048

/** The first `most` whole groups of `each` numbers, or none when `value` is not a list of numbers. */
function groups(value, each, most) {
  if (!(value instanceof Float32Array) && !Array.isArray(value)) return new Float32Array(0)
  const whole = Math.min(value.length - value.length % each, each * most)
  return value instanceof Float32Array ? value.subarray(0, whole) : Float32Array.from(value.slice(0, whole))
}

/**
 * A frame's lamps (`frame-lamps-v1`), 12 numbers each in the package frame: where it is, the way it
 * points, its colour (linear), strength, reach (m) and half angle (degrees). Absent: none.
 */
export const frameLamps = (lamps) => groups(lamps, 12, MAX_LAMPS)

/**
 * Where the snow has gone from the crowns (`bared-crowns-v1`), five numbers each in the package frame: east,
 * north, how far it reaches (m), the height it goes up to and the share gone (0-1). It stays until a frame
 * gives another, so a frame without the field changes nothing: `null`.
 */
export const frameBared = (bared) => bared == null ? null : groups(bared, 5, MAX_BARED)

/**
 * The stars of `pgmaps-environment` (`sky-stars-v1`), five numbers each: the unit direction east, north
 * and up, the brightness (the brightest 1) and the warmth. Absent: none.
 */
export const skyStars = (stars) => groups(stars, 5, MAX_STARS)

/** Whether a scene package is a groomed-snow scene: snow on the ground and a `snowRuns` grid. */
export function groomedSnowScene(scene, environment = scene?.environment) {
  return environment?.ground === 'snow' && !!scene?.snowRuns
}

/**
 * `snowRuns` as the harness's RGBA8 grid (row by row from the south, west to east): R the groomed
 * share, G and B the cosine and sine of twice the across bearing as 0.5 + v / 2, so the direction
 * filters smoothly between posts whichever way along the line it was given. Null when absent or
 * unusable.
 */
export function groomedSnowTexture(snowRuns) {
  if (!snowRuns) return null
  const { west, south, spacing, columns, rows } = snowRuns
  if (![west, south, spacing].every(finite) || !(spacing > 0) || !Number.isInteger(columns) || !Number.isInteger(rows)
    || columns < 1 || rows < 1) return null
  const cells = columns * rows
  const groomed = snowRuns.groomed
  if (!groomed || groomed.length !== cells) return null
  const across = snowRuns.across && snowRuns.across.length === cells ? snowRuns.across : null
  const rgba = new Uint8Array(cells * 4)
  for (let i = 0; i < cells; i++) {
    const share = groomed[i]
    const g = finite(share) ? Math.min(1, Math.max(0, share)) : 0
    rgba[i * 4] = Math.round(g * 255)
    const bearing = across ? across[i] : NaN
    if (g > 0 && finite(bearing)) {
      const twice = bearing * Math.PI / 90
      rgba[i * 4 + 1] = Math.round((0.5 + 0.5 * Math.cos(twice)) * 255)
      rgba[i * 4 + 2] = Math.round((0.5 + 0.5 * Math.sin(twice)) * 255)
    } else {
      rgba[i * 4 + 1] = 128
      rgba[i * 4 + 2] = 128
    }
    rgba[i * 4 + 3] = 255
  }
  return { west, south, spacing, columns, rows, rgba }
}

/**
 * `exposure: 'auto'`: how much the metered picture may raise the exposure worked out from the sun
 * (lightFor), as a camera meters the scene it sees. A view in the long shadows of a low sun is lit by
 * the sky alone; the meter brings it up to a readable daylight (`METER_KEY`, the picture's mean
 * luminance after exposure). It never lowers the exposure, leaves a sun 8 degrees up or higher
 * alone, raises it at most 3 times with the sun 2 to 5 degrees up, and eases off to none at the
 * horizon, so the sun's setting, twilight and night fall dark.
 */
export const METER_KEY = 0.37
export function meterCap(elevationDegrees) {
  const e = elevationDegrees
  const ease = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t) }
  if (!Number.isFinite(e) || e >= 8 || e <= -1) return 1
  if (e >= 5) return 1 + 2 * ease((8 - e) / 3)
  if (e >= 2) return 3
  if (e >= 0) return 1 + 2 * ease(e / 2)
  return 1
}
export function meterBoost(reading, exposure, elevationDegrees) {
  if (!(reading > 0) || !(exposure > 0)) return 1
  return Math.min(meterCap(elevationDegrees), Math.max(1, METER_KEY / (reading * exposure)))
}

/** Streamed tiles may introduce any species. A fixed snow scene already knows every
 * stem, including distant stands and props. Keep the pack's original indices. */
export function sceneVariants(prepared, variants) {
  if (prepared.scene.liveTreeTiles || !groomedSnowScene(prepared.scene)) return variants.map((_, i) => i)
  const used = new Set()
  for (const group of [prepared.detailed, prepared.coarse, prepared.props, prepared.understory, prepared.grass]) {
    for (const stem of group) used.add(stem.variant.index)
  }
  return [...used]
}

/** Keep requests in flight while individual files finish. Decoding and uploading
 * happen synchronously in the worker, one file at a time. */
export async function loadPackFiles(names, read, progress) {
  let next = 0, done = 0
  async function run() {
    while (next < names.length) {
      const name = names[next++]
      await read(name)
      progress(++done, names.length)
    }
  }
  await Promise.all(Array.from({ length: Math.min(names.length, 6) }, run))
}
