// Scene v1 is in local east/north/absolute elevation. SmartImposter is east/up/south.
import { groomedSnowScene } from './live.mjs'
// Compile the renderer's binary inputs without retaining duplicate arrays or changing the source scene.
const FIELDS = ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone']
const DEBRIS_FIELDS = ['x', 'y', 'z', 'footprint']
const TREATED_FIELDS = ['x', 'y', 'z', 'kind', 'length', 'diameter', 'heading']
const MAX_COARSE_GRID = 240
const CORRIDOR_METRES = 480
const MAX_CORRIDOR_CELLS = 96_000
// The coarse forest holds each cell's inventory crown closure, as PGMaps' own road view does
// (`crownWidthForClosure`, forest.ts): stems at the tree's own crown width as far as a cell's
// share allows, then wider crowns, one stem standing for a clump. Closure is 1 − exp(−N·a) for
// crowns falling at random; stems on a jittered grid overlap less, so the crown area is shrunk
// (GRID_CROWN_AREA, measured on PGMaps' raster test) to draw the closure asked for.
const COARSE_STEMS_PER_CELL = 6
const COARSE_STEM_BUDGET = 280_000
const GRID_CROWN_AREA = 0.8
const MAX_CROWN_TO_HEIGHT = 3
const MAX_DRAWN_CLOSURE = 0.9
const MAX_STEMS = 500_000
const MAX_GROUND_PLANTS = 45_000
const GROUND_RADIUS_METRES = 360
const UNDERSTORY_RADIUS_METRES = 90
const MAX_UNDERSTORY_CELLS = 180_000
const GRASS_NEAR_METRES = 60
const GRASS_FAR_METRES = 170
const GRASS_NEAR_STRIDE = 1.9
const GRASS_FAR_STRIDE = 3.6
const MAX_GRASS_PATCHES = 110_000
const ROAD_CLEAR_METRES = 5
const ROUTE_BUCKET_METRES = 64
const WATER_BANK_METRES = 0.5
const WATER_INTERIOR_METRES = 64
const WATER_INTERIOR_ADJUST_METRES = 4
const METRES_PER_DEGREE = 111_320

function numbers(value) {
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return value
  if (value?.$packed && ArrayBuffer.isView(value.data)) {
    const { data, nullValue, divisor = 1 } = value
    // (a plain loop: Float64Array.from with a function takes ten times as long on a mountain's posts)
    const out = new Float64Array(data.length)
    for (let i = 0; i < out.length; i++) out[i] = data[i] === nullValue ? NaN : data[i] / divisor
    return out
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

// Light on level ground: the sun's share plus the sky's, which the lighting pass holds fixed.
const groundLight = (intensity, elevation) => intensity * Math.max(0, Math.sin(elevation * Math.PI / 180)) + 0.6
// A camera adapts as the light falls, so a low winter sun or an overcast day reads dim rather than
// black: exposure rises by part of the light's fall from a clear 38° sun (BASE_EXPOSURE there), at
// most ADAPT_MAX times. Through twilight it returns to the night exposure, because the lighting
// pass's sky light does not dim with the sun.
const BASE_EXPOSURE = 1.6
const NIGHT_EXPOSURE = 1.35
const REFERENCE_LIGHT = groundLight(3.8, 38)
const ADAPT_POWER = 0.6
const ADAPT_MAX = 2.2

// Live scenes (live.mjs) light everything they draw from the sun and the sky as they are: the sun
// sets (its light fades over its last few degrees), cloud takes the direct sun away (overcast casts
// no hard shadow) and the sky's light falls through twilight to a dim night and brightens and
// greys under cloud. Exposure adapts to that light as it does to the road view's.
// The sky's light eases from SUNSET_TOP degrees to HORIZON_SKY of itself at the horizon, then
// halves every TWILIGHT_HALVING degrees down to DUSK_DEGREES (plainly evening at -3, dim at -6) and
// every NIGHTFALL_HALVING degrees below, to night (NIGHT_SKY) by about -12. The sky dome follows (to
// SKY_DOME_FLOOR).
const SUNSET_TOP = 3
const HORIZON_SKY = 0.7
const TWILIGHT_HALVING = 2.9
const DUSK_DEGREES = -6
const NIGHTFALL_HALVING = 1.8
const NIGHT_SKY = 0.01
const SKY_DOME_FLOOR = 0.04
const smooth = (x) => x * x * (3 - 2 * x)
function skyDim(drawnElevation, floor) {
  if (drawnElevation >= SUNSET_TOP) return 1
  if (drawnElevation >= 0) return HORIZON_SKY + (1 - HORIZON_SKY) * smooth(drawnElevation / SUNSET_TOP)
  const dusk = HORIZON_SKY * 2 ** (Math.max(drawnElevation, DUSK_DEGREES) / TWILIGHT_HALVING)
  return Math.max(floor, dusk * 2 ** (Math.min(0, drawnElevation - DUSK_DEGREES) / NIGHTFALL_HALVING))
}
function liveSky(drawnElevation, cloud) {
  const dim = skyDim(drawnElevation, NIGHT_SKY)
  const grey = cloud * cloud
  return {
    skyScale: dim * (1 + 0.8 * grey),
    // how far cloud greys the sky's light (the shader's OVERCAST_SKY_TINT)
    cloudGrey: grey,
    // the sky dome's own brightness through the end of twilight, on top of the sky's colour by
    // the sun's height, so a sky never glows over a dark night ground
    skyDome: skyDim(drawnElevation, SKY_DOME_FLOOR),
  }
}
const luminance = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
const tint = (value) => Array.isArray(value) && value.length === 3 && value.every((v) => finite(v) && v >= 0) ? value : [1, 1, 1]
// `exposure: 'auto'` (auto-exposure-v1, live scenes): metered as a camera is for snow, so that snow
// in the light the view is seen in lands just under white (AUTO_KEY), its texture and the shadows'
// contrast kept (the page's sun and sky colours included). With the sun high that is sunlit snow on a
// slope facing it; as the sun sinks below SUN_METERED_ABOVE degrees its long shadows take the view,
// and the meter moves to snow in open shade, lit by the sky. Below AUTO_HOLD_DEGREES the exposure is
// held, so the sun's setting, twilight and night fall dark, brightness falling with the sun.
const AUTO_HOLD_DEGREES = 3
const SUN_METERED_ABOVE = [3, 8]
// snow in open shade, lit by the sky alone, is shown at this luma (0-1) once the sun is low: daylit
// blue-white, a little under the sunlit snow of a high sun, so the picture still falls with the sun
const SHADE_LUMA = 0.73
const SKY_UP = [0.13, 0.20, 0.36]   // the lighting pass's light from the sky on level ground
const OVERCAST_SKY_TINT = [1.45, 1, 0.6]
const aces = (x) => clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
// the exposure at which a surface of linear colour `rgb` is shown at `target` luma (display: ACES,
// gamma 2.2, as common.wgsl `display`)
function exposureShowing(rgb, target) {
  const shown = (e) => luminance(rgb.map((c) => aces(c * e) ** (1 / 2.2)))
  let lo = 0.05, hi = 64
  if (shown(hi) < target) return hi
  for (let i = 0; i < 40; i++) {
    const mid = Math.sqrt(lo * hi)
    if (shown(mid) < target) lo = mid
    else hi = mid
  }
  return Math.sqrt(lo * hi)
}
const AUTO_KEY = 1.0
// under full cloud, snow is metered to a bright grey-white, not white, so the trees and what moves
// stand out against it
const AUTO_KEY_OVERCAST = 0.62
const AUTO_RANGE = [0.5, 16]
const SNOW_ALBEDO = 0.75
const SKY_LIGHT = 0.197 // the luminance of the lighting pass's light from the sky on level ground
const FACING_SLOPE_DEGREES = 18
const CLOUD_GREY_LUMINANCE = 0.07 // how much the overcast grey (OVERCAST_SKY_TINT) adds to the sky's luminance
function liveSun(drawnElevation, cloud) {
  const clearSun = drawnElevation > 0 ? 0.9 + 3.7 * Math.sqrt(Math.sin(drawnElevation * Math.PI / 180)) : 0
  return clearSun * smooth(clamp((drawnElevation + 1) / 4, 0, 1)) * (1 - cloud * cloud)
}

// night-light-v1: the moon takes over the scene's one directional light once the sun is down (the
// sun gives none below the horizon; the moon is all in by MOON_FULL_BELOW degrees under). Its light
// is set through the display, as an eye used to the dark sees a moonlit night: moonlit level snow
// (metered with the moon where it is, or MOON_METERED_FROM degrees up if it is lower, so a moon
// climbing through the evening does not make the night brighten again) a soft blue-grey, clearly the brightest thing in the view,
// snow in its shadow lit by the moonlit sky well under it, the trees dark against both and the sky
// darker still; under full cloud the direct moon goes and a shadowless glow shows the snow at
// MOON_GLOW_LUMA. These are the lumas at strength 1, whatever the exposure in force; a weaker moon
// shows them in proportion (0.3 about a third). The moon only tops the light up to them: twilight
// that still shows the snow brighter keeps its own light, so dusk falls to the moonlit night
// without dipping under it, and the moon's share grows as the twilight goes.
const MOON_FULL_BELOW = 1
const MOON_METERED_FROM = 20
const MOON_COLOUR = [0.7, 0.82, 1]
const SUN_COLOUR = [1, 0.92, 0.8]   // common.wgsl sun_color
const MOON_SNOW_LUMA = 0.57
const MOON_SHADE_LUMA = 0.26
const MOON_GLOW_LUMA = 0.29
// the moonlit sky dome, which takes the place of the night's SKY_DOME_FLOOR: the moon's light scattered
// in clear air, a deep navy. MOON_SKY is the colour shown overhead (sRGB, 0-1) at a strength of
// MOON_SKY_AT, its light in proportion to the strength; MOON_SKY_LOW, how many times that light at the horizon
const MOON_SKY = [0x04 / 255, 0x0a / 255, 0x26 / 255]
const MOON_SKY_AT = 0.85
const MOON_SKY_LOW = 1.9
export function nightLightOf(value) {
  if (!value || typeof value !== 'object') return null
  const { elevationDegrees, azimuthDegrees, strength } = value
  if (![elevationDegrees, azimuthDegrees, strength].every(finite)) return null
  const s = clamp(strength, 0, 1)
  if (s <= 0) return null
  return { elevationDegrees: clamp(elevationDegrees, -90, 90), azimuthDegrees: ((azimuthDegrees % 360) + 360) % 360, strength: s }
}
// how much of `dir` (linear colour) added to `base` is shown at `target` luma at `exposure`
function scaleShowing(base, dir, exposure, target) {
  const shown = (k) => luminance(base.map((c, i) => aces((c + k * dir[i]) * exposure) ** (1 / 2.2)))
  if (shown(0) >= target) return 0
  let lo = 0, hi = 1
  while (shown(hi) < target && hi < 1e5) hi *= 2
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi)
    if (shown(mid) < target) lo = mid
    else hi = mid
  }
  return 0.5 * (lo + hi)
}

// the light of each channel that is shown as `colour` (sRGB, 0-1) at `exposure`
const lightShowing = (colour, exposure) => colour.map((c) => {
  let lo = 0, hi = 4
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi)
    if (aces(mid) ** (1 / 2.2) < c) lo = mid
    else hi = mid
  }
  return 0.5 * (lo + hi) / exposure
})

// frame-lamps-v1: a lamp's light, strength 1, on a surface that faces it 10 m ahead. As the moon's it
// is set through the display: LAMP_SHOWN times the exposure in force, so it looks the same whatever
// the night is exposed for. By day a lamp is lost in the light: it comes in from LAMP_FROM degrees of
// the sun's height and is all there by LAMP_FULL.
const LAMP_SHOWN = 6.4
const LAMP_FROM = 1
const LAMP_FULL = -6
// sky-stars-v1: the brightest star's light on the same terms, and the sun's heights between which
// the stars come out
const STAR_SHOWN = 16
const STARS_FROM = -4
const STARS_FULL = -12
const between = (v, from, to) => smooth(clamp((v - from) / (to - from), 0, 1))

export function lightFor(env = {}, { live = false } = {}) {
  const light = env.forestLight
  const stops = v => finite(v) ? clamp(v, -2, 2) : 0
  const colour = n => Number.isInteger(n) && n >= 0 && n <= 0xffffff
  const floor = light?.floor
  const forestLight = {
    canopyEV: stops(light?.canopyEV), groundEV: stops(light?.groundEV),
    floor: floor && [floor.litter, floor.moss, floor.cut].every(colour)
      ? { litter: floor.litter, moss: floor.moss, cut: floor.cut } : null,
  }
  const asked = env.sunPosition ?? { azimuthDegrees: 155, elevationDegrees: 35 }
  const drawnElevation = env.sun === 'daylight' ? Math.max(6, asked.elevationDegrees) : asked.elevationDegrees
  const cloud = env.cloudCover ?? 0.25
  const visibility = env.visibilityKm ?? 55
  const clearSun = drawnElevation > 0 ? 0.9 + 3.7 * Math.sqrt(Math.sin(drawnElevation * Math.PI / 180)) : 0
  let sky = live ? liveSky(drawnElevation, cloud) : null
  let intensity = live ? liveSun(drawnElevation, cloud) : clearSun * (1 - 0.72 * cloud)
  const daylight = clamp((drawnElevation + 4) / 8, 0, 1)
  const lit = live
    ? intensity * Math.max(0, Math.sin(drawnElevation * Math.PI / 180)) + 0.6 * sky.skyScale
    : groundLight(intensity, drawnElevation)
  const fall = clamp((REFERENCE_LIGHT / lit) ** ADAPT_POWER, 1, ADAPT_MAX)
  let exposure = lerp(NIGHT_EXPOSURE, BASE_EXPOSURE * fall, daylight) * 2 ** (env.exposureStops ?? 0)
  if (live && env.exposure === 'auto') {
    const held = Math.max(drawnElevation, AUTO_HOLD_DEGREES)
    const heldSky = liveSky(held, cloud)
    const metered = smooth(clamp((held - SUN_METERED_ABOVE[0]) / (SUN_METERED_ABOVE[1] - SUN_METERED_ABOVE[0]), 0, 1))
    const sunOnSnow = liveSun(held, cloud) * luminance(tint(env.sunColour)) / Math.PI
      * Math.max(0, Math.sin((held + FACING_SLOPE_DEGREES) * Math.PI / 180))
    const skyOnSnow = SKY_LIGHT * heldSky.skyScale * (1 + CLOUD_GREY_LUMINANCE * heldSky.cloudGrey) * luminance(tint(env.skyColour))
    const snow = SNOW_ALBEDO * (sunOnSnow + skyOnSnow)
    const key = AUTO_KEY + (AUTO_KEY_OVERCAST - AUTO_KEY) * heldSky.cloudGrey
    const sunMetered = key / Math.max(snow, 1e-4)
    let metered_exposure = sunMetered
    if (metered < 1) {
      // the shade meter: level snow lit by the sky alone, in the sky's colour
      const skyTint = tint(env.skyColour)
      const shade = SKY_UP.map((c, i) => SNOW_ALBEDO * c * heldSky.skyScale * skyTint[i]
        * (1 + (OVERCAST_SKY_TINT[i] - 1) * heldSky.cloudGrey))
      const shadeMetered = exposureShowing(shade, SHADE_LUMA + (key - 1) * 0.3)
      metered_exposure = shadeMetered + (sunMetered - shadeMetered) * metered
    }
    exposure = clamp(metered_exposure, AUTO_RANGE[0], AUTO_RANGE[1]) * 2 ** (finite(env.exposureStops) ? env.exposureStops : 0)
  }
  // the scene's directional light: the sun, or the moon once it has taken over
  let directional = { azimuth: asked.azimuthDegrees, elevation: drawnElevation }
  let moon = null, moonSky = [0, 0, 0, 1]
  const night = live ? nightLightOf(env.nightLight) : null
  const fade = night ? smooth(clamp(-drawnElevation / MOON_FULL_BELOW, 0, 1)) : 0
  if (night && fade > 0) {
    const strength = night.strength * fade
    const grey = cloud * cloud
    const settled = exposure / 2 ** (finite(env.exposureStops) ? env.exposureStops : 0)
    const skyTint = tint(env.skyColour)
    const skyOnSnow = SKY_UP.map((c, i) => SNOW_ALBEDO * c * skyTint[i] * (1 + (OVERCAST_SKY_TINT[i] - 1) * grey))
    // the moonlit sky's light: snow in the moon's shadow (under cloud, all of it), topped up to its luma
    const shade = strength * (MOON_SHADE_LUMA + (MOON_GLOW_LUMA - MOON_SHADE_LUMA) * grey)
    const glow = scaleShowing(skyOnSnow.map((c) => c * sky.skyScale), skyOnSnow, settled, shade)
    const up = night.elevationDegrees > 0
    // the moon itself, on level snow; cloud takes it away, leaving the glow
    const metered = Math.max(night.elevationDegrees, MOON_METERED_FROM)
    const onSnow = MOON_COLOUR.map((c) => SNOW_ALBEDO * c / Math.PI * Math.sin(metered * Math.PI / 180))
    const lit = shade + (strength * MOON_SNOW_LUMA - shade) * (1 - grey)
    const full = up && grey < 1 ? scaleShowing(skyOnSnow.map((c) => c * (sky.skyScale + glow)), onSnow, settled, lit) : 0
    sky = { ...sky, skyScale: sky.skyScale + glow, skyDome: sky.skyDome - SKY_DOME_FLOOR * strength * (1 - grey) }
    moonSky = [...lightShowing(MOON_SKY, settled).map((c) => c * strength * (1 - grey) / MOON_SKY_AT), MOON_SKY_LOW]
    moon = { strength, up, tint: MOON_COLOUR.map((c, i) => c / SUN_COLOUR[i]), disc: strength * (1 - grey) }
    intensity = full
    if (up) directional = { azimuth: night.azimuthDegrees, elevation: night.elevationDegrees }
  }
  const shown = exposure / 2 ** (finite(env.exposureStops) ? env.exposureStops : 0)
  const sun = { elevation: asked.elevationDegrees, azimuth: asked.azimuthDegrees, drawnElevation, drawnAzimuth: asked.azimuthDegrees, exposure }
  return {
    light: directional, ...(moon ? { moon } : {}),
    sun, intensity, exposure, cloud, forestLight, snow: env.ground === 'snow' ? 1 : 0,
    extinction: visibility >= 1000 ? 0 : 3.912 / (Math.max(0.1, visibility) * 1000),
    // Standalone scenes without a look retain their weather. PGMaps sends an explicit
    // VIA convention (a still surface) or Photo match (wind over water).
    viaLook: env.look === 'via',
    wetGround: env.weather === 'rain' && env.ground !== 'snow',
    wind: env.look === 'via' ? 0 : clamp(finite(env.windMs) ? env.windMs : 1, 0, 20),
    ...(live ? {
      live: sky, moonSky,
      lampLight: LAMP_SHOWN * between(drawnElevation, LAMP_FROM, LAMP_FULL) / shown,
      starLight: STAR_SHOWN * between(drawnElevation, STARS_FROM, STARS_FULL) / shown,
    } : {}),
  }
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

function maskOf(scene, grids, half, region) {
  // Cap the material texture at 1024². The mesh retains the actual DEM post spacing.
  // R closure, G cover category, B disturbance age, A the region's dryness (one value).
  const size = 1024
  const data = new Uint8Array(size ** 2 * 4)
  const dryness = Math.round(255 * region.dryness)
  for (let i = 3; i < data.length; i += 4) data[i] = dryness
  const axes = Float32Array.from({ length: size }, (_, i) => ((i + 0.5) / size * 2 - 1) * half)
  const ages = new Map((scene.fires ?? []).map((fire) => [fire.year, clamp(fire.yearsSinceFire / 20, 0, 1)]))
  const put = (i, category, age) => {
    data[i * 4 + 1] = category
    data[i * 4 + 2] = Math.round(255 * age)
  }
  // each grid's column and row under every texel's (indexAt, once an axis)
  const under = grids.map((grid) => ({
    grid,
    columns: Array.from(axes, (x) => indexAt(grid, x, grid.south)),
    rows: Array.from(axes, (y) => indexAt(grid, grid.west, -y)),
  }))
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    for (const { grid, columns, rows } of under) {
      if (columns[i] < 0 || rows[j] < 0) continue
      const index = rows[j] + columns[i]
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

/** The drawings `speciesDrawing` may choose for trees of these species, and any `drawings` by name, by their place in `variants`. */
export function speciesVariants(variants, species = [], young = [], drawings = []) {
  const ids = new Set([...drawings, ...species.flatMap((id) => [id, id + '_v1', id + '_v2']), ...young.map((id) => id + 'Young')])
  return variants.flatMap(({ id }, i) => ids.has(id) ? [i] : [])
}

function speciesDrawing(byName, species, form, selector = 0) {
  if (form === 2 && byName.has('shrub')) return byName.get('shrub')
  if (form === 1 && byName.has(species + 'Young')) return byName.get(species + 'Young')
  // Keep the old split for packs with two drawings. A third drawing takes one in
  // three stems from both groups, leaving seedlings and shrub forms alone.
  if (form === 0) {
    if (selector % 3 === 2 && byName.has(species + '_v2')) return byName.get(species + '_v2')
    if ((selector & 1) === 1 && byName.has(species + '_v1')) return byName.get(species + '_v1')
  }
  return byName.get(species) ?? byName.get('spruce')
}

function isUprightTree(stem) {
  return !stem.tilted && (stem.variant.kind ?? 0) === 0
}

function treeYaw(east, north, origin) {
  const lng = Math.round((origin.lng + east / (METRES_PER_DEGREE * Math.cos(origin.lat * Math.PI / 180))) * 1e6)
  const lat = Math.round((origin.lat + north / METRES_PER_DEGREE) * 1e6)
  return random(lng, lat, 0x51ed) * 2 * Math.PI
}

// Compute SmartImposter's `Tilted` up-axis `(up_x, up_z)` for a lying stem pointed along
// `headingDegrees` clockwise from north. SmartImposter's `arc(+y -> n)` has `n.y >= 0`, so
// uphill stems track terrain slope and flat/downhill stems lie gently along the ground.
function lyingTilt(headingDegrees, terrain, x, y, length) {
  const rad = ((headingDegrees ?? 0) * Math.PI) / 180
  let dx = Math.sin(rad)
  let dy = Math.cos(rad) // north in PGMaps
  const z0 = terrain.coverage(x, y)
  const z1 = terrain.coverage(x + dx * Math.min(length, 10), y + dy * Math.min(length, 10))
  let horiz = 0.996
  if (finite(z0) && finite(z1) && length > 0.5) {
    const slope = (z1 - z0) / Math.min(length, 10)
    if (slope > 0.04) {
      horiz = clamp(1 / Math.hypot(1, Math.min(slope, 0.75)), 0.72, 0.996)
    } else if (slope < -0.04) {
      // Lay from the lower slope end or keep near horizontal when heading downhill.
      horiz = 0.998
    }
  }
  return { upX: dx * horiz, upZ: -dy * horiz }
}

// Convert stems standing inside a recent wildfire burn (`cover === 7`) into thinned/broken
// charred snags matching the burn age curve. Returns null if the stem already fell.
function applyBurnState(stem, mask, byName) {
  const burntSnag = byName.get('burntSnag')
  if (!burntSnag) return stem
  const k = maskIndex(mask, stem.x, stem.y)
  if (mask.data[k + 1] !== 7) return stem
  const ageYears = (mask.data[k + 2] / 255) * 20
  const keep = Math.max(0.18, Math.exp(-ageYears * 0.085))
  const ix = Math.round(stem.x), iy = Math.round(stem.y)
  if (random(ix, iy, 0x9b17) > keep) return null
  const snap = 0.52 + 0.42 * Math.exp(-ageYears * 0.045) * (0.72 + 0.28 * random(ix, iy, 0x3c51))
  return {
    ...stem,
    variant: burntSnag,
    height: Math.max(2.5, stem.height * snap),
    width: Math.max(1.2, stem.width * 0.42),
  }
}

// A surveyed crown (`trees.profiles`, 32 numbers a tree: PGMaps' crownProfile.ts): the reach in
// eight directions, anticlockwise from east, as a share of the tree's half width; then what is left
// of it at three heights, low to high. `trees.crownTips` has 8 more a tree: what is left at the tip,
// which else is the third height's. The renderer takes their products (pack.rs CrownShape).
const PROFILE_NUMBERS = 32
const CROWN_BYTES = 32
const MAX_CROWN_FACTOR = 4
const MAX_SHAPED_TREES = 65535
function crownBytes(profile, tip = profile.subarray(24)) {
  const bytes = new Uint8Array(CROWN_BYTES)
  for (let row = 0; row < 4; row++) {
    for (let sector = 0; sector < 8; sector++) {
      const factor = profile[sector] * (row < 3 ? profile[8 + row * 8 + sector] : tip[sector])
      bytes[row * 8 + sector] = Math.round(Math.min(factor, MAX_CROWN_FACTOR) * 255 / MAX_CROWN_FACTOR)
    }
  }
  return bytes
}

function treesOf(table, byName, origin, terrain, mask) {
  const { fields, species } = table
  const data = numbers(table.data)
  if (!Array.isArray(fields) || FIELDS.some((name, i) => fields[i] !== name) || data.length % fields.length !== 0) {
    throw new Error('SmartImposter could not read the scene’s tree records.')
  }
  const { profiles, crownTips: tips, drawings, drawingIds = [] } = table
  const count = data.length / fields.length
  const unreadable = (values, each) => values && (!(values instanceof Float32Array) || values.length !== count * each
    || values.some((v) => !finite(v) || v < 0 || v > 6))
  if (unreadable(profiles, PROFILE_NUMBERS) || unreadable(tips, 8)) {
    throw new Error('SmartImposter could not read the scene’s crown profiles.')
  }
  // Which drawing a tree is, by name (1 on, in `drawingIds`; 0 leaves it to its species, as does a name not known here).
  if (drawings && (!(drawings instanceof Uint8Array) || drawings.length !== count || !Array.isArray(drawingIds))) {
    throw new Error('SmartImposter could not read the scene’s tree drawings.')
  }
  const formIndex = fields.indexOf('form')
  const stems = []
  for (let o = 0; o < data.length; o += fields.length) {
    const [x, y, z, speciesId, height, width, tone] = [data[o], data[o + 1], data[o + 2], data[o + 3], data[o + 4], data[o + 5], data[o + 6]]
    const selector = hash(Math.round(x), Math.round(y), 0x71a3)
    const variant = byName.get(drawingIds[(drawings?.[o / fields.length] ?? 0) - 1])
      ?? speciesDrawing(byName, species[speciesId], formIndex < 0 ? 0 : data[o + formIndex], selector)
    if (!variant || ![x, y, z, height, width].every(finite) || height <= 0 || width <= 0) continue
    const ground = terrain.coverage(x, y)
    // Keep the supplied elevation where the receiving DEM has no post.
    const stem = { x, y, z: finite(ground) ? ground : z, height, width, tone, variant, yaw: treeYaw(x, y, origin) }
    const resolved = mask ? applyBurnState(stem, mask, byName) : stem
    if (resolved && profiles && resolved.variant.id !== 'snag') {
      // (a row that starts with 0 is a tree without a measured crown)
      const tree = o / fields.length
      const row = tree * PROFILE_NUMBERS
      if (profiles[row] > 0) resolved.crown = crownBytes(profiles.subarray(row, row + PROFILE_NUMBERS), tips?.subarray(tree * 8, tree * 8 + 8))
    }
    if (resolved) stems.push(resolved)
  }
  return stems
}

function debrisOf(table, byName, origin, terrain) {
  const variant = byName.get('debris')
  if (!table || !variant) return []
  const { fields } = table
  const data = numbers(table.data)
  if (!Array.isArray(fields) || DEBRIS_FIELDS.some((name, i) => fields[i] !== name) || data.length % fields.length !== 0) {
    return []
  }
  const stems = []
  for (let o = 0; o < data.length; o += fields.length) {
    const x = data[o], y = data[o + 1], z = data[o + 2], footprint = data[o + 3]
    if (![x, y, z, footprint].every(finite) || footprint <= 0) continue
    const ground = terrain.coverage(x, y)
    stems.push({
      x, y, z: finite(ground) ? ground : z,
      height: 1.0,
      width: footprint,
      tone: 0.5,
      variant,
      yaw: treeYaw(x, y, origin),
    })
  }
  return stems
}

function treatedOf(table, byName, origin, terrain) {
  if (!table) return []
  const { fields, kinds } = table
  const data = numbers(table.data)
  if (!Array.isArray(fields) || !Array.isArray(kinds)
    || TREATED_FIELDS.some((name, i) => fields[i] !== name) || data.length % fields.length !== 0) {
    return []
  }
  const stems = []
  for (let o = 0; o < data.length; o += fields.length) {
    const x = data[o], y = data[o + 1], z = data[o + 2]
    const kindName = kinds[data[o + 3]]
    const length = data[o + 4], diameter = data[o + 5], heading = data[o + 6]
    const variant = byName.get(kindName)
    if (!variant || ![x, y, z, length, diameter].every(finite) || length <= 0 || diameter <= 0) continue
    const ground = terrain.coverage(x, y)
    const baseZ = finite(ground) ? ground : z
    if (kindName === 'log' || kindName === 'felled') {
      const { upX, upZ } = lyingTilt(heading, terrain, x, y, length)
      stems.push({
        x, y, z: baseZ + Math.min(diameter * 0.4, 0.5),
        height: length,
        width: kindName === 'felled' ? Math.max(diameter * 4.5, length * 0.28) : Math.max(diameter, 0.2),
        tone: 0.5,
        variant,
        yaw: treeYaw(x, y, origin),
        tilted: true,
        upX,
        upZ,
      })
    } else {
      stems.push({
        x, y, z: baseZ,
        height: length,
        width: kindName === 'snag' ? Math.max(diameter * 2.5, length * 0.14) : diameter,
        tone: 0.5,
        variant,
        yaw: treeYaw(x, y, origin),
      })
    }
  }
  return stems
}

// A fixed set of denser fallback tiles around the route, independent of the current eye.
function routeTiles(route, size, half, radius = CORRIDOR_METRES) {
  const tiles = new Map()
  const reach = radius + size / Math.SQRT2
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
  const xOrigin = scene.origin.lng * METRES_PER_DEGREE * Math.cos(scene.origin.lat * Math.PI / 180)
  const yOrigin = scene.origin.lat * METRES_PER_DEGREE
  const radius = scene.liveTreeTiles ? 0 : (scene.treeRadiusMeters ?? 0)
  const spacing = scene.liveTreeTiles?.size ?? 256
  const nearby = routeTiles(scene.liveTreeTiles?.route ?? [], spacing, half)
  // First the cells with their stand and the stems each would need at its trees' own crown width.
  const cells = []
  const place = (stride, west, south, east, north, inCorridor) => {
    const startX = Math.floor((xOrigin + west) / stride), startY = Math.floor((yOrigin + south) / stride)
    for (let row = startY; row * stride - yOrigin < north; row++) {
      for (let col = startX; col * stride - xOrigin < east; col++) {
        const x = (col + 0.5) * stride - xOrigin
        const y = (row + 0.5) * stride - yOrigin
        if (x < west || x >= east || y < south || y >= north) continue
        const tile = Math.floor(x / spacing) + '/' + Math.floor(y / spacing)
        if (nearby.has(tile) !== inCorridor) continue
        const k = maskIndex(mask, x, y), closure = Math.min(MAX_DRAWN_CLOSURE, mask.data[k] / 255), cover = mask.data[k + 1]
        if (cover === 5 || cover === 8 || closure <= 0.01) continue
        let record
        for (const grid of grids) {
          const index = indexAt(grid, x, y)
          if (!finite(grid.heights[index])) continue
          record = grid.records[grid.cells[index]]
          break
        }
        const height = record?.heightMeters ?? record?.species?.[0]?.heightMeters ?? 17
        const lead = record?.species?.[0]?.species ?? 'spruce'
        const natural = height * (scene.species?.[lead]?.crownRatio ?? 0.35)
        const crownArea = stride * stride * -Math.log(1 - closure) * GRID_CROWN_AREA
        const wanted = crownArea / (Math.PI * natural * natural / 4)
        // Where one tree's own crown is more than the cell's share, the cell holds one only so often.
        if (wanted < 1 && random(col, row, 941) > wanted) continue
        cells.push({ col, row, stride, west, south, east, north, closure, record, crownArea: Math.max(crownArea, Math.PI * natural * natural / 4), stems: clamp(Math.ceil(wanted), 1, COARSE_STEMS_PER_CELL) })
      }
    }
  }
  place(step, -half, -half, half, half, false)
  const denseStep = Math.min(step, Math.max(10, Math.ceil(spacing * Math.sqrt(nearby.size / MAX_CORRIDOR_CELLS))))
  for (const [col, row] of nearby.values()) {
    place(denseStep, Math.max(-half, col * spacing), Math.max(-half, row * spacing),
      Math.min(half, (col + 1) * spacing), Math.min(half, (row + 1) * spacing), true)
  }
  // Over the budget, every cell gives up stems alike; its crowns widen to keep its closure.
  const wanted = cells.reduce((sum, cell) => sum + cell.stems, 0)
  const share = Math.min(1, COARSE_STEM_BUDGET / Math.max(1, wanted))
  const trees = []
  for (const cell of cells) {
    const { col, row, stride, record, crownArea } = cell
    const count = share >= 1 ? cell.stems : Math.max(1, Math.floor(cell.stems * share + random(col, row, 2203)))
    // A jittered sub-grid of the cell, its places taken in a fixed shuffled order.
    const side = Math.ceil(Math.sqrt(count))
    const order = side === 1 ? [0] : Array.from({ length: side * side }, (_, i) => i)
      .sort((a, b) => random(col * 16 + (a % 16), row, 3301 + a) - random(col * 16 + (b % 16), row, 3301 + b))
    const sub = stride / side
    const each = crownArea / count
    for (let j = 0; j < count; j++) {
      const salt = 7919 * j
      const sx = order[j] % side, sy = Math.floor(order[j] / side)
      const x = col * stride - xOrigin + (sx + 0.16 + 0.68 * random(col, row, 13 + salt)) * sub
      const y = row * stride - yOrigin + (sy + 0.16 + 0.68 * random(col, row, 83 + salt)) * sub
      if (x < cell.west || x >= cell.east || y < cell.south || y >= cell.north) continue
      if (Math.hypot(x, y) < radius) continue
      const z = terrain.coverage(x, y)
      if (!finite(z)) continue
      let seed = random(col, row, 1591 + salt)
      const component = record?.species.find(({ share: part }) => (seed -= part) <= 0)
      const species = component?.species ?? (random(col, row, 1319 + salt) < 0.65 ? 'spruce' : 'pine')
      const height = (component?.heightMeters ?? record?.heightMeters ?? 17) * (0.85 + 0.3 * random(col, row, 554 + salt))
      const selector = hash(col, row, 0x71a3 + salt)
      const variant = speciesDrawing(byName, species, height < 7 ? 1 : 0, selector)
      if (!variant || height <= 0) continue
      const natural = height * (scene.species?.[species]?.crownRatio ?? 0.35)
      const width = clamp(2 * Math.sqrt(each / Math.PI), 0.7 * natural, height * MAX_CROWN_TO_HEIGHT)
      const tile = Math.floor(x / spacing) + '/' + Math.floor(y / spacing)
      const stem = { x, y, z, height, width, variant, yaw: treeYaw(x, y, scene.origin), tone: seed, tile }
      const resolved = applyBurnState(stem, mask, byName)
      if (resolved) trees.push(resolved)
    }
  }
  return trees
}

// How dry the ground is, from the stand's own species (no BEC zone reaches the renderer), weighted by
// the inventory cells they cover: 1 the dry Interior's ponderosa pine and larch, 0 the wet coast's
// Sitka spruce. West of the Coast Mountains' crest (roughly) the coast's moisture caps it.
const SPECIES_DRYNESS = {
  ponderosaPine: 1, garryOak: 0.9, westernLarch: 0.85, douglasFir: 0.8, pine: 0.75, aspen: 0.7,
  birch: 0.5, spruce: 0.45, fir: 0.4, blackSpruce: 0.4, cottonwood: 0.35,
  hemlock: 0.15, westernRedcedar: 0.15, bigleafMaple: 0.15, yellowCedar: 0.1, redAlder: 0.1, sitkaSpruce: 0.05,
}
const coastCrestLongitude = (lat) => -121.4 - 1.15 * clamp(lat - 49, 0, 8)

export function regionOf(scene, grids) {
  const coastal = scene.origin.lng < coastCrestLongitude(scene.origin.lat)
  let sum = 0, weight = 0
  const grid = grids[0]
  if (grid?.cells.length) {
    const counts = new Map()
    for (const cell of grid.cells) if (finite(cell) && cell >= 0) counts.set(cell, (counts.get(cell) ?? 0) + 1)
    for (const [cell, count] of counts) {
      for (const { species, share } of grid.records[cell]?.species ?? []) {
        const dryness = SPECIES_DRYNESS[species]
        if (dryness === undefined || !(share > 0)) continue
        sum += dryness * share * count
        weight += share * count
      }
    }
  }
  const fromStand = weight > 0 ? sum / weight : (coastal ? 0.15 : 0.7)
  return { coastal, dryness: coastal ? Math.min(fromStand, 0.25) : fromStand }
}

// The distance from a point to the drive's route, through buckets of the segments within reach,
// so a long drive stays cheap. Beyond `reach` (or with no route) it is Infinity.
function routeDistance(route, reach) {
  if (route.length < 2) return () => Infinity
  const cell = ROUTE_BUCKET_METRES
  const pad = Math.ceil(reach / cell)
  const key = (c, r) => (c + 2048) * 4096 + r + 2048
  const buckets = new Map()
  for (let i = 1; i < route.length; i++) {
    const [ax, ay] = route[i - 1], [bx, by] = route[i]
    for (let c = Math.floor(Math.min(ax, bx) / cell) - pad; c <= Math.floor(Math.max(ax, bx) / cell) + pad; c++) {
      for (let r = Math.floor(Math.min(ay, by) / cell) - pad; r <= Math.floor(Math.max(ay, by) / cell) + pad; r++) {
        const k = key(c, r)
        const list = buckets.get(k)
        if (list) list.push(i)
        else buckets.set(k, [i])
      }
    }
  }
  return (x, y) => {
    const list = buckets.get(key(Math.floor(x / cell), Math.floor(y / cell)))
    let best = Infinity
    for (const i of list ?? []) {
      const [ax, ay] = route[i - 1], [bx, by] = route[i]
      const dx = bx - ax, dy = by - ay
      const along = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1), 0, 1)
      best = Math.min(best, Math.hypot(x - ax - along * dx, y - ay - along * dy))
    }
    return best <= reach ? best : Infinity
  }
}

// How much of a cell's ground the grass carpet covers, by inventory cover (SCENE_COVER) and age.
function grassShare(cover, closure, ageYears, dryness) {
  switch (cover) {
    case 0: return (1 - closure) ** 1.6 * (0.25 + 0.6 * dryness)
    case 1: return 0.75 * (1 - 0.6 * closure)
    case 2: return 0.55
    case 3: return 0.95
    case 4: return 0.12
    case 6: return clamp((ageYears - 0.5) / 4, 0.1, 0.9)
    case 7: return clamp((ageYears - 1) / 5, 0, 0.75)
    default: return 0
  }
}

// A carpet of generated grass patches along the drive (or round the camera of a still scene): a
// dense band near the road and a sparser one beyond, where the ground's own colour carries on. The
// road the drive follows stays clear. Patches nearest the road come first, so a trimmed carpet
// loses its outer band.
function grassCarpet(scene, terrain, mask, byName, region) {
  const model = byName.get(region.dryness >= 0.5 ? 'dryGrass' : 'meadowGrass') ?? byName.get('dryGrass') ?? byName.get('meadowGrass')
  if (!model) return []
  const { half } = terrain
  const route = scene.liveTreeTiles?.route ?? []
  const [cx, cy] = scene.camera?.position ?? [0, 0]
  const toRoute = routeDistance(route, GRASS_FAR_METRES)
  const distance = route.length >= 2 ? toRoute : (x, y) => Math.hypot(x - cx, y - cy)
  const segments = route.length >= 2 ? route.slice(1).map((end, i) => [route[i], end]) : [[[cx, cy], [cx, cy]]]
  let length = 0
  for (const [[ax, ay], [bx, by]] of segments) length += Math.hypot(bx - ax, by - ay)
  const xOrigin = scene.origin.lng * METRES_PER_DEGREE * Math.cos(scene.origin.lat * Math.PI / 180)
  const yOrigin = scene.origin.lat * METRES_PER_DEGREE
  const patches = []
  const tier = (stride, inner, outer, salt) => {
    // Widen the stride where the drive is too long for the budget left.
    const area = 2 * (outer - inner) * length + Math.PI * (outer * outer - inner * inner)
    const room = MAX_GRASS_PATCHES - patches.length
    if (room <= 0) return
    stride *= Math.max(1, Math.sqrt(area / (stride * stride) / room))
    const seen = new Set()
    for (const [[ax, ay], [bx, by]] of segments) {
      const west = Math.max(-half, Math.min(ax, bx) - outer), east = Math.min(half, Math.max(ax, bx) + outer)
      const south = Math.max(-half, Math.min(ay, by) - outer), north = Math.min(half, Math.max(ay, by) + outer)
      for (let row = Math.floor((yOrigin + south) / stride); row * stride - yOrigin < north; row++) {
        for (let col = Math.floor((xOrigin + west) / stride); col * stride - xOrigin < east; col++) {
          const k = col * 67108864 + row
          if (seen.has(k)) continue
          seen.add(k)
          if (patches.length >= MAX_GRASS_PATCHES) return
          const x = (col + 0.1 + 0.8 * random(col, row, 0x5a17 + salt)) * stride - xOrigin
          const y = (row + 0.1 + 0.8 * random(col, row, 0x3c29 + salt)) * stride - yOrigin
          const d = distance(x, y)
          if (d <= inner || d > outer || (route.length >= 2 && d < ROAD_CLEAR_METRES)) continue
          const m = maskIndex(mask, x, y)
          const cover = mask.data[m + 1]
          const closure = mask.data[m] / 255
          const share = grassShare(cover, closure, (mask.data[m + 2] / 255) * 20, region.dryness)
          if (random(col, row, 0x7e41 + salt) >= share) continue
          const z = terrain.coverage(x, y)
          if (!finite(z)) continue
          // A forest understory has low tufts and bare patches between
          // taller clumps. Leave the meadow and cutblock succession intact.
          const patch = random(Math.floor((xOrigin + x) / 5), Math.floor((yOrigin + y) / 5), 0x78ba)
          const vigour = cover <= 1 ? (0.48 + 0.52 * patch) * (1 - 0.32 * closure) : 1
          patches.push({
            x, y, z,
            height: model.height * vigour * (0.75 + 0.5 * random(col, row, 0x1b03 + salt)),
            width: model.width * Math.sqrt(vigour) * (0.8 + 0.45 * random(col, row, 0x2e57 + salt)),
            tone: random(col, row, 0x4f11 + salt),
            variant: model,
            yaw: treeYaw(x, y, scene.origin),
          })
        }
      }
    }
  }
  tier(GRASS_NEAR_STRIDE, -1, GRASS_NEAR_METRES, 0)
  tier(GRASS_FAR_STRIDE, GRASS_NEAR_METRES, GRASS_FAR_METRES, 0x101)
  return patches
}

// The normal export already carries slash piles. Add loose wood only for
// young, explicitly clearcut openings. Preserve authored treatment layouts.
// Use the mask as a cheap reject, then the rings themselves: an 8 km skyline
// can put a whole road or a retention island inside a single mask texel.
function cutSites(scene, mask, distance, corridor) {
  if (!scene.openings?.length || numbers(scene.treated?.data).length) return null
  const polygons = []
  function add(rings, cut) {
    let west = Infinity, east = -Infinity, south = Infinity, north = -Infinity
    for (const ring of rings) for (const [x, y] of ring) {
      west = Math.min(west, x)
      east = Math.max(east, x)
      south = Math.min(south, y)
      north = Math.max(north, y)
    }
    polygons.push({ west, east, south, north, rings, cut })
  }
  for (const opening of scene.openings) {
    const { ageYears, retainedShare } = opening
    add(opening.rings ?? [], retainedShare === 0 && finite(ageYears) && ageYears >= 0 && ageYears <= 6)
  }
  if (!polygons.some((p) => p.cut)) return null
  for (const water of scene.water ?? []) add(water.rings ?? [], false)
  for (const scar of scene.roadScars ?? []) add([scar.ring], false)
  return (x, y) => {
    const d = distance(x, y)
    if (d > UNDERSTORY_RADIUS_METRES || (corridor && d < ROAD_CLEAR_METRES)) return false
    if (mask.data[maskIndex(mask, x, y) + 1] !== 6) return false
    let eligible = false
    for (const p of polygons) {
      if (x < p.west || x > p.east || y < p.south || y > p.north) continue
      let inside = false
      for (const ring of p.rings) {
        for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
          const [ax, ay] = ring[i], [bx, by] = ring[j]
          if ((ay > y) !== (by > y) && x < ax + (bx - ax) * (y - ay) / (by - ay)) inside = !inside
        }
      }
      if (!inside) continue
      if (!p.cut) return false
      eligible = true
    }
    return eligible
  }
}

function cutWood(x, y, z, col, row, age, site, terrain, byName, piles, origin) {
  const choice = random(col, row, 0xb1d4)
  if (choice > 0.72 - age * 0.08 || !site(x, y)) return null
  const id = choice < 0.29 ? 'stump' : choice < 0.59 ? 'log' : 'debris'
  if (id === 'debris' && !piles) return null
  const variant = byName.get(id)
  if (!variant) return null
  const yaw = treeYaw(x, y, origin)
  const size = random(col, row, 0xab09)
  const stem = { x, y, z, variant, yaw, tone: 0.5 }
  if (id !== 'log') {
    const width = id === 'stump' ? 0.22 + 0.39 * size : 1.3 + 1.6 * size
    const height = id === 'stump' ? 0.18 + 0.32 * random(col, row, 0x6911) : 0.18 * width
    for (const [i, j] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
      const u = x + i * width * 0.5, v = y + j * width * 0.5
      const h = terrain.coverage(u, v)
      if (!site(u, v) || !finite(h) || Math.abs(h - z) > height * 0.55) return null
    }
    return { ...stem, width, height }
  }
  // The renderer encodes the positive vertical root of the up vector.
  // Anchor at the lower end, shorten the horizontal projection on slopes,
  // and reject logs spanning a gully or an excluded surface.
  const span = 1.1 + size * 3.3
  const width = 0.09 + 0.21 * random(col, row, 0xc81a)
  const dx = Math.cos(yaw) * span, dy = Math.sin(yaw) * span
  const end = terrain.coverage(x + dx, y + dy)
  if (!finite(end) || Math.abs(end - z) > 0.65 * span) return null
  const steps = Math.ceil(span / 0.4)
  for (let i = 1; i <= steps; i++) {
    const t = i / steps, u = x + dx * t, v = y + dy * t
    const h = terrain.coverage(u, v)
    if (!site(u, v) || !finite(h) || Math.abs(h - lerp(z, end, t)) > width * 0.32) return null
  }
  const height = Math.hypot(span, end - z)
  const sign = end < z ? -1 : 1
  if (end < z) { stem.x += dx; stem.y += dy }
  return { ...stem, z: Math.min(z, end) + width * 0.42, width, height,
    tilted: true, upX: sign * dx / height, upZ: -sign * dy / height }
}

// Deterministic BC understory, cutblock regeneration, wetland sedge and boulder scatter driven
// by VRI ground cover (`mask`), cutblock age, and wildfire age. Only places models present in
// the baked pack (`byName`) and stays bounded to the near corridor / viewing radius.
function groundLayer(scene, terrain, mask, byName, region, infill, budget) {
  const hasGroundModels = ['salal', 'huckleberry', 'devilsClub', 'swordFern', 'brackenFern',
    'fireweed', 'sedgeGrass', 'coniferSeedling', 'boulder'].some((id) => byName.has(id))
  const wood = infill && ['stump', 'log', 'debris'].some((id) => byName.has(id))
  if ((!hasGroundModels && !wood) || budget <= 0) return []

  const { half } = terrain
  const [cx, cy] = scene.camera?.position ?? [0, 0]
  const reach = infill ? UNDERSTORY_RADIUS_METRES : GROUND_RADIUS_METRES
  const xOrigin = scene.origin.lng * METRES_PER_DEGREE * Math.cos(scene.origin.lat * Math.PI / 180)
  const yOrigin = scene.origin.lat * METRES_PER_DEGREE
  const route = scene.liveTreeTiles?.route ?? []
  const boxes = []
  let stride = infill ? 2.6 : 7
  if (route.length >= 2) {
    const spacing = scene.liveTreeTiles?.size ?? 256
    const tiles = routeTiles(route, spacing, half, infill ? reach : CORRIDOR_METRES)
    // Preserve a uniform distribution along long routes within a fixed sampling budget.
    if (infill) stride = Math.max(stride, spacing * Math.sqrt(tiles.size / MAX_UNDERSTORY_CELLS))
    for (const [col, row] of tiles.values()) {
      boxes.push([
        Math.max(-half, col * spacing), Math.max(-half, row * spacing),
        Math.min(half, (col + 1) * spacing), Math.min(half, (row + 1) * spacing),
      ])
    }
  } else {
    boxes.push([
      Math.max(-half, cx - reach), Math.max(-half, cy - reach),
      Math.min(half, cx + reach), Math.min(half, cy + reach),
    ])
  }

  const corridor = route.length >= 2
  const plants = []
  const pick = (...ids) => {
    const found = ids.map((id) => byName.get(id)).filter(Boolean)
    return found
  }
  // Salal and sword fern belong to the coast; the Interior wet belt keeps devil's club and ferns;
  // the dry Interior's floor is mostly grass (the carpet) with scattered huckleberry.
  const dry = !region.coastal && region.dryness >= 0.45
  const shrubPool = region.coastal ? pick('salal', 'huckleberry', 'shrub') : pick('huckleberry', 'shrub')
  const herbPool = dry ? pick('sedgeGrass') : pick('sedgeGrass', 'brackenFern')
  const forestFloor = region.coastal ? pick('swordFern', 'salal', 'huckleberry', 'devilsClub')
    : dry ? pick('huckleberry') : pick('devilsClub', 'huckleberry', 'swordFern', 'brackenFern')
  const floorShare = dry ? 0.1 : 0.22
  const toRoute = routeDistance(route, infill ? reach : ROAD_CLEAR_METRES)
  const distance = corridor ? toRoute : (x, y) => Math.hypot(x - cx, y - cy)
  const site = wood ? cutSites(scene, mask, distance, corridor) : null
  const piles = site && !numbers(scene.debris?.data).length
  const herbs = dry ? pick('dryGrass', 'huckleberry') : pick('swordFern', 'brackenFern', 'huckleberry')
  const fireweed = byName.get('fireweed')
  const seedling = byName.get('coniferSeedling')
  const bracken = byName.get('brackenFern')
  const boulder = byName.get('boulder')
  const shrub = byName.get('shrub') ?? byName.get('huckleberry')

  for (const [west, south, east, north] of boxes) {
    const startX = Math.floor((xOrigin + west) / stride)
    const startY = Math.floor((yOrigin + south) / stride)
    for (let row = startY; row * stride - yOrigin < north; row++) {
      for (let col = startX; col * stride - xOrigin < east; col++) {
        if (plants.length >= budget) return plants
        const x = (col + 0.12 + 0.76 * random(col, row, 0x2411)) * stride - xOrigin
        const y = (row + 0.12 + 0.76 * random(col, row, 0x6239)) * stride - yOrigin
        if (x < west || x >= east || y < south || y >= north) continue
        const d = distance(x, y)
        if (((!corridor || infill) && d > reach) || (corridor && d < ROAD_CLEAR_METRES)) continue
        const k = maskIndex(mask, x, y)
        const closure = mask.data[k] / 255
        const cover = mask.data[k + 1]
        const ageYears = (mask.data[k + 2] / 255) * 20
        if (cover === 5 || cover === 8) continue
        if (infill && cover === 6) {
          if (!site || random(col, row, 0x750b) * 24 > reach - d) continue
          const z = terrain.coverage(x, y)
          if (!finite(z)) continue
          const piece = cutWood(x, y, z, col, row, ageYears, site, terrain, byName, piles, scene.origin)
          if (piece) plants.push(piece)
          continue
        }
        if (infill) {
          if (cover !== 0 && cover !== 1 && cover !== 2) continue
          // Break up the carpet into roughly 9 m patches. The same seed in
          // map metres survives a change of camera. Taper near the outer edge.
          const patch = random(Math.floor((xOrigin + x) / 9), Math.floor((yOrigin + y) / 9), 0x2e85)
          if (patch > 0.62 || random(col, row, 0x750b) * 30 > reach - d) continue
        }
        const z = terrain.coverage(x, y)
        if (!finite(z)) continue
        const roll = random(col, row, 0x4a7b)
        const sizeJitter = (infill ? 0.47 : 0.75) + 0.5 * random(col, row, 0x81d3)
        let variant = null
        let height = 1
        let width = 1

        if (cover === 2 && shrubPool.length && roll < 0.65) {
          // VRI shrubland: salal / huckleberry / alder-willow clumps.
          variant = shrubPool[hash(col, row, 0x11) % shrubPool.length]
          height = variant.height * sizeJitter
          width = variant.width * sizeJitter
        } else if (cover === 3 && herbPool.length && roll < (dry ? 0.25 : 0.72)) {
          // VRI herb / meadow / wetland: sedge grass swards and bracken fern.
          variant = herbPool[hash(col, row, 0x22) % herbPool.length]
          height = variant.height * sizeJitter
          width = variant.width * (0.85 + 0.35 * sizeJitter)
        } else if (cover === 4 && boulder && roll < 0.24) {
          // VRI rock / bluff / talus: mossy granite boulder clusters.
          variant = boulder
          const scale = 0.7 + 0.9 * random(col, row, 0x33)
          height = variant.height * scale
          width = variant.width * scale
        } else if (cover === 6) {
          // Cutblock opening: age-dependent fireweed, planted seedlings, bracken and regenerating shrubs.
          if (ageYears >= 1 && ageYears <= 7 && fireweed && roll < 0.44) {
            variant = fireweed
            height = variant.height * (0.75 + 0.45 * random(col, row, 0x44))
            width = variant.width * sizeJitter
          } else if (ageYears >= 2 && ageYears <= 12 && seedling && roll < 0.72) {
            variant = seedling
            const growth = clamp((ageYears - 1) / 10, 0.25, 1.55)
            height = variant.height * growth * (0.8 + 0.4 * random(col, row, 0x55))
            width = variant.width * growth * (0.8 + 0.4 * random(col, row, 0x66))
          } else if (ageYears >= 4 && shrub && roll < 0.85) {
            variant = shrub
            height = variant.height * (0.55 + 0.45 * clamp(ageYears / 15, 0, 1))
            width = variant.width * (0.65 + 0.35 * clamp(ageYears / 15, 0, 1))
          } else if (bracken && !dry && roll < 0.92) {
            variant = bracken
            height = variant.height * sizeJitter
            width = variant.width * sizeJitter
          }
        } else if (cover === 7) {
          // Wildfire burn: post-fire fireweed, regenerating shrubs and conifer seedlings.
          if (ageYears >= 1 && ageYears <= 6 && fireweed && roll < 0.38) {
            variant = fireweed
            height = variant.height * sizeJitter
            width = variant.width * sizeJitter
          } else if (ageYears >= 3 && ageYears <= 15 && seedling && roll < 0.58) {
            variant = seedling
            const growth = clamp((ageYears - 2) / 12, 0.25, 1.35)
            height = variant.height * growth
            width = variant.width * growth
          } else if (ageYears >= 3 && shrub && roll < 0.72) {
            variant = shrub
            height = variant.height * (0.5 + 0.4 * clamp(ageYears / 15, 0, 1))
            width = variant.width * (0.6 + 0.35 * clamp(ageYears / 15, 0, 1))
          }
        } else if ((cover === 0 || cover === 1) && forestFloor.length && closure < 0.88 && roll < (infill ? 0.65 : floorShare)) {
          // Understory ferns, salal, huckleberry and devil's club under open/moderate canopy.
          if (d <= 220 || corridor) {
            // Nearby plants share a dominant species. Dense shade favours
            // small ferns in wet stands and thinner cover on dry ground.
            const patch = hash(Math.floor((xOrigin + x) / 7), Math.floor((yOrigin + y) / 7), 0x77)
            const pool = infill && herbs.length && (closure > 0.55 || roll < 0.33) ? herbs : forestFloor
            variant = pool[infill ? patch % pool.length : hash(col, row, 0x77) % pool.length]
            height = variant.height * sizeJitter
            width = variant.width * sizeJitter
          }
        }

        if (!variant || height <= 0 || width <= 0) continue
        plants.push({
          x, y, z, height, width,
          tone: random(col, row, 0x99),
          variant,
          yaw: treeYaw(x, y, scene.origin),
        })
        // Small satellite clumps around a parent, each rechecked against
        // the DEM, road clearance, canopy and cover (including cut edges).
        if (!infill || cover > 1 || !herbs.length) continue
        const count = Math.floor(random(col, row, 0x7162) * (dry ? 3 : 5) * (1 - closure * 0.65))
        for (let i = 0; i < count && plants.length < budget; i++) {
          const angle = random(col, row, 0x2cb4) * Math.PI * 2 + i * 2.4
          const r = 0.42 + random(col, row, 0x42a1 + i) * 0.85
          const u = x + r * Math.cos(angle), v = y + r * Math.sin(angle)
          const dist = distance(u, v)
          if (dist > reach || (corridor && dist < ROAD_CLEAR_METRES)) continue
          const k = maskIndex(mask, u, v)
          if (mask.data[k + 1] !== cover || mask.data[k] > 224) continue
          const h = terrain.coverage(u, v)
          if (!finite(h) || Math.abs(h - z) > 0.75 * r) continue
          const companion = herbs[hash(col, row, 0x321c + i) % herbs.length]
          const scale = (0.18 + 0.33 * random(col, row, 0xdd3c + i)) * (1 - 0.28 * closure)
          plants.push({ x: u, y: v, z: h, height: companion.height * scale, width: companion.width * scale,
            tone: random(col, row, 0xabcc + i), variant: companion, yaw: treeYaw(u, v, scene.origin) })
        }
      }
    }
  }
  return plants
}

export function prepareScene(scene, variants) {
  if (scene?.format !== 'pgmaps-forest-scene' || scene.version !== 1 || !scene.origin || !scene.terrain || !scene.trees) {
    throw new Error('Select a PGMaps forest scene (version 1).')
  }
  const grids = [scene.terrain, scene.farTerrain, scene.skylineTerrain].filter(Boolean).map(readGrid)
  const terrain = terrainOf(scene, grids)
  const region = regionOf(scene, grids)
  const mask = maskOf(scene, grids, terrain.half, region)
  const byName = new Map(variants.map((variant, index) => [variant.id, { ...variant, index }]))
  const detailed = treesOf(scene.trees, byName, scene.origin, terrain, mask)
  const coarse = coarseForest(scene, grids, terrain, mask, byName)
  // Under groomed snow (a live scene's `snowRuns` with snow on the ground) the generated
  // understory, grass and ground plants are buried; trees, debris and treatments still stand.
  const buried = groomedSnowScene(scene)
  const ground = buried ? [] : groundLayer(scene, terrain, mask, byName, region, false, MAX_GROUND_PLANTS)
  const props = [
    ...debrisOf(scene.debris, byName, scene.origin, terrain),
    ...treatedOf(scene.treated, byName, scene.origin, terrain),
    ...ground,
  ]
  // Keep fine understory optional. A late streamed tile always takes priority.
  const understory = buried ? [] : groundLayer(scene, terrain, mask, byName, region, true, MAX_GROUND_PLANTS - ground.length)
  const grass = buried ? [] : grassCarpet(scene, terrain, mask, byName, region)
  return {
    scene, terrain, detailed, coarse, props, understory, grass, mask, region,
    tileTrees(data, fields, species) {
      return treesOf({ data, fields, species }, byName, scene.origin, terrain, mask)
    },
  }
}

export function encodeForest(prepared, tiles = new Map()) {
  const { mask, terrain, coarse, detailed, props = [], understory = [], grass = [] } = prepared
  const all = detailed.concat(coarse.filter((stem) => !tiles.has(stem.tile)))
  for (const stems of tiles.values()) for (const stem of stems) all.push(stem)
  for (const stem of props) all.push(stem)
  if (all.length > MAX_STEMS) throw new RangeError('This preview exceeds the 500,000-stem worker budget.')
  const infillCount = Math.min(understory.length, MAX_STEMS - all.length)
  for (let i = 0; i < infillCount; i++) all.push(understory[i])
  // Grass takes what the budget leaves, its outer band first to go.
  const grassCount = Math.min(grass.length, MAX_STEMS - all.length)
  for (let i = 0; i < grassCount; i++) all.push(grass[i])

  // SISC v2 orders: upright kind=0 trees first (`0..trees`), then upright non-trees (`trees..upright`),
  // then tilted/lying stems (`upright..upright+tilted`), followed by `far_mask`, followed by
  // `(upright + tilted)` horizontal width scales, followed by the surveyed crowns (32 bytes each,
  // of the first trees; their size and count at bytes 36 and 40).
  let uprightTrees = []
  const uprightOther = []
  const tilted = []
  for (const stem of all) {
    if (stem.tilted) tilted.push(stem)
    else if (isUprightTree(stem)) uprightTrees.push(stem)
    else uprightOther.push(stem)
  }
  // Trees with a surveyed crown come first, so that a record's place is its tree's.
  const shaped = uprightTrees.filter((stem) => stem.crown).slice(0, MAX_SHAPED_TREES)
  if (shaped.length) {
    const first = new Set(shaped)
    uprightTrees = shaped.concat(uprightTrees.filter((stem) => !first.has(stem)))
  }
  const upright = uprightTrees.concat(uprightOther)
  const treeCount = uprightTrees.length
  const uprightCount = upright.length
  const tiltedCount = tilted.length
  const totalCount = uprightCount + tiltedCount
  const maskOffset = 48 + uprightCount * 24 + tiltedCount * 32
  const widthOffset = maskOffset + mask.data.length
  const crownOffset = widthOffset + totalCount * 4
  const { bytes, view } = block('SISC', crownOffset + shaped.length * CROWN_BYTES, 2)
  if (shaped.length) {
    view.setUint32(36, CROWN_BYTES, true)
    view.setUint32(40, shaped.length, true)
    shaped.forEach((stem, i) => bytes.set(stem.crown, crownOffset + i * CROWN_BYTES))
  }
  view.setUint32(8, treeCount, true)
  view.setUint32(12, uprightCount, true)
  view.setUint32(16, tiltedCount, true)
  view.setFloat32(20, terrain.half * Math.SQRT2, true)
  view.setUint32(24, 24, true)
  view.setUint32(28, 32, true)
  view.setUint32(32, mask.size, true)

  for (let i = 0; i < uprightCount; i++) {
    const stem = upright[i]
    const off = 48 + i * 24
    const turn = Math.floor(stem.yaw / (Math.PI * 2) * 65536) * (Math.PI * 2 / 65536)
    view.setFloat32(off, stem.x, true)
    view.setFloat32(off + 4, stem.z, true)
    view.setFloat32(off + 8, -stem.y, true)
    view.setFloat32(off + 12, stem.height / stem.variant.height, true)
    view.setFloat32(off + 16, turn, true)
    const seed = (hash(Math.round(stem.x), Math.round(stem.y), 101) & 0x1fff) || 1
    view.setUint32(off + 20, stem.variant.index | (seed << 8), true)
    view.setFloat32(widthOffset + i * 4, Math.max(1e-4, stem.width / stem.variant.width), true)
  }
  for (let i = 0; i < tiltedCount; i++) {
    const stem = tilted[i]
    const off = 48 + uprightCount * 24 + i * 32
    const turn = Math.floor(stem.yaw / (Math.PI * 2) * 65536) * (Math.PI * 2 / 65536)
    view.setFloat32(off, stem.x, true)
    view.setFloat32(off + 4, stem.z, true)
    view.setFloat32(off + 8, -stem.y, true)
    view.setFloat32(off + 12, stem.height / stem.variant.height, true)
    view.setFloat32(off + 16, turn, true)
    const seed = (hash(Math.round(stem.x), Math.round(stem.y), 101) & 0x1fff) || 1
    // SISC Tilted (pack.rs) stores the two axis components before
    // the variant word. Only upright records put the variant at byte 20.
    view.setFloat32(off + 20, stem.upX ?? 0, true)
    view.setFloat32(off + 24, stem.upZ ?? 0, true)
    view.setUint32(off + 28, stem.variant.index | (seed << 8), true)
    view.setFloat32(widthOffset + (uprightCount + i) * 4, Math.max(1e-4, stem.width / stem.variant.width), true)
  }
  bytes.set(mask.data, maskOffset)
  return {
    bytes,
    count: totalCount,
    trees: treeCount,
    upright: uprightCount,
    tilted: tiltedCount,
    grass: grassCount,
    shaped: shaped.length,
    detailed: detailed.length + [...tiles.values()].reduce((sum, stems) => sum + stems.length, 0),
  }
}

// Tile generation is checked by the worker. Preserve arrival order, including
// evictions followed by replacement. A retry must not rebuild the GPU forest.
export function applyTileUpdates(scene, resident, batches) {
  const next = new Map(resident)
  for (const batch of batches) {
    for (const key of batch.remove ?? []) next.delete(key)
    for (const tile of batch.add ?? []) {
      const key = tile.x + '/' + tile.y
      const detail = scene.tileTrees(tile.data, batch.fields, batch.species)
      const old = next.get(key)
      const same = old?.length === detail.length && detail.every((stem, i) => {
        const prev = old[i]
        return stem.x === prev.x && stem.y === prev.y && stem.z === prev.z &&
          stem.variant.index === prev.variant.index && stem.height === prev.height &&
          stem.width === prev.width && stem.yaw === prev.yaw && stem.tilted === prev.tilted &&
          stem.upX === prev.upX && stem.upZ === prev.upZ
      })
      if (!same) next.set(key, detail)
    }
  }
  if (next.size === resident.size && [...next].every(([key, value]) => resident.get(key) === value)) return resident
  return next
}

// Only for an already-mounted scene. The receiver retains the ground bytes
// and their original resolution. Keep mask.half for the radius check.
export function encodeInstanceUpdate(scene, tiles) {
  const mask = { half: scene.mask.half, data: new Uint8Array(0), size: 0 }
  return encodeForest({ ...scene, mask }, tiles)
}
