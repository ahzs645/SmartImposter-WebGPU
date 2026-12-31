# SmartImposter for PGMaps

This build uses the combined `forest` renderer in `harness/src/techniques/tz_forest.rs`.
It draws close trees as meshes, marches their depth atlases in the middle distance,
rasterizes smaller crowns in compute, and traces shadows through the same atlases.

## Browser preview

Install Rust with the `wasm32-unknown-unknown` target and Node.js 22 or later. Build
and serve the generated files with:

```sh
npm run build:pgmaps-worker
npm run preview
```

Open http://127.0.0.1:4177 in a browser with worker WebGPU and OffscreenCanvas.
BC-capable devices sample the compressed textures directly. On other GPUs the
worker decodes BC3 to RGBA8 and BC5 to RG8. It omits the largest mip level
when at least two levels remain, keeping the expanded atlas memory bounded.
The preview starts with a generated spruce stand. Drag to look and
use WASD and Q/E to fly. Press 1 to return to the road or 2 to see the terrain
from above. **Open a PGMaps 3D scene** reads the local JSON exported by PGMaps.

The build uses `wasm-bindgen-cli 0.2.130` from the path, `PGMAPS_WASM_BINDGEN`,
or Cargo's local build directory. Cargo installs the version into `target/`
when needed. Run `npm run test:pgmaps` to check the scene and tile inputs.

## PGMaps worker

PGMaps calls the same build with `--models=<generated mesh JSON>`. The input
contains the generated bough texture and the mesh positions, normals, bark
weights, texture coordinates, triangle indices and palette for each drawing.
`bake.mjs` uses the same foliage cutout for the mesh and the 144 depth and
colour views per drawing. It bakes on the CPU with coverage-preserving mipmaps.
The output records its version and the generated source kit's hash.

The module worker receives `pgmaps-worker-init` with the transferred canvas,
and then scene, camera, viewport, environment and tree-tile messages. Scene v1
uses east, north and absolute elevation. The worker maps it to east, elevation
and south, preserving the vertical lens and the individual tree's height and
crown width. The demo's older SISC reader uses uniform scale. PGMaps' internal
SISC v2 writes a separate horizontal scale without changing PGMaps saved files.

A page may send `pgmaps-warm` straight after `pgmaps-worker-init`, before it has a
scene: `live` when frames will drive it, `species`, `youngSpecies` and `drawings` for the trees
it will hold. The worker fetches those models and compiles the shaders meanwhile.
The message is a hint and never changes the picture.

`pipelines.mjs` keeps every GPU pipeline by its contents. The renderer's first
pipelines are asked for with `create…PipelineAsync` during a start on a small
stand-in scene, so nothing waits behind them; later starts, after a resize or for
another scene, compile nothing. `?nowarm` on the worker's address turns this off to
compare. The trace stage `started` gives the pipelines compiled while a start waited.

`build.mjs` names the WebAssembly, manifest and plant catalogue by a hash of their
contents in the worker's entry, and the manifest names each model file the same way.
The worker asks for them with `?v=<hash>`, so a browser keeps an unchanged file
without asking the server again. The entry itself has no such name: serve it so that
a new build is noticed.

The route's terrain and material mask stay mounted across tree-tile updates.
With `tree-tile-route-v1`, fallback trees grow at finer spacing in the tiles
within 480 metres of the route. The worker budgets about 96,000 candidate
positions there and uses a coarser grid elsewhere. Distant ground uses the
inventory crown closure to fill between the impostors. The same frame swaps
detail for coarse trees in a tile, and eviction restores coarse trees. The
viewing gap applies to trees, canopy shading and shadows. The buffer holds up
to 1.3 million pixels and the stand holds up to 500,000 stems. Lighting, snow
cover and visibility update during the drive. PGMaps' report renderers handle
report class rasters.

## Road view appearance

In the PGMaps worker, `look: "via"` gives the canopy a warmer olive balance,
lightens the horizon and holds the water still. `look: "photo"` uses cooler
diffuse light and takes `windMs` in metres per second. Zero wind keeps the
shore in focus. Both use the selected sun, exposure and visibility. Scenes
without a look retain the standalone wind setting.

The forest pass marks mapped water in the signed alpha channel of its HDR
target. Before temporal accumulation, the water reads the current frame’s
colour and reverse depth. The reflection can show only visible terrain and
plants. It falls back to sky where the ray leaves the frame or meets a
foreground object or other water. The effect changes no terrain height, depth
sample, tree placement or coverage. It supplies no report classes.

## Asset provenance

The engine retains SmartImposter's MIT notice. This build generates its own tree
meshes and atlases from the supplied PGMaps source or the original sample spruce
in `example.mjs`. The compiled PGMaps build excludes the canopy tables fitted
to the upstream benchmark plants. The upstream benchmark and its separate asset
requirements are described in the repository README.

## Moving the camera

The forest worker draws at half the requested width and height during a pan or a drive.
After 300 ms without a pose change it clears temporal history and accumulates 16
samples at the requested resolution. The configured pixel cap and resolution
scale still apply. A change to the window size or lens can rebuild the targets.
Motion alone reuses the full attachments, scene, and forest. The worker's
`moving`, `samples` and `nearLoaded` statistics describe the latest draw.

For comparison, append `?full` to the worker URL to hold full resolution.
`?travelShadows=1` blends from traced shadows into the stand model over
350–1,000 m while moving. `?hiz=1` tests far tiles against the depth pyramid.
Both experiments default to off. `?eager=1` forces immediate mesh downloads.

A static PGMaps scene can defer the near meshes until the camera comes within
40 m of their conservative drawing range. The generated near materials use
brightness 1 and translucency 0.33. Keep those defaults in sync with the baker.
Once a deferred download finishes the worker rebuilds the forest once to bind
the meshes. The live tree stream and custom LOD configurations load meshes
up front. Batched live tile edits keep the original ground mask in WASM and
replace the instance records and widths. The worker keeps the terrain,
mesh materials, lighting tables, render targets and pipelines on the GPU.
The default PGMaps path gets diffuse shade from the fixed inventory mask
and traces direct lighting. It has no use for the stand model's canopy
textures. It binds a single placeholder texel and skips building those maps.
Custom configurations that sample them retain the full builder. During
automatic half-resolution movement only, direct shadows transition between
160 and 470 metres to estimates from crown visibility and ground closure.
Full resolution resumes traced shadows at every distance.

Live v2 scenes can retain up to 64 MiB of instance and grid data on the CPU.
Unchanged Morton leaves keep their shadow-cell membership. Edits remap their
indices and rebuild touched cell lists, packed height offsets and parent
maxima, including empty cells after eviction. The cached grid keeps its
origin as long as new boxes fit. New bounds, large edits or a cache miss
use a fresh grid. The tree index and far records are still regenerated.
Growing a storage buffer replaces that allocation. A change in which
species can use distant crowns triggers a full forest rebuild.
The harness reports `shadow cells refreshed` (−1 on a new grid),
`shadow cells cached`, `grid build ms`, `trace only` and `canopy build ms`.

Only category 6 receives the procedural cut material. The ground uses
the opening age from the mask to blend out simulated slash and exposed
soil. Within the existing 90 m infill area the worker can also seat solid
stumps and log segments on openings aged 0–6 years with retainedShare 0.
Log axes start at the lower terrain sample. Samples along the log reject
large ground gaps, roads, water and polygon holes. An exported pile table
with records suppresses extra piles. A populated treatment table suppresses
all generated wood throughout the scene. Fine clumps and wood share the
45,000 ground-plant limit and yield to streamed trees at the scene limit.
These are illustrative placements. Inventory and terrain stay unchanged.

At each new camera pose the middle-distance pass filters the visible cells'
plants by view, distance and mesh coverage. Only upright plants can
switch to distant crowns. Tilted SISC records store the horizontal axis
components at offsets 20 and 24, followed by the variant word at 28.
The vertex shader makes the final decision using the rotated tree centre.
The original plant numbers keep the same temporal sampling sequence.
The default switch to distant crowns moves from 2 to 3.6 active pixels
during half-resolution travel. The same jitter, width scales and tile
cutoffs apply on both sides. Small crowns at atlas level 2 or coarser use
three depth refinements in motion. Full resolution uses all six.
`march cells` counts selected cell runs before compaction. `march draws`
counts issued commands, at most one for each pipeline per depth slab.
`marchCandidates` counts records before filtering. `march` counts submitted
impostors. A skipped record may still be drawn as a nearby mesh or distant
crown. `residentUpdates` counts successful updates on this forest mount.

### Distant trees

The CPU baker averages albedo in linear light using coverage weights, then
encodes its square root. Rebuild the plant pack for this change. AO, leaf
share and depth remain separate. This follows the material filtering in
[SamG's desktop update](https://github.com/SamG-Coder/SmartImposter/commit/7b44f04d).

During half-resolution motion the first distant raster pass appends the
pixel index, unquantized depth bits and tree ID for each sample that wins
or ties so far. The storage is the unused tail of the full-size ID buffer.
The second pass checks these candidates against final depth and keeps the
largest tied ID. Full-size frames, tiny views without space and overflows
use the original two-pass rasterizer. This PGMaps optimization leaves tree
selection, width and the jittered 2 / 3.6 pixel transition unchanged.

Set `?farReplay=0` on the worker URL for the reference path. A positive
value caps the entries for testing, so `?farReplay=1` can force overflow
in a dense view. `far replay capacity` reports the current limit. With
`?farStats=1` the GPU tile culler also reports `far replay candidates
(previous readback)` asynchronously. Counts can lag a frame or more.
The optional readback is disabled during ordinary use.

Run `node tests/live-forest.cjs dist-pgmaps-worker` with Playwright and
Chromium available to exercise the worker. Set `NO_BC=1` to mask the optional
BC feature and verify the actual uncompressed texture formats. The test uses a local example
scene, checks motion and restoration at an odd viewport size and verifies
tile addition, retry, eviction and growth past the original buffer sizes.
Set `CHROMIUM` to override the default `/usr/bin/chromium` executable.

## Live scenes

The worker also takes a live scene (PGMaps `docs/engine-live-scenes.md`): a page that drives the
view every frame with its own camera, its own solid meshes and soft points. It lists
`live-frames-v1`, `scene-meshes-v1`, `snow-runs-v1` and `frame-points-v1`. The pure handling is in
`live.mjs` (tested in `live.test.mjs`); the drawing is patch 0011 (`harness/src/live_scene.rs`,
`forest/live_light.wgsl`). Nothing in it runs until a page sends live data, so a road view draws
as before.

- `pgmaps-frame` carries the camera, the moving parts' transforms and the points of one picture.
  The worker keeps only the newest frame waiting and draws it at the full requested size (never the
  half-size moving view), once, then answers `pgmaps-engine-frame { id, ms }` with the time from the
  start of the draw to the GPU finishing it. A frame overtaken before it was drawn gets no answer of
  its own; the newer answer stands for it. Frames before a scene, older ids and frames without a
  usable camera are ignored. 300 ms after the last frame the view settles to 16 samples.
- `camera-roll-v1`: a frame's `camera.rollDegrees` leans the view over, clockwise as the viewer feels it. It turns the
  camera's right and up in `gpu.rs` (`FrameInfo::new`), which every pass takes them from; the ground's skyline
  (`horizon.rs`) is walked in level directions and holds for any roll. Absent or 0: level, by the arithmetic of before.
- `bared-crowns-v1`: a frame's `bared` names at most 32 places where the snow has gone from the crowns, five numbers
  each (east, north, reach, the height it goes up to, the share gone). The lighting pass takes that share off
  `canopySnow` for the meshes and impostors there (`snowed_frame` in `forest/live_light.wgsl`). They stay until a frame
  gives others, and a new scene has none. The far bands keep their snow: their light is worked out once for all trees.
- The near plane is the harness's 0.1 m unless a frame asks for a nearer one (at least 0.01 m).
- `pgmaps-meshes` replaces the meshes; a new scene drops them. Each mesh is uploaded as it is
  (position, normal, linear colour, 36 bytes a vertex; 32-bit indices) with one 128-byte record per
  placement (package frame to the renderer's east/up/south, and its normal matrix). Moving parts
  have one record each, rewritten when a frame's transforms change; a missing or all-zero
  transform hides the part. Static meshes are drawn when their placements' box meets the view.
- The meshes are written into the forest's G-buffer in its first pass as their own kind (3), so
  the frame's single depth buffer hides them behind the ground and trees and the trees behind them,
  and the one lighting pass gives them the sun, sky light, tree shadows traced through the stand
  grid, GGX highlights from `roughness` and the same haze as the ground. `unlit` meshes show their
  own colour on screen (the inverse of the exposure and tonemap), then haze. Moving parts write
  alpha 2 into the lit picture. Reprojecting the still world cannot follow them, so the temporal
  pass takes their history from the same pixel (what moves with a live camera stays nearly put on
  the screen) and clips it to the current neighbourhood as usual, so a part crossing the screen
  leaves no trail. When parts move the still-camera average restarts.
- `mesh-surfaces-v1`: a mesh's `patterns` (metres along and up each face, and a row of a table) are drawn by
  `live_surface.wgsl`, and its `picture` repeats over the ground with its own smaller levels. Both only choose the
  colour that goes into the G-buffer. They have pipelines of their own, made when the first such mesh comes, so other
  meshes are drawn as before.
- A 2048² sun shadow map, 96 m across and placed ahead of the eye (snapped to its texels), holds
  every lit mesh. The ground, the trees and the meshes read it with four filtered taps, offset from
  the surface further where the sun grazes it; it fades out at its edges. Meshes further away cast no shadow; they still take the trees' traced shadows.
- Points are camera-facing discs (size across, opacity) drawn after the temporal pass over the
  resolved picture, softened against the depth behind them. Each is lit by sun and sky and hazed
  once, at its corners, so hundreds of large overlapping puffs near the eye stay cheap. Up to
  8,192 a frame.
- `snowRuns` becomes an RGBA8 texture at its own spacing: the groomed share and the doubled across
  bearing (so a run's direction filters smoothly between posts). With snow on the ground, groomed
  ground is smooth snow whatever its slope or canopy. Within about 5 m of the eye it carries
  corduroy ridges 25 mm apart running along the run, anchored in 12 m lanes so a bending run keeps
  them straight; they fade out before a pixel covers half a ridge. The faint seams between groomer
  passes show to about 50 m. A scene with `snowRuns` and `environment.ground: 'snow'` grows no
  generated grass, understory or ground plants (the snow buries them); its listed trees, debris and
  treatments stand.
- Stats gain `live { frames, skipped, parts, meshes, shown, points, shadowMap, marks }` once a live
  scene has been driven.

### Ground marks (`ground-marks-v1`)

A frame's `marks` (start east, north, end east, north, half width, depth) are pressed into a height
map round the eye (`harness/src/live_marks.rs`): 4096² texels of 16-bit float over 64 m (1.56 cm a
texel), addressed by world position modulo its size, so following the eye only clears the 8 m strips
that come into its window. The window moves once the eye is 12 m from its middle, so at least 20 m
round the eye are always kept; farther marks are forgotten. Every frame message presses its marks,
in order, even a frame whose picture is skipped (`MarkQueue` in `live.mjs`); `clearMarks` forgets the
earlier ones first, and a new scene clears the map. A mark is a groove with rounded sides and a small
raised lip, a depth of 1 being 6 cm; marks are added, so a later one over an earlier deepens it (to
18 cm at most when read). Segments have flat ends, so the pieces of one line join with no bead. The
nine mip levels are averaged again only over the rectangles that changed.

The lighting pass tilts the ground's normal by the map's slope and darkens its hollows a little (they
see less sky), on groomed snow, the engine's own snow and bare ground alike. The level it reads
follows the pixel's footprint across the ground, so a 10 cm line stays smooth near the eye (a cubic
B-spline read of the finest level) and fades rather than shimmers far off; marks fade out over the
last 2 m of the window. Under cloud the sun no longer lights a groove's side, so it shows only as a
faint hollow, as on a grey day.

### Reshaped meshes (`mesh-shapes-v1`)

A mesh declared `reshaped` keeps a copy of its vertices; a frame's `shapes` (by mesh id) replace its
positions and, when given, its normals. Without normals each pixel takes its triangle's own facing
(flat shading from the screen-space derivatives of its position). A shape stays until the next one
for that mesh; shapes of skipped frames are kept, the newest per mesh winning (`ShapeQueue`). A
shape for an unknown mesh, a mesh not declared reshaped, or with the wrong vertex count is refused
with a `pgmaps-engine-trace` (stage `shape refused`, its id and reason) and changes nothing. A
reshaped mesh may also be moving; a static reshaped mesh is never culled.

### Light and weather

A scene becomes live with its first `pgmaps-frame` or `pgmaps-meshes`. From then on everything in it
(ground, trees, meshes, puffs, marks, groomed snow) is lit by the live light (`lightFor(env, { live:
true })` in `scene.mjs`, `liveLight` in `live.mjs`):

- The sun fades over its last few degrees and is gone below the horizon; `sun: 'daylight'` still
  lifts a low or night sun to 6° as for a road view.
- Cloud takes the direct sun away as the square of `cloudCover` (overcast, rain and snow: none, so
  nothing casts a hard shadow), and brightens and greys the sky's light.
- The sky's light eases to 70% of itself between 3° and the horizon, then halves every 2.9° down to
  −6° and every 1.8° below, to 1% (night) by about −12°; the sky dome dims with it (to 4%), so dusk
  and night are dark, meshes and puffs with them. Exposure adapts to that light as for a road view,
  or, with `exposure: 'auto'` (`auto-exposure-v1`), as a camera's does:
  - it is worked out from the sun for snow: with the sun 8° up or higher, sunlit snow on a slope
    facing it (18° steeper than the sun's height; the page's sun and sky colours included) lands just
    under white (a bright grey-white under full cloud), keeping its texture and the shadows' contrast;
    as the sun sinks to 3° the meter moves to level snow in open shade, lit by the sky alone, shown at a
    daylit luma of 0.73 (worked out through the display's tonemap, so a blue sky light is not shown
    too dark); below 3° that exposure is held, so the sun's setting, twilight and night fall dark;
  - and it meters the picture it draws (`harness/src/shaders/live_meter.wgsl`: the log-average
    luminance of the lit picture before exposure, read back a frame or two late): a view darker
    than a mid-grey key (0.37) is raised towards it, smoothly, at most 3 times with the sun 2° to 5°
    up, less towards 8° and the horizon, never at 8° or higher nor below the horizon, and never
    lowered. A view lying in the long shadows of a low sun is so shown in daylight.
- `nightLight` (`night-light-v1`): the moon takes over the scene's one directional light once the
  sun is down (the sun gives none below the horizon; all of the moon a degree under), so it lights and
  shadows everything the sun would: ground, trees and their snow, meshes, moving parts, marks lit
  from its side, puffs and falling snow, with the traced tree shadows and the mesh shadow map. It
  lights in its own cool blue-white; the page's sun colour stays on the sun. The sky is still drawn
  from the real sun (dark), with the moon's disc and a faint halo on a dim blue dome. Its light is set
  through the display tonemap at the exposure in force, as an eye used to the dark sees a moonlit
  night: at strength 1 on a clear night moonlit level snow is shown at luma 0.57 (a soft blue-grey,
  the brightest thing in the view; metered with the moon where it is, or as if 20° up when lower, so
  a moon climbing through the evening does not brighten the night again), snow in its shadow, lit by
  the moonlit sky, at 0.26, and the trees dark against both. Under cloud the direct moon goes
  (cloudCover², as for the sun) and a shadowless glow shows the snow at 0.29. A weaker moon shows
  these lumas in proportion (0.3: about a third). The moon only tops the light up to them: twilight
  that still shows the snow brighter keeps its own light, so dusk falls to the moonlit night without
  dipping under it, the moon's share growing as the twilight goes. A moon below the horizon lights
  only the sky. Without `nightLight` the night is as before.
- Meshes and moving parts take the light the snow beside them takes: their undersides are lit by the
  snow below, in the colour of the light on it (the sun or moon on level snow and the sky's light,
  greyed under cloud), so under a cloudy night or dusk they show the same cool glow as the snow, never
  a warmer or brighter light of their own.
- Rain darkens meshes and makes them glossier, as it darkens bare ground; falling snow whitens their
  upward faces.
- Falling snow and rain are the engine's own (`shaders/live_precip.wgsl`): 12,000 flakes or 7,000
  streaks in a 36 m box round the eye and ahead of it that wraps as the eye moves, slanted by
  `windMs` (from the west: no direction is sent), lit and hazed as everything else and hidden by
  what is nearer. They fall only on draws that carry a live frame, so a settled picture and a road
  view have none.
- Puffs are lit like the snow they come from (dust off bare ground, darker in rain), so they never
  outshine the snow beside them in low or flat light; they are hazed with everything else. They are
  not shadowed by the trees.
- `forestLight.groundEV` applies to meshes and puffs (they stand on the ground and must match it,
  the shaped snow of a jump beside the run's own snow); `canopyEV` stays with the trees.
- `canopySnow` lays white, matte, untranslucent snow on foliage and branches, from the lit normal,
  in the near meshes, the marched impostors and the far crowns alike, and whitens the inventory
  canopy in the distance: 0.3-0.5 dusts what faces up, 1 loads every tier but the undersides.
- `sunColour` and `skyColour` multiply the sun's and the sky's light. The sky dome and the haze are
  multiplied by `skyColour` and pulled towards its hue as far as it is coloured, so a warm or cool
  colour warms or cools the whole sky (white leaves the sky's own blue).

The live light is compiled into the shaders (`const LIVE_LIGHT`) only while it is used: a road view's
shaders are the same code as before it existed, and its pictures are pixel-identical. Turning it on
rebuilds the renderer's passes once (when a scene first goes live after its first picture). A road
view that sends `canopySnow`, `sunColour` or `skyColour` gets those fields with its own light. An
environment that changes mid-ride is applied at the next frame without rebuilding anything.
