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

Open http://127.0.0.1:4177 in a browser with worker WebGPU and BC texture
compression. The preview starts with a generated spruce stand. Drag to look and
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
Chromium available to exercise a BC worker. The test uses a local example
scene, checks motion and restoration at an odd viewport size and verifies
tile addition, retry, eviction and growth past the original buffer sizes.
Set `CHROMIUM` to override the default `/usr/bin/chromium` executable.
