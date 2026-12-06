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

## Asset provenance

The engine retains SmartImposter's MIT notice. This build generates its own tree
meshes and atlases from the supplied PGMaps source or the original sample spruce
in `example.mjs`. The compiled PGMaps build excludes the canopy tables fitted
to the upstream benchmark plants. The upstream benchmark and its separate asset
requirements are described in the repository README.
