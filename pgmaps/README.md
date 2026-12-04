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

PGMaps calls the same build with `--models=<generated mesh JSON>`. Each model
supplies an id, normalized positions, normals, bark flags, triangle indices, and
foliage and bark colours. `bake.mjs` produces the meshes and 144 depth and colour
views per tree on the CPU, with coverage-preserving mipmaps. No browser bake is
required. The output records its version and the generated source kit's hash.

The module worker receives `pgmaps-worker-init` with the transferred canvas,
and then scene, camera, viewport, environment and tree-tile messages. Scene v1
uses east, north and absolute elevation. The worker maps it to east, elevation
and south, preserving the vertical lens and the individual tree's height and
crown width. The demo's older SISC reader uses uniform scale. PGMaps' internal
SISC v2 writes a separate horizontal scale without changing PGMaps saved files.

The route's terrain and material mask stay mounted across tree-tile updates.
Coarse trees are replaced inside a tile only when the new detail is drawable.
The same update restores coarse trees when a detail tile is removed. Field
camera clipping is applied to meshes, depth impostors, far crowns and shadows.
The live view caps its buffer at 1.3 million pixels and its total stand at
500,000 stems. Lighting, snow cover and visibility update on the camera without
regrowing the trees. This is an interactive renderer. Report class rasters are
handled by PGMaps' report renderers.

## Asset provenance

The engine retains SmartImposter's MIT notice. This build generates its own tree
meshes and atlases from the supplied PGMaps source or the original sample spruce
in `example.mjs`. The compiled PGMaps build excludes the canopy tables fitted
to the upstream benchmark plants. The upstream benchmark and its separate asset
requirements are described in the repository README.
