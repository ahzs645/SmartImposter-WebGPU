# SmartImposter for PGMaps

This branch owns the PGMaps integration as a small source-composition project. It checks out an exact upstream SmartImposter revision, applies an ordered patch series, adds the owned worker adapter, and builds a verified same-origin WASM worker bundle. PGMaps pins this branch's commit as its existing `vendor/smartimposter-webgpu` submodule.

The maintained branch is **`pgmaps-integration`** in `ahzs645/SmartImposter-WebGPU`. Its source tree is independent of the upstream application's tree. Make integration changes and pull requests against this branch; upstream `main` is an input selected in `upstream.lock.json`, never a branch to merge or rebase into this one. The initial snapshot retains the previous fork commit as its historical parent. The same tree can be moved to a dedicated repository later without changing the worker API.

## Ownership

| Location | Responsibility |
| --- | --- |
| `upstream.lock.json` | Exact upstream and desktop revisions, ordered patches, file hashes, expected composed tree |
| `overlay/pgmaps/` | Owned worker protocol, scene conversion, CPU baker, preview and adapter tests |
| `patches/` | Existing Rust/WGSL hooks required by PGMaps, with reasons and removal criteria |
| `scripts/compose.py` | Isolated source assembly and intentional lock refresh |
| `scripts/build-worker.mjs` | Toolchain selection, source build, provenance and bundle publication |
| `scripts/worker-artifact.mjs` | Independent artifact validation and replacement with rollback |
| `toolchain.json` | Tested Node, Rust, wasm-bindgen and WASM target versions |

This follows the source-composition pattern used by [VSCodium](https://github.com/VSCodium/vscodium) and the explicit, justified patch series described in [Electron's patch maintenance guide](https://www.electronjs.org/docs/latest/development/patches). It gives owned integration files ordinary history while making upstream upgrades explicit. Patches still need review when upstream changes; successful application alone does not prove rendering correctness.

## Build from PGMaps

From a PGMaps checkout containing the integration submodule pin:

```sh
git submodule update --init vendor/smartimposter-webgpu
rustup toolchain install 1.100.1 --profile minimal --target wasm32-unknown-unknown
npm run engines:build -- --engine=smartimposter --require=smartimposter
```

PGMaps generates its models (twenty-nine tree drawings, second silhouettes of nine species and third ones of four, ground and disturbance models, and ten trees for surveyed crowns: 72 in all, the baker taking up to 96) and foliage sheet, supplies them with `--models=<absolute path>`, checks the returned bundle's model/source identities and file hashes, then stages it at `public/engines/smartimposter/`. The worker URL and browser protocol stay the same. No renderer code is imported into PGMaps' application bundle.

The deployment path requires SmartImposter explicitly. Ordinary local `predev` may skip an uninitialized optional engine or unavailable Rust toolchain. An existing verified bundle can be reused without rebuilding; missing, tampered or stale bundle files trigger rebuilding.

## Standalone build

Use Node 22 or newer, Python 3.11 or newer, Git, and the Rust toolchain in `toolchain.json`. The exact Node version in `.nvmrc` is required by `--release`; ordinary local builds record the actual supported Node version. The wrapper selects the configured Rust toolchain privately, so other Rust projects keep their own selection. wasm-bindgen must match the crate version exactly; the existing builder installs its pinned CLI into the disposable build tree if needed.

```sh
npm ci --ignore-scripts
npm test
python3 -m unittest discover -s tests -p 'test_*.py'
python3 scripts/compose.py refresh --check
npm run build:pgmaps-worker -- --example
npm run verify:worker -- --verify dist-pgmaps-worker --profile example
```

`--example` is deliberate: omitting both `--models` and `--example` fails. A PGMaps build must use its generated models, never silently substitute the example forest. For production assets:

```sh
npm run build:pgmaps-worker -- --models=/absolute/path/to/pgmaps-models.json --release
npm run verify:worker -- --verify dist-pgmaps-worker --profile pgmaps --require-clean
node scripts/verify-wasm.mjs dist-pgmaps-worker
```

`dist-pgmaps-worker/engine-manifest.json` records the integration commit and dirty state, upstream and composed source identities, desktop pin, raw model-input SHA-256, actual toolchain, asset version, supported worker capabilities and every delivered file's SHA-256 and size. A production consumer must check the expected model hash and integration commit. File hashes detect corruption; a manifest is not a cryptographic signature from an independent publisher. Pin a release's trusted archive or manifest checksum when distributing a prebuilt artifact.

Use `--allow-dirty` only for an explicitly local preview. Such artifacts are marked dirty, never reused as a clean cache and rejected by normal consumers. `--release` rejects this override. `--force` bypasses worker reuse. Generated sources, caches and output stay under ignored `target/` and `dist-pgmaps-worker/`.

For a standalone page after building, run:

```sh
python3 -m http.server 8462 --directory dist-pgmaps-worker
```

Open `http://localhost:8462/` in a browser supporting worker WebGPU and OffscreenCanvas. Adapters without BC compressed textures use the same assets, expanded in the worker from the next smaller mip level. This simple local server serves the already built output; use HTTPS in a hosted deployment. The adapter's original documentation is in `overlay/pgmaps/README.md`.

## Edit the adapter

1. Edit the owned files under `overlay/pgmaps/`.
2. Run `python3 scripts/compose.py refresh --write`. It reconstructs the source in isolation and updates current hashes/tree only after successful assembly.
3. Review `upstream.lock.json` and `source-provenance.json` with the code change.
4. Run the unit suites and the full worker build; check the browser on supported GPU hardware for rendering changes.
5. Commit to this integration branch, then update PGMaps' submodule pin in a separate consumer change.

Normal composition refuses stale hashes. `bootstrapProvenance` records the old fork that supplied the initial adapter; it does **not** force future code to equal that old fork. The initial composed tree is byte-identical to the previous working fork, so this migration does not intentionally change the renderer.

## Change a renderer hook or upgrade upstream

The ordered array `patches` in `upstream.lock.json` is authoritative. Each entry has a purpose and removal condition. Compose a disposable checkout, modify/test the renderer there, and re-export only the relevant tracked renderer/metadata diff into the appropriate patch. Keep owned `pgmaps/` files in the overlay. Do not edit cached composed source in place and expect the wrapper to accept it: it refuses modified build source.

For an upstream upgrade, choose a reviewed full commit ID, update `upstream.revision` and its Git tree, update the desktop pin if upstream changed that gitlink, and adapt the patch series. Run `refresh --write`, inspect the resulting diff, and test it. No build follows upstream `main` automatically. A patch conflict fails the upgrade without changing the accepted lock or previously staged bundle. Prefer upstreaming general renderer hooks to reduce the patch set over time.

For offline composition against an already fetched source repository:

```sh
python3 scripts/compose.py compose --source /absolute/source/clone --out /absolute/new/checkout --test
```

`SMARTIMPOSTER_SOURCE` supplies that read-only local source to the build wrapper. It must contain the pinned upstream objects. The remote default uses a sparse checkout of the required code and avoids downloading unrelated benchmark media. The full upstream tree identity is retained, and every selected source file and changed file is checked. Existing output directories are refused by the composer.

Explicit executable overrides are `SMARTIMPOSTER_PYTHON`, `SMARTIMPOSTER_CARGO`, `SMARTIMPOSTER_RUSTC` and `SMARTIMPOSTER_WASM_BINDGEN` (the original `PGMAPS_WASM_BINDGEN` also works). Overrides must still satisfy the version checks.

## Tests and limits

The automated source tests cover deterministic composition, changed overlays and lock refresh, stale hashes, patch failures, file tampering and refused overwrites. Artifact tests cover checksum/provenance/model checks, clean-source enforcement, complete asset inventories and retaining the previous target on rejection. The original scene-adapter tests run against the composed source.

The worker build compiles Rust for `wasm32-unknown-unknown` with the `pgmaps` feature and Cargo's locked dependency graph. `scripts/verify-wasm.mjs` loads the actual generated JavaScript bindings and WASM module, decodes every compressed asset through Rust, and compares it byte for byte with Node's independent Brotli decoder. A native `cargo test` is not a substitute: this harness uses browser-only canvas APIs. Browser acceptance additionally needs an OffscreenCanvas/WebGPU scene, completed frames, nonblank pixels, camera/terrain/water checks and the site's actual GPU. Software WebGPU is useful for API and shader smoke checks; it does not establish hardware performance.

Test the portable atlas decoder after composition with the following commands. The browser test requires Playwright and a WebGPU adapter. It hides BC support from the worker and checks the texture formats and completed frames.

```sh
rustc --edition 2021 --test target/composed/$(node -p 'require("./upstream.lock.json").composition.inputsSha256')/harness/src/blocks.rs -o target/test-blocks
target/test-blocks
NO_BC=1 node tests/live-forest.cjs dist-pgmaps-worker
```

SmartImposter remains a live road-view renderer. This project does not advertise analysis-sheet capture, ground/class/depth evidence or report eligibility that the worker has not implemented. PGMaps retains its existing evidence renderer contract.

## Licenses

See `LICENSE`, `THIRD_PARTY_NOTICES.md` and `source-provenance.json`. PGMaps supplies its own procedural model input and stages its license beside the worker. The source composer does not download demonstration model packs or unrelated benchmark media.

### Forest materials

The worker advertises `forest-light-v1`. The optional `pgmaps-environment.forestLight` object carries `canopyEV` for plant geometry, `groundEV` for terrain (both −2 to +2 stops) and an optional `floor` with `litter`, `moss` and `cut` packed as 24-bit RGB integers. Missing values reset to zero gain in stops and the renderer’s usual ground. The forest pass adjusts linear light before haze. Wetness, snow and ground classification stay active. Worker statistics echo the applied settings.

### Forest materials

The worker advertises `forest-light-v1`. Send `forestLight` on the environment message to set
`canopyEV` and `groundEV` (−2 to +2 stops) before atmospheric haze. An optional `floor` object carries
`litter`, `moss` and `cut` as 24-bit sRGB integers. Zero stops and a null floor restore defaults.
Stats echo the effective settings and always report the final stationary sample (16) for comparisons.

### Live scenes

The worker also advertises `live-frames-v1`, `scene-meshes-v1`, `snow-runs-v1`, `frame-points-v1`,
`ground-marks-v1`, `mesh-shapes-v1`, `canopy-snow-v1`, `light-colour-v1`, `auto-exposure-v1`, `night-light-v1` and `mesh-surfaces-v1` (PGMaps
`docs/engine-live-scenes.md`): a page sends `pgmaps-frame` for each picture (camera, moving parts,
points, marks pressed into the ground, new shapes), `pgmaps-meshes` for its own solid meshes,
optionally `snowRuns` in the scene package, and `canopySnow`, `sunColour`, `skyColour`,
`exposure: 'auto'` and `nightLight` in `pgmaps-environment`. `camera-roll-v1` leans a frame's camera
over and `bared-crowns-v1` takes the snow off the crowns at the places a frame names. Each frame is drawn once at full size and answered with `pgmaps-engine-frame { id, ms }`.
The handling is in `overlay/pgmaps/live.mjs`, the drawing in `patches/0011-pgmaps-live-scenes.patch`;
`overlay/pgmaps/README.md` ("Live scenes") describes both. With none of these messages a road view
draws exactly as before.
