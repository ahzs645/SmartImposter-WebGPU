# Ordered upstream patches

`upstream.lock.json` defines the order, allowed paths, SHA-256 checksum, purpose, and removal criteria for every patch. A patch is applied only after `git apply --check --index` succeeds against the result of the preceding patches. Patches may intentionally touch the same file in sequence.

| Order | Patch | Purpose | Removal condition |
| --- | --- | --- | --- |
| 1 | `0001-pgmaps-renderer-harness.patch` | Carries the existing PGMaps Rust/WGSL integration: worker hooks, terrain/water data, vegetation dimensions and rendering changes. | Upstream supplies an equivalent supported renderer/worker API; generic fixes are accepted upstream and application behavior is moved into the owned adapter. |
| 2 | `0002-build-and-docs.patch` | Retains integration-output ignores, the shallow desktop-submodule preference, and the PGMaps entry point in upstream documentation. | These changes are accepted upstream or the integration wrapper makes them unnecessary. |
| 3 | `0003-pgmaps-preview-lighting.patch` | Adds PGMaps preview lighting and reflections from the visible shore to the forest and temporal passes. | An upstream surface pass handles these effects or exposes equivalent hooks. |
| 4 | `0004-pgmaps-forest-detail.patch` | Uses baked foliage masks and bounds independently scaled upright plants. | Upstream supplies equivalent material controls and bounds. |
| 5 | `0005-pgmaps-moving-view.patch` | Provides an active render extent, mesh range checks, resident ground and optional shadow and occlusion tests. | Upstream supports these controls in its combined forest pass. |
| 6 | `0006-pgmaps-visible-trees.patch` | Filters impostor draws, corrects moving far-field distances and refreshes trees without rebuilding fixed render resources. | Upstream supports matching per-tree filtering and instance updates with persistent GPU state. |
| 7 | `0007-pgmaps-driving-detail.patch` | Update affected shadow cells and avoid unused canopy maps on drives. Reuse atlas coverage and add age-sensitive cutblock materials. | Equivalent upstream tile updates and shading. |
| 8 | `0008-pgmaps-middle-distance.patch` | Batch neighbouring draws and coordinate the moving handover between the middle and far passes. | Equivalent upstream motion and batching support. |
| 9 | `0009-pgmaps-far-replay.patch` | Reuse potential distant depth winners during motion, including all ties. Repeat the original second pass if the list overflows. | Equivalent upstream support for exact candidate reuse. |
| 11 | `0011-pgmaps-live-scenes.patch` | Draws PGMaps live scenes: page meshes (and reshaped ones) in the forest G-buffer, moving parts placed per frame with same-pixel temporal history, a sun shadow map of the meshes near the eye, soft points over the resolved picture, groomed snow, ground marks round the eye, falling snow and rain, snow on the crowns, light colours, the moon and the live light (night, cloud, rain; meshes lit from below by the snow's own light), and a nearer near plane on request. The live light is compiled in only while used; inert until a page sends live data. | Upstream offers host meshes, per-frame transforms, particles and surface masks, or these passes move to an owned renderer module. |

The initial patch contents were derived from upstream `a7097fd7947a1d15a3873a9575be92decb92c033` to the user's fork `19e2a3a70dec8f2d46e327bfc4c68c15e039cb28`. That historical fork is provenance, not the required result of every future build.

Edit a patch or the owned `overlay/` files, review the changes, then run `python3 scripts/compose.py refresh --write` from the repository root (or supply `--source` for a prepared local upstream clone). Refresh applies the full series before updating the manifest. A stale lock, failed patch, unlisted patch, or path outside the integration allowlist stops verification. CI should run `refresh --check`; builds run the inexpensive `verify-inputs` check before using a cache.

Adding/removing a patch requires explicitly updating the ordered `patches` list in the lock, including its purpose and removal criteria. Refresh calculates its actual changed paths and checksum. Keep application-owned additions in `overlay/` so that they can evolve without expanding the upstream patch unnecessarily.
