# SmartImposter WebGPU: millions of trees in a browser

[PGMaps worker and interactive example](pgmaps/README.md)

![A river valley in the 4 million tree forest, drawn in the browser](showcase/views/river-valley.jpg)

[SmartImposter](https://github.com/SamG-Coder/SmartImposter) is a Rust and Vulkan renderer that
draws forests of 3 to 16 million plants with **hardware ray tracing**. This repository is the same
forest in a **browser**: Rust compiled to WebAssembly, drawn with WebGPU, which has no ray tracing
at all. Parallel work sessions each took one part of the problem (the near trees, the middle
distance, the far field, the sun's shadows, the unresolved canopy, the download), about 200
measured experiments between them, and the winners were joined into one renderer, `forest`.
Every picture is compared with the desktop engine's own ray-traced picture of the same camera.

## The numbers

1920 x 1080, RTX 5080, Edge 158; the benchmark's six fixed views and its 600-frame camera path.
"fps" waits for the GPU after every frame (a conservative figure); "difference" is the mean
absolute difference from the desktop engine's 64-frame ray-traced picture, in 8-bit levels.

| trees | GPU ms, worst view / path 95th pct. | fps, worst view / path | difference from the desktop |
|---|---|---|---|
| 994,854 | 10.06 / 13.67 | 82 / 110 | 12.46 |
| **4,007,012** | **9.86 / 15.60** | **84 / 89** | **11.41** |
| 15,929,825 | 12.52 / 15.14 | 61 / 68 | 11.71 |

- **60 fps at 4 million trees, with room; at 16 million, only just** (4 ms of headroom on this GPU).
- **11.4 to 11.7 levels from the ray-traced desktop picture**, where every single technique was
  17.6 or further and the plain instanced baseline 31 to 36. Over the trees themselves the tone is
  within a level, and 2.2 to 2.5 levels at 8 x 8 pixel blocks; most of what is left is the ground
  (see [what does not match](#what-does-not-match-the-desktop)).
- Built again from this repository and run from the site's compressed files, under the GPU lock:
  4 million, worst view 84 fps (9.66 ms), path 91 fps; 16 million, worst view 68 fps (12.31 ms),
  path 78 fps. The pictures are **identical, pixel for pixel**, to the measured runs on the
  uncompressed pack ([showcase/RUNS.md](showcase/RUNS.md)).

The table is from [RESULTS-combined.md](RESULTS-combined.md), which has every configuration tried
and where each millisecond goes.

## Against the desktop's ray tracer

The desktop engine's picture, the browser's, and their difference x4, at 4 million trees (click
for full size):

| | |
|---|---|
| [![floor](showcase/stations/floor.jpg)](showcase/stations/floor.jpg) `floor`, eye level: 21.6 | [![canopy](showcase/stations/canopy.jpg)](showcase/stations/canopy.jpg) `canopy`: 7.7 |
| [![ridge](showcase/stations/ridge.jpg)](showcase/stations/ridge.jpg) `ridge`: 10.1 | [![aerial](showcase/stations/aerial.jpg)](showcase/stations/aerial.jpg) `aerial`, 700 m up: 9.9 |
| [![high](showcase/stations/high.jpg)](showcase/stations/high.jpg) `high`, 3 km up, the whole forest in view: 9.8 | [![far](showcase/stations/far.jpg)](showcase/stations/far.jpg) `far`, a grazing view: 9.4 |

[![The benchmark's camera path at 4 million trees](showcase/path-4m.jpg)](showcase/path-4m.mp4)

The benchmark's 600-frame camera path, from the forest floor to 1600 m and back
([video, 10 s](showcase/path-4m.mp4)). More stills: [the 16 million tree forest from 1.8 km](showcase/views/overview-16m.jpg),
[a river from the air](showcase/views/aerial-river.jpg), [the 4 million tree forest from 1.8 km](showcase/views/overview-4m.jpg).

## How it works, by distance

One frame, one G-buffer, one depth buffer: every band writes the same targets, and one lighting
pass shades them all.

| band | what draws it | from |
|---|---|---|
| within 50 m | **real meshes**, reduced on a grid of at most a pixel, blue-noise leaves, dissolving into the impostor with the desktop's own per-pixel random numbers | `near` |
| down to a 2 px crown | **the desktop's impostor ray march, in a fragment shader**: boxes (rectangles beyond 192 m) rasterised, each pixel marching the baked depth of the tree's 144 views as the ray-tracing shader does; nearest first, in four depth slabs | `march` |
| under 2 px | **a compute point rasteriser**: 8-byte tree records in 256 m tiles, culled on the GPU, two atomic passes (depth, then tree) into a copy of the frame's depth | `far` |
| every pixel | **the sun's shadow of every tree, traced**: the desktop's shadow ray marched through each tree's sun-facing impostor, found through a 2.5D grid of 8 m cells, over the whole forest | `shadows` |
| the ground | sky light through the canopy from a **geometric-optical canopy model** (gap fraction from crown sizes and stand density) | `canopy` |
| the picture | one temporal pass: the desktop's TAA while moving, a plain average while still | `near` |

The handovers are exact, not blended: the march leaves a tree to the far field by the far
field's own size test on the far record's quantised scale, so each tree is drawn by exactly one
band.

## What is new in it

- **The desktop's ray-traced shadow without ray tracing.** The shadow ray of the desktop's
  `impostor.rint` (a layered march through the sun-facing view of each tree it meets) in WGSL,
  over a 2.5D grid with a pyramid of tree tops and 24-bit references with a height byte. Grid,
  BVH and GPU-built grid gave pixel-identical pictures; the ground's shadow is within 0.5 to 1.8
  levels of the desktop at 8 x 8 blocks. ([RESULTS-shadows.md](RESULTS-shadows.md))
- **A geometric-optical canopy model** for the forest no pass resolves: light through a stand as
  `exp(-x)`, x the crowns crossed from the atlases' covered areas, fitted on 84 desktop views.
  ([canopy-study/REPORT.md](canopy-study/REPORT.md), [RESULTS-canopy.md](RESULTS-canopy.md))
- **A compute point rasteriser with 8-byte tree records**: 16 million bare points in 0.77 ms
  (one-pixel quads: 7.6 ms); the far field at 16 million trees under a millisecond.
  ([RESULTS-far.md](RESULTS-far.md))
- **The impostor march inside the rasteriser**: frame picks, steps, shell and coverage by chance as
  the desktop's ray-tracing shader has them, in a fragment shader that writes its own depth;
  albedo 1.24 levels from the desktop on opaque crown pixels. ([RESULTS-march.md](RESULTS-march.md))
- **A lossless download**: the block-compressed atlases under brotli are a fifth of their size and
  draw the same pixels. ([assets-study/REPORT.md](assets-study/REPORT.md))

## What was tried and lost

| idea | result |
|---|---|
| **Surfels and gaussian splats** instead of impostors | Beech as 1 M surfels: 6 to 18 levels from the impostor in every distance band, against a noise floor of 1.0 to 1.9; more points moved it only 2 to 3 levels. Fast (all 4 M trees as one species: 4.3 ms) and small (12.6 MB), but not the same trees. Sorted gaussians, stochastic transparency, hashed alpha and weighted blending were all measured. [RESULTS-splats.md](RESULTS-splats.md) |
| Canopy height map for the far shadows | 6 levels worse than tracing every tree (17.4 against 11.5). Tracing the whole forest beat every handover distance tried (1, 2, 4 km) |
| Thinning the far forest, the canopy model filling in | 0.2 levels worse on this benchmark, whose desktop forest does not thin |
| Handing 2 to 4 px trees to the points | 0.16 levels for 0.09 ms: the handover stays at 2 px |
| One shadow threshold per march instead of 16 | 0.8 to 2.1 ms faster, as close when still, noisier in motion (not measured): not the default |
| KTX2 / Basis Universal atlases | every mode loses depth precision the march needs; UASTC is no smaller than brotli of the BC blocks |
| Key views and depth warping, to send fewer of the 144 views | 96 to 98% of blocks still had to be sent: a crown's views are not views of one surface |
| PCA over views, video codecs, a learned decoder, AVIF / WebP | each measured larger, or lossy where it shows ([assets-study/REPORT.md](assets-study/REPORT.md)) |

## Run it

**The demo: https://samg-coder.github.io/SmartImposter-WebGPU/** (a desktop browser with WebGPU;
it downloads 420 to 730 MB). The site is the `gh-pages` branch; to run it locally, serve that
branch with any static web server.

```
git clone --branch gh-pages --depth 1 https://github.com/SamG-Coder/SmartImposter-WebGPU site
python -m http.server --directory site 8000
```

then open http://127.0.0.1:8000/. The page checks for WebGPU and BC texture compression, offers the
forests this device's buffer limits can hold (16 million trees need one 386 MB buffer; WebGPU's
default limit is 128 MiB), defaults to 4 million, shows the download (420 to 730 MB) and loads with a progress bar. Drag to look, W A S D to fly, Q E down and up,
Shift fast, 1 to 6 the benchmark's views, P its camera path, H help. It always draws 1920 x 1080:
no dynamic resolution, no upscaling.

`bench.html` on the same site is the benchmark page, with all its URL parameters (`scene`,
`technique`, `bench`, `debug`, `station`, ...; [HARNESS.md](HARNESS.md)).

**Build it.** Rust with the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` 0.2.130, Python 3
with numpy and Pillow:

```
python tools/build_site.py --pack <a temperate8 pack folder>
```

builds the WebAssembly and writes `site/`: the demo, the benchmark page, `pkg/` and the compressed
pack (about 5 minutes the first time, on 16 threads). A pack is not in git:
[HARNESS.md](HARNESS.md), "Getting a pack", exports one from the desktop engine's assets, and
`tools/near_lods.py` adds the near meshes. To benchmark the site as it is served:
`python tools/run_bench.py --site site --technique forest --scene 4m`.

**The desktop engine's sources** are the submodule `desktop/`, pinned to the commit the benchmark
forests were grown with (`git clone --recursive`, or `git submodule update --init`). Only the
export tool and the asset study need it: the export compiles the engine's own `world.rs`,
`biome.rs`, `erosion.rs`, `catalog.rs`, `atlas.rs`, `asset.rs` and `bc7.rs` by path, so the
exported forest is the engine's forest, and the forest cache key it shares with the engine is a
hash of the first three. A pinned
submodule keeps that true; a checkout beside this one could be at any commit. The harness and the
demo do not need it.

## What is here

| path | what |
|---|---|
| `harness/` | the WebGPU harness (Rust to WASM on `wgpu`), every technique in `src/techniques/`, the pages in `www/`; [HARNESS.md](HARNESS.md) has the pack format, the benchmark protocol and the rules |
| `harness/src/techniques/tz_forest.rs`, `forest/` | the combined renderer |
| `export/` | writes the pack from the desktop engine's assets |
| `sitepack/`, `tools/build_site.py` | the site and its compressed pack |
| `tools/` | build, serve, benchmark (`run_bench.py`), desktop reference pictures, `compare.py`, the GPU lock |
| `bench/protocol.json`, `reference/` | the six views and the path; the desktop's pictures of them |
| `RESULTS*.md` | every experiment, a table per technique; `forest-runs/`, `shadow-runs/`, `march-runs/`, `far-results/`, `results-near/`, `forest-pictures/` the run files they cite |
| `research/PAPERS.md` | the survey of papers that ranked the techniques |
| `assets-study/`, `canopy-study/`, `splat-study/` | the download, canopy and splat studies |
| `showcase/` | this page's pictures, the runs behind them, the clip |

## What does not match the desktop

- **The ground** is a stand-in: flat colours mixed by moisture and canopy, where the desktop paints
  scanned materials. 18% of the pixels at 4 million and a third of the difference, 13 to 14
  levels too bright. No roads; water is a flat tint.
- **Grass at eye level**: the desktop's lawn layer and blades are not drawn, which makes `floor`
  the worst of the six views (21.6).
- **Near-mesh shadows come from the trees' impostors**, not from the meshes.
- **Sampling**: the desktop renders 1281 x 720 and rebuilds it with DLSS Ray Reconstruction; this
  renders 1920 x 1080 and averages, which keeps the per-pixel difference over the crowns at 9 to 10
  levels where 8 x 8 blocks agree within 2.5.
- **Motion is timed, not compared**: there is no desktop reference for moving frames.
- **The desktop's own still picture drifts darker the longer it accumulates** (about 1 level by
  64 frames, 8 by 1024: its running mean is kept in half floats), so every comparison is against
  its 64-frame pictures.

## What was tested where

- **One machine, one browser**: Edge 158 (D3D12 through Dawn) on Windows with an RTX 5080. No other
  GPU, browser or operating system was tried.
- Devices without BC texture compression (most phones) cannot draw the atlases; the page says so.
  Phone formats were studied ([assets-study/REPORT.md](assets-study/REPORT.md)), not built.
- GPU memory, about 1.8, 2.0 and 2.7 GB for 1, 4 and 16 million trees, is from the sizes the
  renderer allocates, not read from the driver. A browser cannot tell a page how much memory the
  GPU has, so the demo decides from buffer limits only; a device with the limits but not the memory
  will fail to load, and the page then suggests a smaller forest.
- The fps include the browser's 3 to 5 ms round trip and move from run to run; GPU ms is the
  steadier number.

## Credits and licence

The plant models are **Quixel Megascans from [Fab](https://www.fab.com)**, used under the Fab
Standard License. They appear here only inside the demo's baked pack (impostor atlases, reduced
meshes and block-compressed materials in this project's own format). **This repository does not
license them to anyone**: the licence below covers the source code only, not the plant data, the
pack, or pictures of it.

The code is under the [MIT licence](LICENSE), as the desktop engine's is. The papers the
techniques build on are in [research/PAPERS.md](research/PAPERS.md).
