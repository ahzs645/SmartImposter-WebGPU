import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { brotliDecompressSync } from 'node:zlib'
import { bakePack, downsample } from './bake.mjs'
import { exampleModels } from './example.mjs'

function decodeBc4Block(buf, off) {
  const a0 = buf[off], a1 = buf[off + 1]
  const pal = [a0, a1]
  if (a0 > a1) {
    for (let i = 1; i <= 6; i++) pal.push(((7 - i) * a0 + i * a1) / 7)
  } else {
    for (let i = 1; i <= 4; i++) pal.push(((5 - i) * a0 + i * a1) / 5)
    pal.push(0, 255)
  }
  const out = new Uint8Array(16)
  for (let half = 0; half < 2; half++) {
    const word = buf.readUIntLE(off + 2 + half * 3, 3)
    for (let i = 0; i < 8; i++) out[half * 8 + i] = Math.round(pal[(word >> (i * 3)) & 7])
  }
  return out
}

function readRegion(atlasBytes, image, level) {
  const count = atlasBytes.readUInt32LE(24)
  for (let i = 0; i < count; i++) {
    const o = 32 + i * 32
    if (atlasBytes.readUInt32LE(o) === image && atlasBytes.readUInt32LE(o + 4) === level) {
      const size = atlasBytes.readUInt32LE(o + 8)
      const offset = Number(atlasBytes.readBigUInt64LE(o + 16))
      const bytes = Number(atlasBytes.readBigUInt64LE(o + 24))
      return { size, data: atlasBytes.subarray(offset, offset + bytes) }
    }
  }
  return null
}

test('bakes >16 models with real SIPL kinds, mixed 32/64 resolution, voxel AO and per-texel leaf share', async () => {
  const base = exampleModels()[0]
  const solidRock = {
    ...base,
    id: 'boulder',
    kind: 4,
    solid: true,
    height: 1.2,
    width: 2.0,
    cull: 420,
    lodScale: 0.4,
    atlasResolution: 32,
    bark: base.bark.map(() => 1),
  }
  const fern = {
    ...base,
    id: 'swordFern',
    kind: 2,
    height: 0.95,
    width: 1.25,
    cull: 220,
    lodScale: 0.28,
    atlasResolution: 32,
    bark: base.bark.map(() => 0),
  }
  // 18 unique models proves the 16-variant cap is lifted.
  const models = [
    { ...base, id: 'spruce', kind: 0, height: 16, width: 6, cull: 0, lodScale: 1, atlasResolution: 64 },
    solidRock,
    fern,
    ...Array.from({ length: 15 }, (_, i) => ({
      ...base,
      id: `variant_${i}`,
      kind: 0,
      height: 14 + i * 0.5,
      width: 5,
      atlasResolution: 32,
    })),
  ]

  const dir = await mkdtemp(join(tmpdir(), 'si-bake-test-'))
  try {
    await bakePack({ models }, dir, 'test-ver')
    const manifest = JSON.parse(await readFile(join(dir, 'manifest.json'), 'utf8'))
    assert.equal(manifest.variants.length, 18)
    assert.equal(manifest.variants[0].kind, 0)
    assert.equal(manifest.variants[1].kind, 4)
    assert.equal(manifest.variants[1].cull, 420)
    assert.equal(manifest.variants[2].kind, 2)

    const plants = brotliDecompressSync(await readFile(join(dir, 'plants.bin.br')))
    assert.equal(plants.subarray(0, 4).toString(), 'SIPL')
    assert.equal(plants.readUInt32LE(8), 18)
    // Variant 0 (spruce): kind 0, res 64
    assert.equal(plants.readUInt32LE(16 + 112), 0)
    assert.equal(plants.readUInt32LE(16 + 188), 64)
    // Variant 1 (boulder): kind 4, cull 420, res 32
    assert.equal(plants.readUInt32LE(16 + 256 + 112), 4)
    assert.equal(plants.readFloatLE(16 + 256 + 128), 420)
    assert.equal(plants.readUInt32LE(16 + 256 + 188), 32)

    // Verify near_01.bin (solid boulder) never sets the leaf bit (0x80) on any vertex.
    const rockNear = brotliDecompressSync(await readFile(join(dir, 'near_01.bin.br')))
    const rockVerts = rockNear.readUInt32LE(20)
    for (let i = 0; i < rockVerts; i++) {
      const mat = rockNear[136 + i * 24 + 14]
      assert.equal(mat & 128, 0, 'solid rock vertex should not have leaf flag set')
    }

    // Verify spruce atlas has non-flat AO (Image 0 alpha) and non-flat leaf share & visibility (Image 3).
    const spruceAtlas = brotliDecompressSync(await readFile(join(dir, 'atlas_00.bin.br')))
    assert.equal(spruceAtlas.readUInt32LE(12), 64)
    const img0 = readRegion(spruceAtlas, 0, 0)
    const img3 = readRegion(spruceAtlas, 3, 0)
    const cov0 = readRegion(spruceAtlas, 2, 0)
    assert(img0 && img3 && cov0)

    const aoValues = new Set()
    const blocks0 = img0.data.length / 16
    for (let b = 0; b < blocks0; b++) {
      const covBlock = decodeBc4Block(cov0.data, b * 16 + 8)
      if (!covBlock.some((c) => c > 128)) continue
      const aoBlock = decodeBc4Block(img0.data, b * 16)
      for (let i = 0; i < 16; i++) if (covBlock[i] > 128) aoValues.add(aoBlock[i])
    }
    assert(aoValues.size > 8, `expected real varying voxel AO, got only ${aoValues.size} distinct values`)
    assert(Math.min(...aoValues) < 220, 'expected interior crown AO below 220')

    // Compare Image 3 leaf share (alpha channel): fern (all foliage) should have high leaf share;
    // boulder (solid) should have 0 leaf share; spruce (trunk + crown) should have both.
    const rockAtlas = brotliDecompressSync(await readFile(join(dir, 'atlas_01.bin.br')))
    const fernAtlas = brotliDecompressSync(await readFile(join(dir, 'atlas_02.bin.br')))
    const sampleVisAlpha = (atlasBuf) => {
      const r = readRegion(atlasBuf, 3, 0)
      let max = 0
      let nonzero = 0
      const visColors = new Set()
      for (let b = 0; b < r.data.length / 16; b++) {
        const hi = r.data.readUInt16LE(b * 16 + 8)
        const lo = r.data.readUInt16LE(b * 16 + 10)
        visColors.add((hi << 16) | lo)
        const a = decodeBc4Block(r.data, b * 16)
        for (let i = 0; i < 16; i++) {
          if (a[i] > max) max = a[i]
          if (a[i] > 200) nonzero++
        }
      }
      return { max, nonzero, visColors: visColors.size }
    }
    const rockVis = sampleVisAlpha(rockAtlas)
    const fernVis = sampleVisAlpha(fernAtlas)
    const spruceVis = sampleVisAlpha(spruceAtlas)
    assert.equal(rockVis.max, 0, 'solid boulder must have 0 baked leaf share')
    assert(fernVis.nonzero > 50, 'foliage fern must have high baked leaf share')
    assert(spruceVis.nonzero > 50 && spruceVis.visColors > 12, 'spruce Image 3 must encode real varying visibility + leaf share')

    // Reject > 64 models.
    await assert.rejects(
      bakePack({ models: Array.from({ length: 65 }, (_, i) => ({ ...base, id: `m${i}` })) }, dir, 'v'),
      /1–64/,
    )
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('a limb inside a crown is pulled toward its axis, its length kept', async () => {
  const { thinLimbs } = await import('./bake.mjs')
  // A three-sided tube 2 m long and 0.2 m across, bark weight 0.6, untextured.
  const ring = (z) => [0, 1, 2].map((k) => [0.1 * Math.cos(k * 2.0944), 0.1 * Math.sin(k * 2.0944), z])
  const points = [...ring(0), ...ring(2)]
  const px = Float32Array.from(points, (p) => p[0])
  const py = Float32Array.from(points, (p) => p[1])
  const pz = Float32Array.from(points, (p) => p[2])
  const bark = new Float32Array(6).fill(0.6)
  const uvs = new Float32Array(12).fill(-1)
  const indices = Uint32Array.from([0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5])
  assert.equal(thinLimbs(px, py, pz, bark, uvs, indices), 1)
  for (let i = 0; i < 6; i++) assert.ok(Math.abs(Math.hypot(px[i], py[i]) - 0.04) < 1e-6)
  assert.deepEqual([...pz], [0, 0, 0, 2, 2, 2])
  // Full bark (a stem) and textured cards are left alone.
  const stem = Float32Array.from(points, (p) => p[0])
  assert.equal(thinLimbs(stem, py.slice(), pz.slice(), new Float32Array(6).fill(1), uvs, indices), 0)
})

test('filters encoded albedo in linear light without changing coverage or averaging empty background', () => {
  // Equal areas of black and white reflect half the energy of white.
  // Blue is constant on the plant. The empty texels carry arbitrary RGB.
  const src = {
    size: 2,
    rgb: Uint8Array.of(0, 128, 90, 255, 64, 90, 250, 250, 255, 0, 0, 0),
    cov: Uint8Array.of(255, 255, 0, 0),
    aoLeaf: Uint8Array.of(80, 0, 120, 255, 0, 0, 0, 0),
    visRB: new Uint8Array(8),
    nrm: new Int8Array(12),
    depthByte: Uint8Array.of(90, 110, 0, 0),
  }
  const half = downsample(src)
  assert.deepEqual([...half.rgb], [180, 101, 90])
  assert.equal(half.cov[0], 128)
  assert.equal(half.depthByte[0], 100)
  assert.deepEqual([...half.aoLeaf], [100, 128])

  src.cov.set([192, 64, 0, 0])
  assert.deepEqual([...downsample(src).rgb], [128, 115, 90])
  src.cov.fill(0)
  assert.deepEqual([...downsample(src).rgb], [0, 0, 0])
})
