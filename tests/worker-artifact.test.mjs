import assert from 'node:assert/strict'
import { test } from 'node:test'
import { cp, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { brotliCompressSync } from 'node:zlib'
import { MANIFEST_NAME, sha256, stageWorkerBundle, validateWorkerBundle, writeWorkerManifest } from '../scripts/worker-artifact.mjs'

const repository = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const modelHash = 'a'.repeat(64)
const compositionCommit = '3'.repeat(40)
const metadata = () => ({
  profile: 'pgmaps', modelHash,
  source: {
    integration: { commit: '1'.repeat(40), tree: '2'.repeat(40), dirty: false },
    upstream: { repository: 'https://github.com/SamG-Coder/SmartImposter-WebGPU.git', revision: '4'.repeat(40), tree: '5'.repeat(40) },
    composition: { commit: compositionCommit, tree: '6'.repeat(40), inputsSha256: '7'.repeat(64) },
    submodules: [{ path: 'desktop', repository: 'https://github.com/SamG-Coder/SmartImposter', revision: '8'.repeat(40) }],
  },
  toolchain: { node: process.version, rustc: 'rustc fixture', cargo: 'cargo fixture', wasmBindgen: 'wasm-bindgen fixture',
    platform: process.platform, arch: process.arch, target: 'wasm32-unknown-unknown', features: ['pgmaps'] },
})

async function fixture(t, source = metadata()) {
  const directory = await mkdtemp(join(tmpdir(), 'smartimposter-bundle-test-'))
  t.after(() => rm(directory, { recursive: true, force: true }))
  const bundle = join(directory, 'incoming')
  await mkdir(join(bundle, 'assets'), { recursive: true })
  await mkdir(join(bundle, 'pkg'), { recursive: true })
  // Use the real adapter's protocol declaration; binary fixtures test distribution, not GPU rendering.
  for (const name of ['pgmaps-engine.js', 'pipelines.mjs', 'scene.mjs']) {
    await cp(join(repository, 'overlay', 'pgmaps', name), join(bundle, name))
  }
  await writeFile(join(bundle, 'pkg/si_web_harness.js'), 'export default async function init() {}\n')
  await writeFile(join(bundle, 'pkg/si_web_harness_bg.wasm'), Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]))
  await writeFile(join(bundle, 'LICENSE-SMARTIMPOSTER'), 'MIT license fixture\n')
  await writeFile(join(bundle, 'assets/key'), 'b'.repeat(64))
  const files = {}
  for (const name of ['plants.bin', 'atlas_00.bin', 'near_00.bin']) {
    const bytes = Buffer.alloc(16)
    bytes.write(name.startsWith('plants') ? 'SIPL' : name.startsWith('atlas') ? 'SIAT' : 'SINR')
    bytes.writeUInt32LE(1, 4)
    files[name] = bytes.length
    await writeFile(join(bundle, 'assets', name + '.br'), brotliCompressSync(bytes))
  }
  await writeFile(join(bundle, 'assets/manifest.json'), JSON.stringify({
    version: compositionCommit.slice(0, 12), variants: [{ id: 'spruce', height: 16, width: 6 }], files,
  }))
  const manifest = await writeWorkerManifest(bundle, source)
  return { directory, bundle, manifest }
}

async function updateFileRecord(bundle, name) {
  const path = join(bundle, MANIFEST_NAME)
  const manifest = JSON.parse(await readFile(path, 'utf8'))
  const bytes = await readFile(join(bundle, name))
  manifest.files[name] = { sha256: sha256(bytes), bytes: bytes.length }
  await writeFile(path, JSON.stringify(manifest))
}

test('complete bundle validates and stages the actual worker protocol with its entire file inventory', async (t) => {
  const { directory, bundle, manifest } = await fixture(t)
  assert(manifest.capabilities.includes('live-tree-tiles-v1'))
  assert(manifest.files['assets/atlas_00.bin.br'])
  const checked = await validateWorkerBundle(bundle, {
    expectedModelHash: modelHash, expectedProfile: 'pgmaps', expectedIntegrationCommit: '1'.repeat(40),
    expectedInputsSha256: '7'.repeat(64), expectedCompositionTree: '6'.repeat(40),
  })
  assert.deepEqual(checked, manifest)
  const target = join(directory, 'published')
  await stageWorkerBundle(bundle, target, { expectedModelHash: modelHash })
  assert.deepEqual(await validateWorkerBundle(target), manifest)
  assert.deepEqual(await readFile(join(target, 'pgmaps-engine.js')), await readFile(join(bundle, 'pgmaps-engine.js')))
  assert.deepEqual((await readdir(directory)).sort(), ['incoming', 'published'])
})

test('a missing or changed runtime file cannot replace a previously staged worker', async (t) => {
  const { directory, bundle } = await fixture(t)
  const target = join(directory, 'published')
  await stageWorkerBundle(bundle, target)
  const before = await readFile(join(target, MANIFEST_NAME))
  await writeFile(join(bundle, 'scene.mjs'), 'changed after build\n')
  await assert.rejects(stageWorkerBundle(bundle, target), /checksum mismatch: scene\.mjs/)
  assert.deepEqual(await readFile(join(target, MANIFEST_NAME)), before)
  await validateWorkerBundle(target)
  await rm(join(bundle, 'pkg/si_web_harness_bg.wasm'))
  await assert.rejects(validateWorkerBundle(bundle), /missing or unlisted files/)
  assert.deepEqual((await readdir(directory)).sort(), ['incoming', 'published'])
})

test('model identity, profile, trusted manifest digest and source provenance are consumer requirements', async (t) => {
  const { bundle } = await fixture(t)
  await assert.rejects(validateWorkerBundle(bundle, { expectedModelHash: 'f'.repeat(64) }), /model hash mismatch/)
  await assert.rejects(validateWorkerBundle(bundle, { expectedProfile: 'example' }), /model profile mismatch/)
  await assert.rejects(validateWorkerBundle(bundle, { expectedIntegrationCommit: 'f'.repeat(40) }), /integration commit mismatch/)
  await assert.rejects(validateWorkerBundle(bundle, { expectedInputsSha256: 'f'.repeat(64) }), /composition inputs mismatch/)
  await assert.rejects(validateWorkerBundle(bundle, { expectedUpstreamRevision: 'f'.repeat(40) }), /upstream revision mismatch/)
  await assert.rejects(validateWorkerBundle(bundle, { expectedManifestSha256: 'f'.repeat(64) }), /manifest checksum mismatch/)
  const digest = sha256(await readFile(join(bundle, MANIFEST_NAME)))
  await validateWorkerBundle(bundle, { expectedManifestSha256: digest })
})

test('asset declarations must be complete and versioned consistently even with matching byte checksums', async (t) => {
  const { bundle } = await fixture(t)
  const assetPath = join(bundle, 'assets/manifest.json')
  const asset = JSON.parse(await readFile(assetPath, 'utf8'))
  asset.version = 'wrongversion'
  await writeFile(assetPath, JSON.stringify(asset))
  await updateFileRecord(bundle, 'assets/manifest.json')
  await assert.rejects(validateWorkerBundle(bundle), /Generated asset version mismatch/)
  asset.version = compositionCommit.slice(0, 12)
  asset.variants.push({ id: 'pine', height: 17, width: 5 })
  await writeFile(assetPath, JSON.stringify(asset))
  await updateFileRecord(bundle, 'assets/manifest.json')
  await assert.rejects(validateWorkerBundle(bundle), /Missing atlas for variant 1/)
})

test('invalid WASM and misleading capability metadata are rejected independently of file hashes', async (t) => {
  const { bundle } = await fixture(t)
  const path = join(bundle, MANIFEST_NAME)
  const manifest = JSON.parse(await readFile(path, 'utf8'))
  manifest.capabilities.push('report-capture-v1')
  await writeFile(path, JSON.stringify(manifest))
  await assert.rejects(validateWorkerBundle(bundle), /capability declaration mismatch/)
  manifest.capabilities.pop()
  await writeFile(path, JSON.stringify(manifest))
  await writeFile(join(bundle, 'pkg/si_web_harness_bg.wasm'), 'not a WebAssembly module')
  await updateFileRecord(bundle, 'pkg/si_web_harness_bg.wasm')
  await assert.rejects(validateWorkerBundle(bundle), /WASM is invalid/)
})

test('a corrupt generated asset cannot be legitimized by rewriting its file checksum', async (t) => {
  const { bundle } = await fixture(t)
  const wrongType = Buffer.alloc(16)
  wrongType.write('SIPL')
  await writeFile(join(bundle, 'assets/atlas_00.bin.br'), brotliCompressSync(wrongType))
  await updateFileRecord(bundle, 'assets/atlas_00.bin.br')
  await assert.rejects(validateWorkerBundle(bundle), /does not match its declared size\/type: atlas_00\.bin/)
})

test('consumer stamps must be explicitly allowed and cannot bypass validation of renderer files', async (t) => {
  const { bundle } = await fixture(t)
  await writeFile(join(bundle, 'engine.json'), '{"consumer":"pgmaps"}\n')
  await assert.rejects(validateWorkerBundle(bundle), /missing or unlisted files/)
  await validateWorkerBundle(bundle, { allowedExtraFiles: ['engine.json'] })
  await assert.rejects(validateWorkerBundle(bundle, { allowedExtraFiles: ['scene.mjs'] }), /Invalid extra-file allowlist/)
})

test('dirty development provenance requires an explicit opt-in and cannot satisfy a clean release check', async (t) => {
  const source = metadata()
  source.source.integration.dirty = true
  const { directory, bundle } = await fixture(t, source)
  await assert.rejects(validateWorkerBundle(bundle), /dirty integration/)
  await assert.rejects(stageWorkerBundle(bundle, join(directory, 'published')), /dirty integration/)
  await validateWorkerBundle(bundle, { allowDirtySource: true })
  await assert.rejects(validateWorkerBundle(bundle, { allowDirtySource: true, requireCleanSource: true }), /dirty integration/)
})

test('staging refuses overlapping paths and symlinks without altering their destinations', async (t) => {
  const { directory, bundle } = await fixture(t)
  await assert.rejects(stageWorkerBundle(bundle, bundle), /separate directories/)
  await assert.rejects(stageWorkerBundle(bundle, join(bundle, 'nested')), /separate directories/)
  const outside = join(directory, 'untouched')
  await mkdir(outside)
  await writeFile(join(outside, 'keep.txt'), 'keep\n')
  const link = join(directory, 'linked-output')
  await symlink(outside, link, 'dir')
  await assert.rejects(stageWorkerBundle(bundle, link), /regular directory/)
  assert.equal(await readFile(join(outside, 'keep.txt'), 'utf8'), 'keep\n')
  await symlink(join(bundle, 'scene.mjs'), join(bundle, 'aliased.mjs'))
  await assert.rejects(validateWorkerBundle(bundle), /Symlink in worker bundle/)
})

test('accepts up to 64 generated variants and rejects 65', async (t) => {
  const { bundle } = await fixture(t)
  const assetPath = join(bundle, 'assets/manifest.json')
  const asset = JSON.parse(await readFile(assetPath, 'utf8'))
  const addVariant = async (index) => {
    const tag = String(index).padStart(2, '0')
    asset.variants.push({ id: `v_${tag}`, kind: 0, height: 16, width: 6 })
    for (const prefix of ['atlas', 'near']) {
      const bytes = Buffer.alloc(16)
      bytes.write(prefix === 'atlas' ? 'SIAT' : 'SINR')
      bytes.writeUInt32LE(1, 4)
      const name = `${prefix}_${tag}.bin`
      asset.files[name] = bytes.length
      await writeFile(join(bundle, 'assets', name + '.br'), brotliCompressSync(bytes))
      await updateFileRecord(bundle, `assets/${name}.br`)
    }
  }
  for (let i = 1; i < 20; i++) await addVariant(i)
  await writeFile(assetPath, JSON.stringify(asset))
  await updateFileRecord(bundle, 'assets/manifest.json')
  await validateWorkerBundle(bundle)

  for (let i = 20; i < 65; i++) await addVariant(i)
  await writeFile(assetPath, JSON.stringify(asset))
  await updateFileRecord(bundle, 'assets/manifest.json')
  await assert.rejects(validateWorkerBundle(bundle), /Invalid generated asset variants/)
})
