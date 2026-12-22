/** Validate and stage complete worker bundles. No npm dependencies or browser globals. */
import { createHash, randomUUID } from 'node:crypto'
import { cp, lstat, mkdir, mkdtemp, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { brotliDecompressSync } from 'node:zlib'

export const MANIFEST_NAME = 'engine-manifest.json'
export const BUNDLE_FORMAT = 'pgmaps-worker-bundle'
const SHA256 = /^[0-9a-f]{64}$/
const GIT_SHA = /^[0-9a-f]{40}$/
const REQUIRED_FILES = [
  'pgmaps-engine.js', 'pipelines.mjs', 'scene.mjs', 'pkg/si_web_harness.js', 'pkg/si_web_harness_bg.wasm',
  'assets/manifest.json', 'assets/key', 'LICENSE-SMARTIMPOSTER',
]

const requireValue = (condition, message) => {
  if (!condition) throw new Error(message)
}
export const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex')
const record = (value) => value !== null && typeof value === 'object' && !Array.isArray(value)
const safePath = (name) => typeof name === 'string' && /^[A-Za-z0-9_.\/-]+$/.test(name)
  && !name.startsWith('/') && !name.includes('\\')
  && name.split('/').every((part) => part !== '' && part !== '.' && part !== '..' && part !== '.git')
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)

async function exists(path) {
  try { await lstat(path); return true } catch (error) {
    if (error.code === 'ENOENT') return false
    throw error
  }
}

async function regularFiles(directory, prefix = '') {
  const directoryInfo = await lstat(directory)
  requireValue(directoryInfo.isDirectory() && !directoryInfo.isSymbolicLink(), `Not a regular directory: ${directory}`)
  const files = []
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const name = prefix + entry.name
    requireValue(safePath(name), `Unsafe bundle path: ${name}`)
    const absolute = join(directory, entry.name)
    const info = await lstat(absolute)
    requireValue(!info.isSymbolicLink(), `Symlink in worker bundle: ${name}`)
    if (info.isDirectory()) files.push(...await regularFiles(absolute, name + '/'))
    else {
      requireValue(info.isFile(), `Nonregular file in worker bundle: ${name}`)
      files.push(name)
    }
  }
  return files.sort()
}

export async function readWorkerCapabilities(directory) {
  const worker = await readFile(join(directory, 'pgmaps-engine.js'), 'utf8')
  const match = worker.match(/\bconst\s+CAPABILITIES\s*=\s*(\[[\s\S]*?\])/)
  requireValue(match && /^[\[\]\s,'"a-z0-9-]+$/.test(match[1]), 'Cannot read worker capabilities')
  const capabilities = JSON.parse(match[1].replaceAll("'", '"'))
  requireValue(Array.isArray(capabilities) && capabilities.every((value) => typeof value === 'string' && /^[a-z0-9-]+$/.test(value))
    && new Set(capabilities).size === capabilities.length, 'Invalid worker capabilities')
  return capabilities
}

function validateMetadata(manifest, options) {
  requireValue(record(manifest) && manifest.format === BUNDLE_FORMAT && manifest.version === 1
    && manifest.id === 'smartimposter', 'Unsupported worker manifest')
  requireValue(manifest.entry === 'pgmaps-engine.js', 'Unexpected worker entry point')
  requireValue(manifest.profile === 'pgmaps' || manifest.profile === 'example', 'Invalid model profile')
  requireValue(SHA256.test(manifest.modelHash), 'Invalid model hash')
  requireValue(record(manifest.protocol) && manifest.protocol.name === 'pgmaps-engine' && manifest.protocol.version === 1,
    'Unsupported worker protocol')
  requireValue(record(manifest.scene) && manifest.scene.format === 'pgmaps-forest-scene' && manifest.scene.version === 1,
    'Unsupported scene format')
  const source = manifest.source
  requireValue(record(source) && record(source.integration) && record(source.upstream) && record(source.composition),
    'Missing source provenance')
  requireValue(GIT_SHA.test(source.integration.commit) && GIT_SHA.test(source.integration.tree)
    && typeof source.integration.dirty === 'boolean', 'Invalid integration provenance')
  requireValue(GIT_SHA.test(source.upstream.revision) && GIT_SHA.test(source.upstream.tree)
    && typeof source.upstream.repository === 'string' && source.upstream.repository.length > 0, 'Invalid upstream provenance')
  requireValue(GIT_SHA.test(source.composition.commit) && GIT_SHA.test(source.composition.tree)
    && SHA256.test(source.composition.inputsSha256), 'Invalid composition provenance')
  requireValue(Array.isArray(source.submodules) && source.submodules.every((item) => record(item)
    && safePath(item.path) && GIT_SHA.test(item.revision) && typeof item.repository === 'string')
    && new Set(source.submodules.map((item) => item.path)).size === source.submodules.length, 'Invalid submodule provenance')
  requireValue(manifest.assetVersion === source.composition.commit.slice(0, 12), 'Asset version does not identify the composed source')
  requireValue(SHA256.test(manifest.assetKey), 'Invalid asset cache key')
  requireValue(record(manifest.toolchain) && ['node', 'rustc', 'cargo', 'wasmBindgen', 'platform', 'arch']
    .every((key) => typeof manifest.toolchain[key] === 'string' && manifest.toolchain[key].length > 0)
    && manifest.toolchain.target === 'wasm32-unknown-unknown'
    && same(manifest.toolchain.features, ['pgmaps']), 'Missing or invalid build toolchain')
  const expected = [
    ['expectedModelHash', manifest.modelHash, 'model hash'],
    ['expectedProfile', manifest.profile, 'model profile'],
    ['expectedIntegrationCommit', source.integration.commit, 'integration commit'],
    ['expectedInputsSha256', source.composition.inputsSha256, 'composition inputs'],
    ['expectedCompositionTree', source.composition.tree, 'composition tree'],
    ['expectedCompositionCommit', source.composition.commit, 'composition commit'],
    ['expectedUpstreamRevision', source.upstream.revision, 'upstream revision'],
    ['expectedAssetKey', manifest.assetKey, 'asset cache key'],
  ]
  for (const [option, actual, label] of expected) {
    if (options[option] !== undefined) requireValue(options[option] === actual, `Worker ${label} mismatch`)
  }
  if (options.requireCleanSource || options.allowDirtySource !== true) {
    requireValue(!source.integration.dirty, 'Worker was built from a dirty integration checkout')
  }
}

/**
 * Verify the manifest, every delivered byte, required runtime assets, and optional consumer expectations.
 * A caller accepting a published release should also pass its trusted manifest SHA-256 or archive hash.
 * allowedExtraFiles is only for consumer-owned stamps/notices added after staging, never renderer files.
 */
export async function validateWorkerBundle(directory, options = {}) {
  const root = resolve(directory)
  const allFiles = await regularFiles(root)
  requireValue(allFiles.includes(MANIFEST_NAME), `Missing ${MANIFEST_NAME}`)
  const manifestBytes = await readFile(join(root, MANIFEST_NAME))
  if (options.expectedManifestSha256 !== undefined) {
    requireValue(sha256(manifestBytes) === options.expectedManifestSha256, 'Worker manifest checksum mismatch')
  }
  const manifest = JSON.parse(manifestBytes)
  validateMetadata(manifest, options)
  requireValue(record(manifest.files), 'Missing bundle file inventory')
  const names = Object.keys(manifest.files).sort()
  requireValue(names.length > 0 && names.every((name) => safePath(name) && name !== MANIFEST_NAME), 'Unsafe bundle file inventory')
  const extras = options.allowedExtraFiles ?? []
  requireValue(Array.isArray(extras) && extras.every((name) => safePath(name) && name !== MANIFEST_NAME
    && !names.includes(name)), 'Invalid extra-file allowlist')
  const actual = allFiles.filter((name) => name !== MANIFEST_NAME && !extras.includes(name))
  requireValue(same(names, actual), 'Worker bundle has missing or unlisted files')
  for (const name of REQUIRED_FILES) requireValue(names.includes(name), `Missing required worker file: ${name}`)
  for (const name of names) {
    const expected = manifest.files[name]
    requireValue(record(expected) && SHA256.test(expected.sha256) && Number.isSafeInteger(expected.bytes) && expected.bytes > 0,
      `Invalid file record: ${name}`)
    const bytes = await readFile(join(root, name))
    requireValue(bytes.length === expected.bytes && sha256(bytes) === expected.sha256, `Worker file checksum mismatch: ${name}`)
  }
  requireValue(same(await readWorkerCapabilities(root), manifest.capabilities), 'Worker capability declaration mismatch')
  const wasm = await readFile(join(root, 'pkg/si_web_harness_bg.wasm'))
  requireValue(WebAssembly.validate(wasm), 'Worker WASM is invalid')
  const asset = JSON.parse(await readFile(join(root, 'assets/manifest.json'), 'utf8'))
  requireValue(record(asset) && asset.version === manifest.assetVersion, 'Generated asset version mismatch')
  requireValue(Array.isArray(asset.variants) && asset.variants.length > 0 && asset.variants.length <= 64
    && asset.variants.every((variant) => record(variant) && typeof variant.id === 'string' && /^\w+$/.test(variant.id)
      && Number.isFinite(variant.height) && variant.height > 0 && Number.isFinite(variant.width) && variant.width > 0)
    && new Set(asset.variants.map((variant) => variant.id)).size === asset.variants.length, 'Invalid generated asset variants')
  requireValue(record(asset.files) && Object.hasOwn(asset.files, 'plants.bin'), 'Missing generated plant catalog')
  for (const [name, bytes] of Object.entries(asset.files)) {
    requireValue(/^(plants|spray|atlas_\d{2}|near_\d{2})\.bin$/.test(name) && Number.isSafeInteger(bytes) && bytes >= 16,
      `Invalid generated asset record: ${name}`)
    requireValue(names.includes(`assets/${name}.br`), `Missing generated asset: ${name}.br`)
    const decoded = brotliDecompressSync(await readFile(join(root, 'assets', `${name}.br`)), { maxOutputLength: bytes })
    const magic = name.startsWith('plants') ? 'SIPL' : name.startsWith('atlas') ? 'SIAT' : name.startsWith('near') ? 'SINR' : 'SISP'
    requireValue(decoded.length === bytes && decoded.subarray(0, 4).toString() === magic,
      `Generated asset does not match its declared size/type: ${name}`)
  }
  for (let index = 0; index < asset.variants.length; index++) {
    const tag = String(index).padStart(2, '0')
    for (const kind of ['atlas', 'near']) {
      requireValue(Object.hasOwn(asset.files, `${kind}_${tag}.bin`), `Missing ${kind} for variant ${index}`)
    }
  }
  const declaredAssets = new Set(Object.keys(asset.files).map((name) => `assets/${name}.br`))
  requireValue(names.filter((name) => name.startsWith('assets/') && name.endsWith('.br'))
    .every((name) => declaredAssets.has(name)), 'Unlisted compressed asset in generated manifest')
  requireValue((await readFile(join(root, 'assets/key'), 'utf8')).trim() === manifest.assetKey, 'Asset cache key mismatch')
  return manifest
}

/** Write integrity metadata only after the build has produced its complete directory. */
export async function writeWorkerManifest(directory, metadata) {
  const root = resolve(directory)
  const files = {}
  for (const name of await regularFiles(root)) {
    if (name === MANIFEST_NAME) continue
    const bytes = await readFile(join(root, name))
    files[name] = { sha256: sha256(bytes), bytes: bytes.length }
  }
  const asset = JSON.parse(await readFile(join(root, 'assets/manifest.json'), 'utf8'))
  const manifest = {
    format: BUNDLE_FORMAT,
    version: 1,
    id: 'smartimposter',
    entry: 'pgmaps-engine.js',
    protocol: { name: 'pgmaps-engine', version: 1 },
    scene: { format: 'pgmaps-forest-scene', version: 1 },
    ...metadata,
    capabilities: await readWorkerCapabilities(root),
    assetVersion: asset.version,
    assetKey: (await readFile(join(root, 'assets/key'), 'utf8')).trim(),
    files,
  }
  validateMetadata(manifest, { allowDirtySource: true })
  const pending = join(root, `${MANIFEST_NAME}.tmp-${randomUUID()}`)
  try {
    await writeFile(pending, JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx' })
    await rename(pending, join(root, MANIFEST_NAME))
  } finally {
    await rm(pending, { force: true })
  }
  return validateWorkerBundle(root, { allowDirtySource: true })
}

const contains = (parent, child) => {
  const path = relative(parent, child)
  return path === '' || (!path.startsWith('..' + sep) && path !== '..' && !isAbsolute(path))
}

/** Stage a validated copy before replacing a previous output; restore the previous directory on rename failure. */
export async function stageWorkerBundle(sourceDirectory, targetDirectory, options = {}) {
  const source = resolve(sourceDirectory), target = resolve(targetDirectory)
  requireValue(!contains(source, target) && !contains(target, source), 'Worker source and target must be separate directories')
  const manifest = await validateWorkerBundle(source, options)
  await mkdir(dirname(target), { recursive: true })
  if (await exists(target)) {
    const info = await lstat(target)
    requireValue(info.isDirectory() && !info.isSymbolicLink(), 'Worker target must be a regular directory')
  }
  const stage = await mkdtemp(join(dirname(target), `.${basename(target)}.stage-`))
  const backup = join(dirname(target), `.${basename(target)}.previous-${randomUUID()}`)
  let movedOld = false
  try {
    for (const name of await readdir(source)) {
      await cp(join(source, name), join(stage, name), { recursive: true, force: false, errorOnExist: true })
    }
    await validateWorkerBundle(stage, options)
    if (await exists(target)) {
      await rename(target, backup)
      movedOld = true
    }
    try {
      await rename(stage, target)
    } catch (error) {
      if (movedOld) await rename(backup, target)
      movedOld = false
      throw error
    }
    if (movedOld) await rm(backup, { recursive: true, force: true })
    return manifest
  } finally {
    await rm(stage, { recursive: true, force: true })
  }
}

async function main(args) {
  const options = {}
  let directory
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]
    if (arg === '--verify') directory = args[++index]
    else if (arg === '--model-hash') options.expectedModelHash = args[++index]
    else if (arg === '--profile') options.expectedProfile = args[++index]
    else if (arg === '--integration-commit') options.expectedIntegrationCommit = args[++index]
    else if (arg === '--inputs-sha256') options.expectedInputsSha256 = args[++index]
    else if (arg === '--manifest-sha256') options.expectedManifestSha256 = args[++index]
    else if (arg === '--require-clean') options.requireCleanSource = true
    else if (arg === '--allow-dirty') options.allowDirtySource = true
    else throw new Error(`Unknown verification argument: ${arg}`)
    if (arg !== '--require-clean' && arg !== '--allow-dirty') requireValue(args[index] !== undefined && !args[index].startsWith('--'), `Missing value for ${arg}`)
  }
  requireValue(directory, 'Usage: node scripts/worker-artifact.mjs --verify DIR [--model-hash SHA256] [--profile pgmaps] [--require-clean]')
  const manifest = await validateWorkerBundle(directory, options)
  console.log(JSON.stringify({ valid: true, directory: resolve(directory), profile: manifest.profile,
    modelHash: manifest.modelHash, compositionCommit: manifest.source.composition.commit,
    files: Object.keys(manifest.files).length }, null, 2))
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((error) => { console.error(error.message); process.exitCode = 1 })
}
