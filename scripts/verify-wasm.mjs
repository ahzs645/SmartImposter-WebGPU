/**
 * Verify a built worker's real JavaScript/WASM ABI and compressed assets in Node.
 * This executes the generated bindings from a trusted, integrity-checked bundle.
 * It does not create a GPU device or claim that browser pixels were verified.
 */
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { brotliDecompressSync } from 'node:zlib'
import { sha256, validateWorkerBundle } from './worker-artifact.mjs'

/** Validate integrity first, then instantiate the actual compiled module and exercise its decoder. */
export async function verifyWasmBundle(directory = 'dist-pgmaps-worker', options = {}) {
  const root = resolve(directory)
  const manifest = await validateWorkerBundle(root, options)
  const wasm = await readFile(join(root, 'pkg', 'si_web_harness_bg.wasm'))
  assert(WebAssembly.validate(wasm), 'Built WASM is not a valid WebAssembly module')
  // A caller can verify successive builds in one process. Include both hashes so
  // Node cannot accidentally reuse bindings that already initialized another WASM.
  const bindingsUrl = pathToFileURL(join(root, 'pkg', 'si_web_harness.js'))
  bindingsUrl.searchParams.set('verified', `${manifest.files['pkg/si_web_harness.js'].sha256}-${sha256(wasm)}`)
  const bindings = await import(bindingsUrl.href)
  assert.equal(typeof bindings.default, 'function', 'Generated WASM initializer is missing')
  assert.equal(typeof bindings.unbrotli, 'function', 'Compiled asset decoder export is missing')
  await bindings.default({ module_or_path: wasm })

  const assets = JSON.parse(await readFile(join(root, 'assets', 'manifest.json'), 'utf8'))
  const decoded = []
  for (const [name, size] of Object.entries(assets.files)) {
    const compressed = await readFile(join(root, 'assets', name + '.br'))
    const native = brotliDecompressSync(compressed, { maxOutputLength: size })
    const actual = bindings.unbrotli(compressed, size)
    assert.equal(actual.length, size, `${name}: compiled decoder returned an incorrect length`)
    assert.equal(Buffer.compare(native, actual), 0, `${name}: compiled decoder differs from Node's decoder`)
    const magic = name.startsWith('plants') ? 'SIPL'
      : name.startsWith('atlas') ? 'SIAT'
      : name.startsWith('near') ? 'SINR' : 'SISP'
    assert.equal(Buffer.from(actual.subarray(0, 4)).toString(), magic, `${name}: invalid binary header`)
    decoded.push({ name, compressedBytes: compressed.length, decodedBytes: actual.length, magic })
  }
  assert(decoded.length > 0, 'No generated assets were exercised')
  return {
    valid: true,
    verification: 'compiled-wasm-and-asset-decode',
    gpuRenderingVerified: false,
    directory: root,
    node: process.version,
    profile: manifest.profile,
    modelHash: manifest.modelHash,
    compositionCommit: manifest.source.composition.commit,
    wasmBytes: wasm.length,
    wasmSha256: sha256(wasm),
    variants: assets.variants.map(({ id }) => id),
    decodedAssetCount: decoded.length,
    totalCompressedBytes: decoded.reduce((sum, asset) => sum + asset.compressedBytes, 0),
    totalDecodedBytes: decoded.reduce((sum, asset) => sum + asset.decodedBytes, 0),
    assets: decoded,
  }
}

async function main(args) {
  let directory
  const options = {}
  for (const arg of args) {
    if (arg === '--allow-dirty') options.allowDirtySource = true
    else if (!arg.startsWith('--') && directory === undefined) directory = arg
    else throw new Error('Usage: node scripts/verify-wasm.mjs [BUNDLE_DIRECTORY] [--allow-dirty]')
  }
  const result = await verifyWasmBundle(directory, options)
  console.log(JSON.stringify(result, null, 2))
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((error) => {
    console.error(error.stack ?? error.message)
    process.exitCode = 1
  })
}
