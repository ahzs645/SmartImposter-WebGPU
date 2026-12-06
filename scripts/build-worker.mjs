/** Compose and build the existing renderer without changing its runtime source. */
import { execFileSync } from 'node:child_process'
import { lstat, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { delimiter, dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { sha256, stageWorkerBundle, validateWorkerBundle, writeWorkerManifest } from './worker-artifact.mjs'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const requireValue = (condition, message) => { if (!condition) throw new Error(message) }
const gitEnv = { ...process.env, GIT_TERMINAL_PROMPT: '0', GIT_NO_REPLACE_OBJECTS: '1' }
for (const name of ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES']) delete gitEnv[name]
const git = (directory, ...args) => execFileSync('git', ['-c', 'core.hooksPath=/dev/null', '-C', directory, ...args],
  { encoding: 'utf8', env: gitEnv, maxBuffer: 16 * 1024 * 1024 }).trim()
const exists = async (path) => {
  try { await lstat(path); return true } catch (error) {
    if (error.code === 'ENOENT') return false
    throw error
  }
}

function parseArgs(args) {
  const options = { example: false, force: false, allowDirty: false, release: false }
  for (const arg of args) {
    if (arg.startsWith('--models=')) options.models = arg.slice('--models='.length)
    else if (arg === '--example') options.example = true
    else if (arg === '--force') options.force = true
    else if (arg === '--allow-dirty') options.allowDirty = true
    else if (arg === '--release') options.release = true
    else throw new Error(`Unknown build argument: ${arg}`)
  }
  requireValue(Boolean(options.models) !== options.example,
    'Choose --models=/absolute/path/to/models.json or explicitly --example.')
  requireValue(!options.models || isAbsolute(options.models), '--models must name an absolute path')
  requireValue(!options.release || !options.allowDirty, '--release cannot be combined with --allow-dirty')
  return options
}

function integrationSource(allowDirty) {
  requireValue(resolve(git(root, 'rev-parse', '--show-toplevel')) === root,
    'The integration must have its own Git checkout and commit before building')
  const source = {
    commit: git(root, 'rev-parse', 'HEAD'),
    tree: git(root, 'rev-parse', 'HEAD^{tree}'),
    dirty: git(root, 'status', '--porcelain', '--untracked-files=all') !== '',
  }
  requireValue(!source.dirty || allowDirty,
    'Integration checkout has uncommitted changes. Commit them, or use --allow-dirty for an explicitly local build.')
  return source
}

async function compose(lock) {
  const script = join(root, 'scripts', 'compose.py')
  const python = process.env.SMARTIMPOSTER_PYTHON || 'python3'
  const preflight = JSON.parse(execFileSync(python, [script, 'verify-inputs'], { cwd: root, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 }))
  requireValue(preflight.inputsSha256 === lock.composition.inputsSha256, 'Composition fingerprint mismatch')
  const directory = join(root, 'target', 'composed', lock.composition.inputsSha256)
  const receiptPath = directory + '.receipt.json'
  if (!await exists(directory)) {
    await mkdir(dirname(directory), { recursive: true })
    const args = [script, 'compose', '--out', directory]
    if (process.env.SMARTIMPOSTER_SOURCE) args.push('--source', resolve(process.env.SMARTIMPOSTER_SOURCE))
    console.log(`Composing SmartImposter ${lock.upstream.revision.slice(0, 12)} with checked integration patches…`)
    execFileSync(python, args, { cwd: root, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 })
  }
  requireValue(await exists(receiptPath), `Composed checkout has no receipt: ${directory}`)
  const receipt = JSON.parse(await readFile(receiptPath, 'utf8'))
  verifyComposition(directory, receipt, lock)
  return { directory, receipt }
}

function submoduleUrls(directory, lock) {
  const paths = lock.submodules.length
    ? git(directory, 'config', '--file', '.gitmodules', '--get-regexp', '^submodule\\..*\\.path$').split('\n')
    : []
  for (const submodule of lock.submodules) {
    const setting = paths.map((line) => line.match(/^(\S+)\s+(.+)$/)).find((row) => row?.[2] === submodule.path)
    requireValue(setting, `Missing .gitmodules entry: ${submodule.path}`)
    const url = git(directory, 'config', '--file', '.gitmodules', '--get', setting[1].replace(/\.path$/, '.url'))
    requireValue(url === submodule.repository, `Source submodule URL differs from lock: ${submodule.path}`)
  }
}

function verifyHydratedSubmodules(directory, lock) {
  submoduleUrls(directory, lock)
  for (const submodule of lock.submodules) {
    const nested = join(directory, submodule.path)
    requireValue(resolve(git(nested, 'rev-parse', '--show-toplevel')) === nested
      && git(nested, 'rev-parse', 'HEAD') === submodule.revision, `Initialized submodule revision mismatch: ${submodule.path}`)
    requireValue(git(nested, 'config', '--get', 'remote.origin.url') === submodule.repository,
      `Initialized submodule remote differs from lock: ${submodule.path}`)
    requireValue(git(nested, 'status', '--porcelain', '--untracked-files=all') === '',
      `Initialized submodule has local changes: ${submodule.path}`)
  }
}

async function hydrateSubmodules(directory, lock) {
  submoduleUrls(directory, lock)
  for (const submodule of lock.submodules) {
    if (!await exists(join(directory, submodule.path, '.git'))) {
      console.log(`Initializing locked source dependency ${submodule.path} (${submodule.revision.slice(0, 12)})…`)
      git(directory, 'submodule', 'update', '--init', '--depth', '1', '--', submodule.path)
    }
  }
  verifyHydratedSubmodules(directory, lock)
}

function verifyComposition(directory, receipt, lock) {
  requireValue(receipt.inputsSha256 === lock.composition.inputsSha256
    && receipt.compositionTree === lock.composition.expectedTree, 'Composed receipt does not match the source lock')
  requireValue(git(directory, 'rev-parse', 'HEAD') === receipt.compositionCommit
    && git(directory, 'rev-parse', 'HEAD^{tree}') === receipt.compositionTree, 'Cached composed checkout has the wrong source identity')
  requireValue(git(directory, 'status', '--porcelain', '--untracked-files=all') === '',
    `Cached composed checkout has source changes; preserve or remove it before rebuilding: ${directory}`)
  for (const submodule of lock.submodules) {
    const row = git(directory, 'ls-tree', 'HEAD', '--', submodule.path)
    requireValue(row.startsWith(`160000 commit ${submodule.revision}\t`), `Composed submodule pin mismatch: ${submodule.path}`)
  }
}

const executable = (primary, fallback, defaultValue) => process.env[primary] || process.env[fallback] || defaultValue
function toolEnvironment(pin) {
  const cargo = executable('SMARTIMPOSTER_CARGO', 'CARGO', 'cargo')
  const rustc = executable('SMARTIMPOSTER_RUSTC', 'RUSTC', 'rustc')
  const env = { ...process.env }
  const executableDirs = [cargo, rustc].filter(isAbsolute).map(dirname)
  env.PATH = [...new Set(executableDirs), process.env.PATH || ''].join(delimiter)
  if (pin.rust) env.RUSTUP_TOOLCHAIN = pin.rust
  if (rustc !== 'rustc') env.RUSTC = rustc
  return { cargo, rustc, env }
}

function commandVersion(command, args, env) {
  return execFileSync(command, args, { cwd: root, env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 1024 * 1024 }).trim()
}

function findBindgen(directory, requiredVersion, env) {
  const explicit = process.env.SMARTIMPOSTER_WASM_BINDGEN || process.env.PGMAPS_WASM_BINDGEN
  const exe = process.platform === 'win32' ? 'wasm-bindgen.exe' : 'wasm-bindgen'
  const candidates = explicit ? [explicit] : [exe, join(directory, 'target', 'pgmaps-tools', 'bin', exe)]
  for (const path of candidates) {
    let version
    try { version = commandVersion(path, ['--version'], env) } catch (error) {
      if (explicit) throw new Error(`Configured wasm-bindgen is unavailable: ${path}`, { cause: error })
      continue
    }
    if (version === `wasm-bindgen ${requiredVersion}`) return { path, version }
    requireValue(!explicit, `Configured wasm-bindgen is ${version}; source requires ${requiredVersion}`)
  }
  return null
}

function toolchainInfo(tools, bindgen, pin, release) {
  const rustc = commandVersion(tools.rustc, ['--version', '--verbose'], tools.env)
  const rustRelease = rustc.match(/^release:\s*(.+)$/m)?.[1]
  const node = process.versions.node
  requireValue(Number(node.split('.')[0]) >= (pin.minimumNodeMajor ?? 22), 'Node.js 22 or newer is required')
  if (pin.rust) requireValue(rustRelease === pin.rust, `Rust ${pin.rust} is required; found ${rustRelease}`)
  if (release) {
    requireValue(typeof pin.node === 'string' && typeof pin.rust === 'string' && typeof pin.wasmBindgen === 'string',
      'Release builds require pinned Node, Rust and wasm-bindgen in toolchain.json')
    requireValue(node === pin.node, `Release builds use Node ${pin.node}; found ${node}`)
  }
  return {
    node: `v${node}`,
    brotli: process.versions.brotli ?? 'not-reported',
    rustc,
    cargo: commandVersion(tools.cargo, ['--version'], tools.env),
    wasmBindgen: bindgen?.version ?? '',
    platform: process.platform,
    arch: process.arch,
    target: 'wasm32-unknown-unknown',
    features: ['pgmaps'],
  }
}

async function modelInput(options, directory) {
  const bytes = options.models
    ? await readFile(options.models)
    : Buffer.from(JSON.stringify({ models: (await import(pathToFileURL(join(directory, 'pgmaps/example.mjs')).href)).exampleModels() }) + '\n')
  const parsed = JSON.parse(bytes)
  requireValue(parsed && Array.isArray(parsed.models) && parsed.models.length > 0, 'Model input must contain a nonempty models array')
  const modelHash = sha256(bytes)
  const path = join(root, 'target', 'models', modelHash + '.json')
  await mkdir(dirname(path), { recursive: true })
  if (!await exists(path)) await writeFile(path, bytes, { flag: 'wx' })
  requireValue(sha256(await readFile(path)) === modelHash, 'Cached model input was changed')
  return { modelHash, path, parsed, profile: options.example ? 'example' : 'pgmaps' }
}

async function main() {
  const options = parseArgs(process.argv.slice(2))
  const integration = integrationSource(options.allowDirty)
  const lock = JSON.parse(await readFile(join(root, 'upstream.lock.json'), 'utf8'))
  const pin = await exists(join(root, 'toolchain.json')) ? JSON.parse(await readFile(join(root, 'toolchain.json'), 'utf8')) : {}
  requireValue(!pin.target || pin.target === 'wasm32-unknown-unknown', 'Unsupported configured WASM target')
  const { directory, receipt } = await compose(lock)
  await hydrateSubmodules(directory, lock)
  const models = await modelInput(options, directory)
  const cargoManifest = await readFile(join(directory, 'harness', 'Cargo.toml'), 'utf8')
  const requiredBindgen = cargoManifest.match(/^wasm-bindgen\s*=\s*"=([0-9.]+)"/m)?.[1]
  requireValue(requiredBindgen, 'Source must pin its wasm-bindgen crate version')
  requireValue(!pin.wasmBindgen || pin.wasmBindgen === requiredBindgen, 'Toolchain wasm-bindgen pin differs from the composed source')
  const tools = toolEnvironment(pin)
  let bindgen = findBindgen(directory, requiredBindgen, tools.env)
  let toolchain = toolchainInfo(tools, bindgen, pin, options.release)
  const assetKey = sha256(Buffer.concat([
    await readFile(join(directory, 'pgmaps', 'bake.mjs')),
    Buffer.from(JSON.stringify(models.parsed)),
    Buffer.from(receipt.compositionCommit.slice(0, 12)),
  ]))
  const expected = {
    expectedProfile: models.profile,
    expectedModelHash: models.modelHash,
    expectedIntegrationCommit: integration.commit,
    expectedInputsSha256: receipt.inputsSha256,
    expectedCompositionTree: receipt.compositionTree,
    expectedCompositionCommit: receipt.compositionCommit,
    expectedUpstreamRevision: lock.upstream.revision,
    expectedAssetKey: assetKey,
    allowDirtySource: options.allowDirty,
  }
  const output = join(root, 'dist-pgmaps-worker')
  if (!options.force && !integration.dirty && bindgen && await exists(output)) {
    try {
      const cached = await validateWorkerBundle(output, expected)
      if (JSON.stringify(cached.toolchain) === JSON.stringify(toolchain)) {
        console.log(`SmartImposter worker is current: ${receipt.compositionCommit.slice(0, 12)}, model ${models.modelHash.slice(0, 12)}.`)
        return
      }
    } catch (error) {
      console.log(`Worker cache will be rebuilt: ${error.message}`)
    }
  }
  const buildEnv = { ...tools.env }
  // The unchanged child builder reads this fixed path when invoking wasm-bindgen.
  // Keep an inherited workspace CARGO_TARGET_DIR from redirecting Cargo elsewhere.
  buildEnv.CARGO_TARGET_DIR = join(directory, 'target')
  if (bindgen) buildEnv.PGMAPS_WASM_BINDGEN = bindgen.path
  const childOutput = join(directory, 'dist-pgmaps-worker')
  // Upstream's bake cache includes source/models, but not Node's bundled Brotli implementation.
  // Reuse it only when a previous verified bundle records the same baker environment.
  let reusableAssets = false
  if (!options.force && await exists(childOutput)) {
    try {
      const previous = await validateWorkerBundle(childOutput, {
        expectedModelHash: models.modelHash, expectedProfile: models.profile,
        expectedCompositionCommit: receipt.compositionCommit, expectedAssetKey: assetKey, allowDirtySource: true,
      })
      reusableAssets = previous.toolchain.node === toolchain.node && previous.toolchain.brotli === toolchain.brotli
    } catch { /* Incomplete or unverified prior output is rebuilt. */ }
  }
  if (!reusableAssets) await rm(join(childOutput, 'assets', 'key'), { force: true })
  console.log(`Building ${models.profile} worker from composed source ${receipt.compositionCommit.slice(0, 12)}…`)
  execFileSync(process.execPath, [join(directory, 'pgmaps', 'build.mjs'), `--models=${models.path}`],
    { cwd: directory, env: buildEnv, stdio: 'inherit' })
  verifyComposition(directory, receipt, lock)
  verifyHydratedSubmodules(directory, lock)
  requireValue(JSON.stringify(integrationSource(options.allowDirty)) === JSON.stringify(integration),
    'Integration source changed during the build; rebuild from a stable checkout')
  bindgen = findBindgen(directory, requiredBindgen, tools.env)
  requireValue(bindgen, 'Build completed without its required wasm-bindgen tool')
  toolchain = toolchainInfo(tools, bindgen, pin, options.release)
  await writeWorkerManifest(childOutput, {
    profile: models.profile,
    modelHash: models.modelHash,
    modelHashAlgorithm: 'sha256-raw-input-bytes',
    source: {
      integration,
      upstream: lock.upstream,
      composition: { commit: receipt.compositionCommit, tree: receipt.compositionTree, inputsSha256: receipt.inputsSha256 },
      submodules: lock.submodules.map(({ path, repository, revision }) => ({ path, repository, revision })),
    },
    toolchain,
  })
  await validateWorkerBundle(childOutput, expected)
  await stageWorkerBundle(childOutput, output, expected)
  console.log(`Validated worker ready: ${output}`)
}

main().catch((error) => {
  console.error(error.message)
  process.exitCode = 1
})
