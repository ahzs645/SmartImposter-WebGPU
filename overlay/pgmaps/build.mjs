import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { cp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { bakePack, contentName } from './bake.mjs'
import { exampleModels, exampleScene } from './example.mjs'

const directory = dirname(fileURLToPath(import.meta.url))
const root = join(directory, '..')
const output = join(root, 'dist-pgmaps-worker')
const staging = output + '.stage'
const tooling = join(root, 'target', 'pgmaps-tools')
const wasm = 'wasm-bindgen'
const run = (command, args) => execFileSync(command, args, { cwd: root, stdio: 'inherit' })
const bindgenVersion = '0.2.130'
const builtVersion = (command) => {
  try { return execFileSync(command, ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim() }
  catch { return '' }
}
const version = execFileSync('git', ['rev-parse', '--short=12', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim()
const platform = { darwin: 'apple-darwin', linux: 'unknown-linux-gnu', win32: 'pc-windows-msvc' }[process.platform]
const arch = { arm64: 'aarch64', x64: 'x86_64' }[process.arch]
const exe = process.platform === 'win32' ? 'wasm-bindgen.exe' : wasm
const downloadedTool = join(tooling, 'wasm-bindgen-' + bindgenVersion + '-' + arch + '-' + platform, exe)
let cli = [process.env.PGMAPS_WASM_BINDGEN, wasm, downloadedTool, join(tooling, 'bin', exe)]
  .filter(Boolean).find((command) => builtVersion(command) === wasm + ' ' + bindgenVersion)
if (!cli) {
  run('cargo', ['install', 'wasm-bindgen-cli', '--version', bindgenVersion, '--locked', '--root', tooling])
  cli = join(tooling, 'bin', exe)
}

const input = process.argv.find((arg) => arg.startsWith('--models='))?.slice('--models='.length)
const models = input ? JSON.parse(await readFile(input, 'utf8')) : { models: exampleModels() }
const bakeSource = await readFile(join(directory, 'bake.mjs'))
const key = createHash('sha256').update(bakeSource).update(JSON.stringify(models)).update(version).digest('hex')
const previousKey = await readFile(join(output, 'assets', 'key'), 'utf8').catch(() => '')
await rm(staging, { recursive: true, force: true })
await mkdir(staging, { recursive: true })
try {
  run('cargo', ['build', '--release', '--locked', '-p', 'si_web_harness', '--target', 'wasm32-unknown-unknown', '--features', 'pgmaps'])
  run(cli, ['--target', 'web', '--out-dir', join(staging, 'pkg'),
    join(root, 'target', 'wasm32-unknown-unknown', 'release', 'si_web_harness.wasm')])
  for (const name of ['pgmaps-engine.js', 'pipelines.mjs', 'scene.mjs', 'live.mjs', 'index.html', 'example-view.js']) {
    await cp(join(directory, name), join(staging, name))
  }
  await cp(join(root, 'LICENSE'), join(staging, 'LICENSE-SMARTIMPOSTER'))
  if (previousKey === key && existsSync(join(output, 'assets', 'manifest.json'))) {
    await cp(join(output, 'assets'), join(staging, 'assets'), { recursive: true })
  } else {
    await bakePack(models, join(staging, 'assets'), version)
    await writeFile(join(staging, 'assets', 'key'), key)
  }
  // The entry names the files it asks for first by their contents, so a kept copy of an unchanged one is used unasked.
  const entry = join(staging, 'pgmaps-engine.js')
  const contents = {}
  for (const path of ['pkg/si_web_harness_bg.wasm', 'assets/manifest.json', 'assets/plants.bin.br']) {
    contents[path] = contentName(await readFile(join(staging, path)))
  }
  const source = await readFile(entry, 'utf8')
  const placeholder = 'const CONTENTS = {}\n'
  if (source.split(placeholder).length !== 2) throw new Error('pgmaps-engine.js: expected one ' + placeholder.trim())
  await writeFile(entry, source.replace(placeholder, 'const CONTENTS = ' + JSON.stringify(contents) + '\n'))
  await writeFile(join(staging, 'example-scene.json'), JSON.stringify(exampleScene()))
  await rm(output, { recursive: true, force: true })
  await rename(staging, output)
} finally {
  await rm(staging, { recursive: true, force: true })
}
