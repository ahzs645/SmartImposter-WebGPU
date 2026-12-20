// Manual test of a PGMaps worker built with the generated BC model pack.
// node tests/live-forest.cjs <worker directory> [optional JSON output file]
// Requires Playwright, Chromium and a WebGPU adapter. NO_BC=1 forces the portable atlas path.
const { chromium } = require('playwright')
const fs = require('node:fs'),
  path = require('node:path'),
  assert = require('node:assert/strict')
const root = path.resolve(process.argv[2] || path.join(__dirname, '..', 'dist-pgmaps-worker'))
const withoutBC = process.env.NO_BC === '1'
// Mask only the feature the device reports to the renderer. Each texture and
// draw still goes through the real WebGPU device and validation.
const portableProbe = `
  const capabilities = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'features').get
  Object.defineProperty(GPUAdapter.prototype, 'features', {
    get() {
      return new Set([...capabilities.call(this)].filter(name => !name.startsWith('texture-compression-bc')))
    }
  })
  const create = GPUDevice.prototype.createTexture
  GPUDevice.prototype.createTexture = function (descriptor) {
    if (descriptor.label?.startsWith('atlas ')) {
      postMessage({ type: 'test-atlas', name: descriptor.label, format: descriptor.format })
    }
    return create.call(this, descriptor)
  }
`
const args = [
  '--enable-unsafe-webgpu',
  '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader',
  '--disable-gpu-watchdog',
  '--enable-features=Vulkan',
  '--disable-vulkan-surface',
  '--use-vulkan=swiftshader',
]
;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/bin/chromium', args })
  const page = await browser.newPage()
  const rows = [],
    errors = [],
    atlas = {}
  try {
    page.on('pageerror', (e) => {
      errors.push(e.message)
      console.log(e.message)
    })
    await page.route('http://localhost:5555/**', async (route) => {
      const f = new URL(route.request().url()).pathname.slice(1)
      if (!f) return route.fulfill({ body: '<canvas width="161" height="119"></canvas>', contentType: 'text/html' })
      const file = path.resolve(root, f)
      if (!file.startsWith(root + path.sep) || !fs.existsSync(file)) return route.fulfill({ status: 404 })
      const contentType = f.endsWith('wasm')
        ? 'application/wasm'
        : f.endsWith('js')
          ? 'text/javascript'
          : f.endsWith('json')
            ? 'application/json'
            : 'application/octet-stream'
      if (f !== 'pgmaps-engine.js') return route.fulfill({ path: file, contentType })
      // Observe the normal worker without changing its timing or motion controller.
      const body = fs
        .readFileSync(file, 'utf8')
        .replace(
          'async function draw(now)',
          'let updatedAt=0,reused=false,rebind=0,updates=0, maskBytes=0, startCount=0, packetSize=0;async function draw(now)',
        )
        .replace(
          'harness.load_scene(bufferedForest.bytes)',
          'maskBytes=scene.mask.data.length;harness.load_scene(bufferedForest.bytes)',
        )
        .replace(
          'harness.update_instances(forest.bytes)',
          'updates++;packetSize=forest.bytes.length;updatedAt=performance.now();reused=harness.update_instances(forest.bytes)===true;rebind=performance.now()-updatedAt',
        )
        .replace('harness.start(TECHNIQUE)', '{startCount++;harness.start(TECHNIQUE)}')
        .replace(
          '    frameShape = shape',
          `
        const pixels = await harness.capture()
        const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",pixels))).map(v=>v.toString(16).padStart(2,"0")).join("")
        send('test-frame',{stats:JSON.parse(harness.stats()),reused,rebind,afterUpload:updatedAt?performance.now()-updatedAt:null,samples,inMotion,maskBytes,packetSize,startCount,updates,hash,pixels:pixels.length,tiles:tiles.size,trees:bufferedForest.count,tilted:bufferedForest.tilted})
        frameShape = shape`,
        )
      return route.fulfill({ body: withoutBC ? portableProbe + body : body, contentType })
    })
    await page.exposeFunction('record', (data) => {
      if (data.type === 'test-atlas') atlas[data.name] = data.format
      if (data.type === 'pgmaps-engine-error' || data.error) errors.push(data.error || data.message)
      if (data.type === 'test-frame' || data.type === 'pgmaps-tree-tiles-applied') {
        rows.push(data)
        if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(rows, null, 2))
        if (data.samples === 1 || data.samples === 16 || data.inMotion)
          console.log(data.samples, data.inMotion, data.tiles, data.updates, data.pixels, data.hash.slice(0, 12))
      }
    })
    await page.goto('http://localhost:5555/')
    await page.evaluate(async () => {
      const scene = await (await fetch('example-scene.json')).json()
      // Exercise SISC tilted records through the Rust decoder, including
      // compact tile uploads. An axis in the variant slot can crash WASM.
      scene.treated = {
        fields: ['x', 'y', 'z', 'kind', 'length', 'diameter', 'heading'],
        kinds: ['log'],
        count: 1,
        data: [320, -135, 275, 0, 3.2, 0.27, 37],
      }
      scene.liveTreeTiles = { generation: 27, size: 256 }
      const worker = new Worker('./pgmaps-engine.js', { type: 'module' })
      const canvas = document.querySelector('canvas').transferControlToOffscreen()
      worker.onerror = (e) => window.record({ error: e.message || 'worker error' })
      worker.onmessage = ({ data }) => {
        window.record(data)
        if (data.type === 'pgmaps-engine-hello') worker.postMessage({ type: 'pgmaps-scene', scene })
      }
      const sendCamera = (a) =>
        worker.postMessage({ ...scene.camera, bearingDegrees: scene.camera.bearingDegrees + a, type: 'pgmaps-camera' })
      const tile = (x, generation = 27) =>
        worker.postMessage({
          type: 'pgmaps-tree-tiles',
          generation,
          fields: scene.trees.fields,
          species: scene.trees.species,
          add: [{ x, y: -1, data: [x * 256 + 32, -120, 279, 0, 18, 5, 0.7] }],
        })
      window.batch = () => {
        tile(6, 18)
        tile(1)
        tile(2)
      }
      // Occupy more slots than the initial forest. Force the records and
      // visibility buffers to grow and then re-use their larger allocations.
      window.dense = () => {
        const data = []
        for (let i = 0; i < 4096; i++)
          data.push(256 + 2 + 4 * (i % 64), -254 + 4 * Math.floor(i / 64), 279, 0, 18, 5, 0.7)
        worker.postMessage({
          type: 'pgmaps-tree-tiles',
          generation: 27,
          fields: scene.trees.fields,
          species: scene.trees.species,
          add: [{ x: 1, y: -1, data }],
        })
      }
      window.retry = () => tile(2)
      window.remove = () => worker.postMessage({ type: 'pgmaps-tree-tiles', generation: 27, remove: ['1/-1', '2/-1'] })
      window.motion = () => {
        let i = 0
        window.timer = setInterval(() => sendCamera(++i), 40)
      }
      window.stopMotion = () => {
        clearInterval(window.timer)
        sendCamera(0)
      }
      worker.postMessage({ type: 'pgmaps-worker-init', canvas, viewport: { width: 161, height: 119, pixelRatio: 1 } }, [
        canvas,
      ])
    })
    const wait = async (predicate) => {
      const time = Date.now()
      for (;;) {
        if (errors.length || Date.now() - time > 140000) throw Error(errors.join('\n') || 'timeout')
        const row = rows.filter((x) => x.type === 'test-frame').at(-1)
        if (row && predicate(row)) return row
        await page.waitForTimeout(50)
      }
    }
    const initial = await wait((r) => r.samples === 16)
    if (withoutBC) {
      assert.deepEqual(atlas, {
        'atlas albedo': 'rgba8unorm',
        'atlas normal': 'rg8unorm',
        'atlas depth': 'rg8unorm',
        'atlas visibility': 'rgba8unorm',
      })
    }
    await page.evaluate(() => window.motion())
    const moving = await wait((r) => r.inMotion)
    assert.equal(initial.stats['far replay capacity'], 0)
    assert.equal(moving.stats['far replay capacity'], Math.floor((161 * 119 - 81 * 60 - 1) / 3))
    assert.equal(moving.tilted, 1)
    assert(moving.stats['march draws'] > 0)
    assert(moving.stats['march draws'] <= 2 * moving.stats['march passes'])
    assert.equal(moving.pixels, 81 * 60 * 4)
    await page.evaluate(() => window.stopMotion())
    const after = await wait((r) => !r.inMotion && r.samples === 16)
    assert.equal(initial.hash, after.hash)
    assert.equal(after.pixels, 161 * 119 * 4)
    assert.equal(after.stats['far replay capacity'], 0)
    await page.evaluate(() => window.batch())
    await wait((r) => r.tiles === 2 && r.samples >= 2)
    const acks = () => rows.filter((r) => r.type === 'pgmaps-tree-tiles-applied')
    await wait(() => acks().length === 2)
    await page.evaluate(() => window.retry())
    const retry = await wait(() => acks().length === 3)
    assert.equal(retry.updates, 1)
    await page.evaluate(() => window.remove())
    const end = await wait((r) => !r.tiles && r.updates === 2 && r.samples === 16)
    assert(end.reused && retry.reused)
    assert.equal(end.tilted, 1)
    assert.equal(end.startCount, 1)
    assert.equal(end.hash, initial.hash)
    assert.equal(end.trees, initial.trees)
    assert.equal(acks().length, 4)
    assert(acks().every((r) => r.generation === 27))
    await page.evaluate(() => window.dense())
    const dense = await wait((r) => r.tiles === 1 && r.updates === 3 && r.samples >= 2)
    assert(dense.trees > initial.trees)
    assert(dense.reused)
    await page.evaluate(() => window.remove())
    const empty = await wait((r) => !r.tiles && r.updates === 4 && r.samples === 16)
    assert.equal(empty.startCount, 1)
    assert.equal(empty.hash, initial.hash)
    assert(empty.reused)
    assert.equal(acks().length, 6)
    const changes = rows.filter((r) => r.type === 'test-frame' && r.samples === 1 && r.updates > 0)
    // Retrying an already loaded tile can emit another first sample. Count
    // actual instance uploads independently of presentation and retries.
    assert.deepEqual([...new Set(changes.map((r) => r.updates))], [1, 2, 3, 4])
    for (const { stats } of changes) {
      assert.equal(stats['trace only'], 1)
      assert.equal(stats['canopy build ms'], 0)
      assert(stats['shadow cells refreshed'] > 0)
      assert(stats['shadow cells refreshed'] < stats['shadow cells cached'] / 4)
    }
    console.log(JSON.stringify({ stable: true, initial, end, dense, empty }))
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
