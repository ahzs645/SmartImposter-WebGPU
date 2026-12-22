import assert from 'node:assert/strict'
import { test } from 'node:test'
import { PipelineStore, standInScene } from './pipelines.mjs'
import { encodeForest, prepareScene } from './scene.mjs'

/** A browser that counts what it compiles; objects are of its own classes, as a browser's are. */
function browser({ refuse } = {}) {
  class Thing { constructor(d) { this.d = d } }
  const log = { now: [], later: [], set: [] }
  const later = async (d) => { log.later.push(d); if (refuse) throw new Error('no'); return new Thing(d) }
  class GPUDevice {
    createShaderModule(d) { return new Thing(d) }
    createBindGroupLayout(d) { return new Thing(d) }
    createPipelineLayout(d) { return new Thing(d) }
    createRenderPipeline(d) { log.now.push(d); return new Thing(d) }
    createComputePipeline(d) { log.now.push(d); return new Thing(d) }
    createRenderPipelineAsync(d) { return later(d) }
    createComputePipelineAsync(d) { return later(d) }
  }
  class GPURenderPassEncoder { setPipeline(p) { log.set.push(p) } }
  class GPUComputePassEncoder { setPipeline(p) { log.set.push(p) } }
  const scope = { GPUDevice, GPURenderPassEncoder, GPUComputePassEncoder }
  const store = new PipelineStore(scope)
  return { device: new GPUDevice(), draw: new GPURenderPassEncoder(), compute: new GPUComputePassEncoder(), log, store, Thing }
}
/** One start: fresh modules and layouts each time, as the renderer makes them. */
function build(device, code = 'draw', format = 'rgba8unorm') {
  const module = device.createShaderModule({ label: 'a', code })
  const group = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, buffer: { type: 'uniform' } }] })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [group] })
  return [
    device.createRenderPipeline({ label: 'x', layout, vertex: { module }, fragment: { module, targets: [{ format }] } }),
    device.createComputePipeline({ layout, compute: { module, entryPoint: 'm' } }),
  ]
}

test('a second start with the same programs compiles nothing', () => {
  const { device, log, store } = browser()
  const first = build(device)
  assert.deepEqual(build(device), first)
  assert.equal(log.now.length, 2)
  assert.equal(store.waited, 2)
})

test('another program, or the same one for another format, is its own pipeline', () => {
  const { device, log } = browser()
  build(device)
  assert.notEqual(build(device, 'other')[0], build(device)[0])
  build(device, 'draw', 'rgba16float')
  assert.equal(log.now.length, 5)
})

test('a gathered start waits for nothing, and its stand-ins become the pipelines where they are used', async () => {
  const { device, draw, compute, log, store, Thing } = browser()
  const [picture, sums] = store.gather(() => build(device))
  assert.equal(log.later.length, 2)
  assert.equal(log.now.length, 0)
  assert.equal(await store.settled(), 2)
  draw.setPipeline(picture)
  compute.setPipeline(sums)
  assert.ok(log.set.every((p) => p instanceof Thing))
  assert.deepEqual(log.set.map((p) => p.d), log.later)
  // The next start is given the pipelines themselves.
  assert.deepEqual(build(device), log.set)
  assert.equal(store.waited, 0)
})

test('sums run before their pipeline is ready come to nothing; a picture is refused', () => {
  const { device, draw, compute, log, store } = browser()
  const [picture, sums] = store.gather(() => build(device))
  compute.setPipeline(sums)
  assert.equal(log.set[0].d.compute.entryPoint, 'nothing')
  assert.throws(() => draw.setPipeline(picture), /before its pipelines/)
})

test('a start that is a promise is gathered to its end, and no further', async () => {
  const { device, log, store } = browser()
  await store.gather(async () => { await null; build(device) })
  assert.equal(log.later.length, 2)
  build(device, 'other')
  assert.equal(log.now.length, 2)
})

test('a pipeline refused ahead is made the ordinary way, where the renderer hears what is wrong', async () => {
  const { device, log, store } = browser({ refuse: true })
  store.gather(() => build(device))
  await store.settled()
  assert.equal(log.now.length, 2)
})

test('a start that throws leaves the store out of gathering', () => {
  const { device, log, store } = browser()
  assert.throws(() => store.gather(() => { throw new Error('stop') }), /stop/)
  build(device)
  assert.equal(log.now.length, 2)
})

test('a pipeline with an automatic layout is made at once', () => {
  const { device, log, store } = browser()
  const module = device.createShaderModule({ code: 'draw' })
  store.gather(() => device.createRenderPipeline({ layout: 'auto', vertex: { module } }))
  assert.equal(log.now.length, 1)
})

test('an object from elsewhere is never taken for a known one', () => {
  const { device, log, Thing } = browser()
  const layout = new Thing({})
  const module = device.createShaderModule({ code: 'draw' })
  device.createComputePipeline({ layout, compute: { module } })
  device.createComputePipeline({ layout, compute: { module } })
  assert.equal(log.now.length, 2)
})

test('the stand-in scene is one the renderer accepts', () => {
  const variants = [{ id: 'pine', kind: 0, height: 16, width: 6, cull: 0, lodScale: 1 }]
  const scene = prepareScene(standInScene(), variants)
  assert.ok(scene.terrain.bytes.length > 0)
  assert.ok(encodeForest(scene).count >= 1)
})
