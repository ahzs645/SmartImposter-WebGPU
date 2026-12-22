// Compiled drawing programs (GPU pipelines), kept by what they are made from.
//
// The renderer makes its pipelines one after another, and a browser compiles each as it is asked for on the GPU
// process's one thread: seconds the first time a device sees them (over ten in Safari), with every upload and every
// other start waiting behind. While `gather` runs they are asked for with `create…PipelineAsync` instead, which holds
// nothing up and which Chrome compiles side by side. The renderer is given a stand-in for each, which becomes the
// pipeline itself where it is used (`setPipeline`), once `settled`. A later start (a new size, another scene) finds
// every one made.

const METHODS = ['createRenderPipeline', 'createComputePipeline']

export class PipelineStore {
  /** What each descriptor made: its pipeline, or a stand-in whose `pipeline` is filled in. */
  #made = new Map()
  #names = new WeakMap()
  #codes = new Map()
  #standIns = new WeakSet()
  #jobs = []
  #gathering = false
  #idle = new WeakMap()
  /** Pipelines compiled while something waited for them. */
  waited = 0

  /** Stands between the renderer and a browser's WebGPU classes (`scope`: a worker's global scope). */
  constructor(scope) {
    const store = this
    const wrap = (proto, name, make) => {
      const original = proto?.[name]
      if (typeof original !== 'function') return
      proto[name] = function (...args) { return make(this, original, ...args) }
    }
    const device = scope.GPUDevice.prototype
    const named = (prefix, content) => (self, original, descriptor) => {
      const object = original.call(self, descriptor)
      const key = content(descriptor)
      if (key !== null) store.#names.set(object, prefix + store.#number(prefix + key))
      return object
    }
    wrap(device, 'createShaderModule', named('shader', (d) => d.code))
    wrap(device, 'createBindGroupLayout', named('group', (d) => store.#key(d)))
    wrap(device, 'createPipelineLayout', named('layout', (d) => store.#key(d)))
    for (const name of METHODS) wrap(device, name, (self, original, d) => store.#pipeline(self, original, name, d))
    for (const pass of ['GPURenderPassEncoder', 'GPURenderBundleEncoder', 'GPUComputePassEncoder']) {
      wrap(scope[pass]?.prototype, 'setPipeline', (self, original, pipeline) =>
        original.call(self, store.#standIns.has(pipeline) ? pipeline.pipeline ?? store.#nothing(pipeline) : pipeline))
    }
  }

  /** A short name for a long text, the same each time. */
  #number(text) {
    if (!this.#codes.has(text)) this.#codes.set(text, this.#codes.size)
    return this.#codes.get(text)
  }

  /** What a descriptor asks for, its objects by their own contents; null when one is not known. */
  #key(descriptor) {
    let known = true
    const text = JSON.stringify(descriptor, (field, value) => {
      if (field === 'label') return undefined
      if (typeof value !== 'object' || value === null) return value
      const name = this.#names.get(value)
      if (name) return name
      if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype) known = false
      return value
    })
    return known ? text : null
  }

  #pipeline(device, original, name, descriptor) {
    const content = this.#key(descriptor)
    // An automatic layout is read back from the pipeline at once: it cannot be a stand-in.
    const key = content && descriptor.layout !== 'auto' ? name + content : null
    const made = key && this.#made.get(key)
    if (made) return this.#standIns.has(made) ? made.pipeline ?? made : made
    if (key && this.#gathering) {
      const standIn = { device, name, pipeline: null }
      this.#standIns.add(standIn)
      this.#made.set(key, standIn)
      this.#jobs.push(device[name + 'Async'](descriptor)
        // Refused: made the ordinary way, which reports what is wrong where the renderer listens.
        .catch(() => original.call(device, descriptor))
        .then((pipeline) => { standIn.pipeline = pipeline }))
      return standIn
    }
    this.waited++
    const pipeline = original.call(device, descriptor)
    if (key) this.#made.set(key, pipeline)
    return pipeline
  }

  /** What work recorded before its pipeline is ready runs instead: nothing. */
  #nothing({ device, name }) {
    if (name !== 'createComputePipeline') throw new Error('A picture was drawn before its pipelines were ready.')
    if (!this.#idle.has(device)) {
      const module = device.createShaderModule({ code: '@compute @workgroup_size(1) fn nothing() {}' })
      this.#idle.set(device, device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'nothing' } }))
    }
    return this.#idle.get(device)
  }

  /**
   * Runs `start` with every pipeline it makes asked for ahead. It must draw nothing; what it computes comes to nothing,
   * so whatever it worked out has to be worked out again once `settled`.
   */
  gather(start) {
    this.#gathering = true
    let result
    try {
      result = start()
    } catch (error) {
      this.#gathering = false
      throw error
    }
    if (typeof result?.then !== 'function') {
      this.#gathering = false
      return result
    }
    return result.finally(() => { this.#gathering = false })
  }

  /** When every pipeline asked for so far is made; how many that was. */
  async settled() {
    const { length } = this.#jobs
    await Promise.all(this.#jobs)
    return length
  }
}

/** The smallest scene that has the renderer make every pipeline a scene may need: flat snow, one tree. */
export function standInScene() {
  const side = 9, spacing = 40, west = -160, count = side * side
  const flat = () => Array(count).fill(0)
  return {
    format: 'pgmaps-forest-scene', version: 1, origin: { lng: 0, lat: 0, elevationMeters: 0 },
    terrain: { west, south: west, columns: side, rows: side, spacing, heights: flat(), canopy: flat(), cover: flat() },
    species: {},
    trees: { fields: ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone'], species: ['pine'], count: 1,
      data: [0, 30, 0, 0, 16, 5, 0.5] },
    treeRadiusMeters: 0, environment: { ground: 'snow' },
  }
}
