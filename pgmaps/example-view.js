const canvas = document.getElementById('view')
const status = document.getElementById('status')
if (!canvas.transferControlToOffscreen) {
  status.textContent = 'This browser cannot run an OffscreenCanvas WebGPU renderer.'
  throw new Error(status.textContent)
}
const worker = new Worker(new URL('./pgmaps-engine.js', import.meta.url), { type: 'module' })
const post = (type, fields = {}, transfer) => worker.postMessage({ type, ...fields }, transfer)
const viewport = () => ({ width: Math.max(1, canvas.clientWidth), height: Math.max(1, canvas.clientHeight), pixelRatio: devicePixelRatio })
const offscreen = canvas.transferControlToOffscreen()
post('pgmaps-worker-init', { canvas: offscreen, viewport: viewport() }, [offscreen])
new ResizeObserver(() => post('pgmaps-worker-viewport', { viewport: viewport() })).observe(canvas)
let scene, camera
const open = (next) => {
  if (next.format !== 'pgmaps-forest-scene' || next.version !== 1 || !next.camera) {
    throw new Error('Choose a PGMaps forest scene exported with Save & export → 3D scene.')
  }
  scene = next
  camera = structuredClone(scene.camera)
  status.textContent = 'Preparing the terrain and trees…'
  post('pgmaps-scene', { scene })
}
worker.onmessage = async ({ data }) => {
  switch (data.type) {
    case 'pgmaps-engine-hello':
      try {
        const response = await fetch('./example-scene.json')
        if (!response.ok) throw new Error('Could not load the example scene.')
        open(await response.json())
      } catch (error) { status.textContent = error.message }
      break
    case 'pgmaps-engine-stats':
      status.textContent = new Intl.NumberFormat().format(data.total) + ' trees · ' + data.gpuMs.toFixed(1) + ' ms GPU'
      break
    case 'pgmaps-engine-error':
      status.textContent = data.message
      break
  }
}
worker.onerror = ({ message }) => { status.textContent = message || 'The rendering worker stopped.' }
document.getElementById('file').addEventListener('change', async ({ target }) => {
  if (!target.files[0]) return
  try { open(JSON.parse(await target.files[0].text())) }
  catch (error) { status.textContent = error.message }
})
const sendCamera = () => post('pgmaps-camera', camera)
const keys = new Set()
addEventListener('keydown', (event) => {
  if (!camera || event.target instanceof HTMLInputElement || event.ctrlKey || event.metaKey || event.altKey) return
  keys.add(event.code)
  if (event.key === '1' || event.key === '2') {
    camera = structuredClone(scene.camera)
    if (event.key === '2') {
      camera.position[2] += 340
      camera.pitchDegrees -= 32
    }
    sendCamera()
  }
})
addEventListener('keyup', (event) => keys.delete(event.code))
addEventListener('blur', () => keys.clear())
canvas.addEventListener('pointerdown', (event) => canvas.setPointerCapture(event.pointerId))
canvas.addEventListener('pointermove', (event) => {
  if (!camera || !(event.buttons & 1)) return
  camera.bearingDegrees = (camera.bearingDegrees + event.movementX * 0.17 + 360) % 360
  camera.pitchDegrees = Math.max(-85, Math.min(85, camera.pitchDegrees - event.movementY * 0.17))
  sendCamera()
})
let previous = performance.now()
function fly(now) {
  const elapsed = Math.min((now - previous) / 1000, 0.07)
  previous = now
  if (camera && keys.size) {
    const bearing = camera.bearingDegrees * Math.PI / 180, pitch = camera.pitchDegrees * Math.PI / 180
    const forward = Number(keys.has('KeyW')) - Number(keys.has('KeyS'))
    const right = Number(keys.has('KeyD')) - Number(keys.has('KeyA'))
    const up = Number(keys.has('KeyE')) - Number(keys.has('KeyQ'))
    if (forward || right || up) {
      const step = (keys.has('ShiftLeft') ? 180 : 35) * elapsed
      camera.position[0] += (forward * Math.sin(bearing) * Math.cos(pitch) + right * Math.cos(bearing)) * step
      camera.position[1] += (forward * Math.cos(bearing) * Math.cos(pitch) - right * Math.sin(bearing)) * step
      camera.position[2] += (forward * Math.sin(pitch) + up) * step
      sendCamera()
    }
  }
  requestAnimationFrame(fly)
}
requestAnimationFrame(fly)
