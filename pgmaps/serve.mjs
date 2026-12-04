import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { isAbsolute, relative, resolve, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
const root = fileURLToPath(new URL('../dist-pgmaps-worker', import.meta.url))
const content = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' }
const port = Number(process.env.PORT ?? 4177)
createServer(async (req, res) => {
  try {
    const { pathname } = new URL(req.url, 'http://localhost')
    if (pathname === '/favicon.ico') return res.writeHead(204).end()
    const file = resolve(root, '.' + (pathname === '/' ? '/index.html' : pathname))
    const route = relative(root, file)
    if (route.startsWith('..') || isAbsolute(route)) throw new Error('Invalid path.')
    const bytes = await readFile(file)
    res.setHeader('Content-Type', content[extname(file)] ?? 'application/octet-stream')
    res.end(bytes)
  } catch {
    res.statusCode = 404
    res.end('File not found. Run npm run build:pgmaps-worker first.')
  }
}).listen(port, '127.0.0.1', () => console.log('SmartImposter at http://127.0.0.1:' + port))
