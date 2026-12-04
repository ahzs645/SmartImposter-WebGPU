// A small original scene for checking the renderer without a PGMaps checkout or Fab assets.
export function exampleModels() {
  const positions = [], normals = [], bark = [], indices = []
  const triangle = (p, q, r, woody) => {
    const a = q.map((x, i) => x - p[i]), b = r.map((x, i) => x - p[i])
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    const length = Math.hypot(...n)
    for (const point of [p, q, r]) {
      indices.push(bark.length)
      bark.push(woody)
      positions.push(...point)
      normals.push(...n.map((v) => v / length))
    }
  }
  const cone = (x, north, height, radius, top, woody, turn = 0) => {
    const point = (i) => {
      const angle = (i * Math.PI / 4) + turn
      return [x + Math.cos(angle) * radius, north + Math.sin(angle) * radius, height]
    }
    for (let i = 0; i < 8; i++) triangle(point(i), point(i + 1), [x, north, top], woody)
  }
  cone(0, 0, 0, 0.035, 0.96, 1)
  for (let i = 0; i < 13; i++) {
    const height = 0.18 + i * 0.058
    const radius = 0.48 * (1 - height ** 1.45)
    for (let k = 0; k < 7; k++) {
      const theta = i * 2.399963 + k * Math.PI * 2 / 7
      cone(Math.cos(theta) * radius * 0.65, Math.sin(theta) * radius * 0.65, height, radius * 0.35, height + 0.16, 0, theta)
    }
  }
  cone(0, 0, 0.9, 0.09, 1, 0)
  return [{
    id: 'spruce', positions, normals, bark, indices,
    palette: { foliage: [0.26, 0.37, 0.19], bark: [0.34, 0.28, 0.23] },
  }]
}

export function exampleScene() {
  const side = 301, spacing = 12, half = (side - 1) * spacing / 2
  const heights = [], canopy = [], cover = [], cells = []
  const low = 255
  const height = (x, y) => low + 145 * Math.sin((x - 50) / 920) ** 2 + 148 * Math.cos((y - 440) / 800) ** 2
    - 258 * Math.exp(-(((x + 400) / 700) ** 2 + ((y - 350) / 1150) ** 2))
  const water = [[-1100, -650], [-710, -990], [-215, -880], [80, -400], [200, 480], [-80, 1020],
    [-505, 1410], [-890, 1150], [-1110, 400], [-1100, -650]]
  const road = [[322, -1800], [331, -460], [339, -100], [322, 1800], [307, 1800], [324, -100],
    [316, -460], [308, -1800], [322, -1800]]
  const opening = [[510, 420], [775, 468], [1040, 820], [905, 1126], [600, 951], [510, 420]]
  const isWater = (x, y) => ((x + 460) / 525) ** 2 + ((y - 265) / 1140) ** 2 < 1
  const cut = (x, y) => x >= 610 && x <= 900 && y >= 495 && y <= 965
  for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) {
    const x = i * spacing - half, y = j * spacing - half
    heights.push(height(x, y))
    const land = !isWater(x, y), clear = cut(x, y) || Math.abs(x - 320) < 13
    canopy.push(land && !clear ? 0.53 : 0)
    cover.push(!land ? 5 : clear ? 6 : 0)
    cells.push(land && !clear ? 0 : -1)
  }
  const fields = ['x', 'y', 'z', 'species', 'height', 'crownWidth', 'tone']
  const data = []
  for (let y = -380; y < 230; y += 11) for (let x = 175; x <= 584; x += 11) {
    if (isWater(x, y) || Math.abs(x - 321) < 14) continue
    const jitter = Math.sin(x * 3.114 + y) * 3
    data.push(x + jitter, y - jitter, height(x, y), 0, 17 + jitter * 1.67, 6 - jitter * 0.47, 0.5)
  }
  return {
    format: 'pgmaps-forest-scene', version: 1,
    origin: { lng: -122.7, lat: 53.9, elevationMeters: low },
    terrain: { west: -half, south: -half, columns: side, rows: side, spacing, heights, canopy, cover,
      stand: { cells, records: [{ heightMeters: 18, source: 'regional', species: [{ species: 'spruce', share: 1 }] }] } },
    species: { spruce: { label: 'Spruce', crownRatio: 0.34 } },
    trees: { fields, species: ['spruce'], count: data.length / fields.length, data },
    treeRadiusMeters: 0,
    openings: [{ rings: [opening], ageYears: 4 }],
    roadScars: [{ kind: 'cut', ring: road }],
    water: [{ elevationMeters: 105, rings: [water] }],
    camera: { position: [319, -140, height(319, -140) + 4], bearingDegrees: 10, pitchDegrees: 0, verticalFovDegrees: 56 },
  }
}
