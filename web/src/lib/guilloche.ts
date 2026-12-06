// Guilloché: the interlaced engine-turned line patterns printed on banknotes and cheques
// to make them hard to forge. Here they are generated, never decorative-only: the seal's
// pattern is seeded by the commitment hash, so every commitment prints a different rosette.

export function rosettePaths(seed: string, size = 100, curves = 14): string[] {
  let h = 0
  for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0
  const rnd = () => ((h = (h * 1664525 + 1013904223) >>> 0) / 4294967296)
  const R = 5 + Math.floor(rnd() * 4)           // fixed circle
  const r = 2 + Math.floor(rnd() * 3)           // rolling circle
  const d = 0.6 + rnd() * 1.6
  const c = size / 2
  const scale = (size * 0.46) / (R - r + d)
  const out: string[] = []
  for (let k = 0; k < curves; k++) {
    const phase = (k / curves) * Math.PI * 2 / R
    const amp = 1 - k * 0.018
    let p = ''
    const steps = 720
    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * Math.PI * 2 * r
      const x = (R - r) * Math.cos(t + phase) + d * Math.cos(((R - r) / r) * t + phase)
      const y = (R - r) * Math.sin(t + phase) - d * Math.sin(((R - r) / r) * t + phase)
      p += `${i ? 'L' : 'M'}${(c + x * scale * amp).toFixed(2)} ${(c + y * scale * amp).toFixed(2)}`
    }
    out.push(p)
  }
  return out
}

export function wavePaths(width: number, height: number, lines = 9, seed = 1): string[] {
  const out: string[] = []
  for (let k = 0; k < lines; k++) {
    let p = ''
    const ph = k * 0.55 + seed
    for (let x = 0; x <= width; x += 4) {
      const t = x / width
      const y = height / 2 + Math.sin(t * Math.PI * 10 + ph) * height * 0.32 * Math.sin(t * Math.PI * 2 + k * 0.3)
        + Math.sin(t * Math.PI * 23 + ph * 2) * height * 0.06
      p += `${x ? 'L' : 'M'}${x} ${y.toFixed(2)}`
    }
    out.push(p)
  }
  return out
}
