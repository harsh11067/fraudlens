import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { api, fmt, prefersReducedMotion } from '../lib/api'
import { glsl } from '../lib/ui'

export type PointState = 'drawn' | 'fraud' | 'legit'

const BG_VERT = glsl`
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`

// Two crossing families of sinusoidal lines = the moiré "engine turning" of security paper.
const BG_FRAG = glsl`
precision highp float;
varying vec2 vUv;
uniform vec2 uRes;
uniform vec2 uMouse;
uniform float uLens;
float line(float v, float w) {
  float d = abs(fract(v) - 0.5);
  float e = 0.5 - d;
  return 1.0 - smoothstep(0.0, max(fwidth(v) * w, 1e-4), e);
}
void main() {
  vec2 p = gl_FragCoord.xy / uRes.y;
  float a = 0.0;
  float v1 = p.y * 34.0 + 0.9 * sin(p.x * 7.0 + p.y * 2.6) + 0.32 * sin(p.x * 21.0);
  float v2 = p.y * 34.0 - 0.9 * sin(p.x * 7.0 - p.y * 2.6 + 1.3) - 0.32 * sin(p.x * 17.0 + 2.0);
  a = max(line(v1, 1.1), line(v2, 1.1));
  // stronger on the right, fading under the headline
  float mask = smoothstep(0.15, 0.85, vUv.x) * 0.9 + 0.1;
  // the lens shows the paper fibres more strongly
  float lensD = length(gl_FragCoord.xy - uMouse);
  float inLens = 1.0 - smoothstep(uLens - 1.5, uLens + 1.5, lensD);
  vec3 paper = vec3(0.902, 0.922, 0.894);
  vec3 sage = vec3(0.545, 0.639, 0.592);
  vec3 col = mix(paper, sage, a * (0.16 * mask + 0.22 * inLens));
  // lens rim: a thin engraved ring
  float rim = 1.0 - smoothstep(0.0, 1.2, abs(lensD - uLens));
  col = mix(col, vec3(0.078, 0.129, 0.114), rim * 0.55 * step(1.0, uLens));
  gl_FragColor = vec4(col, 1.0);
}`

const PT_VERT = glsl`
attribute float aT;
attribute float aState;
uniform vec4 uRegion;
uniform vec2 uMouse;
uniform float uLens;
uniform float uProgress;
uniform float uDpr;
uniform float uTime;
varying float vState;
varying float vAlpha;
varying float vInLens;
void main() {
  vec2 p = vec2(mix(uRegion.x, uRegion.z, position.x), mix(uRegion.y, uRegion.w, position.y));
  vec2 d = p - uMouse;
  float r = length(d);
  float inLens = 0.0;
  if (uLens > 1.0 && r < uLens) {           // fisheye magnifier
    float k = pow(r / uLens, 0.55);
    p = uMouse + normalize(d + 1e-5) * k * uLens;
    inLens = 1.0;
  }
  vInLens = inLens;
  vState = aState;
  vAlpha = smoothstep(aT - 0.05, aT, uProgress);
  float size = 1.7 + inLens * 1.6;
  if (aState > 0.5) size = 9.0;
  if (aState > 0.5 && aState < 1.5) size = 22.0 + 4.0 * sin(uTime * 3.0);
  gl_PointSize = size * uDpr;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 0.0, 1.0);
}`

const PT_FRAG = glsl`
precision highp float;
varying float vState;
varying float vAlpha;
varying float vInLens;
void main() {
  vec2 c = gl_PointCoord - 0.5;
  float r = length(c);
  vec3 ink = vec3(0.078, 0.129, 0.114);
  vec3 fraud = vec3(0.753, 0.149, 0.247);
  vec3 legit = vec3(0.169, 0.294, 0.659);
  vec3 uv = vec3(0.416, 0.173, 0.961);
  float a;
  vec3 col;
  if (vState < 0.5) {                        // sealed
    a = (1.0 - smoothstep(0.38, 0.5, r)) * (0.34 + 0.4 * vInLens);
    col = ink;
  } else if (vState < 1.5) {                 // drawn, awaiting reveal: UV ring
    a = 1.0 - smoothstep(0.03, 0.06, abs(r - 0.4));
    a = max(a, 1.0 - smoothstep(0.08, 0.12, r));
    col = uv;
  } else if (vState < 2.5) {                 // revealed fraud: filled carmine + surface ring
    a = 1.0 - smoothstep(0.42, 0.5, r);
    col = r > 0.33 ? vec3(0.902, 0.922, 0.894) : fraud;
  } else {                                   // revealed legit: hollow ultramarine
    a = 1.0 - smoothstep(0.05, 0.09, abs(r - 0.34));
    col = legit;
  }
  if (a < 0.01) discard;
  gl_FragColor = vec4(col, a * vAlpha);
}`

const STATE_CODE: Record<PointState, number> = { drawn: 1, fraud: 2, legit: 3 }

export default function VaultField({ states }: { states: Map<number, PointState> }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const apiRef = useRef<{ setState: (tid: number, s: number) => void } | null>(null)
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null)
  const [count, setCount] = useState<number | null>(null)
  const [region, setRegion] = useState<{ x0: number; x1: number; y0: number; y1: number } | null>(null)
  const [span, setSpan] = useState<{ d0: number; d1: number; a0: number; a1: number } | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current!
    let disposed = false
    let raf = 0
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    const scene = new THREE.Scene()
    const cam = new THREE.OrthographicCamera(0, 1, 1, 0, -1, 1)
    const mouse = new THREE.Vector2(-9999, -9999)
    const uniforms = {
      uRes: { value: new THREE.Vector2(1, 1) },
      uMouse: { value: mouse },
      uLens: { value: 0 },
      uRegion: { value: new THREE.Vector4(0, 0, 1, 1) },
      uProgress: { value: prefersReducedMotion() ? 1.2 : 0 },
      uDpr: { value: renderer.getPixelRatio() },
      uTime: { value: 0 },
    }
    const bg = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({ vertexShader: BG_VERT, fragmentShader: BG_FRAG, uniforms, depthTest: false }),
    )
    bg.frustumCulled = false
    bg.renderOrder = -1
    scene.add(bg)

    let geo: THREE.BufferGeometry | null = null
    let xs: Float32Array, ys: Float32Array, tids: Uint32Array, days: Float32Array, amts: Float32Array
    const index = new Map<number, number>()
    let grid: Map<string, number[]> = new Map()
    const CELL = 0.02

    const layout = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight
      renderer.setSize(w, h, false)
      cam.right = w; cam.top = h; cam.updateProjectionMatrix()
      const dpr = renderer.getPixelRatio()
      uniforms.uRes.value.set(w * dpr, h * dpr)
      const narrow = w < 820
      // region in CSS px; the dots occupy the right of the hero, under the copy on narrow screens
      uniforms.uRegion.value.set(narrow ? w * 0.05 : Math.max(w * 0.5, 690), h * (narrow ? 0.06 : 0.12), w * (narrow ? 0.95 : 0.975), h * (narrow ? 0.94 : 0.84))
      setRegion({ x0: uniforms.uRegion.value.x, x1: uniforms.uRegion.value.z, y0: h - uniforms.uRegion.value.w, y1: h - uniforms.uRegion.value.y })
    }

    api.bin('test_points.bin').then((buf) => {
      if (disposed) return
      const n = new Uint32Array(buf, 0, 1)[0]
      days = new Float32Array(buf, 4, n)
      amts = new Float32Array(buf, 4 + 4 * n, n)
      tids = new Uint32Array(buf, 4 + 8 * n, n)
      setCount(n)
      let d0 = Infinity, d1 = -Infinity
      for (let i = 0; i < n; i++) { d0 = Math.min(d0, days[i]); d1 = Math.max(d1, days[i]) }
      const sorted = Float32Array.from(amts).sort()
      const a0 = sorted[0], a1 = sorted[n - 1]
      setSpan({ d0, d1, a0, a1 })
      xs = new Float32Array(n); ys = new Float32Array(n)
      const pos = new Float32Array(n * 3), aT = new Float32Array(n), aState = new Float32Array(n)
      for (let i = 0; i < n; i++) {
        xs[i] = (days[i] - d0) / (d1 - d0)
        const jitter = (((tids[i] * 2654435761) >>> 0) / 4294967296 - 0.5) * 0.012
        ys[i] = Math.min(1, Math.max(0, (amts[i] - a0) / (a1 - a0) + jitter))
        pos[3 * i] = xs[i]; pos[3 * i + 1] = ys[i]
        aT[i] = xs[i]
        index.set(tids[i], i)
        const key = `${Math.floor(xs[i] / CELL)},${Math.floor(ys[i] / CELL)}`
        const cell = grid.get(key)
        if (cell) cell.push(i); else grid.set(key, [i])
      }
      geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
      geo.setAttribute('aT', new THREE.BufferAttribute(aT, 1))
      geo.setAttribute('aState', new THREE.BufferAttribute(aState, 1))
      const pts = new THREE.Points(geo, new THREE.ShaderMaterial({
        vertexShader: PT_VERT, fragmentShader: PT_FRAG, uniforms, transparent: true, depthTest: false,
      }))
      pts.frustumCulled = false
      scene.add(pts)
      apiRef.current = {
        setState: (tid, s) => {
          const i = index.get(tid)
          if (i == null || !geo) return
          const attr = geo.getAttribute('aState') as THREE.BufferAttribute
          attr.setX(i, s)
          attr.needsUpdate = true
        },
      }
      window.dispatchEvent(new Event('vault-ready'))
    })

    const onMove = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect()
      const x = e.clientX - r.left, y = r.height - (e.clientY - r.top)
      const dpr = renderer.getPixelRatio()
      mouse.set(x, y)
      ;(uniforms.uMouse.value as THREE.Vector2).set(x, y)
      // background shader works in device pixels; points in CSS px -> keep both in sync
      bgMouse.set(x * dpr, y * dpr)
      uniforms.uLens.value = 72
      if (!xs) return
      const R = uniforms.uRegion.value
      const nx = (x - R.x) / (R.z - R.x), ny = (y - R.y) / (R.w - R.y)
      let best = -1, bd = (0.006) ** 2
      const cx = Math.floor(nx / CELL), cy = Math.floor(ny / CELL)
      for (let gx = cx - 1; gx <= cx + 1; gx++) for (let gy = cy - 1; gy <= cy + 1; gy++) {
        for (const i of grid.get(`${gx},${gy}`) ?? []) {
          const dd = (xs[i] - nx) ** 2 + ((ys[i] - ny) * 0.6) ** 2
          if (dd < bd) { bd = dd; best = i }
        }
      }
      if (best >= 0) {
        setHover({ x: e.clientX - r.left, y: e.clientY - r.top,
          text: `#${tids[best]} · ${fmt.money(10 ** amts[best])} · day ${days[best].toFixed(1)}` })
      } else setHover(null)
    }
    const bgMouse = new THREE.Vector2(-9999, -9999)
    // background reads device-pixel mouse; give it its own uniform object
    ;(bg.material as THREE.ShaderMaterial).uniforms = { ...uniforms, uMouse: { value: bgMouse },
      uLens: { get value() { return uniforms.uLens.value * renderer.getPixelRatio() } } as any }
    const onLeave = () => { uniforms.uLens.value = 0; mouse.set(-9999, -9999); bgMouse.set(-9999, -9999); setHover(null) }
    canvas.addEventListener('pointermove', onMove)
    canvas.addEventListener('pointerleave', onLeave)

    const ro = new ResizeObserver(layout)
    ro.observe(canvas)
    layout()
    let visible = true
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting })
    io.observe(canvas)
    const t0 = performance.now()
    let printStart = 0
    const tick = (t: number) => {
      raf = requestAnimationFrame(tick)
      if (!visible) return
      uniforms.uTime.value = (t - t0) / 1000
      if (geo && uniforms.uProgress.value < 1.2) {
        if (!printStart) printStart = t
        uniforms.uProgress.value = Math.min(1.2, (t - printStart) / 2400)
      }
      renderer.render(scene, cam)
    }
    raf = requestAnimationFrame(tick)
    return () => {
      disposed = true
      cancelAnimationFrame(raf); ro.disconnect(); io.disconnect()
      canvas.removeEventListener('pointermove', onMove); canvas.removeEventListener('pointerleave', onLeave)
      renderer.dispose(); geo?.dispose()
    }
  }, [])

  // push state changes (drawn / revealed) into the GPU attribute
  useEffect(() => {
    const apply = () => states.forEach((s, tid) => apiRef.current?.setState(tid, STATE_CODE[s]))
    apply()
    window.addEventListener('vault-ready', apply)
    return () => window.removeEventListener('vault-ready', apply)
  }, [states])

  return (
    <>
      <canvas ref={canvasRef} className="vault" aria-label={`Scatter of ${count ?? ''} sealed test transactions by time and amount. Labels are hidden.`} />
      {hover && <div className="hero-hover" style={{ left: hover.x, top: hover.y }}>{hover.text}</div>}
      {region && span && (
        <div className="vault-axes" aria-hidden="true" style={{ left: region.x0, width: region.x1 - region.x0, top: region.y0, height: region.y1 - region.y0 }}>
          <span className="tick tl">{fmt.money(10 ** span.a1).replace(/\.\d+$/, '')}</span>
          <span className="tick bl">{fmt.money(10 ** span.a0).replace(/\.\d+$/, '')}</span>
          <span className="axis-y">amount, log scale</span>
          <span className="tick br">day {Math.round(span.d1)}</span>
          <span className="tick bm">sealed test period, in time order</span>
          <span className="tick bl2">day {Math.round(span.d0)}</span>
        </div>
      )}
    </>
  )
}
