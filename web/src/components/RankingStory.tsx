import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { api, fmt, prefersReducedMotion } from '../lib/api'
import { glsl } from '../lib/ui'

const VERT = glsl`
attribute vec2 aA;      // layout A: time x amount
attribute vec2 aB;      // layout B: rank x (fraud strip / legit strip)
attribute float aLab;
attribute float aRank;
uniform float uMix;
uniform float uBudget;  // 0..1 share of rows reviewed (only in stage 3)
uniform float uShowBudget;
uniform vec4 uRegion;
uniform float uDpr;
varying float vLab;
varying float vIn;
void main() {
  vec2 p = mix(aA, aB, uMix);
  vec2 q = vec2(mix(uRegion.x, uRegion.z, p.x), mix(uRegion.y, uRegion.w, p.y));
  vLab = aLab;
  vIn = 1.0 - uShowBudget * step(uBudget, aRank);
  gl_PointSize = (aLab > 0.5 ? 3.2 : 1.6) * uDpr;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(q, aLab * 0.1, 1.0);
}`
const FRAG = glsl`
precision highp float;
varying float vLab;
varying float vIn;
void main() {
  float r = length(gl_PointCoord - 0.5);
  float a = 1.0 - smoothstep(0.36, 0.5, r);
  vec3 c = vLab > 0.5 ? vec3(0.753, 0.149, 0.247) : vec3(0.169, 0.294, 0.659);
  float alpha = vLab > 0.5 ? 0.85 : 0.22;
  alpha *= mix(0.18, 1.0, vIn);
  if (a < 0.02) discard;
  gl_FragColor = vec4(c, a * alpha);
}`

type Stats = { n: number; fraud: number; recall2: number; recall5: number; prec2: number }

export default function RankingStory() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const stepRefs = useRef<(HTMLDivElement | null)[]>([])
  const target = useRef({ mix: 0, budget: 0 })
  const [stage, setStage] = useState(0)
  const [stats, setStats] = useState<Stats | null>(null)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current!
    const r = new THREE.WebGLRenderer({ canvas, antialias: true })
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    r.setClearColor(0xe6ebe4, 1)
    const scene = new THREE.Scene()
    const cam = new THREE.OrthographicCamera(0, 1, 1, 0, -10, 10)
    const uniforms = { uMix: { value: 0 }, uBudget: { value: 0.02 }, uShowBudget: { value: 0 },
      uRegion: { value: new THREE.Vector4() }, uDpr: { value: r.getPixelRatio() } }
    const budgetLine = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0x14211d, transparent: true, opacity: 0 }))
    scene.add(budgetLine)
    let ready = false
    api.bin('val_points.bin').then((buf) => {
      const f = new Float32Array(buf)
      const n = f.length / 4
      const day = new Float32Array(n), amt = new Float32Array(n), p = new Float32Array(n), y = new Float32Array(n)
      for (let i = 0; i < n; i++) { day[i] = f[4 * i]; amt[i] = f[4 * i + 1]; p[i] = f[4 * i + 2]; y[i] = f[4 * i + 3] }
      const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[b] - p[a])
      const rank = new Float32Array(n)
      order.forEach((i, k) => { rank[i] = k / n })
      let d0 = Infinity, d1 = -Infinity
      for (let i = 0; i < n; i++) { d0 = Math.min(d0, day[i]); d1 = Math.max(d1, day[i]) }
      const sortedAmt = Float32Array.from(amt).sort()
      const a0 = sortedAmt[0], a1 = sortedAmt[n - 1]
      const A = new Float32Array(2 * n), B = new Float32Array(2 * n)
      let fraud = 0
      for (let i = 0; i < n; i++) {
        const h = ((i * 2654435761) >>> 0) / 4294967296
        A[2 * i] = (day[i] - d0) / (d1 - d0)
        A[2 * i + 1] = Math.min(1, Math.max(0, (amt[i] - a0) / (a1 - a0)))
        // rank layout: x is rank by score (left = most suspicious); two strips by true label
        B[2 * i] = Math.sqrt(rank[i])               // sqrt stretches the crowded top of the ranking
        B[2 * i + 1] = y[i] > 0.5 ? 0.62 + h * 0.3 : 0.04 + h * 0.46
        fraud += y[i]
      }
      const k2 = Math.round(0.02 * n), k5 = Math.round(0.05 * n)
      let c2 = 0, c5 = 0
      for (let k = 0; k < k5; k++) { if (y[order[k]] > 0.5) { c5++; if (k < k2) c2++ } }
      setStats({ n, fraud, recall2: c2 / fraud, recall5: c5 / fraud, prec2: c2 / k2 })
      const geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3))
      geo.setAttribute('aA', new THREE.BufferAttribute(A, 2))
      geo.setAttribute('aB', new THREE.BufferAttribute(B, 2))
      geo.setAttribute('aLab', new THREE.BufferAttribute(y, 1))
      geo.setAttribute('aRank', new THREE.BufferAttribute(rank, 1))
      const pts = new THREE.Points(geo, new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms, transparent: true, depthTest: false }))
      pts.frustumCulled = false
      scene.add(pts)
      ready = true
    }, (e) => setErr(e.message))

    const resize = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight
      r.setSize(w, h, false); cam.right = w; cam.top = h; cam.updateProjectionMatrix()
      uniforms.uRegion.value.set(24, 30, w - 24, h - 30)
    }
    const ro = new ResizeObserver(resize); ro.observe(canvas); resize()
    let raf = 0, visible = true
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting }); io.observe(canvas)
    const tick = () => {
      raf = requestAnimationFrame(tick)
      if (!visible || !ready) return
      const k = prefersReducedMotion() ? 1 : 0.06
      uniforms.uMix.value += (target.current.mix - uniforms.uMix.value) * k
      uniforms.uShowBudget.value += (target.current.budget - uniforms.uShowBudget.value) * k
      const R = uniforms.uRegion.value
      const bx = R.x + Math.sqrt(0.02) * (R.z - R.x)
      budgetLine.scale.set(1.5, R.w - R.y + 20, 1); budgetLine.position.set(bx, (R.y + R.w) / 2, 1)
      ;(budgetLine.material as THREE.MeshBasicMaterial).opacity = uniforms.uShowBudget.value * 0.9
      r.render(scene, cam)
    }
    tick()
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); r.dispose() }
  }, [])

  useEffect(() => {
    const io = new IntersectionObserver((es) => {
      for (const e of es) if (e.isIntersecting) setStage(Number((e.target as HTMLElement).dataset.stage))
    }, { rootMargin: '-45% 0px -45% 0px' })
    stepRefs.current.forEach((el) => el && io.observe(el))
    return () => io.disconnect()
  }, [])
  useEffect(() => {
    target.current = stage === 0 ? { mix: 0, budget: 0 } : stage === 1 ? { mix: 1, budget: 0 } : { mix: 1, budget: 1 }
  }, [stage])

  const s = stats
  return (
    <div className="story">
      <div className="story-steps">
        <div className="step" data-stage={0} ref={(el) => { stepRefs.current[0] = el }}>
          <p className="big num">{s ? fmt.int(s.n) : '…'}</p>
          <p>validation transactions, plotted by time and amount. The {s ? fmt.int(s.fraud) : '…'} frauds are in carmine.
            At this point the model has done nothing: fraud is scattered everywhere, with no pattern you could act on.</p>
        </div>
        <div className="step" data-stage={1} ref={(el) => { stepRefs.current[1] = el }}>
          <p className="big">Sorted by score</p>
          <p>Now every row is placed by the model's rank, most suspicious on the left, with frauds on the upper strip and
            legitimate rows on the lower one. A useless model would spread the carmine evenly from left to right.
            PR-AUC measures how far it piles up on the left.</p>
        </div>
        <div className="step" data-stage={2} ref={(el) => { stepRefs.current[2] = el }}>
          <p className="big num">{s ? fmt.pct(s.recall2, 0) : '…'}</p>
          <p>of all fraud is caught if analysts review only the top 2% of transactions, the line on the left.
            {s && <> At that budget {fmt.pct(s.prec2, 0)} of alerts are real fraud, and at 5% the catch rises to {fmt.pct(s.recall5, 0)}.
              No ranking could do much better at 2%: fraud is {fmt.pct(s.fraud / s.n, 1)} of these rows, so a perfect model would
              catch at most {fmt.pct(Math.min(1, 0.02 * s.n / s.fraud), 0)}.</>}{' '}
            A bank chooses the budget from analyst capacity, not from accuracy.</p>
          <p className="sidenote">Validation split, which is not sealed, so its labels may be shown. The sealed-test
            numbers follow below and in the batch test above.</p>
        </div>
      </div>
      <div className="story-canvas">
        <div className="gl-frame" style={{ height: '100%' }}>
          <canvas ref={canvasRef} aria-label="Validation transactions, morphing from time order to score rank" />
          <span className="corner" style={{ left: 10, top: 8 }}>
            {stage === 0 ? 'time →   ·   amount ↑' : 'model rank → (most suspicious on the left)'}
          </span>
          {stage > 0 && <span className="corner" style={{ right: 10, top: 8 }}><span style={{ color: 'var(--fraud)' }}>●</span> fraud strip, <span style={{ color: 'var(--legit)' }}>●</span> legitimate strip</span>}
          {err && <span className="corner" style={{ left: 10, bottom: 8 }}>{err}</span>}
        </div>
      </div>
    </div>
  )
}
