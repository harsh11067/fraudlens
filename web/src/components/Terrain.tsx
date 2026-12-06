import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { api, fmt, prefersReducedMotion, type Json, subjectBody, type Subject } from '../lib/api'
import { glsl, useAsync } from '../lib/ui'

const NX = 120, NZ = 72                 // display resolution (bilinear upsample of the 40 × 24 model grid)
const SX = 2.6, SZ = 1.7, SY = 0.95     // world size

const VERT = glsl`
attribute float aP;
varying float vP;
varying vec3 vN;
varying vec3 vW;
varying vec2 vUv;
void main() {
  vP = aP; vUv = uv;
  vN = normalize(normalMatrix * normal);
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`

// Engraving: iso-probability contours + hatching whose density follows the shading.
const FRAG = glsl`
precision highp float;
varying float vP;
varying vec3 vN;
varying vec3 vW;
varying vec2 vUv;
uniform float uT;
uniform vec3 uLight;
float iso(float v, float w) { float d = abs(fract(v) - 0.5); return 1.0 - smoothstep(0.0, max(fwidth(v) * w, 1e-4), 0.5 - d); }
void main() {
  vec3 paper = vec3(0.925, 0.941, 0.918);
  vec3 ink = vec3(0.078, 0.129, 0.114);
  vec3 carmine = vec3(0.753, 0.149, 0.247);
  vec3 sage = vec3(0.545, 0.639, 0.592);
  vec3 n = normalize(cross(dFdx(vW), dFdy(vW)));
  float lit = clamp(dot(n, normalize(uLight)) * 0.5 + 0.5, 0.0, 1.0);
  vec3 c = paper;
  if (vP > uT) c = mix(c, carmine, 0.10);                       // above the decision threshold
  float hatchV = (vW.x * 0.8 + vW.z * 1.4) * 90.0;              // engraved hatch lines
  float hatch = iso(hatchV, 1.0 + (1.0 - lit) * 3.5) * smoothstep(0.55, 0.15, lit);
  c = mix(c, ink, hatch * 0.55);
  float grid = max(iso(vUv.x * 4.0, 0.9), iso(vUv.y * 4.0, 0.9)); // amount decades / 6-hour marks
  c = mix(c, sage, grid * 0.35);
  float contour = iso(vP * 20.0, 1.1);                          // every 0.05 of probability
  c = mix(c, ink, contour * 0.7);
  float th = 1.0 - smoothstep(0.0, max(fwidth(vP) * 2.2, 1e-4), abs(vP - uT));
  c = mix(c, carmine, th);
  gl_FragColor = vec4(c, 1.0);
}`

function upsample(g: number[][], nx: number, nz: number): Float32Array {
  const A = g.length, H = g[0].length
  const out = new Float32Array(nx * nz)
  for (let i = 0; i < nx; i++) for (let j = 0; j < nz; j++) {
    const fa = (i / (nx - 1)) * (A - 1), fh = (j / (nz - 1)) * (H - 1)
    const a0 = Math.floor(fa), h0 = Math.floor(fh), a1 = Math.min(a0 + 1, A - 1), h1 = Math.min(h0 + 1, H - 1)
    const ta = fa - a0, th = fh - h0
    out[j * nx + i] = (g[a0][h0] * (1 - ta) + g[a1][h0] * ta) * (1 - th) + (g[a0][h1] * (1 - ta) + g[a1][h1] * ta) * th
  }
  return out
}

type Surface = { amounts: number[]; hours: number[]; prob: number[][]; threshold: number; origin: Json }

function TerrainGL({ surface }: { surface: Surface | null }) {
  const host = useRef<HTMLDivElement | null>(null)
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const labels = useRef<HTMLDivElement | null>(null)
  const st = useRef<any>(null)

  useEffect(() => {
    const cv = canvas.current!
    const r = new THREE.WebGLRenderer({ canvas: cv, antialias: true })
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    r.setClearColor(0xe6ebe4, 1)
    const scene = new THREE.Scene()
    const cam = new THREE.PerspectiveCamera(32, 1, 0.1, 50)
    cam.position.set(2.75, 2.45, 3.55)
    const ctl = new OrbitControls(cam, cv)
    ctl.enableDamping = true; ctl.target.set(0, 0.25, 0); ctl.minPolarAngle = 0.25; ctl.maxPolarAngle = 1.45
    ctl.minDistance = 2.2; ctl.maxDistance = 7; ctl.enablePan = false
    const geo = new THREE.PlaneGeometry(SX, SZ, NX - 1, NZ - 1)
    geo.rotateX(-Math.PI / 2)
    const aP = new Float32Array(NX * NZ)
    geo.setAttribute('aP', new THREE.BufferAttribute(aP, 1))
    const mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      uniforms: { uT: { value: 0.5 }, uLight: { value: new THREE.Vector3(-0.6, 1.0, 0.45) } } })
    const mesh = new THREE.Mesh(geo, mat)
    scene.add(mesh)
    // base frame (the plate the engraving sits on)
    const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SX, 0.001, SZ)),
      new THREE.LineBasicMaterial({ color: 0x5f716a }))
    scene.add(frame)
    const pinMat = new THREE.LineBasicMaterial({ color: 0x2b4ba8, depthTest: false, transparent: true })
    const pin = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 1, 0)]), pinMat)
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.028, 20, 12), new THREE.MeshBasicMaterial({ color: 0x2b4ba8, depthTest: false, transparent: true }))
    pin.renderOrder = 10; head.renderOrder = 11          // the real transaction stays visible through the surface
    scene.add(pin, head)

    const state: { from: Float32Array; to: Float32Array; t: number; pinX: number; pinZ: number; pinI: number } = { from: new Float32Array(NX * NZ), to: new Float32Array(NX * NZ), t: 1, pinX: 0, pinZ: 0, pinI: 0 }
    const toWorld = (i: number, j: number) => new THREE.Vector3((i / (NX - 1) - 0.5) * SX, 0, (j / (NZ - 1) - 0.5) * SZ)
    const anchors: { el: HTMLDivElement; p: THREE.Vector3 }[] = []
    const addLabel = (text: string, p: THREE.Vector3, cls = '') => {
      const el = document.createElement('div')
      el.className = `corner ${cls}`
      el.textContent = text
      el.style.transform = 'translate(-50%, -50%)'
      labels.current!.appendChild(el)
      anchors.push({ el, p })
    }

    const apply = () => {
      const pos = geo.getAttribute('position') as THREE.BufferAttribute
      const e = state.t >= 1 ? 1 : 1 - Math.pow(1 - state.t, 3)
      for (let k = 0; k < NX * NZ; k++) {
        const v = state.from[k] + (state.to[k] - state.from[k]) * e
        aP[k] = v
        pos.setY(k, v * SY)
      }
      pos.needsUpdate = true
      ;(geo.getAttribute('aP') as THREE.BufferAttribute).needsUpdate = true
      geo.computeVertexNormals()
      const y = aP[state.pinI] * SY
      head.position.set(state.pinX, y, state.pinZ)
      pin.geometry.setFromPoints([new THREE.Vector3(state.pinX, 0, state.pinZ), new THREE.Vector3(state.pinX, y, state.pinZ)])
    }

    st.current = {
      set(s: Surface) {
        const next = upsample(s.prob, NX, NZ)
        state.from = Float32Array.from(aP); state.to = next; state.t = prefersReducedMotion() ? 1 : 0
        mat.uniforms.uT.value = s.threshold
        const la0 = Math.log10(s.amounts[0]), la1 = Math.log10(s.amounts[s.amounts.length - 1])
        const fa = (Math.log10(Math.max(s.origin.TransactionAmt, s.amounts[0])) - la0) / (la1 - la0)
        const fh = s.origin.hour / 23
        const i = Math.round(Math.min(1, Math.max(0, fa)) * (NX - 1)), j = Math.round(fh * (NZ - 1))
        const w = toWorld(i, j); state.pinX = w.x; state.pinZ = w.z; state.pinI = j * NX + i
        if (!anchors.length) {
          for (const a of [1, 10, 100, 1000]) {
            const fx = (Math.log10(a) - la0) / (la1 - la0)
            addLabel(fmt.money(a).replace('.00', ''), new THREE.Vector3((fx - 0.5) * SX, 0, SZ / 2 + 0.13))
          }
          for (const h of [0, 6, 12, 18, 23]) addLabel(`${String(h).padStart(2, '0')}:00`, new THREE.Vector3(SX / 2 + 0.2, 0, (h / 23 - 0.5) * SZ))
          for (const p of [0.5, 1]) addLabel(`${p * 100}%`, new THREE.Vector3(-SX / 2 - 0.1, p * SY, -SZ / 2))
          addLabel('amount →', new THREE.Vector3(0, 0, SZ / 2 + 0.3))
          addLabel('hour of day →', new THREE.Vector3(SX / 2 + 0.25, 0, SZ / 2 + 0.12))
        }
      },
    }
    const resize = () => {
      const w = host.current!.clientWidth, h = host.current!.clientHeight
      r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize); ro.observe(host.current!)
    let raf = 0, visible = true
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting }); io.observe(cv)
    const v = new THREE.Vector3()
    let last = performance.now()
    const tick = (now = performance.now()) => {
      raf = requestAnimationFrame(tick)
      const dt = Math.min(0.1, (now - last) / 1000); last = now
      if (!visible) return
      if (state.t < 1) { state.t = Math.min(1, state.t + dt / 0.7); apply() }
      ctl.update()
      r.render(scene, cam)
      const w = cv.clientWidth, h = cv.clientHeight
      for (const a of anchors) {
        v.copy(a.p).project(cam)
        a.el.style.left = `${(v.x * 0.5 + 0.5) * w}px`; a.el.style.top = `${(-v.y * 0.5 + 0.5) * h}px`
      }
    }
    tick()
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); ctl.dispose(); r.dispose(); geo.dispose() }
  }, [])

  useEffect(() => { if (surface) st.current?.set(surface) }, [surface])

  return (
    <div ref={host} className="gl-frame" style={{ height: 'min(68vh, 560px)' }}>
      <canvas ref={canvas} aria-label="3D surface of fraud probability over amount and hour of day" />
      <div ref={labels} className="overlay" />
    </div>
  )
}

const EDIT_FIELDS: [string, string][] = [['ProductCD', 'Product'], ['P_emaildomain', 'Purchaser email'], ['DeviceType', 'Device'], ['card6', 'Card type']]

export default function Terrain({ subject }: { subject: Subject | null }) {
  const opts = useAsync(() => api.options(), [])
  const [edits, setEdits] = useState<Json>({})
  const [surface, setSurface] = useState<Surface | null>(null)
  const [cf, setCf] = useState<Json | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => { setEdits({}); setCf(null) }, [subject])
  useEffect(() => {
    if (!subject) return
    setBusy(true); setErr(null)
    api.surface({ ...subjectBody(subject), edits }).then((s) => setSurface(s as Surface), (e) => setErr(e.message))
      .finally(() => setBusy(false))
  }, [subject, edits])

  const o = surface?.origin
  const atOrigin = (() => {
    if (!surface || !o) return null
    const ai = surface.amounts.reduce((b, a, i) => (Math.abs(Math.log(a / o.TransactionAmt)) < Math.abs(Math.log(surface.amounts[b] / o.TransactionAmt)) ? i : b), 0)
    return surface.prob[ai][o.hour]
  })()
  const share = surface ? surface.prob.flat().filter((p) => p >= surface.threshold).length / surface.prob.flat().length : 0

  async function findFlip() {
    if (!subject) return
    setBusy(true)
    try { setCf(await api.counterfactual(subjectBody(subject))) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }

  return (
    <section className="exhibit" id="terrain" aria-labelledby="terrain-title">
      <div className="exhibit-head">
        <h2 id="terrain-title">{subject?.fields ? 'The risk terrain around the transaction you wrote' : 'The risk terrain around one real transaction'}</h2>
        <p>Keep everything about the transaction fixed except its amount and its hour, and ask the model for a score
          at every combination. The carmine contour is the pre-registered decision threshold. Drag to turn the plate.</p>
      </div>
      <div className="grid g-main-side">
        <div className="block">
          <TerrainGL surface={surface} />
          <div className="row" style={{ marginTop: '0.7rem', justifyContent: 'space-between' }}>
            <span className="hypo">Hypothetical: edited transactions have no true label. This shows how the model behaves, not whether it is right.</span>
            {busy && <span className="faint">Scoring {40 * 24} variants…</span>}
          </div>
        </div>
        <aside className="block" style={{ display: 'grid', gap: '1.3rem', alignContent: 'start' }}>
          {o && (
            <div>
              <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>{subject?.fields ? 'Your transaction (blue pin)' : 'Real transaction (blue pin)'}</div>
              <div className="num" style={{ fontSize: 'var(--t-l)' }}>
                {subject?.fields ? <span className="mono" style={{ color: 'var(--uv)' }}>Written by you</span>
                  : <span className="mono" style={{ color: 'var(--fraud)' }}>№ {o.TransactionID}</span>} · {fmt.money(o.TransactionAmt)} at {String(o.hour).padStart(2, '0')}:00
              </div>
              <div className="muted num" style={{ fontSize: 'var(--t-s)' }}>
                Score at the pin {fmt.pct(atOrigin, 1)} · {fmt.pct(share, 0)} of this plane lies above the threshold ({fmt.pct(surface!.threshold, 1)})
              </div>
            </div>
          )}
          {EDIT_FIELDS.map(([k, label]) => (
            <div key={k}>
              <div className="faint" style={{ fontSize: 'var(--t-xs)', marginBottom: '0.3rem' }}>{label}</div>
              <div className="chips">
                <button className="chip" aria-pressed={!(k in edits)} onClick={() => { const e = { ...edits }; delete e[k]; setEdits(e) }}>as recorded</button>
                {((opts.data as Json)?.[k] ?? []).slice(0, k === 'P_emaildomain' ? 7 : 5).map((v: string) => (
                  <button key={v} className="chip" aria-pressed={edits[k] === v} onClick={() => setEdits({ ...edits, [k]: v })}>{v}</button>
                ))}
              </div>
            </div>
          ))}
          <div>
            <button className="ghost" onClick={findFlip} disabled={busy || !subject}>Find the smallest change that flips the decision</button>
            {cf && (
              <div style={{ marginTop: '0.8rem' }}>
                <p className="sub-note" style={{ marginBottom: '0.4rem' }}>
                  Starting at {fmt.pct(cf.original_prob, 1)} ({cf.flagged ? 'flagged' : 'passed'}), greedy search over readable fields:
                </p>
                <ol style={{ margin: 0, paddingLeft: '1.2rem', fontSize: 'var(--t-m)' }}>
                  {cf.path.map((s: Json, i: number) => (
                    <li key={i} className="num">set <b>{s.field}</b> to <b>{String(s.value ?? 'missing')}</b> → {fmt.pct(s.prob, 1)}</li>
                  ))}
                </ol>
                <p className="sidenote" style={{ marginTop: '0.6rem' }}>
                  {cf.flipped ? <><strong>Flips after {cf.path.length} edit{cf.path.length > 1 ? 's' : ''}.</strong> A fraudster who controls these fields could do the same, so this doubles as an evasion-cost check.</>
                    : <><strong>No flip within 3 edits.</strong> The decision rests on fields a person cannot easily change, such as history, velocity and the anonymised C, D and V columns.</>}
                </p>
              </div>
            )}
          </div>
          {err && <p className="error">{err}</p>}
        </aside>
      </div>
    </section>
  )
}
