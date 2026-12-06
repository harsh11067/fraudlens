import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { api, fmt, subjectBody, type Json, type Subject } from '../lib/api'
import { glsl, tooltip, useAsync } from '../lib/ui'
import { DeltaBars } from './charts'

const VERT = glsl`varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`

// Sequential: one hue (spruce ink) light -> dark. Diverging: ultramarine <- grey -> carmine.
const FRAG = glsl`
precision highp float;
varying vec2 vUv;
uniform sampler2D uTex;
uniform float uM;
uniform float uMax;
uniform float uGamma;
uniform int uMode;
uniform vec2 uHover;
uniform float uCellPx;
vec3 seq(float t) {
  vec3 c0 = vec3(0.902, 0.922, 0.894);
  vec3 c1 = vec3(0.663, 0.741, 0.694);
  vec3 c2 = vec3(0.369, 0.541, 0.475);
  vec3 c3 = vec3(0.141, 0.341, 0.290);
  vec3 c4 = vec3(0.051, 0.165, 0.137);
  t = clamp(t, 0.0, 1.0) * 4.0;
  if (t < 1.0) return mix(c0, c1, t);
  if (t < 2.0) return mix(c1, c2, t - 1.0);
  if (t < 3.0) return mix(c2, c3, t - 2.0);
  return mix(c3, c4, t - 3.0);
}
vec3 div(float t) {
  vec3 mid = vec3(0.86, 0.88, 0.85);
  vec3 neg = vec3(0.169, 0.294, 0.659);
  vec3 pos = vec3(0.753, 0.149, 0.247);
  t = clamp(t, -1.0, 1.0);
  return t < 0.0 ? mix(mid, neg, pow(-t, 0.8)) : mix(mid, pos, pow(t, 0.8));
}
void main() {
  float gx = vUv.x * uM;
  float gy = (1.0 - vUv.y) * uM;
  float col = floor(gx), row = floor(gy);
  float v = texture2D(uTex, vec2((col + 0.5) / uM, (row + 0.5) / uM)).r;
  vec3 c = uMode == 0 ? seq(pow(v / uMax, uGamma)) : div(v / uMax);
  // 1px paper gap between cells when cells are large enough
  vec2 f = vec2(fract(gx), fract(gy)) * uCellPx;
  float gap = (uCellPx > 6.0) ? max(1.0 - step(1.0, f.x), 1.0 - step(1.0, f.y)) : 0.0;
  c = mix(c, vec3(0.902, 0.922, 0.894), gap);
  // crosshair on the hovered query row / key column
  float onRow = (row == uHover.x) ? 1.0 : 0.0;
  float onCol = (col == uHover.y) ? 1.0 : 0.0;
  c = mix(c, vec3(0.416, 0.173, 0.961), 0.18 * max(onRow, onCol) * step(0.0, uHover.x));
  gl_FragColor = vec4(c, 1.0);
}`

type Mode = { kind: 'layer'; layer: number; head: number | 'avg' } | { kind: 'rollout' } | { kind: 'contrast'; layer: number }

function Heatmap({ matrix, tokens, diverging, onHover }: { matrix: number[][]; tokens: string[]; diverging: boolean; onHover: (rc: [number, number] | null) => void }) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const st = useRef<{ r: THREE.WebGLRenderer; mat: THREE.ShaderMaterial; scene: THREE.Scene; cam: THREE.OrthographicCamera; tex?: THREE.DataTexture } | null>(null)
  const m = matrix.length

  useEffect(() => {
    const canvas = ref.current!
    const r = new THREE.WebGLRenderer({ canvas, antialias: false })
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    const scene = new THREE.Scene()
    const cam = new THREE.OrthographicCamera(0, 1, 1, 0, -1, 1)
    const mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: {
      uTex: { value: null }, uM: { value: 1 }, uMax: { value: 1 }, uGamma: { value: 0.6 }, uMode: { value: 0 },
      uHover: { value: new THREE.Vector2(-1, -1) }, uCellPx: { value: 8 } } })
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat)
    quad.position.set(0.5, 0.5, 0)
    scene.add(quad)
    st.current = { r, mat, scene, cam }
    const resize = () => {
      const w = canvas.clientWidth
      r.setSize(w, w, false)
      mat.uniforms.uCellPx.value = (w / Math.max(1, mat.uniforms.uM.value)) * r.getPixelRatio()
      r.render(scene, cam)
    }
    const ro = new ResizeObserver(resize); ro.observe(canvas)
    return () => { ro.disconnect(); r.dispose() }
  }, [])

  useEffect(() => {
    const s = st.current
    if (!s || !m) return
    const data = new Float32Array(m * m)
    let mx = 1e-9
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      const v = matrix[i][j]; data[i * m + j] = v; mx = Math.max(mx, Math.abs(v))
    }
    s.tex?.dispose()
    const tex = new THREE.DataTexture(data, m, m, THREE.RedFormat, THREE.FloatType)
    tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.NearestFilter; tex.needsUpdate = true
    s.tex = tex
    const u = s.mat.uniforms
    u.uTex.value = tex; u.uM.value = m; u.uMax.value = mx; u.uMode.value = diverging ? 1 : 0
    u.uCellPx.value = (ref.current!.clientWidth / m) * s.r.getPixelRatio()
    s.r.render(s.scene, s.cam)
  }, [matrix, diverging, m])

  const move = (e: React.PointerEvent) => {
    const c = ref.current!.getBoundingClientRect()
    const col = Math.floor(((e.clientX - c.left) / c.width) * m), row = Math.floor(((e.clientY - c.top) / c.height) * m)
    if (row < 0 || col < 0 || row >= m || col >= m) return
    const s = st.current!
    s.mat.uniforms.uHover.value.set(row, col); s.r.render(s.scene, s.cam)
    onHover([row, col])
    const v = matrix[row][col]
    tooltip.show(e.clientX, e.clientY, `<b>${tokens[row]}</b> attends to <b>${tokens[col]}</b><div class="t-row"><span>${diverging ? 'fraud − legit' : 'weight'}</span><b>${diverging ? fmt.signed(v, 4) : v.toFixed(4)}</b></div>${diverging ? '' : `<div style="opacity:.7">uniform would be ${(1 / m).toFixed(4)}</div>`}`)
  }
  const leave = () => {
    const s = st.current!
    s.mat.uniforms.uHover.value.set(-1, -1); s.r.render(s.scene, s.cam)
    onHover(null); tooltip.hide()
  }
  return <canvas ref={ref} style={{ width: '100%', aspectRatio: '1', display: 'block', cursor: 'crosshair' }} onPointerMove={move} onPointerLeave={leave}
    role="img" aria-label="Attention heatmap: rows are query columns, columns are the columns they attend to" />
}

const FEATURED_NAMES: Record<string, string> = {
  high_fraud: 'Caught fraud', false_alarm: 'False alarm', borderline: 'Borderline', missed_fraud: 'Missed fraud', clear_legit: 'Clear legitimate',
}

export default function Inside({ focus, onSubject, mainRun }: { focus: Subject | null; onSubject: (r: Subject) => void; mainRun?: string }) {
  const featured = useAsync(() => api.featured(), [])
  const meanAtt = useAsync(() => api.web('attention_mean.json'), [])
  const [ref, setRef] = useState<Subject | null>(null)
  const [ex, setEx] = useState<Json | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [mode, setMode] = useState<Mode>({ kind: 'layer', layer: 0, head: 'avg' })
  const [hover, setHover] = useState<[number, number] | null>(null)

  useEffect(() => { if (focus) setRef(focus) }, [focus])
  useEffect(() => {
    if (!ref && featured.data) {
      const f = featured.data as Json
      const first = f.borderline?.[0] ?? f.high_fraud?.[0]
      if (first) setRef({ split: 'val', tid: first })
    }
  }, [featured.data, ref])
  useEffect(() => {
    if (!ref) return
    onSubject(ref)
    setErr(null)
    api.explain(subjectBody(ref)).then(setEx, (e) => setErr(e.message))
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ref])

  const tokens: string[] = ex?.tokens?.map((t: Json) => t.name) ?? []
  const L = ex?.attention?.length ?? 0
  const H = ex?.attention?.[0]?.length ?? 0
  const matrix = useMemo<number[][] | null>(() => {
    if (!ex?.attention) return null
    if (mode.kind === 'rollout') return ex.rollout
    if (mode.kind === 'contrast') {
      const a = meanAtt.data as Json
      if (!a?.fraud) return null
      return a.fraud[mode.layer].map((row: number[], i: number) => row.map((v, j) => v - a.legit[mode.layer][i][j]))
    }
    const layer = ex.attention[mode.layer]
    if (mode.head === 'avg') return layer[0].map((row: number[], i: number) => row.map((_, j) => layer.reduce((s: number, h: number[][]) => s + h[i][j], 0) / layer.length))
    return layer[mode.head]
  }, [ex, mode, meanAtt.data])

  const f = ex?.features ?? {}
  const topIn = useMemo(() => {
    if (!matrix || !hover) return null
    const row = matrix[hover[0]].map((v, j) => ({ j, v })).sort((a, b) => b.v - a.v).slice(0, 3)
    return row
  }, [matrix, hover])

  return (
    <section className="exhibit" id="inside" aria-labelledby="inside-title">
      <div className="exhibit-head">
        <h2 id="inside-title">Inside one decision: every column reads every other column</h2>
        <p>The TabTransformer turns each categorical field into a token and runs self-attention across the fields of a
          single transaction. That way the meaning of an email domain can depend on the device, the product and the amount.</p>
      </div>

      <div className="row" style={{ marginBottom: '1.4rem' }}>
        {featured.data && Object.entries(featured.data as Json).map(([k, ids]) => (ids as number[]).slice(0, 2).map((tid, i) => (
          <button key={`${k}${tid}`} className="chip" aria-pressed={ref?.tid === tid}
            onClick={() => setRef({ split: 'val', tid })}>{FEATURED_NAMES[k] ?? k}{i ? ` ${i + 1}` : ''}</button>
        )))}
        {focus && focus.split === 'test' && (
          <button className="chip" aria-pressed={ref?.tid === focus.tid} onClick={() => setRef(focus)}>From your challenge · №{focus.tid}</button>
        )}
        {focus?.fields && (
          <button className="chip" aria-pressed={ref === focus} onClick={() => setRef(focus)}>The transaction you wrote</button>
        )}
      </div>
      {err && <p className="error">{err}</p>}

      {ex && (
        <div className="grid g-main-side">
          <div className="block">
            <div className="row" style={{ justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.8rem' }}>
              <div>
                {ref?.fields ? <span className="mono" style={{ color: 'var(--uv)' }}>Written by you</span>
                  : <span className="mono" style={{ color: 'var(--fraud)' }}>№ {f.TransactionID}</span>}{' '}
                <span className="num">{fmt.money(f.TransactionAmt)} · {f.ProductCD} · {f.card4 ?? '—'} {f.card6 ?? ''} · {f.P_emaildomain ?? 'no email'} · {f.DeviceType ?? 'no device'}</span>
              </div>
              <div className="num" style={{ fontWeight: 600 }}>
                {fmt.pct(ex.prob, 1)} <span className="muted" style={{ fontWeight: 400 }}>{ex.decision === 'flag' ? 'flagged' : 'passed'}</span>
                {ex.label != null && <span style={{ marginLeft: '0.8rem', color: ex.label ? 'var(--fraud)' : 'var(--legit)' }}>truth: {ex.label ? 'fraud' : 'legitimate'}</span>}
                {ex.label == null && ref?.split === 'test' && <span className="faint" style={{ marginLeft: '0.8rem', fontWeight: 400 }}>label sealed</span>}
                {ref?.fields && <span className="faint" style={{ marginLeft: '0.8rem', fontWeight: 400 }}>no label: it never happened</span>}
              </div>
            </div>
            <div className="row tight" style={{ marginBottom: '0.8rem' }}>
              {Array.from({ length: L }, (_, l) => (
                <button key={l} className="chip" aria-pressed={mode.kind === 'layer' && mode.layer === l}
                  onClick={() => setMode({ kind: 'layer', layer: l, head: 'avg' })}>Layer {l + 1}</button>
              ))}
              <button className="chip" aria-pressed={mode.kind === 'rollout'} onClick={() => setMode({ kind: 'rollout' })}>Rollout through all layers</button>
              <button className="chip" aria-pressed={mode.kind === 'contrast'} onClick={() => setMode({ kind: 'contrast', layer: L - 1 })}
                disabled={!(meanAtt.data as Json)?.fraud || (mainRun != null && ex.run_id !== mainRun)}>Frauds minus legitimate, 1,500 each</button>
            </div>
            {mode.kind === 'layer' && (
              <div className="row tight" style={{ marginBottom: '0.8rem' }}>
                <button className="chip" aria-pressed={mode.head === 'avg'} onClick={() => setMode({ ...mode, head: 'avg' })}>All heads</button>
                {Array.from({ length: H }, (_, h) => (
                  <button key={h} className="chip" aria-pressed={mode.head === h} onClick={() => setMode({ ...mode, head: h })}>Head {h + 1}</button>
                ))}
              </div>
            )}
            {matrix && (
              <div className="heat-wrap">
                <div className="heat-labels" style={{ gridTemplateRows: `repeat(${tokens.length}, 1fr)` }} aria-hidden="true">
                  {tokens.map((t, i) => <span key={t} className={hover?.[0] === i ? 'on' : ''}>{t}</span>)}
                </div>
                <div>
                  <Heatmap matrix={matrix} tokens={tokens} diverging={mode.kind === 'contrast'} onHover={setHover} />
                  <div className="faint" style={{ fontSize: 'var(--t-xs)', marginTop: '0.4rem', minHeight: '1.2em' }}>
                    {hover && topIn
                      ? <>Row <b style={{ color: 'var(--ink)' }}>{tokens[hover[0]]}</b> attends most to {topIn.map((t) => `${tokens[t.j]} (${t.v.toFixed(3)})`).join(', ')}</>
                      : mode.kind === 'contrast'
                        ? 'Carmine: attention is stronger in frauds. Ultramarine: stronger in legitimate rows.'
                        : 'Each row is a field asking "which other fields matter for me?". Hover to read it.'}
                  </div>
                </div>
              </div>
            )}
            {!ex.attention && <p className="empty">This model has no attention layers (transformer-removed ablation).</p>}
          </div>

          <aside className="block">
            <h3 className="sub">What actually moved the score</h3>
            <p className="sub-note">Occlusion is the primary explanation. Each field is blanked out in turn (set to missing,
              or to the training median for numbers) and we measure how far the calibrated probability moves.</p>
            <DeltaBars rows={ex.occlusion.map((o: Json) => ({ feature: o.feature, delta: o.delta }))} />
            <p className="sidenote" style={{ marginTop: '1rem' }}>
              <strong>Attention is not an explanation.</strong> It shows where the model looked, not why it decided
              (Jain &amp; Wallace, 2019). Occlusion measures sensitivity, not causality. Neither one says who committed fraud.
            </p>
            {ex.conformal_set && (
              <p className="sidenote" style={{ marginTop: '1rem' }}>
                <strong>Conformal set at 90%: {`{${ex.conformal_set}}`}.</strong>{' '}
                {ex.conformal_set === 'uncertain'
                  ? 'Both labels are plausible at this confidence level, so this row should go to a human reviewer.'
                  : ex.conformal_set === 'outlier' ? 'Neither label is typical: the score falls between the range that covers 90% of validation frauds and the range that covers 90% of legitimate rows. Send it to a human.'
                    : `Only "${ex.conformal_set}" is plausible at this level.`}
              </p>
            )}
          </aside>
        </div>
      )}
    </section>
  )
}
