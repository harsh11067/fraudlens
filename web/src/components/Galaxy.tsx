import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { type Json } from '../lib/api'
import { glsl } from '../lib/ui'

const VERT = glsl`
attribute float aLab;
attribute float aOn;
uniform float uDpr;
varying float vLab;
varying float vOn;
void main() {
  vLab = aLab; vOn = aOn;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = (aOn > 0.5 ? 5.0 : 2.4) * uDpr * (2.6 / -mv.z);
  gl_Position = projectionMatrix * mv;
}`
const FRAG = glsl`
precision highp float;
varying float vLab;
varying float vOn;
void main() {
  float r = length(gl_PointCoord - 0.5);
  if (r > 0.5) discard;
  vec3 c = vLab > 0.5 ? vec3(0.753, 0.149, 0.247) : vec3(0.169, 0.294, 0.659);
  float ring = smoothstep(0.32, 0.38, r) * vOn;
  c = mix(c, vec3(0.902, 0.922, 0.894), ring);
  float a = (vLab > 0.5 ? 0.8 : 0.45) * mix(0.16, 1.0, vOn);
  gl_FragColor = vec4(c, a * (1.0 - smoothstep(0.42, 0.5, r)));
}`

function Cloud({ xyz, label, on, title, note }: { xyz: number[][]; label: number[]; on: boolean[]; title: string; note: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const geoRef = useRef<THREE.BufferGeometry | null>(null)
  useEffect(() => {
    const cv = ref.current!
    const r = new THREE.WebGLRenderer({ canvas: cv, antialias: true })
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2)); r.setClearColor(0xe6ebe4, 1)
    const scene = new THREE.Scene()
    const cam = new THREE.PerspectiveCamera(40, 1, 0.1, 20)
    cam.position.set(2.3, 1.45, 3.1)
    const ctl = new OrbitControls(cam, cv); ctl.enableDamping = true; ctl.enablePan = false
    const n = xyz.length
    const pos = new Float32Array(n * 3)
    xyz.forEach((p, i) => { pos[3 * i] = p[0]; pos[3 * i + 1] = p[1]; pos[3 * i + 2] = p[2] })
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    geo.setAttribute('aLab', new THREE.BufferAttribute(Float32Array.from(label), 1))
    geo.setAttribute('aOn', new THREE.BufferAttribute(new Float32Array(n).fill(1), 1))
    geoRef.current = geo
    scene.add(new THREE.Points(geo, new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false,
      uniforms: { uDpr: { value: r.getPixelRatio() } } })))
    const dial = new THREE.PolarGridHelper(1.35, 12, 5, 96, 0xb7c4bb, 0xb7c4bb)   // an engraved dial under the cloud
    dial.position.y = -1.05
    scene.add(dial)
    const resize = () => { const w = cv.clientWidth, h = cv.clientHeight; r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix() }
    const ro = new ResizeObserver(resize); ro.observe(cv)
    let raf = 0, vis = true
    const io = new IntersectionObserver(([e]) => { vis = e.isIntersecting }); io.observe(cv)
    const tick = () => { raf = requestAnimationFrame(tick); if (!vis) return; ctl.update(); r.render(scene, cam) }
    tick()
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); ctl.dispose(); r.dispose(); geo.dispose() }
  }, [xyz, label])
  useEffect(() => {
    const g = geoRef.current
    if (!g) return
    const a = g.getAttribute('aOn') as THREE.BufferAttribute
    on.forEach((v, i) => a.setX(i, v ? 1 : 0)); a.needsUpdate = true
  }, [on])
  return (
    <figure className="figure" style={{ margin: 0 }}>
      <div className="gl-frame" style={{ height: 'min(48vh, 420px)' }}>
        <canvas ref={ref} aria-label={title} />
        <span className="corner" style={{ left: 10, top: 8, fontWeight: 600 }}>{title}</span>
      </div>
      <figcaption>{note}</figcaption>
    </figure>
  )
}

export default function Galaxy({ data }: { data: Json }) {
  const domains = useMemo(() => {
    const c = new Map<string, number>()
    data.domain.forEach((d: string) => c.set(d, (c.get(d) ?? 0) + 1))
    return [...c.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([d]) => d)
  }, [data])
  const [pick, setPick] = useState<string | null>('anonymous.com')
  const on = useMemo(() => data.domain.map((d: string) => !pick || d === pick), [data, pick])
  const sel = data.models['selected'], abl = data.models['transformer removed']
  const nDomains = useMemo(() => new Set(data.domain).size, [data])
  return (
    <div>
      <div className="row tight" style={{ marginBottom: '0.9rem' }}>
        <button className="chip" aria-pressed={pick === null} onClick={() => setPick(null)}>All domains</button>
        {domains.map((d: string) => <button key={d} className="chip" aria-pressed={pick === d} onClick={() => setPick(d)}>{d}</button>)}
      </div>
      <div className="grid g-2">
        <Cloud xyz={sel.xyz} label={data.label} on={on} title="With attention"
          note={`The vector for the email-domain token after the transformer, for ${data.domain.length.toLocaleString()} validation rows: ${sel.distinct_vectors.toLocaleString()} distinct vectors. The same domain lands in different places depending on the rest of the row.`} />
        <Cloud xyz={abl.xyz} label={data.label} on={on} title="Transformer removed"
          note={abl.distinct_vectors <= nDomains
            ? `Same rows, ablation model: only ${abl.distinct_vectors.toLocaleString()} distinct vectors for ${nDomains} domain values. Without attention a domain always means the same thing, whatever else is in the row.`
            : `Same rows, ablation model: ${abl.distinct_vectors.toLocaleString()} distinct vectors.`} />
      </div>
    </div>
  )
}
