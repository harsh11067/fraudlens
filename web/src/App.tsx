import { useEffect, useState } from 'react'
import Lenis from 'lenis'
import { api, prefersReducedMotion, type Json, type Subject } from './lib/api'
import Challenge from './components/Challenge'
import Inside from './components/Inside'
import Terrain from './components/Terrain'
import Evidence from './components/Evidence'
import Retrain from './components/Retrain'
import ScoreFile from './components/ScoreFile'
import Method from './components/Method'
import InputLab from './components/InputLab'

const SECTIONS = [
  ['challenge', 'A', 'Challenge'],
  ['write', 'B', 'Write a transaction'],
  ['inside', 'C', 'Inside a decision'],
  ['terrain', 'D', 'Risk terrain'],
  ['evidence', 'E', 'Evidence'],
  ['retrain', 'F', 'Retrain'],
  ['score', 'G', 'Score a file'],
  ['method', 'H', 'Method & limits'],
] as const

type Ref = Subject

export default function App() {
  const [meta, setMeta] = useState<Json | null>(null)
  const [metaErr, setMetaErr] = useState<string | null>(null)
  const [focus, setFocus] = useState<Ref | null>(null)
  const [subject, setSubject] = useState<Ref | null>(null)
  const [active, setActive] = useState('challenge')

  useEffect(() => { api.meta().then(setMeta, (e) => setMetaErr(e.message)) }, [])

  useEffect(() => {
    if (prefersReducedMotion()) return
    const lenis = new Lenis({ autoRaf: true, duration: 1.05 })
    const onClick = (e: MouseEvent) => {
      const a = (e.target as HTMLElement).closest('a[href^="#"]') as HTMLAnchorElement | null
      if (!a) return
      const el = document.querySelector(a.getAttribute('href')!)
      if (el) { e.preventDefault(); lenis.scrollTo(el as HTMLElement, { offset: -48 }) }
    }
    document.addEventListener('click', onClick)
    return () => { document.removeEventListener('click', onClick); lenis.destroy() }
  }, [])

  useEffect(() => {
    const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && setActive(e.target.id)), { rootMargin: '-40% 0px -55% 0px' })
    SECTIONS.forEach(([id]) => { const el = document.getElementById(id); if (el) io.observe(el) })
    return () => io.disconnect()
  }, [meta])

  const inspect = (r: Ref) => {
    setFocus(r); setSubject(r)
    document.getElementById('inside')?.scrollIntoView({ behavior: 'smooth' })
  }
  const synth = meta?.source === 'synth'

  return (
    <>
      <header className="masthead">
        <a className="wordmark" href="#top">FraudLens</a>
        <span className="faint tagline" style={{ fontVariationSettings: "'wdth' 88" }}>TabTransformer fraud detection, checked in public</span>
        <span className="spacer" />
        {meta && <span className={`badge ${synth ? 'synth' : 'real'}`} title={synth ? 'Results come from FraudLens-Synth, an IEEE-CIS schema replica' : 'IEEE-CIS'}>
          {synth ? 'Synthetic data' : 'IEEE-CIS data'}</span>}
        {meta && <span className="mono faint run-id" title="active model run">{meta.run_id}</span>}
      </header>
      {metaErr && <p className="error" style={{ padding: '4rem 2rem 0' }}>The FraudLens server is not answering ({metaErr}). Start it with <span className="mono">make serve</span>.</p>}
      <div className="layout">
        <nav className="rail" aria-label="Sections">
          {SECTIONS.map(([id, letter, name]) => (
            <a key={id} href={`#${id}`} aria-current={active === id}><span className="letter">{letter}</span><span>{name}</span></a>
          ))}
          <div className="rail-foot">Research prototype. Scores are prompts for human review, never accusations.</div>
        </nav>
        <main>
          <Challenge meta={meta} onInspect={inspect} />
          <InputLab onInspect={inspect} />
          <InsideBridge focus={focus} subject={subject} setSubject={setSubject} mainRun={meta?.run_id} />
          <Evidence meta={meta} />
          <Retrain meta={meta} />
          <ScoreFile />
          <Method meta={meta} />
        </main>
      </div>
      <footer className="footer">
        <p>FraudLens · TabTransformer after Huang, Khetan, Cvitkovic &amp; Karnin (2020), arXiv:2012.06678. Attention caveat: Jain &amp; Wallace (2019).
          Rollout: Abnar &amp; Zuidema (2020). Built to be checked rather than believed: every number on this page is read from files produced by the evaluation pipeline.</p>
      </footer>
    </>
  )
}

// Inside and Terrain look at the same transaction: picking one in "Inside" moves the terrain too.
function InsideBridge({ focus, subject, setSubject, mainRun }: { focus: Ref | null; subject: Ref | null; setSubject: (r: Ref) => void; mainRun?: string }) {
  return (
    <>
      <Inside focus={focus} onSubject={setSubject} mainRun={mainRun} />
      <Terrain subject={subject} />
    </>
  )
}
