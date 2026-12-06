// Thin, typed wrappers around the FraudLens JSON API.

export type Json = Record<string, any>

async function call<T = Json>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let detail: any = res.statusText
    try {
      detail = (await res.json()).detail
    } catch {
      /* body was not JSON */
    }
    const msg = typeof detail === 'string' ? detail : detail?.message ?? JSON.stringify(detail)
    throw new Error(msg || `request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

const post = <T = Json>(path: string, body: unknown) =>
  call<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

// The challenge log lives in the browser as a token the server signs; it goes back with every call.
let sessionToken: string | null = null
const withToken = async <T = Json>(path: string, body: Json): Promise<T> => {
  const r = await post<Json>(path, { ...body, token: sessionToken })
  if (r.token) sessionToken = r.token
  return r as T
}

/** A stored transaction (split + id) or one a person typed in (fields). */
export type Subject = { split: string; tid: number; fields?: undefined } | { split: 'typed'; tid?: undefined; fields: Json }
export const subjectBody = (s: Subject): Json => (s.fields ? { fields: s.fields } : { split: s.split, TransactionID: s.tid })

export const api = {
  meta: () => call('/api/meta'),
  results: (source = '') => call(`/api/results${source ? `?source=${source}` : ''}`),
  web: <T = Json>(name: string, source = '') => call<T>(`/api/web/${name}${source ? `?source=${source}` : ''}`),
  bin: async (name: string) => {
    const r = await fetch(`/api/web/${name}`)
    if (!r.ok) throw new Error(`${name} not exported yet`)
    return r.arrayBuffer()
  },
  featured: () => call('/api/featured'),
  options: () => call<Record<string, string[]>>('/api/options'),
  session: async () => {
    const r = await post<{ session_id: string; token: string }>('/api/challenge/session', {})
    sessionToken = r.token
    return r
  },
  draw: (b: { seed: number; mode: string; index: number }) => post('/api/challenge/draw', b),
  commit: (b: Json) => withToken('/api/challenge/commit', b),
  reveal: (b: { commit_hash: string }) => withToken('/api/challenge/reveal', b),
  batch: (b: Json) => withToken('/api/challenge/batch', b),
  batchReveal: (b: Json) => withToken('/api/challenge/batch/reveal', b),
  proof: (root: string, tid: number, probs: number[]) => withToken('/api/challenge/proof', { root, TransactionID: tid, probs }),
  downloadLog: async () => {
    const res = await fetch('/api/challenge/log', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token: sessionToken }) })
    if (!res.ok) throw new Error('could not build the log')
    const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'fraudlens_challenge.jsonl'
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(await res.blob()), download: name })
    a.click(); URL.revokeObjectURL(a.href)
  },
  explain: (b: Json) => post('/api/explain', { ...b, token: sessionToken }),
  inputOptions: () => call('/api/input/options'),
  surface: (b: Json) => post('/api/surface', b),
  whatif: (b: Json) => post('/api/whatif', b),
  counterfactual: (b: Json) => post('/api/counterfactual', b),
  runs: (source = '') => call<Json[]>(`/api/runs${source ? `?source=${source}` : ''}`),
  score: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return call('/api/score', { method: 'POST', body: fd })
  },
}

export const fmt = {
  p: (x: number | null | undefined, d = 3) => (x == null || Number.isNaN(x) ? '—' : x.toFixed(d)),
  pct: (x: number | null | undefined, d = 1) => (x == null || Number.isNaN(x) ? '—' : `${(x * 100).toFixed(d)}%`),
  int: (x: number | null | undefined) => (x == null ? '—' : Math.round(x).toLocaleString('en-US')),
  money: (x: number | null | undefined) =>
    x == null ? '—' : `$${x.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 3 })}`,
  signed: (x: number, d = 3) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`,
  hash: (h: string, n = 10) => `${h.slice(0, n)}…${h.slice(-6)}`,
}

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
