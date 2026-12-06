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

export const api = {
  meta: () => call('/api/meta'),
  results: () => call('/api/results'),
  web: <T = Json>(name: string) => call<T>(`/api/web/${name}`),
  bin: async (name: string) => {
    const r = await fetch(`/api/web/${name}`)
    if (!r.ok) throw new Error(`${name} not exported yet`)
    return r.arrayBuffer()
  },
  featured: () => call('/api/featured'),
  options: () => call<Record<string, string[]>>('/api/options'),
  session: () => post<{ session_id: string }>('/api/challenge/session', {}),
  draw: (b: { session_id: string; seed: number; mode: string; index: number }) => post('/api/challenge/draw', b),
  commit: (b: Json) => post('/api/challenge/commit', b),
  reveal: (b: { session_id: string; commit_hash: string }) => post('/api/challenge/reveal', b),
  batch: (b: Json) => post('/api/challenge/batch', b),
  batchReveal: (b: Json) => post('/api/challenge/batch/reveal', b),
  proof: (root: string, tid: number) => call(`/api/challenge/proof/${root}/${tid}`),
  explain: (b: Json) => post('/api/explain', b),
  surface: (b: Json) => post('/api/surface', b),
  whatif: (b: Json) => post('/api/whatif', b),
  counterfactual: (b: Json) => post('/api/counterfactual', b),
  runs: () => call<Json[]>('/api/runs'),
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
