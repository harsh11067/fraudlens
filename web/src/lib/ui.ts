import { useEffect, useRef, useState } from 'react'

// ---------------------------------------------------------------- tooltip (one shared element)
let tipEl: HTMLDivElement | null = null
export const tooltip = {
  show(x: number, y: number, html: string) {
    if (!tipEl) {
      tipEl = document.createElement('div')
      tipEl.className = 'tooltip'
      tipEl.setAttribute('role', 'status')
      document.body.appendChild(tipEl)
    }
    tipEl.innerHTML = html
    tipEl.style.display = 'block'
    const w = tipEl.offsetWidth
    const left = x + 16 + w > window.innerWidth ? x - w - 16 : x + 16
    tipEl.style.left = `${left}px`
    tipEl.style.top = `${Math.max(8, y - 12)}px`
  },
  hide() {
    if (tipEl) tipEl.style.display = 'none'
  },
}

// ---------------------------------------------------------------- visibility (pause WebGL off-screen)
export function useInView<T extends Element>(margin = '200px') {
  const ref = useRef<T | null>(null)
  const [inView, setInView] = useState(false)
  useEffect(() => {
    if (!ref.current) return
    const io = new IntersectionObserver(([e]) => setInView(e.isIntersecting), { rootMargin: margin })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [margin])
  return [ref, inView] as const
}

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [state, set] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true })
  useEffect(() => {
    let alive = true
    set((s) => ({ ...s, loading: true }))
    fn().then(
      (data) => alive && set({ data, loading: false }),
      (e) => alive && set({ error: String(e.message ?? e), loading: false }),
    )
    return () => {
      alive = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return state
}

// ---------------------------------------------------------------- colour
export const INK = {
  paper: [0.902, 0.922, 0.894],
  ink: [0.078, 0.129, 0.114],
  sage: [0.545, 0.639, 0.592],
  fraud: [0.753, 0.149, 0.247],
  legit: [0.169, 0.294, 0.659],
  uv: [0.416, 0.173, 0.961],
} as const

export const glsl = (strings: TemplateStringsArray, ...v: unknown[]) => String.raw({ raw: strings }, ...v)
