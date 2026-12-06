import { useMemo } from 'react'
import { rosettePaths, wavePaths } from '../lib/guilloche'

/** A guilloché rosette seeded by the commitment hash: each commitment prints a distinct seal. */
export function Seal({ hash, color = 'var(--uv)', size = 88 }: { hash: string; color?: string; size?: number }) {
  const paths = useMemo(() => rosettePaths(hash || 'empty', 100, 16), [hash])
  return (
    <svg viewBox="0 0 100 100" width={size} height={size} role="img" aria-label="commitment seal">
      <circle cx="50" cy="50" r="49" fill="none" stroke={color} strokeWidth="0.6" />
      <circle cx="50" cy="50" r="46.5" fill="none" stroke={color} strokeWidth="0.3" />
      {paths.map((d, i) => (
        <path key={i} d={d} fill="none" stroke={color} strokeWidth={0.28} opacity={0.85} />
      ))}
    </svg>
  )
}

export function GuillocheBand({ seed = 1, color = 'var(--sage)' }: { seed?: number; color?: string }) {
  const paths = useMemo(() => wavePaths(800, 36, 10, seed), [seed])
  return (
    <svg className="guilloche-band" viewBox="0 0 800 36" preserveAspectRatio="none" aria-hidden="true">
      {paths.map((d, i) => (
        <path key={i} d={d} fill="none" stroke={color} strokeWidth={0.6} vectorEffect="non-scaling-stroke" />
      ))}
    </svg>
  )
}
