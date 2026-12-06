import { useId, type CSSProperties } from 'react'
import './instrument-typography.css'
import './power-gauge.css'

// Lucide Zap geometry, from the project's pinned lucide-react package (ISC).
const BOLT = 'M15.914 4a1.5 1.5 0 0 0-2.474-1.561l-9 9A1.5 1.5 0 0 0 5.5 14h4.002a.5.5 0 0 1 .471.666L8.086 20a1.5 1.5 0 0 0 2.475 1.56l9-9A1.5 1.5 0 0 0 18.5 10h-3.997a.5.5 0 0 1-.472-.667z'

export function PowerGauge({ value }: { value: number | null | undefined }) {
  const id = useId().replaceAll(':', '')
  const known = typeof value === 'number' && Number.isFinite(value)
  const state = !known ? 'unknown' : value >= 80 ? 'hot' : value >= 50 ? 'warm' : 'normal'
  const level = known ? Math.max(0, Math.min(1, value / 120)) : 0
  const display = known ? Math.floor(value * 10) / 10 : '–'
  return (
    <div className="hardware-gauge power-gauge power-instrument" data-state={state}
      style={{ '--power-level': level } as CSSProperties} role="group" aria-label="GPU power">
      <span className="power-label">GPU Power</span>
      <div className="power-bolt-stage" aria-hidden="true">
        <svg className="power-bolt" width="44" height="44" viewBox="0 0 24 24">
          <defs>
            <clipPath id={`${id}-shape`}><path d={BOLT} /></clipPath>
            <linearGradient id={`${id}-gradient`} gradientUnits="userSpaceOnUse" x1="0" y1="22" x2="0" y2="2">
              <stop offset="0" className="power-gradient-base" />
              <stop offset=".55" className="power-gradient-mid" />
              <stop offset="1" className="power-gradient-tip" />
            </linearGradient>
          </defs>
          <path className="power-bolt-track" d={BOLT} />
          {known && <g clipPath={`url(#${id}-shape)`}>
            <rect className="power-bolt-charge" x="2" y="2" width="20" height="20" fill={`url(#${id}-gradient)`} />
          </g>}
          <path className="power-bolt-outline" d={BOLT} fill="none" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <span className="power-value-row"><span className="power-number">{display}</span><small>W</small></span>
    </div>
  )
}
