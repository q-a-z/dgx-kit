import { useId, type CSSProperties } from 'react'
import { ArrowDown, ArrowUp } from 'lucide-react'
import type { Snapshot } from '../api'
import { clockIndication } from './clock-indication'
import './instrument-typography.css'
import './performance-instruments.css'

const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n)
const clamp = (n: number) => Math.max(0, Math.min(1, n))
const loadTone = (value: number | null | undefined) => !finite(value) ? 'unknown' : value >= 80 ? 'hot' : value >= 50 ? 'warm' : 'normal'

export function LoadGauge({ cpu, gpu }: { cpu: number | null | undefined; gpu: number | null | undefined }) {
  const id = useId().replaceAll(':', '')
  const number = (value: number | null | undefined) => finite(value) ? Math.round(value) : '–'
  const ring = (radius: number, value: number | null | undefined, color: string) => <g transform="rotate(135 55 55)" fill="none" strokeWidth="3" strokeLinecap="round">
    <circle cx="55" cy="55" r={radius} pathLength="100" stroke="var(--track)" strokeDasharray="75 100" />
    {finite(value) && value > 0 && <circle className="load-arc" cx="55" cy="55" r={radius} pathLength="100" stroke={color} strokeDasharray={`${clamp(value / 100) * 75} 100`} />}
  </g>
  return <div className="hardware-gauge load-instrument" role="group" aria-label="GPU and CPU load">
    <span className="instrument-label">Load</span>
    <svg className="load-dial" width="110" height="110" viewBox="0 0 110 110" role="img" aria-label={`CPU ${number(cpu)}%, GPU ${number(gpu)}%`}>
      <defs>
        {(['cpu', 'gpu'] as const).map(device => <linearGradient key={device} id={`${id}-${device}`} className="load-gradient" data-tone={loadTone(device === 'cpu' ? cpu : gpu)} gradientUnits="userSpaceOnUse" x1="55" y1="105" x2="55" y2="5" gradientTransform="rotate(-135 55 55)">
          <stop offset="0" stopColor="var(--load-color)" stopOpacity=".35" />
          <stop offset=".55" stopColor="var(--load-color)" stopOpacity=".7" />
          <stop offset="1" stopColor="color-mix(in srgb, var(--load-color) 80%, white)" stopOpacity=".9" />
        </linearGradient>)}
      </defs>
      {ring(50, cpu, `url(#${id}-cpu)`)}
      {ring(42, gpu, `url(#${id}-gpu)`)}
      <text x="24" y="48" className="load-device" data-tone={loadTone(cpu)}>CPU</text>
      <text x="86" y="49" textAnchor="end" className="load-number">{number(cpu)}<tspan className="load-unit">%</tspan></text>
      <text x="24" y="71" className="load-device" data-tone={loadTone(gpu)}>GPU</text>
      <text x="86" y="72" textAnchor="end" className="load-number">{number(gpu)}<tspan className="load-unit">%</tspan></text>
    </svg>
  </div>
}

function formatRate(value: number | null | undefined): [string, string] {
  if (!finite(value) || value < 0) return ['–', 'B/s']
  const scale = value >= 1e9 ? 1e9 : value >= 1e6 ? 1e6 : value >= 1e3 ? 1e3 : 1
  return [new Intl.NumberFormat(undefined, { maximumFractionDigits: scale === 1 ? 0 : 1 }).format(value / scale), scale === 1e9 ? 'GB/s' : scale === 1e6 ? 'MB/s' : scale === 1e3 ? 'KB/s' : 'B/s']
}

export function NetworkGauge({ receive, transmit }: { receive: number | null | undefined; transmit: number | null | undefined }) {
  const line = (value: number | null | undefined, direction: 'up' | 'down') => {
    const [number, unit] = formatRate(value), Arrow = direction === 'up' ? ArrowUp : ArrowDown
    return <div className="network-reading" data-active={finite(value) && value > 0} title={direction === 'up' ? 'Transmit' : 'Receive'}>
      <Arrow size={24} className={`network-arrow network-${direction}`} aria-label={direction === 'up' ? 'Transmit' : 'Receive'} />
      <span className="network-number">{number}<small>{unit}</small></span>
    </div>
  }
  return <div className="hardware-gauge network-instrument" role="group" aria-label="Network throughput"><span className="instrument-label">Network</span><div className="network-readings">{line(transmit, 'up')}{line(receive, 'down')}</div></div>
}

export function CoreLoadGauge({ loads, frequencies }: { loads?: Record<string, number>; frequencies?: Record<string, number> }) {
  const names = [...new Set([...Object.keys(loads ?? {}), ...Object.keys(frequencies ?? {})])].filter(cpu => /^cpu\d+$/.test(cpu)).sort((a, b) => +a.slice(3) - +b.slice(3))
  return <div className="hardware-gauge cores-instrument" role="group" aria-label="CPU core loads"><span className="instrument-label">CPU cores</span><div className="core-sticks" style={{ '--core-count': names.length || 20 } as CSSProperties}>
    {names.length ? names.map(cpu => { const value = loads?.[cpu], known = finite(value)
      return <div key={cpu} className="core-lane" role={known ? 'meter' : 'group'} aria-label={`${cpu} load`} aria-valuenow={known ? value : undefined} aria-valuemin={known ? 0 : undefined} aria-valuemax={known ? 100 : undefined} title={`${cpu}: ${known ? Math.round(value) + '%' : 'unavailable'}${finite(frequencies?.[cpu]) ? ', ' + frequencies![cpu] + ' MHz' : ''}`}>
        {known && <i className="core-stick" data-tone={loadTone(value)} style={{ transform: `scaleY(${clamp(value / 100)})` }} />}
      </div>
    }) : <span className="core-empty">–</span>}
  </div></div>
}

export function ClockGauge({ latest, history = [] }: { latest: Snapshot; history?: Snapshot[] }) {
  const readings = clockIndication(latest, history)
  return <div className="hardware-gauge clock-instrument" role="group" aria-label="Clock frequencies"><span className="instrument-label">Clock</span><div className="clock-readings">
    {(['cpu', 'gpu'] as const).map(device => { const value = readings[device]
      const points = Array.from({ length: 49 }, (_, i) => `${i * 3},${7 - Math.sin(i / 48 * 6 * Math.PI * (value.ratio ?? 0)) * (value.state === 'idle' ? 1.5 : 2.5)}`).join(' ')
      return <div key={device} className="clock-reading" data-state={value.state} title={value.reason}>
        <div className="clock-value-row"><span>{device.toUpperCase()}</span><strong>{value.mhz === null ? '–' : (value.mhz / 1000).toFixed(2)}<small>GHz</small>{value.state === 'reduced' && <ArrowDown size={12} aria-label="Reduced frequency" />}</strong></div>
        <svg className="clock-signal" viewBox="0 0 144 14" width="144" height="14" aria-hidden="true"><polyline points={points} /></svg>
      </div>
    })}
  </div></div>
}
