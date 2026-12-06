import type { CSSProperties } from 'react'
import './instrument-typography.css'
import './temperature-gauge.css'

function Thermometer({ device, value }: { device: 'CPU' | 'GPU'; value: number | null | undefined }) {
  const known = typeof value === 'number' && Number.isFinite(value)
  const state = !known ? 'unknown' : value >= 80 ? 'hot' : value >= 70 ? 'warm' : 'normal'
  const fill = known ? Math.max(0, Math.min(1, (value - 20) / 80)) : 0
  return (
    <div className="thermo-device" data-device={device} data-state={state}
      style={{ '--thermo-fill': fill } as CSSProperties}
      role={known ? 'meter' : 'group'} aria-label={`${device} temperature${known ? '' : ': unavailable'}`}
      aria-valuenow={known ? value : undefined} aria-valuemin={known ? 20 : undefined}
      aria-valuemax={known ? 100 : undefined} aria-valuetext={known ? `${Math.round(value)} °C` : undefined}>
      <span className="thermo-label">{device}</span>
      <svg className="thermo-glass" viewBox="0 0 32 90" width="28" height="78" aria-hidden="true">
        <path className="thermo-shell" d="M11 64.2V10a5 5 0 0 1 10 0v54.2a11 11 0 1 1-10 0Z" />
        <path className="thermo-reflection" d="M13 11v48" />
        {known && <g className="thermo-fluid">
          <rect className="thermo-column" x="13.5" y="12" width="5" height="62" rx="2.5" />
          <circle cx="16" cy="74" r="7.5" />
          <ellipse className="thermo-bulb-shine" cx="13.4" cy="71.8" rx="1.3" ry="2.7" />
        </g>}
      </svg>
      <span className="thermo-reading"><span className="thermo-value">{known ? Math.round(value) : '–'}</span><small>°C</small></span>
    </div>
  )
}

export function TemperatureGauge({ cpu, gpu }: { cpu: number | null | undefined; gpu: number | null | undefined }) {
  return <div className="hardware-gauge temperature-gauge temperature-instruments" role="group" aria-label="CPU and GPU temperatures">
    <Thermometer device="CPU" value={cpu} /><Thermometer device="GPU" value={gpu} />
  </div>
}
