import { fmtNum } from '../api'
import { LiveHardwareIcon } from './LiveHardwareIcon'
import './hardware.css'

/** Hardware readings stay explicit; an icon identifies the metric, not its scale. */
export function TelemetryGauge({ kind, label, rows, unit, fine = false, iconMax }: {
  kind: 'clock' | 'load' | 'network' | 'disk'
  label: string
  rows: { tag: string; value: number | null | undefined }[]
  unit: string
  fine?: boolean
  iconMax?: number
}) {
  return (
    <div className={`hardware-gauge symbol-gauge ${kind}-gauge`} role="group" aria-label={label}>
      <div className="hardware-heading"><LiveHardwareIcon kind={kind} values={rows.map((row) => row.value)} max={iconMax} /><span>{label}</span></div>
      <dl className="gauge-readings">
        {rows.map(({ tag, value }) => {
          const known = typeof value === 'number' && Number.isFinite(value)
          const color = known && kind === 'load' && value >= 90 ? 'var(--instrument-alert)'
            : known && kind === 'load' && value >= 75 ? 'var(--warn)' : undefined
          return <div key={tag}><dt>{tag}</dt><dd className="n" style={{ color }}>{known ? fmtNum(value, fine && value < 10 ? 1 : 0) : '–'}<small>{unit}</small></dd></div>
        })}
      </dl>
    </div>
  )
}

export { TemperatureGauge } from './TemperatureGauge'

export { PowerGauge } from './PowerGauge'
