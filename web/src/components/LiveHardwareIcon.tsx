import type { CSSProperties } from 'react'
import { Cpu, Gauge, HardDrive, Network, Thermometer, Zap } from 'lucide-react'

export type HardwareKind = 'clock' | 'load' | 'network' | 'disk' | 'temperature' | 'power'
const finite = (value: number | null | undefined): value is number => typeof value === 'number' && Number.isFinite(value)
const clamp = (value: number) => Math.max(0, Math.min(1, value))

/** Lucide outlines with measured state: no random movement or invented activity. */
export function LiveHardwareIcon({ kind, values, max = kind === 'clock' ? 4000 : kind === 'power' ? 120 : 100 }: {
  kind: HardwareKind; values: (number | null | undefined)[]; max?: number
}) {
  const first = values[0]
  const reading = finite(first) ? first : (kind === 'network' || kind === 'disk') && finite(values[1]) ? values[1] : null
  const known = reading !== null
  const level = reading !== null ? clamp(kind === 'temperature' ? (reading - 20) / 80 : reading / max) : 0
  const incoming = finite(values[0]) && values[0] > 0
  const outgoing = finite(values[1]) && values[1] > 0
  const signal = reading !== null && ((kind === 'load' && reading >= 90) || (kind === 'temperature' && reading >= 85) || (kind === 'power' && reading >= 100))
    ? 'var(--instrument-alert)' : reading !== null && ((kind === 'load' && reading >= 75) || (kind === 'temperature' && reading >= 70) || (kind === 'power' && reading >= 80))
      ? 'var(--warn)' : 'var(--accent)'
  const style = {
    '--needle': `${-165 + 240 * level}deg`,
    '--icon-level': level,
    '--icon-signal': signal,
    '--rx-duration': `${Math.max(.7, 2.4 - Math.log10((values[0] ?? 0) + 1) * .3)}s`,
    '--tx-duration': `${Math.max(.7, 2.4 - Math.log10((values[1] ?? 0) + 1) * .3)}s`,
  } as CSSProperties
  const props = { size: 22, strokeWidth: 1.65, 'aria-hidden': true as const }
  let icon
  if (kind === 'clock') icon = <Gauge {...props} />
  else if (kind === 'load') icon = <Cpu {...props}>
    <rect className="live-chip-fill" x="8" y="8" width="8" height="8" rx="1" stroke="none" />
  </Cpu>
  else if (kind === 'network') icon = <Network {...props}>
    {incoming && <circle className="live-flow live-flow-in" cx="12" cy="8" r="1.5" stroke="none" />}
    {outgoing && <circle className="live-flow live-flow-out" cx="12" cy="8" r="1.5" stroke="none" />}
  </Network>
  else if (kind === 'disk') icon = <HardDrive {...props}>
    <circle className="live-disk-read" cx="6" cy="16" r="1.2" stroke="none" opacity={incoming ? .35 + .6 * clamp(Math.log10((values[0] ?? 0) + 1) / 3) : .12} />
    <circle className="live-disk-write" cx="10" cy="16" r="1.2" stroke="none" opacity={outgoing ? .35 + .6 * clamp(Math.log10((values[1] ?? 0) + 1) / 3) : .12} />
  </HardDrive>
  else if (kind === 'temperature') icon = <Thermometer {...props}>
    <rect className="live-heat-fill" x="11" y="9" width="2" height="10" rx="1" stroke="none" />
  </Thermometer>
  else icon = <Zap {...props} fill="currentColor" fillOpacity={known ? .12 + .7 * level : 0} />
  return <span className={`live-hardware-icon live-icon-${kind}`} data-known={known} style={style}>{icon}</span>
}
