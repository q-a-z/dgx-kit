import type { Snapshot, System } from '../api'

export type ClockState = 'normal' | 'idle' | 'watch' | 'reduced' | 'unknown'
export type ClockReading = { mhz: number | null; ratio: number | null; state: ClockState; reason: string }
const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n)
const bounded = (n: number) => Math.max(0, Math.min(1, n))
const mean = (xs: number[]) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null
const hardReasons = new Set(['hw_slowdown', 'sw_thermal_slowdown', 'hw_thermal_slowdown', 'hw_power_brake'])

function busyLow(s: System | null, cpu: string): boolean {
  const load = s?.cpu_pct?.[cpu], hz = s?.cpu_freq_mhz[cpu], max = s?.cpu_freq_max_mhz?.[cpu]
  return finite(load) && load >= 70 && finite(hz) && hz > 0 && finite(max) && max > 0 && hz < .9 * max
}

/** Red means a driver limit or sustained low frequency under load, never idle DVFS. */
export function clockIndication(latest: Snapshot, history: Snapshot[] = []): { gpu: ClockReading; cpu: ClockReading } {
  const g = latest.gpu, s = latest.system
  const gpuMhz = finite(g?.sm_clock_mhz) && g.sm_clock_mhz > 0 ? g.sm_clock_mhz : null
  const gpuRatio = gpuMhz !== null && finite(g?.sm_clock_max_mhz) && g.sm_clock_max_mhz > 0 ? bounded(gpuMhz / g.sm_clock_max_mhz) : null
  const reasons = (g?.events ?? []).filter(reason => hardReasons.has(reason) || (reason === 'sw_power_cap' && (g?.util_pct ?? 0) >= 30))
  const gpu: ClockReading = { mhz: gpuMhz, ratio: gpuRatio,
    state: gpuMhz === null ? 'unknown' : reasons.length ? 'reduced' : !finite(g?.util_pct) ? 'unknown' : g.util_pct < 30 ? 'idle' : 'normal',
    reason: reasons.length ? `Driver clock limit: ${reasons.join(', ')}` : 'Idle frequency scaling is normal' }
  const clocks = Object.values(s?.cpu_freq_mhz ?? {}).filter(n => finite(n) && n > 0)
  const pairs = Object.entries(s?.cpu_freq_mhz ?? {}).filter(([cpu, hz]) => finite(hz) && hz > 0 && finite(s?.cpu_freq_max_mhz?.[cpu]) && s!.cpu_freq_max_mhz![cpu] > 0)
  const ratio = pairs.length ? bounded(pairs.reduce((a, [, hz]) => a + hz, 0) / pairs.reduce((a, [cpu]) => a + s!.cpu_freq_max_mhz![cpu], 0)) : null
  const loadKeys = Object.keys(s?.cpu_pct ?? {}).filter(cpu => cpu !== 'cpu')
  const low = loadKeys.filter(cpu => busyLow(s, cpu))
  const samples = [...new Map([...history, latest].filter(p => finite(p.t) && p.t <= latest.t && latest.t - p.t <= 6).map(p => [p.t, p])).values()].sort((a, b) => a.t - b.t).slice(-3)
  // Three distinct samples spanning at least two seconds; gaps must be short.
  const sustained = samples.length === 3 && samples[2].t - samples[0].t >= 2 && samples[1].t - samples[0].t <= 2.5 && samples[2].t - samples[1].t <= 2.5
    && low.some(cpu => samples.every(p => busyLow(p.system, cpu)))
  const busy = loadKeys.some(cpu => (s?.cpu_pct?.[cpu] ?? 0) >= 70)
  const cpu: ClockReading = { mhz: mean(clocks), ratio,
    state: !clocks.length || ratio === null || !loadKeys.length ? 'unknown' : sustained ? 'reduced' : low.length ? 'watch' : busy ? 'normal' : 'idle',
    reason: sustained ? 'Loaded CPU cores stayed below 90% of their own hardware maxima for at least 2 seconds; cause not inferred'
      : low.length ? 'Watching a frequency drop under load' : ratio === null ? 'Per-core maximum frequency is unavailable' : 'Each core is compared with its own maximum; idle scaling is normal' }
  return { gpu, cpu }
}
