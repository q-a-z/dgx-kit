import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Pause, Play } from 'lucide-react'
import { fmtNum, fmtTime, resetStats, sum as rateSum, type Live, type Snapshot } from '../api'
import { toast } from '../toast'
import { Icon } from '../components/Icon'
import { PowerGauge, TemperatureGauge } from '../components/HardwareGauges'
import { ClockGauge, CoreLoadGauge, LoadGauge, NetworkGauge } from '../components/PerformanceInstruments'

/** The GB10 has no CPU-only sensor; its SoC's thermal zones are the acpitz ones, so the hottest of them stands for the CPU. */
function cpuTemp(latest: Snapshot): number | null {
  const t = (latest.system?.sensors ?? []).filter((x) => x.chip === 'acpitz' && x.unit === 'C').map((x) => x.value)
  return t.length ? Math.max(...t) : null
}

const sum = (xs: Live[], k: string) => xs.reduce((a, x) => a + (typeof x[k] === 'number' ? (x[k] as number) : 0), 0)
const compact = (n: number) => n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} K` : `${Math.round(n)}`
/** Tokens over the time spent on them, across models: each model's per-request speed weighted by its token count. */
function avgSpeed(xs: Live[], toks: string, speed: string): number | null {
  const parts = xs.filter((x) => typeof x[toks] === 'number' && typeof x[speed] === 'number' && (x[speed] as number) > 0)
  const t = parts.reduce((a, x) => a + (x[toks] as number), 0)
  const secs = parts.reduce((a, x) => a + (x[toks] as number) / (x[speed] as number), 0)
  return secs > 0 ? t / secs : null
}

/** Speed now against the average: green up when at least as fast, amber level a little slower, red down when well below. Nothing while idle. */
function pace(now: number, avg: number | null) {
  if (!avg || now <= 0) return null
  const r = now / avg
  const [mark, cls, word] = r >= 0.95 ? ['▲', 'ok', 'fast'] : r >= 0.7 ? ['▶', 'warn', 'a little slow'] : ['▼', 'bad', 'slow']
  return <span className={`pace ${cls}`} role="img" aria-label={`${word} against the average`}> {mark}</span>
}

/** Traffic through the running models: totals since each started, speeds now and on average. */
function TrafficStats({ latest }: { latest: Snapshot }) {
  const up = Object.values(latest.models).filter((x) => x.up)
  if (!up.length) return <div className="traffic-wrap"><span className="muted small">No model running</span></div>
  const dec = avgSpeed(up, 'gen_tokens_total', 'decode_tps_req')
  const pre = avgSpeed(up, 'prompt_tokens_total', 'prefill_tps_req')
  const decNow = sum(up, 'decode_tps')
  const preNow = sum(up, 'prefill_tps')
  const decDisplay = decNow > 0 ? decNow : (dec ?? 0)
  const preDisplay = preNow > 0 ? preNow : (pre ?? 0)
  const waiting = sum(up, 'waiting')
  const since = Math.max(0, ...up.map((x) => (typeof x.stats_since === 'number' ? x.stats_since : 0)))
  const stat = (k: string, v: string, sub?: string, tip?: string, arrow?: ReactNode) =>
    <div title={tip}><dt>{k}</dt><dd><b className="n">{v}</b>{arrow}{sub && <small className="muted"> {sub}</small>}</dd></div>
  return (
    <div className="traffic-wrap">
      <dl className="traffic">
        {stat('In', compact(sum(up, 'prompt_tokens_total')), 'tokens', 'Prompt tokens since the models started, or since the last reset')}
        {stat('Out', compact(sum(up, 'gen_tokens_total')), 'tokens', 'Generated tokens since the models started, or since the last reset')}
        {stat('Requests', compact(sum(up, 'requests_total')), undefined, 'Finished requests since the models started, or since the last reset')}
        {stat('Decode', fmtNum(decDisplay), decNow > 0 ? (dec != null ? `/ avg ${fmtNum(dec)} t/s` : 'aggregate') : dec != null ? 'avg / request' : 'tok/s', decNow > 0 ? 'Aggregate output rate from requests that completed between sampler reads; the smaller rate is the mean per completed request.' : 'No request completed in the latest sampler interval; showing the mean decode rate of completed requests instead.', pace(decNow, dec))}
        {stat('Prefill', fmtNum(preDisplay), preNow > 0 ? (pre != null ? `/ avg ${fmtNum(pre)} t/s` : 'aggregate') : pre != null ? 'avg / request' : 'tok/s', preNow > 0 ? 'Aggregate prompt rate from requests that completed between sampler reads; the smaller rate is the mean per completed request.' : 'No request completed in the latest sampler interval; showing the mean prefill rate of completed requests instead.', pace(preNow, pre))}
        {stat('Busy', String(sum(up, 'running')), waiting ? `+${waiting} waiting` : undefined, 'Requests running now')}
      </dl>
      <button className="ghost icon-only reset-stats" aria-label="Reset stats"
        title={since ? `Counting since ${fmtTime(since)}. Click to start the totals from zero again.` : 'Reset stats: start the token and request totals from zero'}
        onClick={() => resetStats().then(() => toast('Stats reset.')).catch((e: Error) => toast(e.message, true))}>
        <Icon name="restart" size={14} />
      </button>
    </div>
  )
}

/** The main interface's rate, else the sum over all of them (as the Network tile does). */
function net(latest: Snapshot, key: 'net_rx_bps' | 'net_tx_bps'): number | undefined {
  const r = latest.system?.[key], iface = latest.system?.net_iface
  return r ? (iface && iface in r ? r[iface] : rateSum(r)) : undefined
}

export const TINTS = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)']

/** The box itself, in one row: GPU heat, power, free memory and the gateway, each with what it means. */
export function SparkCard({ latest, history = [] }: { latest: Snapshot; history?: Snapshot[] }) {
  const [paused, setPaused] = useState(false)
  const [visible, setVisible] = useState(true)
  const panel = useRef<HTMLElement>(null)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting))
    if (panel.current) observer.observe(panel.current)
    return () => observer.disconnect()
  }, [])
  const g = latest.gpu
  const throttled = !!g?.events.length
  return (
    <section ref={panel} className="system" aria-label="System" data-motion={paused || !visible ? 'paused' : 'live'}>
      <div className="sys-row">
        {g && (
          <div className="gauges hardware-instruments">
            <TemperatureGauge gpu={g.temp_c} cpu={cpuTemp(latest)} />
            <PowerGauge value={g.power_w} />
            <LoadGauge cpu={latest.system?.cpu_pct?.cpu} gpu={g.util_pct} />
            <ClockGauge latest={latest} history={history} />
            <NetworkGauge receive={net(latest, 'net_rx_bps')} transmit={net(latest, 'net_tx_bps')} />
            <CoreLoadGauge loads={latest.system?.cpu_pct} frequencies={latest.system?.cpu_freq_mhz} />
            {throttled && <span className="warn small throttle">▲ throttling</span>}
          </div>
        )}
      </div>
      <div className="stats-line"><TrafficStats latest={latest} />
        <button type="button" className="ghost instrument-motion" aria-pressed={paused}
          aria-label={paused ? 'Resume indicator animations' : 'Pause indicator animations'}
          title="Only animations pause; readings keep updating" onClick={() => setPaused(!paused)}>
          {paused ? <Play size={13} aria-hidden="true" /> : <Pause size={13} aria-hidden="true" />}<span>Motion</span>
        </button>
      </div>
    </section>
  )
}
