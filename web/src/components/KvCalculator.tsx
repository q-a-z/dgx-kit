import { useEffect, useState } from 'react'
import { api, fmtBytes, fmtNum, type Recipe } from '../api'
import './kv-calculator.css'

type NodeMemory = { rank: number; label: string; target_weights: number | null; draft_weights: number | null; target_kv: number; draft_kv: number | null; runtime_reserve: number; os_reserve: number; required_bytes: number | null; known_required_bytes: number; available_bytes: number | null; capacity_bytes: number | null; remaining_bytes: number | null; status: 'estimated_fit' | 'does_not_fit' | 'unknown'; reasons: string[] }
type Estimate = { memory_pending?: boolean; nodes?: NodeMemory[]; memory_note?: string; draft?: { bytes_per_node: number | null; reason?: string }; available: boolean; reason?: string; context: number; requests: number; tp: number; dtype: string; bytes_per_node: number; total_bytes: number; minimum_per_node: number; fixed_bytes: number | null; can_apply: boolean; note: string }

export function KvCalculator({ recipeId, modelId, settings, options, onApply, disabled = false }: {
  recipeId?: string; modelId?: string; settings: Partial<Recipe>; options?: string;
  onApply?: (bytes: number | null) => void; disabled?: boolean
}) {
  const previewSettings = settings
  const request = JSON.stringify({ recipe_id: recipeId, model_id: modelId, engine: settings.engine, settings: previewSettings, ...(options === undefined ? {} : { options }) })
  const enabled = !!(recipeId || modelId)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    if (!enabled) return
    const timer = window.setInterval(() => setRefresh((n) => n + 1), 15000)
    return () => window.clearInterval(timer)
  }, [enabled])
  const [state, setState] = useState<{ key: string; result?: Estimate; error?: string }>({ key: '' })
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      api<Estimate>('/api/kv/estimate', { method: 'POST', json: JSON.parse(request), signal: controller.signal })
        .then((result) => { if (!controller.signal.aborted) setState({ key: request, result }) })
        .catch((error: Error) => { if (!controller.signal.aborted) setState({ key: request, error: error.message }) })
    }, 100)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [enabled, request, refresh])
  useEffect(() => {
    if (state.key !== request || !state.result?.memory_pending) return
    const timer = window.setTimeout(() => setRefresh((n) => n + 1), 500)
    return () => window.clearTimeout(timer)
  }, [state, request])
  const current = state.key === request ? state : null
  const result = current?.result
  const fixedBytes = settings.kv_cache_bytes === undefined ? result?.fixed_bytes : settings.kv_cache_bytes
  return (
    <section className="kv-calculator full" aria-label="KV cache calculator">
      <b>KV cache calculator</b>
      {!enabled ? <p className="muted">Choose a model to calculate its KV cache.</p>
        : !current ? <p role="status">Calculating…</p>
          : current.error ? <p role="status" className="warn">{current.error}</p>
            : result && !result.available ? <p role="status" className="muted">{result.reason}</p>
              : result && <>
                <div className="kv-calculator-values" aria-live="polite">
                  <span><strong>{fmtBytes(result.bytes_per_node)}</strong> per node</span>
                  <span>{fmtBytes(result.total_bytes)} across TP{result.tp}</span>
                  <span>{fmtNum(result.context)} tokens × {fmtNum(result.requests, 1)} requests · {result.dtype}</span>
                </div>
                <p className="muted">{result.note}</p>
                {result.memory_pending && <p role="status" className="muted">Updating node memory… KV calculation is ready.</p>}
                {result.nodes && <div className="kv-memory-nodes" aria-label="Memory by node">
                  {result.nodes.map((node) => <section key={node.rank} className="kv-memory-node" aria-label={node.label}>
                    <div className="kv-memory-heading"><b>{node.label}</b><strong className={node.status === 'estimated_fit' ? 'kv-fit' : node.status === 'does_not_fit' ? 'kv-no-fit' : 'muted'}>{node.status === 'estimated_fit' ? 'Fits estimate' : node.status === 'does_not_fit' ? 'Does not fit now' : 'Unknown'}</strong></div>
                    <dl>{([
                      ['Model weights', node.target_weights], ['Draft weights', node.draft_weights],
                      ['Target KV pool', node.target_kv], ['Draft KV', node.draft_kv],
                      ['Runtime allowance', node.runtime_reserve], ['OS reserve', node.os_reserve],
                      ['Total needed', node.required_bytes], ['Available now', node.available_bytes],
                      ['Headroom after launch', node.remaining_bytes],
                    ] as [string, number | null][]).map(([label, bytes]) => <div key={label}><dt>{label}</dt><dd>{bytes == null ? 'Unknown' : bytes < 0 ? `−${fmtBytes(-bytes)}` : fmtBytes(bytes)}</dd></div>)}</dl>
                    {node.reasons.length > 0 && <p className="warn">{node.reasons.join(' ')}</p>}
                  </section>)}
                </div>}
                {result.memory_note && <p className="muted">{result.memory_note}</p>}
                <button type="button" className="ghost" onClick={() => setRefresh((n) => n + 1)}>Refresh memory</button>
                {fixedBytes != null && <p className="muted">Current fixed pool: {fmtBytes(fixedBytes!)} per node.</p>}
                {onApply && result.can_apply && <div className="row">
                  <button type="button" disabled={disabled} onClick={() => onApply(result.bytes_per_node)}>Use calculated KV size</button>
                  {fixedBytes != null && <button type="button" className="ghost" disabled={disabled} onClick={() => onApply(null)}>Auto at launch</button>}
                  <small className="muted">Applies to the form. Save separately.</small>
                </div>}
              </>}
    </section>
  )
}
