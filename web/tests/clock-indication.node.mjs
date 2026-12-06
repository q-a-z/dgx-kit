// Local CPU/GPU telemetry fixtures only. No network, model or benchmark access.
import assert from 'node:assert/strict'
import { readFile, mkdir, writeFile, unlink } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import ts from 'typescript'

const root = new URL('../', import.meta.url)
const source = await readFile(new URL('src/components/clock-indication.ts', root), 'utf8')
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ESNext } }).outputText
const cache = new URL('node_modules/.cache/', root)
await mkdir(cache, { recursive: true })
const module = new URL('clock-indication-check.mjs', cache)
await writeFile(module, compiled)
try {
  const { clockIndication } = await import(pathToFileURL(module.pathname))
  function snapshot(t, hz = 2808, busy = 95) {
    return { t, gpu: { sm_clock_mhz: 2528, sm_clock_max_mhz: 3003, util_pct: 96, events: [] }, system: {
      cpu_freq_mhz: { cpu0: hz, cpu1: 3900 }, cpu_freq_max_mhz: { cpu0: 2808, cpu1: 3900 }, cpu_pct: { cpu: busy / 2, cpu0: busy, cpu1: 0 },
    } }
  }
  const normal = snapshot(2)
  assert.equal(clockIndication(normal).cpu.state, 'normal', 'an efficient core is not compared with the fast-core maximum')
  assert.equal(clockIndication(normal).gpu.state, 'normal', 'below advertised GPU maximum alone is not a throttle signal')
  assert.equal(clockIndication(snapshot(2, 600, 0)).cpu.state, 'idle', 'idle DVFS is not red')
  const history = [snapshot(0, 2000), snapshot(1, 2000)]
  assert.equal(clockIndication(snapshot(2, 2000), history).cpu.state, 'reduced', 'sustained drop on the same busy core is red')
  assert.equal(clockIndication(snapshot(2, 2000)).cpu.state, 'watch', 'one low sample is only a watch state')
  assert.equal(clockIndication(snapshot(2, 600, 0), history).cpu.state, 'idle', 'ending work clears the loaded-frequency alarm')
  assert.equal(clockIndication(snapshot(20, 2000), history).cpu.state, 'watch', 'stale history cannot confirm a reduction')
  const missing = snapshot(2)
  delete missing.system.cpu_freq_max_mhz
  assert.equal(clockIndication(missing).cpu.state, 'unknown', 'no invented CPU maximum')
  const gpuIdle = snapshot(2)
  gpuIdle.gpu.util_pct = 0
  gpuIdle.gpu.events = ['sw_power_cap']
  assert.equal(clockIndication(gpuIdle).gpu.state, 'idle', 'idle power-cap blips stay neutral')
  const thermal = snapshot(2)
  thermal.gpu.events = ['hw_thermal_slowdown']
  assert.equal(clockIndication(thermal).gpu.state, 'reduced', 'driver-confirmed restriction is red')
  console.log('10 clock indication checks passed; no inference requests.')
} finally {
  await unlink(module)
}
