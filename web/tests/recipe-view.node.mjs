import assert from 'node:assert/strict'
import { readFile, writeFile, unlink } from 'node:fs/promises'
import ts from 'typescript'
const source = new URL('../src/views/recipe-view.ts', import.meta.url)
const module = new URL('../node_modules/.cache/recipe-view-check.mjs', import.meta.url)
await writeFile(module, ts.transpileModule(await readFile(source, 'utf8'), { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText)
try {
  const { initialRecipeFolder, inRecipeFolder, recipeFacts, recipeFolderCounts } = await import(module.href)
  const active = { active: true, folder_id: 'saved' }
  const stopped = { active: false, folder_id: null }
  assert.equal(inRecipeFolder(active, 'active'), true)
  assert.equal(inRecipeFolder(stopped, 'active'), false)
  assert.equal(inRecipeFolder({ ...active, active: false }, 'active'), false)
  assert.equal(inRecipeFolder(active, 'saved'), true)
  assert.equal(inRecipeFolder(active, 'unfiled'), false)
  assert.equal(inRecipeFolder(stopped, 'unfiled'), true)
  assert.equal(inRecipeFolder(stopped, 'all'), true)
  assert.deepEqual(recipeFolderCounts([active, stopped]), { all: 2, active: 1, unfiled: 1, saved: 1 })
  assert.equal(active.folder_id, 'saved')
  assert.equal(initialRecipeFolder(), 'active')
  assert.equal(initialRecipeFolder('model:stopped-model'), 'all')
  const facts = Object.fromEntries(recipeFacts({ engine: 'velogb10', quantization: 'nvfp4', kv_cache_dtype: 'fp8', max_context: 262144, cluster: { workers: [{}] }, draft_method: 'mtp', num_speculative_tokens: 7 }, 'veloGB10').map(f => [f.label, f.value]))
  assert.deepEqual(facts, { Engine: 'veloGB10', Weights: 'NVFP4', 'KV cache': 'FP8', Context: '262,144', Nodes: '2', Draft: 'MTP / 7' })
  const gguf = recipeFacts({ engine: 'llamacpp', quantization: 'gguf', gguf_file: 'model-Q4_K_M.gguf' })
  assert.equal(gguf.find(f => f.label === 'Weights').value, 'Q4_K_M')
  console.log('13 recipe view checks passed; no network or workloads.')
} finally { await unlink(module) }
