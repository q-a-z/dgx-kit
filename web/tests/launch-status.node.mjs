import assert from 'node:assert/strict'
import { readFile,writeFile,unlink } from 'node:fs/promises'
import ts from 'typescript'
const source = new URL('../src/views/launch-status.ts', import.meta.url)
const module = new URL('../node_modules/.cache/launch-status-check.mjs', import.meta.url)
await writeFile(module, ts.transpileModule(await readFile(source,'utf8'),{compilerOptions:{module:ts.ModuleKind.ESNext}}).outputText)
try {
 const {launchMessage}=await import(module.href)
 const supported={status:'supported',reason:'matches'}, unknown={status:'unknown',reason:'architecture not reviewed'}, unsupported={status:'unsupported',reason:'EXL cannot be read'}
 assert.match(launchMessage('vLLM',supported,0).heading,/No saved recipe/)
 assert.match(launchMessage('vLLM',unknown,0).heading,/not verified/)
 assert.match(launchMessage('vLLM',unsupported,0).heading,/cannot use/)
 assert.equal(launchMessage('vLLM',supported,1,{compatibility:unknown}).body,unknown.reason)
 assert.equal(launchMessage('vLLM',supported,1,{compatibility:unsupported}).body,unsupported.reason)
 assert.equal(launchMessage('vLLM',supported,1,{compatibility:supported}),null)
 console.log('6 launch message checks passed; no requests.')
} finally {await unlink(module)}
