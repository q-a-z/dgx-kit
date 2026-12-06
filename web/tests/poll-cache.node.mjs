import assert from 'node:assert/strict'
import { readFile, writeFile, unlink } from 'node:fs/promises'
import ts from 'typescript'
const source = new URL('../src/poll-cache.ts', import.meta.url)
const module = new URL('../node_modules/.cache/poll-cache-check.mjs', import.meta.url)
await writeFile(module, ts.transpileModule(await readFile(source, 'utf8'), { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText)
try {
 const {PollCache}=await import(module.href)
 let calls=0,resolve,signal
 const reads=new PollCache((_path,s)=>{calls++;signal=s;return new Promise(r=>{resolve=r})})
 const a=reads.acquire('/api/organization/models'),b=reads.acquire('/api/organization/models')
 await Promise.resolve()
 assert.equal(calls,1)
 a.release();assert.equal(signal.aborted,false)
 resolve({folders:[{id:'active',name:'Active'}],items:{}})
 await b.promise;b.release()
 assert.equal(reads.peek('/api/organization/models').data.folders[0].name,'Active')
 assert.ok(reads.peek('/api/organization/models').at>0)
 reads.clear();assert.equal(reads.peek('/api/organization/models'),undefined)
 let cancelled=false
 const cancellable=new PollCache((_path,s)=>new Promise((_,reject)=>{s.addEventListener('abort',()=>{cancelled=true;reject(s.reason)},{once:true})}))
 const lease=cancellable.acquire('/api/library');const rejected=assert.rejects(lease.promise)
 await Promise.resolve();lease.release();await rejected;assert.equal(cancelled,true)
 const timed=new PollCache((_path,s)=>new Promise((_,reject)=>s.addEventListener('abort',()=>reject(s.reason),{once:true})),10)
 const stuck=timed.acquire('/api/catalog')
 await assert.rejects(stuck.promise,/timed out/);stuck.release()
 const value=new PollCache(async()=>['model'])
 const normal=value.acquire('/api/downloads');await normal.promise;normal.release()
 assert.equal(value.peek('/api/downloads'),undefined)
 console.log('Poll cache: shared reads, navigation metadata, cancellation, timeout and cache reset passed')
} finally {await unlink(module)}
