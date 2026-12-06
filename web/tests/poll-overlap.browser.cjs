const {chromium}=require(process.env.DGXKIT_PLAYWRIGHT_MODULE||'playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const base=process.env.DGXKIT_PREVIEW_URL||'http://127.0.0.1:18987'
 assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(base).hostname))
 assert.equal((await fetch(base+'/api/me')).headers.get('x-dgxkit-fixture'),'catalog-no-workloads')
 const browser=await chromium.launch({headless:true,...(process.env.DGXKIT_CHROMIUM_PATH?{executablePath:process.env.DGXKIT_CHROMIUM_PATH}:{})})
 try{
  const page=await browser.newPage();let requests=0
  await page.route('**/api/downloads',async route=>{requests++;await new Promise(r=>setTimeout(r,7000));await route.continue().catch(()=>{})})
  await page.goto(base);await page.locator('.catalog-model').first().waitFor()
  await page.waitForTimeout(4300)
  assert.equal(requests,1,'A slow GET must not overlap with its next polling tick')
  console.log('At most one pending GET per polled path')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
