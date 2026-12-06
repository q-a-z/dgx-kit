const { chromium } = require(process.env.DGXKIT_PLAYWRIGHT_MODULE || 'playwright')
const assert = require('node:assert/strict')
;(async()=>{
 const base=process.env.DGXKIT_PREVIEW_URL||'http://127.0.0.1:18987'
 assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(base).hostname))
 assert.equal((await fetch(base+'/api/me')).headers.get('x-dgxkit-fixture'),'catalog-no-workloads')
 const browser=await chromium.launch({headless:true,...(process.env.DGXKIT_CHROMIUM_PATH?{executablePath:process.env.DGXKIT_CHROMIUM_PATH}:{})})
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1000}})
  const errors=[],workloads=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.method()!=='GET'&&/\/(start|stop|bench)(\/|$)/.test(new URL(r.url()).pathname))workloads.push(r.url())})
  const initialFolders=page.waitForResponse(r=>r.url().endsWith('/api/organization/models'))
  await page.goto(base);await initialFolders;await page.locator('.catalog-model').first().waitFor()
  await page.route('**/api/organization/models',async route=>{await new Promise(r=>setTimeout(r,5000));await route.continue().catch(()=>{})})
  await page.getByRole('link',{name:'Settings',exact:true}).click()
  await page.getByRole('link',{name:'Back to dashboard',exact:true}).click()
  await page.locator('.catalog-folder-picker > summary').click()
  const menu=page.locator('.catalog-folder-popover')
  const all=menu.getByRole('button',{name:/All models/})
  await page.screenshot({path:(process.env.DGXKIT_SCREENSHOT_DIR||'/private/tmp')+'/catalog-folder-loading.png'})
  await all.waitFor({state:'visible',timeout:500})
  assert.equal(await page.getByText('Loading model catalog…',{exact:true}).isVisible(),false)
  assert.deepEqual(errors,[]);assert.deepEqual(workloads,[])
  console.log('Folder choices and cached models remain immediately available after returning with a slow refresh')
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
