const { chromium, webkit } = require(process.env.DGXKIT_PLAYWRIGHT_MODULE || 'playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
;(async () => {
  const base = process.env.DGXKIT_PREVIEW_URL || 'http://127.0.0.1:18987'
  assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(new URL(base).hostname))
  assert.equal((await fetch(base + '/api/me')).headers.get('x-dgxkit-fixture'), 'catalog-no-workloads')
  const browser = await (process.env.DGXKIT_BROWSER === 'webkit' ? webkit : chromium).launch({headless:true,
    ...(process.env.DGXKIT_CHROMIUM_PATH ? {executablePath:process.env.DGXKIT_CHROMIUM_PATH}: {})})
  const page = await browser.newPage({ viewport: {width:1440,height:1000} })
  const errors = [], workloads = [], observed = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {if(r.method() !== 'GET' && /\/(start|stop|bench)(\/|$)/.test(new URL(r.url()).pathname)) workloads.push(r.url())})
  try {
    await page.goto(base)
    await page.locator('.catalog-model').first().waitFor()
    for (const section of ['Recipes', 'Models on disk', 'Settings']) {
      await page.locator('.catalog-folder-picker > summary').click()
      await page.locator('.catalog-folder-popover').waitFor({state:'visible'})
      await page.getByRole('link', {name:section,exact:true}).click()
      await page.getByRole('link', {name:'Back to dashboard',exact:true}).click()
      await page.locator('.catalog-folder-picker > summary').waitFor()
      const picker = page.locator('.catalog-folder-picker')
      assert.equal(await picker.getAttribute('open'), null)
      const shown = await page.locator('.catalog-folder-popover').isVisible()
      observed.push({section, closedPopoverVisible:shown, loading:await page.getByText('Loading model catalog…',{exact:true}).isVisible()})
      assert.equal(shown, false, 'closed folder menu must not paint after returning from '+section)
      await page.locator('.catalog-folder-picker > summary').click()
      const bounds = await page.locator('.catalog-folder-popover').boundingBox()
      assert.ok(bounds && bounds.height > 32 && bounds.x >= 0 && bounds.y >= 0 && bounds.x+bounds.width<=1440)
      await page.screenshot({path:(process.env.DGXKIT_SCREENSHOT_DIR||'/private/tmp')+'/dashboard-return-'+section.replaceAll(' ','-')+'.png'})
      await page.locator('.catalog-folder-picker > summary').click()
    }
    assert.deepEqual(errors,[])
    assert.deepEqual(workloads,[])
    console.log(JSON.stringify({observed,errors,workloads}))
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
