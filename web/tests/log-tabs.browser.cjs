const { chromium } = require(process.env.DGXKIT_PLAYWRIGHT_MODULE || 'playwright')
const assert = require('node:assert/strict')

;(async () => {
  const base = process.env.DGXKIT_PREVIEW_URL || 'http://127.0.0.1:18852'
  assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(new URL(base).hostname))
  assert.equal((await fetch(base + '/api/me')).headers.get('x-dgxkit-fixture'), 'catalog-no-workloads')
  const browser = await chromium.launch({ headless: true,
    ...(process.env.DGXKIT_CHROMIUM_PATH ? { executablePath: process.env.DGXKIT_CHROMIUM_PATH } : {}),
  })
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
    const errors = [], writes = []
    let reads = 0
    page.on('pageerror', e => errors.push(e.message))
    page.on('request', r => { if (r.method() !== 'GET') writes.push(r.url()) })
    await page.route('**/api/models/qwen-fast/logs?*', route => {
      assert.equal(new URL(route.request().url()).searchParams.get('separate'), 'true')
      reads++
      const log = source => Array.from({ length: 300 }, (_, i) => `${source} line ${i}`).join('\n') + `\n${source} update ${reads}`
      return route.fulfill({ json: { streams: [
        { id: 'head', label: 'Head', logs: log('HEAD') },
        { id: 'rank 1 on gx10-2', label: 'Worker 1 on gx10-2', logs: log('WORKER1') },
        { id: 'rank 2 on gx10-3', label: 'Worker 2 on gx10-3', logs: '' },
      ] } })
    })
    await page.goto(base + '/#/model/qwen-fast')
    await page.getByRole('tab', { name: 'Logs', exact: true }).click()
    const tabs = page.getByRole('tablist', { name: 'Log sources' })
    const head = tabs.getByRole('tab', { name: 'Head', exact: true })
    const worker = tabs.getByRole('tab', { name: 'Worker 1 on gx10-2', exact: true })
    await head.waitFor()
    const visible = page.locator('[role=tabpanel]:visible .logs')
    assert.equal(await head.getAttribute('aria-selected'), 'true')
    assert.match(await visible.innerText(), /HEAD line 0/)
    assert.doesNotMatch(await visible.innerText(), /WORKER/)
    await visible.evaluate(el => { el.scrollTop = 90 })
    await page.waitForTimeout(100)
    await worker.click()
    assert.match(await visible.innerText(), /WORKER1 line 0/)
    assert.doesNotMatch(await visible.innerText(), /HEAD/)
    await visible.evaluate(el => { el.scrollTop = 50 })
    await page.waitForTimeout(100)
    await head.click()
    assert.equal(await visible.evaluate(el => el.scrollTop), 90)
    await worker.click()
    assert.equal(await visible.evaluate(el => el.scrollTop), 50)
    const previousReads = reads
    await page.waitForFunction(() => document.querySelector('[role=tabpanel]:not([hidden]) pre')?.textContent?.includes('update 2'))
    assert.ok(reads > previousReads)
    assert.equal(await visible.evaluate(el => el.scrollTop), 50)
    await tabs.getByRole('tab', { name: 'Worker 2 on gx10-3', exact: true }).click()
    assert.equal(await visible.innerText(), 'No output yet.')
    await head.click()
    await head.press('ArrowRight')
    assert.equal(await worker.getAttribute('aria-selected'), 'true')
    await visible.evaluate(el => { el.scrollTop = el.scrollHeight })
    const next = reads + 1
    await page.waitForFunction(n => document.querySelector('[role=tabpanel]:not([hidden]) pre')?.textContent?.includes(`update ${n}`), next)
    assert.ok(await visible.evaluate(el => el.scrollHeight - el.scrollTop - el.clientHeight < 2))
    assert.deepEqual(errors, [])
    assert.deepEqual(writes, [])
    console.log('Log tabs: isolated sources, default head, independent scroll, refresh, follow-tail, empty worker and keyboard navigation passed; GET-only local fixture.')
  } finally { await browser.close() }
})().catch(e => { console.error(e); process.exit(1) })
