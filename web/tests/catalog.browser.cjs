const { chromium } = require(
  process.env.DGXKIT_PLAYWRIGHT_MODULE || 'playwright',
)
const assert = require('node:assert/strict')
;(async () => {
  const preview = process.env.DGXKIT_PREVIEW_URL || 'http://127.0.0.1:18852'
  assert.ok(
    ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(preview).hostname),
    'Use a local fixture only',
  )
  const marker = await fetch(preview + '/api/me')
  assert.equal(
    marker.headers.get('x-dgxkit-fixture'),
    'catalog-no-workloads',
    'The preview must forbid model workloads',
  )
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.DGXKIT_CHROMIUM_PATH
      ? { executablePath: process.env.DGXKIT_CHROMIUM_PATH }
      : {}),
  })
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  })
  const errors = [],
    starts = []
  const modelFolder = 'Daily models ' + Date.now(),
    recipeFolder = 'Draft recipes ' + Date.now()
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (r) => {
    if (/\/(start|stop|bench)(\?|$)/.test(r.url()) && r.method() !== 'GET')
      starts.push(r.url())
  })
  await page.goto(preview)
  await page.getByRole('navigation', { name: 'Models', exact: true }).waitFor()
  await page.locator('.catalog-model').waitFor()
  assert.equal(
    await page.locator('.catalog-model').count(),
    1,
    'three recipes should produce one model',
  )
  await page.locator('.catalog-model').first().click()
  await page.getByRole('button', { name: 'Choose recipe', exact: true }).click()
  const launch = page.getByRole('dialog')
  await launch.getByLabel('Recipe', { exact: true }).selectOption('qwen-long')
  assert.equal(
    await launch
      .getByLabel('Recipe', { exact: true })
      .locator('option[value="qwen-unsupported"]')
      .count(),
    0,
  )
  assert.equal(
    starts.length,
    0,
    'opening or choosing recipes must never start models',
  )
  await page.screenshot({
    path:
      (process.env.DGXKIT_SCREENSHOT_DIR || '/private/tmp') +
      '/dgxkit-start-picker.png',
  })
  await launch.getByRole('button', { name: 'Cancel', exact: true }).click()
  await page.getByRole('button', { name: 'New folder', exact: true }).click()
  await page.getByLabel('New folder name', { exact: true }).fill(modelFolder)
  await page.getByRole('button', { name: 'Save folder', exact: true }).click()
  await page.locator('.catalog-model').click()
  await page
    .getByRole('button', { name: 'Move to folder', exact: true })
    .click()
  await page
    .getByLabel('Move selected models to folder')
    .selectOption({ label: modelFolder })
  await page.getByRole('button', { name: 'Undo move', exact: true }).waitFor()
  await page.reload()
  await page.getByRole('navigation', { name: 'Models', exact: true }).waitFor()
  await page.getByRole('button', { name: modelFolder, exact: true }).click()
  await page.locator('.catalog-model').waitFor()
  await page.getByRole('link', { name: 'Recipes', exact: true }).click()
  await page.getByRole('heading', { name: 'Recipes', exact: true }).waitFor()
  await page.locator('.recipe-book-row').nth(2).waitFor()
  assert.equal(await page.locator('.recipe-book-row').count(), 3)
  await page.getByRole('button', { name: 'New folder', exact: true }).click()
  await page.getByLabel('New folder name', { exact: true }).fill(recipeFolder)
  await page.getByRole('button', { name: 'Save folder', exact: true }).click()
  const first = page
    .locator('.recipe-book-row')
    .filter({ has: page.locator('code').filter({ hasText: /^qwen-fast$/ }) })
  await first.getByRole('button', { name: 'Edit recipe', exact: true }).click()
  const editor = page.getByRole('dialog')
  await editor
    .getByRole('button', { name: 'Complete configuration', exact: true })
    .click()
  const before = JSON.parse(
    await editor.getByLabel('Recipe configuration').inputValue(),
  )
  assert.equal(before.num_speculative_tokens, 7)
  before.title = 'Qwen fast edited'
  await editor
    .getByLabel('Recipe configuration')
    .fill(JSON.stringify(before, null, 2))
  await editor
    .getByRole('button', { name: 'Save configuration', exact: true })
    .click()
  await editor.waitFor({ state: 'hidden' })
  await page
    .getByRole('heading', { name: 'Qwen fast edited', exact: true })
    .waitFor()
  await page.screenshot({
    path:
      (process.env.DGXKIT_SCREENSHOT_DIR || '/private/tmp') +
      '/dgxkit-recipes.png',
  })
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 1000 })
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    )
    assert.equal(overflow, false, `Recipes overflow at ${width}`)
  }
  await page.goto(preview)
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 1000 })
    await page.locator('.catalog-model').waitFor()
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    )
    assert.equal(overflow, false, `Models overflow at ${width}`)
  }
  assert.deepEqual(errors, [])
  assert.deepEqual(starts, [])
  console.log(
    JSON.stringify({
      modelGrouping: true,
      compatibleRecipeSelection: true,
      folderPersistence: true,
      separateFolderTrees: true,
      recipeEdit: true,
      responsiveWidths: [320, 768, 1024, 1440],
      consoleErrors: errors,
      modelStarts: starts,
    }),
  )
  await browser.close()
})().catch((e) => {
  console.error(e)
  process.exit(1)
})
