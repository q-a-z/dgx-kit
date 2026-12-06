const { chromium } = require(
  process.env.DGXKIT_PLAYWRIGHT_MODULE || 'playwright',
)
const assert = require('node:assert/strict')
const fs = require('node:fs')

;(async () => {
  const base = process.env.DGXKIT_PREVIEW_URL || 'http://127.0.0.1:18852'
  assert.ok(
    ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(base).hostname),
  )
  const marker = await fetch(base + '/api/me')
  assert.equal(marker.headers.get('x-dgxkit-fixture'), 'catalog-no-workloads')
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.DGXKIT_CHROMIUM_PATH
      ? { executablePath: process.env.DGXKIT_CHROMIUM_PATH }
      : {}),
  })
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1100 },
  })
  const errors = [],
    workloads = [],
    mutations = []
  const shots = process.env.DGXKIT_SCREENSHOT_DIR || '/private/tmp'
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (r) => {
    if (r.method() === 'GET') return
    if (/\/(start|stop|bench)(\/|\?|$)/.test(r.url())) workloads.push(r.url())
    if (/\/organization\//.test(r.url())) mutations.push(r.url())
  })
  const request = async (path, method, json) => {
    const response = await page.request.fetch(base + path, {
      method,
      data: json,
    })
    assert.ok(response.ok(), await response.text())
    return response.json()
  }
  await page.goto(base)
  await page.getByRole('button', { name: 'Memory map', exact: true }).click()
  await page.locator('.map').waitFor()
  await page.evaluate(() => document.fonts.ready)
  const originalGeometry = await page
    .locator('header,.system,.map-top,.map')
    .evaluateAll((es) =>
      es.map((e) => ({
        class: e.className,
        x: e.getBoundingClientRect().x,
        y: e.getBoundingClientRect().y,
        width: e.getBoundingClientRect().width,
        height: e.getBoundingClientRect().height,
      })),
    )
  if (process.env.DGXKIT_BEFORE_GEOMETRY) {
    assert.deepEqual(
      originalGeometry,
      JSON.parse(fs.readFileSync(process.env.DGXKIT_BEFORE_GEOMETRY)),
      'Top/map geometry must match before the catalogue changes',
    )
  }
  for (const recipe of await request('/api/recipes', 'GET')) {
    if (recipe.name.startsWith('folder-fixture-'))
      await request('/api/recipes/' + recipe.name, 'DELETE')
  }
  const saved = (await request('/api/recipes', 'GET')).find(
    (r) => r.name === 'qwen-fast',
  )
  const extraName = 'folder-fixture-' + Date.now()
  await request('/api/models', 'POST', {
    ...saved,
    name: extraName,
    revision: extraName,
  })
  await page.reload()
  await page.getByRole('button', { name: 'All models', exact: true }).waitFor()
  await page.waitForFunction(
    () => document.querySelectorAll('.catalog-model').length === 2,
  )
  assert.equal(
    await page
      .locator('.catalog-model-facts')
      .first()
      .locator(':scope > span')
      .count(),
    3,
  )
  assert.equal(await page.locator('.catalog-model button').count(), 0)
  const name = 'Drag folder ' + Date.now()
  await page.getByRole('button', { name: 'New folder', exact: true }).click()
  assert.equal(
    await page.getByLabel('Parent folder', { exact: true }).count(),
    0,
  )
  await page.getByLabel('New folder name').fill(name)
  await page.getByRole('button', { name: 'Save folder', exact: true }).click()
  const target = page.getByRole('button', { name, exact: true })
  await target.waitFor()
  const org = await request('/api/organization/models', 'GET')
  const folder = org.folders.find((f) => f.name === name)
  assert.ok(org.folders.every((f) => f.parent_id === null))
  const nested = await page.request.post(
    base + '/api/organization/models/folders',
    { data: { name: 'No nesting', parent_id: folder.id } },
  )
  assert.equal(nested.status(), 422)
  await page.locator('.catalog-model').nth(0).click()
  await page
    .locator('.catalog-model')
    .nth(1)
    .click({ modifiers: ['ControlOrMeta'] })
  assert.equal(await page.locator('.catalog-model.selected').count(), 2)
  await page.locator('.catalog-model').first().dragTo(target)
  await page.getByRole('button', { name: 'Undo move', exact: true }).waitFor()
  let assignments = (await request('/api/organization/models', 'GET')).items
  const ids = await page
    .locator('.catalog-model')
    .evaluateAll((es) => es.map((e) => e.dataset.modelId))
  assert.ok(ids.every((id) => assignments[id] === folder.id))
  await target.click()
  await page.reload()
  await page.getByRole('button', { name, exact: true }).click()
  assert.equal(await page.locator('.catalog-model').count(), 2)
  await page.locator('.catalog-model').first().click()
  await page
    .locator('.catalog-model')
    .nth(1)
    .click({ modifiers: ['ControlOrMeta'] })
  await page
    .locator('.catalog-model')
    .first()
    .dragTo(page.getByRole('button', { name: 'Unfiled', exact: true }))
  await page.getByRole('button', { name: 'Undo move', exact: true }).waitFor()
  await page.waitForFunction(
    () => document.querySelectorAll('.catalog-model').length === 0,
  )
  await page.getByRole('button', { name: 'Undo move', exact: true }).click()
  await page.waitForFunction(
    () => document.querySelectorAll('.catalog-model').length === 2,
  )
  assignments = (await request('/api/organization/models', 'GET')).items
  assert.ok(ids.every((id) => assignments[id] === folder.id))
  await page.getByRole('button', { name: 'Edit folder', exact: true }).click()
  await page.getByLabel('Folder name', { exact: true }).fill(name + ' renamed')
  await page.getByRole('button', { name: 'Save folder', exact: true }).click()
  await page
    .getByRole('button', { name: name + ' renamed', exact: true })
    .waitFor()
  await page.getByRole('button', { name: 'Delete folder', exact: true }).click()
  await page
    .getByRole('dialog')
    .getByRole('button', { name: 'Delete folder', exact: true })
    .click()
  await page.waitForFunction(
    () => document.querySelectorAll('.catalog-model').length === 2,
  )
  await page
    .getByRole('button', { name: name + ' renamed', exact: true })
    .waitFor({ state: 'hidden' })
  assignments = (await request('/api/organization/models', 'GET')).items
  assert.ok(ids.every((id) => assignments[id] === null))
  await page.getByRole('button', { name: 'All models', exact: true }).click()
  await page.locator('.catalog-model').first().click()
  await page.getByRole('button', { name: 'Choose recipe', exact: true }).click()
  await page.getByRole('dialog').getByLabel('Engine', { exact: true }).waitFor()
  await page
    .getByRole('dialog')
    .getByRole('button', { name: 'Cancel', exact: true })
    .click()
  await page.screenshot({
    path: shots + '/flat-folders-dashboard.png',
    fullPage: true,
  })
  assert.deepEqual(
    await page.locator('header,.system,.map-top,.map').evaluateAll((es) =>
      es.map((e) => ({
        class: e.className,
        x: e.getBoundingClientRect().x,
        y: e.getBoundingClientRect().y,
        width: e.getBoundingClientRect().width,
        height: e.getBoundingClientRect().height,
      })),
    ),
    originalGeometry,
  )
  await request('/api/recipes/' + extraName, 'DELETE')
  const beforeReadonly = mutations.length
  await page.route('**/api/me', async (route) => {
    const response = await route.fetch()
    await route.fulfill({
      response,
      json: { ...(await response.json()), readonly: true },
    })
  })
  await page.reload()
  await page.locator('.catalog-model').first().waitFor()
  assert.equal(
    await page.locator('.catalog-model').first().getAttribute('draggable'),
    'false',
  )
  assert.equal(
    await page
      .getByRole('button', { name: 'New folder', exact: true })
      .isDisabled(),
    true,
  )
  await page.locator('.catalog-model').first().click()
  assert.equal(
    await page
      .getByRole('button', { name: 'Move to folder', exact: true })
      .isDisabled(),
    true,
  )
  assert.equal(
    await page
      .getByRole('button', { name: 'Choose recipe', exact: true })
      .isDisabled(),
    true,
  )
  assert.equal(mutations.length, beforeReadonly)
  assert.deepEqual(errors, [])
  assert.deepEqual(workloads, [])
  console.log(
    JSON.stringify({
      flatFolders: true,
      dragAndDrop: true,
      multiSelection: true,
      persistence: true,
      undo: true,
      readOnly: true,
      unchangedTopAndMap: true,
      consoleErrors: errors,
      workloads,
    }),
  )
  await browser.close()
})().catch((e) => {
  console.error(e)
  process.exit(1)
})
