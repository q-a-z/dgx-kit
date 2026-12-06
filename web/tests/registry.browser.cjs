const { chromium } = require(
  process.env.DGXKIT_PLAYWRIGHT_MODULE || "playwright",
);
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async () => {
  const base = process.env.DGXKIT_PREVIEW_URL || "http://127.0.0.1:18965";
  assert.ok(
    ["127.0.0.1", "localhost", "[::1]"].includes(new URL(base).hostname),
  );
  assert.equal(
    (await fetch(base + "/api/me")).headers.get("x-dgxkit-fixture"),
    "catalog-no-workloads",
  );
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.DGXKIT_CHROMIUM_PATH
      ? { executablePath: process.env.DGXKIT_CHROMIUM_PATH }
      : {}),
  });
  const page = await browser.newPage({
    viewport: { width: 1536, height: 1100 },
  });
  const errors = [],
    workloads = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (
      r.method() !== "GET" &&
      /\/(start|stop|bench)(\/|$)/.test(new URL(r.url()).pathname)
    )
      workloads.push(r.url());
  });
  const request = async (path, method = "GET", data) => {
    const response = await page.request.fetch(base + "/api/" + path, {
      method,
      data,
    });
    assert.ok(response.ok(), await response.text());
    return response.json();
  };
  for (const recipe of await request("recipes"))
    if (recipe.name.startsWith("registry-"))
      await request("recipes/" + recipe.name, "DELETE");
  for (const folder of (await request("organization/models")).folders)
    if (["Active", "Work", "Safety"].includes(folder.name))
      await request("organization/models/folders/" + folder.id, "DELETE");
  const original = (await request("recipes")).find(
    (r) => r.name === "qwen-fast",
  );
  for (let i = 0; i < 3; i++)
    await request("models", "POST", {
      ...original,
      name: "registry-fixture-" + i,
      revision: "registry-" + i,
    });
  const active = await request("organization/models/folders", "POST", {
    name: "Active",
  });
  const work = await request("organization/models/folders", "POST", {
    name: "Work",
  });
  const destination = await request("organization/models/folders", "POST", {
    name: "Safety",
  });
  await request("organization/models/default-folder", "PUT", {
    folder_id: active.id,
  });
  const models = await request("catalog");
  assert.equal(models.length, 4);
  const workerId = models[0].id;
  await page.route("**/api/catalog", async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    await route.fulfill({
      json: data.map((m) =>
        m.id === workerId
          ? {
              ...m,
              instances: [
                {
                  recipe_id: m.recipe_ids[0],
                  role: "worker",
                  state: "running",
                },
              ],
            }
          : m,
      ),
    });
  });
  await page.addInitScript(() =>
    localStorage.setItem("dgxkit.catalog-view", "map"),
  );
  const chooseFolder = async (name) => {
    await page.getByLabel("Choose model folder", { exact: true }).click();
    await page
      .locator(".catalog-folder-popover")
      .getByRole("button", { name, exact: true })
      .click();
  };
  await page.goto(base);
  await page.locator(".catalog-registry").waitFor();
  await page.waitForFunction(
    () => document.querySelectorAll(".catalog-model").length === 1,
  );
  assert.match(
    await page.getByLabel("Choose model folder", { exact: true }).innerText(),
    /Active/,
  );
  await chooseFolder("All models");
  assert.equal(await page.locator(".catalog-model").count(), 4);
  const geometry = await page.locator(".catalog-model").evaluateAll((es) =>
    es.map((e) => {
      const r = e.getBoundingClientRect();
      return {
        x: r.x,
        height: r.height,
        overflow: e.scrollWidth > e.clientWidth,
      };
    }),
  );
  assert.equal(new Set(geometry.map((r) => r.x)).size, 2);
  assert.ok(
    geometry.every((r) => r.height === 34 && !r.overflow),
    JSON.stringify(geometry),
  );
  await page.locator(".catalog-model input").nth(0).check();
  await page.locator(".catalog-model input").nth(1).check();
  await page.getByRole("button", { name: "Move to…", exact: true }).click();
  await page.getByLabel("Move selected models to folder").selectOption(work.id);
  await page.getByRole("button", { name: "Undo move", exact: true }).waitFor();
  let org = await request("organization/models");
  assert.equal(
    Object.values(org.items).filter((id) => id === work.id).length,
    2,
  );
  await page.getByRole("button", { name: "Undo move", exact: true }).click();
  await page.getByText("Move undone.", { exact: true }).waitFor();
  org = await request("organization/models");
  assert.equal(
    Object.values(org.items).filter((id) => id === work.id).length,
    0,
  );
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  await page.getByLabel("Choose model folder", { exact: true }).click();
  await page
    .locator(".catalog-model")
    .first()
    .dragTo(
      page
        .locator(".catalog-folder-popover")
        .getByRole("button", { name: "Safety", exact: true }),
    );
  await page.getByRole("button", { name: "Undo move", exact: true }).waitFor();
  org = await request("organization/models");
  assert.equal(
    Object.values(org.items).filter((id) => id === destination.id).length,
    1,
  );
  await chooseFolder("Safety");
  assert.equal(await page.locator(".catalog-model").count(), 1);
  const modelId = await page
    .locator(".catalog-model")
    .getAttribute("data-model-id");
  await page.locator(".catalog-model-name").click();
  let modal = page.getByRole("dialog");
  await modal.getByLabel("Engine", { exact: true }).waitFor();
  await modal.locator("h3").click();
  assert.ok(await modal.isVisible(), "inside click stays open");
  await page.mouse.click(10, 100);
  assert.equal(await page.getByRole("dialog").count(), 0, "backdrop closes");
  await page.locator(".catalog-model-name").click();
  await page.keyboard.press("Escape");
  assert.equal(await page.getByRole("dialog").count(), 0);
  await page.locator(".catalog-model-name").click();
  await page.getByRole("button", { name: "Close dialog", exact: true }).click();
  assert.equal(await page.getByRole("dialog").count(), 0);
  await page.locator(".catalog-model-name").click();
  await page.getByRole("link", { name: "Create recipe", exact: true }).click();
  modal = page.getByRole("dialog");
  await modal
    .getByRole("heading", { name: "New recipe", exact: true })
    .waitFor();
  await page.waitForFunction(
    (id) =>
      document.querySelector('dialog[open] select[aria-label="Model"]')
        ?.value === id,
    modelId,
  );
  assert.equal(
    await modal.getByLabel("Model", { exact: true }).inputValue(),
    modelId,
  );
  const recipeName = "registry-created-" + Date.now();
  await modal.getByLabel("Recipe name", { exact: true }).fill(recipeName);
  await modal
    .getByRole("button", { name: "Create and edit", exact: true })
    .click();
  await page.waitForFunction(
    (name) => document.body.textContent.includes(name),
    recipeName,
  );
  assert.equal(
    (await request("recipes")).find((r) => r.name === recipeName).model_id,
    modelId,
  );
  await page.getByRole("button", { name: "Close dialog", exact: true }).click();
  await page.goto(base);
  await page.locator(".catalog-model").first().waitFor();
  for (const width of [1024, 768, 390]) {
    await page.setViewportSize({ width, height: 1100 });
    await chooseFolder("All models");
    const items = await page.locator(".catalog-model").evaluateAll((es) =>
      es.map((e) => ({
        x: e.getBoundingClientRect().x,
        overflow: e.scrollWidth > e.clientWidth,
      })),
    );
    assert.equal(new Set(items.map((r) => r.x)).size, width > 760 ? 2 : 1);
    assert.ok(items.every((r) => !r.overflow));
  }
  await page.setViewportSize({ width: 1536, height: 1100 });
  await page.route("**/api/me", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      json: { ...(await response.json()), readonly: true },
    });
  });
  await page.reload();
  await page.locator(".catalog-model").first().waitFor();
  assert.equal(
    await page.locator(".catalog-model").first().getAttribute("draggable"),
    "false",
  );
  await page.locator(".catalog-model-name").first().click();
  await page
    .getByRole("link", { name: "Create recipe", exact: true })
    .waitFor();
  assert.equal(
    await page
      .getByRole("link", { name: "Create recipe", exact: true })
      .getAttribute("aria-disabled"),
    "true",
  );
  assert.ok(
    await page.getByRole("button", { name: "Start", exact: true }).isDisabled(),
  );
  assert.deepEqual(errors, []);
  assert.deepEqual(workloads, []);
  const report = {
    twoColumns: true,
    compactRows: true,
    workerActive: true,
    folderFilter: true,
    multiMoveUndo: true,
    dragAndDrop: true,
    modalBackdrop: true,
    modalEscape: true,
    modalClose: true,
    createRecipeWithModel: true,
    persistedRecipe: true,
    responsive: true,
    readonly: true,
    errors,
    workloads,
  };
  if (process.env.DGXKIT_REPORT_PATH)
    fs.writeFileSync(
      process.env.DGXKIT_REPORT_PATH,
      JSON.stringify(report, null, 2),
    );
  await browser.close();
  console.log(JSON.stringify(report));
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
