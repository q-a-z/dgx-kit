# Model catalog verification

The catalog is verified through fake-GPU API tests and a loopback browser fixture. These checks do not start models or launch benchmarks.

## Checks

- Python: 425 passed for release 0.2.0, including the preset metadata check. The suite uses fake GPUs, fake runners and temporary files. Socket-dependent fixtures require local socket permission in the desktop sandbox; the preset metadata check also requires access to Hugging Face.
- New catalog tests: model grouping and identity, revision/quantization/GGUF separation, raw recipe field/history preservation, cached inventory, folder persistence and cycle rejection, backend launch guards, stale edits, live publication preservation and read-only access.
- Frontend: TypeScript and production build passed. Oxlint reports no errors; existing warnings remain in the older dashboard components. New UI modules have no lint warnings.
- Browser: model grouping, compatible recipe selection, folder creation and persistence, independent folder trees, complete recipe editing and layouts at 320, 768, 1024 and 1440 pixels passed. No page errors and zero model start/stop requests were observed.

## Repeat the browser check safely

Build the frontend with `npm run build --prefix web`, then run:

```sh
.venv/bin/python -m tests.catalog_preview
```

This binds only `127.0.0.1:18852`, creates temporary fixture state, disables background controller jobs and uses a runner that raises on any model Start or Stop. It never uses Docker. Its responses carry `X-Dgxkit-Fixture: catalog-no-workloads`.

In another terminal, with Playwright available to Node:

```sh
DGXKIT_PREVIEW_URL=http://127.0.0.1:18852 node web/tests/registry.browser.cjs
```

`DGXKIT_PLAYWRIGHT_MODULE` can name an existing Playwright installation, and `DGXKIT_CHROMIUM_PATH` can select an existing Chromium executable. `DGXKIT_SCREENSHOT_DIR` selects the screenshot directory (default `/private/tmp`). The browser script refuses a non-loopback target or a server without the fixture safety marker. Stop the fixture server with Ctrl+C afterward.

## Compatibility boundaries

`dgxkit/capabilities.py` contains versioned, image-specific capability data and source pointers. Missing architecture, quantization, draft or image coverage produces an explicit Unknown result. Unsupported formats are rejected before image pulls, cluster preflight or container creation. This policy also guards the existing model Start endpoint.

The initial manifest covers a subset of the installed engine/image combinations, including the recovered universal image's reviewed vLLM and Qwen4 SGLang paths. Other combinations require additional reviewed capability entries. A Supported result describes configuration compatibility, not measured GPU inference stability or speed. No inference qualification was attempted for this UI change.

The model catalog is derived from existing recipes and cached disk inventory; existing YAML records are not rewritten during catalog discovery. Folder metadata is separate. Running publication preferences saved during recipe edits are keyed by container ID so they cannot affect a later instance. Explicit Publish/Unpublish clears that override and changes the live route as before.

The deployment also added regression cases for the Qwen3.8 Flash Next Velo architecture alias, legacy null metadata and disabling automatic startup speed checks. The focused catalog/API suite passes 20 cases. Both controllers set `DGXKIT_START_CHECKS=0`.
