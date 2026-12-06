import assert from "node:assert/strict";
import { readFile, writeFile, unlink, mkdir } from "node:fs/promises";
import ts from "typescript";
const cache = new URL("../node_modules/.cache/", import.meta.url);
await mkdir(cache, { recursive: true });
const module = new URL("model-presentation-check.mjs", cache);
await writeFile(
  module,
  ts.transpileModule(
    await readFile(
      new URL("../src/views/model-presentation.ts", import.meta.url),
      "utf8",
    ),
    { compilerOptions: { module: ts.ModuleKind.ESNext } },
  ).outputText,
);
try {
  const { modelDisplayName } = await import(module.href);
  const original = "huihui-qwen36-35b-a3b-nvfp4-fp8head";
  assert.equal(modelDisplayName(original), "Huihui · Qwen3.6 35B A3B");
  assert.equal(original, "huihui-qwen36-35b-a3b-nvfp4-fp8head");
  assert.equal(
    modelDisplayName("kitaniai-qwen4-35b-a3b-uncensored-nvfp4"),
    "Kitaniai · Qwen4 35B A3B uncensored",
  );
  assert.equal(
    modelDisplayName("Qwen3.8-Flash-Next-exl3-3.05bpw-heretic"),
    "Qwen3.8 Flash Next Heretic",
  );
  assert.equal(modelDisplayName("custom-model-123b"), "Custom model 123B");
  console.log("5 model presentation checks passed; no network or workloads.");
} finally {
  await unlink(module);
}
