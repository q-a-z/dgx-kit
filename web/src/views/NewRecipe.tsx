import { useState } from "react";
import { api } from "../api";
import type { CatalogModel, LaunchOptions } from "../catalog";
import { Modal } from "../components/Confirm";
import { KvCalculator } from "../components/KvCalculator";
import { ENGINES } from "../fleet";
import { usePoll } from "../usePoll";
import type { BookRecipe } from "./Recipes";

export function NewRecipe({
  open,
  onClose,
  readonly,
  models,
  loadingModels = false,
  modelError,
  initialModel,
  initialEngine,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  readonly: boolean;
  models: CatalogModel[];
  loadingModels?: boolean;
  modelError?: string | null;
  initialModel?: string;
  initialEngine?: string;
  onCreated: (r: BookRecipe) => void;
}) {
  const [model, setModel] = useState(initialModel ?? "");
  const [engine, setEngine] = useState(initialEngine || "vllm");
  const [name, setName] = useState("");
  const [image, setImage] = useState("");
  const [context, setContext] = useState<number | null>(null);
  const [requests, setRequests] = useState(2);
  const [kvType, setKvType] = useState("auto");
  const [kvBytes, setKvBytes] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const options = usePoll<LaunchOptions>(
    `/api/catalog/${model}/launch-options?check_ready=false`,
    30000,
    open && !!model,
  );
  const images = usePoll<{ default: string; choices: string[] }>(
    `/api/images/choices/${engine}`,
    30000,
    open,
  );
  const create = async () => {
    if (readonly || !model || busy) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api<BookRecipe>("/api/recipes", {
        method: "POST",
        json: {
          model_id: model,
          name: name.trim(),
          engine,
          image: image || null,
          max_context: context,
          min_concurrency: requests,
          kv_cache_dtype: kvType,
          kv_cache_bytes: kvBytes,
        },
      });
      onCreated(r);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const support = options.data?.engines.find(
    (e) => e.engine === engine,
  )?.compatibility;
  return (
    <Modal open={open} onClose={() => !busy && onClose()} title="New recipe">
      <div className="catalog-form">
        {modelError && <p role="alert" className="bad">{modelError}</p>}
        <label>
          Model
          <select
            aria-label="Model"
            disabled={loadingModels}
            aria-busy={loadingModels}
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            <option value="">{loadingModels ? "Loading models…" : "Choose a model"}</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.title} · {m.quantization ?? m.format}
              </option>
            ))}
          </select>
        </label>
        <label>
          Recipe name
          <input
            autoFocus
            value={name}
            maxLength={64}
            placeholder="e.g. qwen-single-draft7"
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label>
          Engine
          <select
            value={engine}
            onChange={(e) => {
              setEngine(e.target.value);
              setImage("");
            }}
          >
            {Object.entries(ENGINES)
              .filter(
                ([key]) => !["laya", "lev", "bekko", "deberta"].includes(key),
              )
              .map(([key, title]) => (
                <option key={key} value={key}>
                  {title}
                </option>
              ))}
          </select>
        </label>
        <label>
          Image
          <select value={image} onChange={(e) => setImage(e.target.value)}>
            <option value="">
              Engine default{images.data ? ` (${images.data.default})` : ""}
            </option>
            {images.data?.choices.map((i) => (
              <option key={i} value={i}>
                {i}
              </option>
            ))}
          </select>
        </label>
        <label>Max context<input aria-label="Max context" type="number" min="1" value={context ?? ""} placeholder="From model, capped at 32K" onChange={(e) => setContext(e.target.value === "" ? null : Number(e.target.value))} /></label>
        <label>Concurrent requests<input aria-label="Concurrent requests" type="number" min="0.5" step="0.5" value={requests} onChange={(e) => setRequests(Number(e.target.value))} /></label>
        <label>KV cache type<select aria-label="KV cache type" value={kvType} onChange={(e) => setKvType(e.target.value)}><option value="auto">auto</option><option value="bf16">bf16</option><option value="fp16">fp16</option><option value="fp8">fp8</option></select></label>
        <KvCalculator modelId={model} settings={{ engine, max_context: context, min_concurrency: requests, kv_cache_dtype: kvType, kv_cache_bytes: kvBytes }} onApply={setKvBytes} disabled={readonly || busy} />
        {support && (
          <p className="muted">
            Default image: {support.status}. {support.reason} You can save a
            draft recipe; compatibility is checked again before launch.
          </p>
        )}
        {error && (
          <p role="alert" className="bad">
            {error}
          </p>
        )}
        <div className="row modal-actions">
          <button disabled={busy} onClick={onClose}>
            Cancel
          </button>
          <button
            className="primary"
            disabled={readonly || busy || !model || !name.trim() || (context != null && context < 1) || requests <= 0}
            onClick={create}
          >
            {busy ? "Creating…" : "Create and edit"}
          </button>
        </div>
      </div>
    </Modal>
  );
}
