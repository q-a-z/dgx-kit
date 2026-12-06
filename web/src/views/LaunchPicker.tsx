import { useEffect, useState } from "react";
import { api, fmtNum } from "../api";
import {
  type CatalogModel,
  type LaunchOptions,
  type LaunchTarget,
  catalogChanged,
} from "../catalog";
import { ENGINES } from "../fleet";
import { Modal } from "../components/Confirm";
import { go, href, select } from "../nav";
import { launchMessage } from "./launch-status";

export function LaunchPicker({
  readonly,
  onChanged,
}: {
  readonly: boolean;
  onChanged: () => void;
}) {
  const [target, setTarget] = useState<LaunchTarget | null>(null);
  const [options, setOptions] = useState<LaunchOptions | null>(null);
  const [engine, setEngine] = useState("");
  const [recipe, setRecipe] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const on = (event: Event) => {
      setOptions(null);
      setError(null);
      setEngine("");
      setRecipe("");
      setTarget((event as CustomEvent<LaunchTarget>).detail);
    };
    window.addEventListener("dgxkit:launch", on);
    return () => window.removeEventListener("dgxkit:launch", on);
  }, []);
  useEffect(() => {
    if (!target) return;
    let cancelled = false;
    const load = async () => {
      try {
        let id = target.model_id;
        if (!id)
          id = (await api<CatalogModel[]>("/api/catalog")).find((m) =>
            m.recipe_ids.includes(target.recipe_id ?? ""),
          )?.id;
        if (!id)
          throw new Error("This recipe no longer belongs to a catalog model.");
        const data = await api<LaunchOptions>(
          `/api/catalog/${id}/launch-options`,
        );
        if (cancelled) return;
        const valid = data.recipes.filter(
          (r) => r.compatibility.status === "supported",
        );
        const chosen =
          data.recipes.find((r) => r.recipe_id === target.recipe_id) ??
          valid.find((r) => r.recipe_id === data.last_used_recipe_id) ??
          valid[0];
        setOptions(data);
        setEngine(
          chosen?.engine ??
            data.engines.find((e) => e.compatibility.status === "supported")
              ?.engine ??
            data.recipes[0]?.engine ??
            data.engines[0]?.engine ??
            "",
        );
        setRecipe(chosen?.recipe_id ?? "");
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, [target]);
  const chosen = options?.recipes.find(
    (r) => r.recipe_id === recipe && r.engine === engine,
  );
  const matching = options?.recipes.filter((r) => r.engine === engine) ?? [];
  const engineInfo = options?.engines.find((e) => e.engine === engine);
  const message = launchMessage(
    ENGINES[engine] ?? engine,
    engineInfo?.compatibility,
    matching.length,
    chosen,
  );
  const launch = async () => {
    if (
      !options ||
      !chosen ||
      readonly ||
      busy ||
      !chosen.readiness.ready ||
      chosen.compatibility.status !== "supported"
    )
      return;
    setBusy(true);
    setError(null);
    try {
      await api(`/api/catalog/${options.model.id}/start`, {
        method: "POST",
        json: { recipe_id: chosen.recipe_id, fingerprint: chosen.fingerprint },
      });
      setTarget(null);
      catalogChanged();
      onChanged();
      select(chosen.recipe_id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const create = () => {
    if (!options) return;
    setTarget(null);
    go({ page: "recipes", arg: `new:${options.model.id}:${engine}` });
  };
  return (
    <Modal
      open={!!target}
      onClose={() => !busy && setTarget(null)}
      title={options ? `Start ${options.model.title}` : "Start model"}
    >
      {!options && !error && <p role="status">Checking compatible recipes…</p>}
      {options && (
        <div className="catalog-form">
          <p className="muted">
            Choose how to run these weights. The model starts only when you
            press Start.
          </p>
          <label>
            Engine
            <select
              aria-label="Engine"
              value={engine}
              disabled={busy}
              onChange={(e) => {
                setEngine(e.target.value);
                setRecipe(
                  options.recipes.find(
                    (r) =>
                      r.engine === e.target.value &&
                      r.compatibility.status === "supported",
                  )?.recipe_id ??
                    options.recipes.find((r) => r.engine === e.target.value)
                      ?.recipe_id ??
                    "",
                );
              }}
            >
              <option value="">Choose a supported engine</option>
              {options.engines.map((e) => (
                <option key={e.engine} value={e.engine}>
                  {ENGINES[e.engine] ?? e.engine}
                  {` · ${options.recipes.filter((r) => r.engine === e.engine).length} recipes`}
                  {options.recipes.some((r) => r.engine === e.engine && r.nodes > 1)
                    ? ` · ${options.recipes.filter((r) => r.engine === e.engine && r.nodes > 1).length} TP2`
                    : ""}
                  {e.compatibility.status === "supported"
                    ? ""
                    : ` (${e.compatibility.status === "unknown" ? "not verified" : "unsupported"})`}
                </option>
              ))}
            </select>
          </label>
          <label>
            Recipe
            <select
              aria-label="Recipe"
              value={recipe}
              disabled={busy || !matching.length}
              onChange={(e) => setRecipe(e.target.value)}
            >
              <option value="">Choose a compatible recipe</option>
              {matching.map((r) => (
                <option key={r.recipe_id} value={r.recipe_id}>
                  {r.title.replace(/\s*[·-]\s*TP\d+\s*$/i, "")}{` · TP${r.nodes}`}
                  {r.compatibility.status !== "supported"
                    ? ` (${r.compatibility.status === "unknown" ? "not verified" : "unsupported"})`
                    : r.readiness.ready
                      ? ""
                      : " (not ready)"}
                </option>
              ))}
            </select>
          </label>
          {chosen && (
            <>
              <dl className="launch-details">
                <dt>Image</dt>
                <dd>
                  <code>{chosen.image}</code>
                </dd>
                <dt>Draft</dt>
                <dd>
                  {chosen.draft
                    ? `${chosen.draft} · ${chosen.draft_tokens} tokens`
                    : "None"}
                </dd>
                <dt>Context</dt>
                <dd>{chosen.context ? fmtNum(chosen.context) : "Automatic"}</dd>
                <dt>Topology</dt>
                <dd>{`TP${chosen.nodes} · ${chosen.nodes} ${chosen.nodes === 1 ? "node" : "nodes"}`}</dd>
              </dl>
              {chosen.readiness.problems.length > 0 && (
                <div role="status" className="warn">
                  <b>Not ready</b>
                  <ul>
                    {chosen.readiness.problems.map((p) => (
                      <li key={p}>{p}</li>
                    ))}
                  </ul>
                </div>
              )}
              {chosen.readiness.peer_check_pending && (
                <p className="muted">
                  Peer reachability and memory are checked again on Start.
                </p>
              )}
            </>
          )}
          {message && (
            <div
              role="status"
              className={
                chosen?.compatibility.status === "supported" ? "note" : "warn"
              }
            >
              <b>{message.heading}</b>
              <p>{message.body}</p>
            </div>
          )}
          <details>
            <summary>Compatibility details</summary>
            {options.engines
              .filter((e) => e.compatibility.status !== "supported")
              .map((e) => (
                <p key={e.engine}>
                  <b>
                    {ENGINES[e.engine] ?? e.engine}: {e.compatibility.status}.
                  </b>{" "}
                  {e.compatibility.reason}
                </p>
              ))}
            {options.recipes
              .filter((r) => r.compatibility.status !== "supported")
              .map((r) => (
                <p key={r.recipe_id}>
                  <b>{r.title}:</b> {r.compatibility.reason}
                </p>
              ))}
          </details>
          <a
            className="catalog-create-recipe"
            href={href({
              page: "recipes",
              arg: `new:${options.model.id}:${engine}`,
            })}
            aria-disabled={readonly || busy}
            onClick={(event) => {
              event.preventDefault();
              if (!readonly && !busy) create();
            }}
          >
            Create recipe
          </a>
        </div>
      )}
      {error && (
        <p role="alert" className="bad">
          {error}
        </p>
      )}
      <div className="row modal-actions">
        <button disabled={busy} autoFocus onClick={() => setTarget(null)}>
          Cancel
        </button>
        <button
          className="primary"
          disabled={
            readonly ||
            busy ||
            !chosen?.readiness.ready ||
            chosen.compatibility.status !== "supported"
          }
          onClick={launch}
        >
          {busy ? "Starting…" : "Start"}
        </button>
      </div>
    </Modal>
  );
}
