import {
  useEffect,
  useRef,
  useState,
  type DragEvent,
  type MouseEvent,
} from "react";
import { api, fmtBytes, type Download, type Snapshot } from "../api";
import {
  catalogChanged,
  chooseRecipe,
  type CatalogModel,
  type Organization,
} from "../catalog";
import {
  DownloadActions,
  ModelActions,
  type Tab,
} from "../components/ModelActions";
import { MODEL_DRAG_TYPE, VirtualFolders } from "../components/VirtualFolders";
import { Icon } from "../components/Icon";
import { modelDisplayName } from "./model-presentation";
import { ENGINES, stateText, type Entry } from "../fleet";
import type { Alert } from "../health";
import { go, RUN, select } from "../nav";
import { usePoll } from "../usePoll";
import "./model-catalog.css";

type FolderModel = CatalogModel & {
  serviceEntry?: Entry;
  externalEntry?: Entry;
};

type MovedModel = { id: string; before: string | null; after: string | null };

/** catalogue organization is independent of the serving instance selected on the map. */
export function CatalogList({
  switcher,
  entries,
  orphans,
  readonly,
  onOpen,
  onChanged,
}: {
  switcher: React.ReactNode;
  entries: Entry[];
  orphans: Download[];
  readonly: boolean;
  selected?: string;
  history?: Snapshot[];
  alerts?: Alert[];
  free?: number;
  onOpen: (name: string, tab: Tab) => void;
  onChanged: () => void;
}) {
  const models = usePoll<CatalogModel[]>("/api/catalog", 10000);
  const folders = usePoll<Organization>("/api/organization/models", 10000);
  const [folder, setFolder] = useState("default");
  const [find, setFind] = useState("");
  const [selection, setSelection] = useState<Set<string>>(new Set());
  const [showDetails, setShowDetails] = useState(false);
  const [moving, setMoving] = useState(false);
  const [moveMenu, setMoveMenu] = useState(false);
  const [undo, setUndo] = useState<MovedModel[]>([]);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState<string | null>(null);
  const anchor = useRef<string | null>(null);
  const moveLock = useRef(false);
  const folderPicker = useRef<HTMLDetailsElement>(null);
  const placeFolderMenu = () => {
    const picker = folderPicker.current;
    if (!picker?.open) return;
    const menu = picker.querySelector<HTMLElement>(".catalog-folder-popover");
    const summary = picker.querySelector("summary");
    if (!menu || !summary) return;
    const bounds = summary.getBoundingClientRect();
    const below = window.innerHeight - bounds.bottom - 14;
    const above = bounds.top - 14;
    const upward = below < 240 && above > below;
    menu.style.maxHeight = `${Math.max(0, Math.min(420, upward ? above : below))}px`;
    menu.style.left = `${Math.max(12, Math.min(bounds.left, window.innerWidth - menu.offsetWidth - 12))}px`;
    menu.style.top = upward ? "auto" : `${bounds.bottom + 6}px`;
    menu.style.bottom = upward ? `${window.innerHeight - bounds.top + 6}px` : "auto";
  };
  useEffect(() => {
    window.addEventListener("resize", placeFolderMenu);
    document.addEventListener("scroll", placeFolderMenu, true);
    return () => {
      window.removeEventListener("resize", placeFolderMenu);
      document.removeEventListener("scroll", placeFolderMenu, true);
    };
  }, []);
  useEffect(() => {
    const close = (event: PointerEvent) => {
      if ((event.target as Element).closest?.(".catalog-model")) return;
      if (
        folderPicker.current &&
        !folderPicker.current.contains(event.target as Node)
      )
        folderPicker.current.open = false;
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && folderPicker.current?.open) {
        folderPicker.current.open = false;
        folderPicker.current.querySelector("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", escape);
    };
  }, []);
  const reload = () => {
    models.reload();
    folders.reload();
    onChanged();
  };
  const refreshModels = models.reload;
  const refreshFolders = folders.reload;
  useEffect(() => {
    const refresh = () => {
      refreshModels();
      refreshFolders();
    };
    window.addEventListener("dgxkit:catalog-changed", refresh);
    return () => window.removeEventListener("dgxkit:catalog-changed", refresh);
  }, [refreshModels, refreshFolders]);
  const artifactRows: FolderModel[] = (models.data ?? []).map((model) => ({
    ...model,
    serviceEntry: entries.find(
      (entry) =>
        entry.service?.name === "deberta" &&
        model.title.toLowerCase() === "deberta-v3-base-prompt-injection-v2",
    ),
  }));
  const serviceRows: FolderModel[] = entries
    .filter(
      (entry) =>
        entry.service &&
        !artifactRows.some((model) => model.serviceEntry?.name === entry.name),
    )
    .map((entry) => ({
      id: `service:${entry.name}`,
      title: entry.service!.title,
      repo: "",
      path: null,
      revision: null,
      format: "",
      quantization: null,
      gguf_file: null,
      architecture: null,
      size_bytes: 0,
      downloaded: true,
      recipe_ids: [],
      folder_id: null,
      instances: [],
      serviceEntry: entry,
    }));
  const externalRows: FolderModel[] = entries
    .filter((entry) => !entry.managed && !entry.service)
    .map((entry) => ({
      id: `external:${entry.name}`,
      title: entry.ext?.served_name || entry.ext?.model || entry.name,
      repo: "",
      path: null,
      revision: null,
      format: "",
      quantization: null,
      gguf_file: null,
      architecture: null,
      size_bytes: 0,
      downloaded: true,
      recipe_ids: [],
      folder_id: null,
      instances: [],
      externalEntry: entry,
    }));
  const rows = [...artifactRows, ...serviceRows, ...externalRows];
  const organization = folders.data;
  const membership = (model: CatalogModel) =>
    organization && model.id in organization.items
      ? organization.items[model.id]
      : model.folder_id;
  const requestedFolder =
    folder === "default" ? (organization?.default_folder_id ?? "all") : folder;
  const activeFolder = organization?.folders.some(
    (f) => f.id === requestedFolder,
  )
    ? requestedFolder
    : requestedFolder === "unfiled"
      ? "unfiled"
      : "all";
  const activeView = organization?.folders.find(
    (f) => f.name.toLowerCase() === "active",
  );
  const activeOnly = !!activeView && activeFolder === activeView.id;
  const isRunning = (model: FolderModel) =>
    model.instances.some(
      (instance) => instance.role === "worker" && instance.state === "running",
    ) ||
    (!!model.externalEntry && model.externalEntry.state === "running") ||
    entries.some(
      (entry) =>
        entry.state === "running" &&
        (model.serviceEntry
          ? entry.name === model.serviceEntry.name
          : model.recipe_ids.includes(entry.name)),
    );
  const shown = rows.filter(
    (m) =>
      (activeOnly
        ? isRunning(m)
        : activeFolder === "all" ||
          (activeFolder === "unfiled"
            ? !membership(m)
            : membership(m) === activeFolder)) &&
      [m.title, modelDisplayName(m.title), m.quantization, m.format]
        .join(" ")
        .toLowerCase()
        .includes(find.trim().toLowerCase()),
  );
  const selectedModels = rows.filter((m) => selection.has(m.id));
  const current = selectedModels.length === 1 ? selectedModels[0] : null;
  const counts: Record<string, number> = { all: rows.length, unfiled: 0 };
  rows.forEach((m) => {
    const id = membership(m) ?? "unfiled";
    counts[id] = (counts[id] ?? 0) + 1;
  });
  if (activeView) counts[activeView.id] = rows.filter(isRunning).length;
  const selectFolder = (id: string) => {
    setFolder(id);
    if (folderPicker.current) folderPicker.current.open = false;
    setFind("");
    setSelection(new Set());
    setShowDetails(false);
    setMoveMenu(false);
  };
  const pick = (e: MouseEvent, model: CatalogModel) => {
    setSelection((previous) => {
      if (e.shiftKey && anchor.current) {
        const ids = shown.map((m) => m.id),
          start = ids.indexOf(anchor.current),
          end = ids.indexOf(model.id);
        if (start >= 0)
          return new Set([
            ...previous,
            ...ids.slice(Math.min(start, end), Math.max(start, end) + 1),
          ]);
      }
      anchor.current = model.id;
      const next = new Set(previous);
      if (next.has(model.id)) next.delete(model.id);
      else next.add(model.id);
      return next;
    });
    setShowDetails(false);
    setMoveMenu(false);
  };
  const drag = (e: DragEvent, model: FolderModel) => {
    if (readonly || moving || model.externalEntry) {
      e.preventDefault();
      return;
    }
    const ids = selection.has(model.id)
      ? selectedModels.map((m) => m.id)
      : [model.id];
    setSelection(new Set(ids));
    e.dataTransfer.setData(MODEL_DRAG_TYPE, JSON.stringify(ids));
    e.dataTransfer.effectAllowed = "move";
  };
  const assign = (id: string, destination: string | null) =>
    api(`/api/organization/models/items/${encodeURIComponent(id)}`, {
      method: "PUT",
      json: { folder_id: destination },
    });
  const move = async (ids: string[], destination: string | null) => {
    if (
      readonly ||
      moveLock.current ||
      !organization ||
      (destination !== null &&
        !organization.folders.some(
          (f) => f.id === destination && f.id !== activeView?.id,
        ))
    )
      return;
    const changes = rows.filter(
      (m) =>
        !m.externalEntry && ids.includes(m.id) && membership(m) !== destination,
    );
    if (!changes.length) return;
    if (folderPicker.current) folderPicker.current.open = false;
    moveLock.current = true;
    setMoving(true);
    setError(null);
    setUndo([]);
    setNotice("");
    setMoveMenu(false);
    const completed: MovedModel[] = [];
    const failures: string[] = [];
    for (const model of changes) {
      try {
        await assign(model.id, destination);
        completed.push({
          id: model.id,
          before: membership(model),
          after: destination,
        });
      } catch (e) {
        failures.push(`${model.title}: ${(e as Error).message}`);
      }
    }
    setUndo(completed);
    if (completed.length)
      setNotice(
        `${completed.length} ${completed.length === 1 ? "model moved" : "models moved"}.`,
      );
    setError(failures.length ? failures.join(" ") : null);
    moveLock.current = false;
    setMoving(false);
    catalogChanged();
    reload();
  };
  const undoMove = async () => {
    if (readonly || moveLock.current || !undo.length) return;
    moveLock.current = true;
    setMoving(true);
    setError(null);
    const pending: MovedModel[] = [];
    try {
      const latest = await api<Organization>("/api/organization/models");
      for (const change of undo) {
        if (latest.items[change.id] !== change.after) {
          pending.push(change);
          continue;
        }
        try {
          await assign(
            change.id,
            latest.folders.some((f) => f.id === change.before)
              ? change.before
              : null,
          );
        } catch {
          pending.push(change);
        }
      }
      setUndo(pending);
      setNotice(
        pending.length
          ? "Some models could not be restored; their folder may have changed. Retry or move them manually."
          : "Move undone.",
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      moveLock.current = false;
      setMoving(false);
      catalogChanged();
      reload();
    }
  };
  const folderName =
    activeFolder === "all"
      ? "All models"
      : activeFolder === "unfiled"
        ? "Unfiled"
        : (organization?.folders.find((item) => item.id === activeFolder)
            ?.name ?? "All models");
  const openModel = (model: FolderModel) => {
    if (folderPicker.current) folderPicker.current.open = false;
    const entry = model.serviceEntry ?? model.externalEntry;
    if (entry) onOpen(entry.name, "live");
    else chooseRecipe({ model_id: model.id });
  };
  const half = Math.ceil(shown.length / 2);
  const columns = shown.length
    ? [shown.slice(0, half), ...(shown.length > 1 ? [shown.slice(half)] : [])]
    : [];
  return (
    <nav
      className="rail catalog-rail compact-catalog catalog-registry"
      aria-label="Models"
    >
      {switcher}
      <div className="catalog-toolbar">
        <h2>
          Models{" "}
          <small className="muted">{models.data ? rows.length : "…"}</small>
        </h2>
        <label className="catalog-search">
          <Icon name="search" />
          <input
            type="search"
            aria-label="Search models"
            value={find}
            onChange={(event) => setFind(event.target.value)}
            placeholder="Search models…"
          />
        </label>
        <button
          type="button"
          className="catalog-add"
          disabled={readonly}
          onClick={() => select(RUN)}
        >
          <Icon name="plus" />
          Add model
        </button>
      </div>
      <div className="catalog-folder-bar">
        <details ref={folderPicker} className="catalog-folder-picker" onToggle={placeFolderMenu}>
          <summary
            aria-label="Choose model folder"
            onDragEnter={() => {
              if (!readonly && folderPicker.current)
                folderPicker.current.open = true;
            }}
          >
            {activeOnly ? (
              <i className="catalog-live-dot" />
            ) : (
              <Icon name={activeFolder === "all" ? "grid" : "folder"} />
            )}
            <span>{folderName}</span>
            <small>{counts[activeFolder] ?? 0}</small>
            <span aria-hidden="true">⌄</span>
          </summary>
          <div className="catalog-folder-popover">
            {!organization && <p role="status">{folders.error ? "Folders could not be loaded." : "Loading folders…"}</p>}
            {organization && (
              <VirtualFolders
                kind="models"
                data={organization}
                selected={activeFolder}
                onSelect={selectFolder}
                readonly={readonly || moving}
                onChanged={reload}
                counts={counts}
                onDropModels={(ids, destination) => {
                  void move(ids, destination);
                }}
              />
            )}
          </div>
        </details>
        <span className="catalog-folder-note">
          {activeOnly
            ? "Running now · automatic"
            : "Choose a folder or search the library"}
        </span>
        {!!selectedModels.length && (
          <div className="catalog-selection">
            <b>{selectedModels.length} selected</b>
            <button
              type="button"
              disabled={readonly || moving || !organization}
              onClick={() => setMoveMenu(!moveMenu)}
            >
              Move to…
            </button>
            {current && (
              <button
                type="button"
                onClick={() => setShowDetails(!showDetails)}
                aria-expanded={showDetails}
              >
                Details
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setSelection(new Set());
                setShowDetails(false);
                setMoveMenu(false);
              }}
            >
              Clear
            </button>
          </div>
        )}
      </div>
      {moveMenu && organization && (
        <label className="catalog-move-target">
          Destination
          <select
            aria-label="Move selected models to folder"
            defaultValue=""
            disabled={readonly || moving}
            onChange={(event) => {
              if (event.target.value)
                void move(
                  selectedModels.map((model) => model.id),
                  event.target.value === "unfiled" ? null : event.target.value,
                );
            }}
          >
            <option value="" disabled>
              Choose a folder
            </option>
            <option value="unfiled">Unfiled</option>
            {organization.folders
              .filter((item) => item.id !== activeView?.id)
              .map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
          </select>
        </label>
      )}
      {(models.error || folders.error || error) && (
        <p role="alert" className="bad">
          {error ?? models.error ?? folders.error}{" "}
          <button type="button" onClick={reload}>
            Retry
          </button>
        </p>
      )}
      {!models.data && !models.error && (
        <p role="status">Loading model catalog…</p>
      )}
      {notice && (
        <div className="catalog-move-notice" role="status">
          {notice}
          {!!undo.length && (
            <button
              type="button"
              disabled={readonly || moving}
              onClick={undoMove}
            >
              Undo move
            </button>
          )}
        </div>
      )}
      {models.data && !shown.length && (
        <p className="catalog-empty">
          {find
            ? "No matching models. Change or clear your search."
            : activeOnly
              ? "No models are running. This view updates automatically."
              : "This folder is empty."}
          <button type="button" onClick={() => selectFolder("all")}>
            All models
          </button>
        </p>
      )}
      <div className="catalog-models" aria-label="Model catalog">
        {columns.map((column, index) => (
          <div className="catalog-registry-group" key={index}>
            <div className="catalog-registry-head" aria-hidden="true">
              <span />
              <span>Model</span>
              <span>Quant.</span>
              <span>Format</span>
              <span className="num">On disk</span>
              <span />
            </div>
            {column.map((model) => (
              <div
                className={`catalog-model ${selection.has(model.id) ? "selected" : ""}`}
                key={model.id}
                data-model-id={model.id}
                draggable={!readonly && !moving && !model.externalEntry}
                onDragStart={(event) => drag(event, model)}
              >
                <label className="catalog-check">
                  <input
                    type="checkbox"
                    aria-label={`Select ${model.title}`}
                    checked={selection.has(model.id)}
                    readOnly
                    onClick={(event) => pick(event, model)}
                    disabled={moving || !!model.externalEntry}
                  />
                </label>
                <button
                  type="button"
                  className="catalog-model-name"
                  title={model.title}
                  onClick={() => openModel(model)}
                >
                  {modelDisplayName(model.title)}
                  {isRunning(model) && (
                    <i className="catalog-live-dot" aria-label="Running" />
                  )}
                </button>
                <span
                  className="catalog-model-quant"
                  title={`Quantization: ${model.quantization || "unknown"}`}
                >
                  {model.quantization?.toUpperCase() || "—"}
                </span>
                <span
                  className="catalog-model-format"
                  title={`Format: ${model.format || "unknown"}`}
                >
                  {model.format || "—"}
                </span>
                <span className="catalog-model-size" title="Disk size">
                  {(model.serviceEntry && !model.size_bytes) ||
                  model.externalEntry
                    ? "—"
                    : fmtBytes(model.size_bytes)}
                </span>
                <button
                  type="button"
                  className="catalog-model-open"
                  aria-label={`${model.serviceEntry || model.externalEntry ? "Open" : "Choose recipe for"} ${model.title}`}
                  title={
                    model.serviceEntry || model.externalEntry
                      ? "Open instance"
                      : "Choose recipe"
                  }
                  onClick={() => openModel(model)}
                >
                  <Icon name="start" size={13} />
                </button>
              </div>
            ))}
          </div>
        ))}
      </div>
      <p className="catalog-drag-hint">
        {moving
          ? "Moving…"
          : "Drag to the folder selector to move models · Active updates automatically"}
      </p>
      {current?.serviceEntry && showDetails && (
        <section
          className="catalog-model-details"
          aria-label="Selected service details"
        >
          <h3>{current.title}</h3>
          <span className="muted">{stateText(current.serviceEntry)}</span>
          <ModelActions
            entry={current.serviceEntry}
            readonly={readonly}
            onChanged={onChanged}
            onOpen={(tab) => onOpen(current.serviceEntry!.name, tab)}
          />
        </section>
      )}
      {current &&
        !current.serviceEntry &&
        !current.externalEntry &&
        showDetails && (
          <CatalogDetails
            model={current}
            entries={entries}
            readonly={readonly}
            onOpen={onOpen}
            onChanged={reload}
          />
        )}
      {(activeFolder === "all" || activeFolder === "unfiled") &&
        orphans.map((download) => (
          <div key={download.repo} className="item row">
            <span className="grow">
              {download.repo} · {download.state}
            </span>
            <DownloadActions
              d={download}
              readonly={readonly}
              onChanged={onChanged}
            />
          </div>
        ))}
    </nav>
  );
}

/** keep operational controls outside the four-field model list. */
function CatalogDetails({
  model,
  entries,
  readonly,
  onOpen,
  onChanged,
}: {
  model: CatalogModel;
  entries: Entry[];
  readonly: boolean;
  onOpen: (name: string, tab: Tab) => void;
  onChanged: () => void;
}) {
  const instances = entries.filter((e) => model.recipe_ids.includes(e.name));
  return (
    <section
      className="catalog-model-details"
      aria-label="Selected model details"
    >
      <h3>{model.title}</h3>
      <p className="muted artifact-name">{model.path ?? model.repo}</p>
      {model.architecture && <p className="muted">{model.architecture}</p>}
      {model.gguf_file && (
        <p className="muted artifact-name">{model.gguf_file}</p>
      )}
      {model.revision && <p className="muted">Revision: {model.revision}</p>}
      <div className="row">
        <button
          onClick={() => go({ page: "recipes", arg: `model:${model.id}` })}
        >
          View recipes
        </button>
        <button
          disabled={readonly}
          onClick={() => go({ page: "recipes", arg: `new:${model.id}` })}
        >
          Create recipe
        </button>
      </div>
      {instances
        .filter((e) => e.running || e.state !== "stopped" || !model.downloaded)
        .map((entry) => (
          <div className="catalog-instance" key={entry.name}>
            <div className="row">
              <button
                className="link grow"
                onClick={() => onOpen(entry.name, "live")}
              >
                {entry.name}
              </button>
              <span>{ENGINES[entry.row?.engine ?? ""]}</span>
              <span>{stateText(entry)}</span>
            </div>
            <ModelActions
              labels
              entry={entry}
              readonly={readonly}
              onChanged={onChanged}
              onOpen={(tab) => onOpen(entry.name, tab)}
            />
          </div>
        ))}
    </section>
  );
}
