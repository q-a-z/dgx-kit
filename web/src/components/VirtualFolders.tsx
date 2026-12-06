import { useState, type DragEvent } from "react";
import { api } from "../api";
import {
  catalogChanged,
  folderOptions,
  type Folder,
  type Organization,
} from "../catalog";
import { useConfirm } from "./Confirm";
import { Icon } from "./Icon";
import "./virtual-folders.css";

export const MODEL_DRAG_TYPE = "application/x-dgxkit-models";

/** flat folder navigation; all mutations affect catalogue metadata only. */
export function VirtualFolders({
  kind,
  data,
  selected,
  onSelect,
  readonly,
  onChanged,
  counts,
  smartFolders = [],
  onDropModels,
}: {
  kind: "models" | "recipes";
  data: Organization;
  selected: string;
  onSelect: (id: string) => void;
  readonly: boolean;
  onChanged: () => void;
  counts?: Record<string, number>;
  smartFolders?: { id: string; label: string; icon: string }[];
  onDropModels?: (ids: string[], folderId: string | null) => void;
}) {
  const [editing, setEditing] = useState<Folder | "new" | null>(null);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState<string | null>(null);
  const ask = useConfirm();
  const current = data.folders.find(
    (f) =>
      f.id === selected &&
      !(kind === "models" && f.name.toLowerCase() === "active"),
  );
  const open = (folder: Folder | "new") => {
    setEditing(folder);
    setError(null);
    setName(folder === "new" ? "" : folder.name);
  };
  const changed = () => {
    onChanged();
    catalogChanged();
  };
  const save = async () => {
    if (!editing || readonly || busy) return;
    if (!name.trim()) {
      setError("Enter a folder name.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api(
        `/api/organization/${kind}/folders${editing === "new" ? "" : `/${editing.id}`}`,
        {
          method: editing === "new" ? "POST" : "PUT",
          json: { name, parent_id: null },
        },
      );
      setEditing(null);
      changed();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const remove = async () => {
    if (
      !current ||
      readonly ||
      busy ||
      !(await ask({
        title: `Delete folder ${current.name}?`,
        body: "Its items become Unfiled. Model weights and recipes are preserved.",
        label: "Delete folder",
      }))
    )
      return;
    setBusy(true);
    try {
      await api(`/api/organization/${kind}/folders/${current.id}`, {
        method: "DELETE",
      });
      onSelect("unfiled");
      changed();
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const acceptsDrop = (e: DragEvent) =>
    !!onDropModels &&
    !readonly &&
    !busy &&
    e.dataTransfer.types.includes(MODEL_DRAG_TYPE);
  const drop = (e: DragEvent, id: string) => {
    setOver(null);
    if (!acceptsDrop(e)) return;
    e.preventDefault();
    try {
      const ids: unknown = JSON.parse(e.dataTransfer.getData(MODEL_DRAG_TYPE));
      if (
        !Array.isArray(ids) ||
        !ids.length ||
        !ids.every((id) => typeof id === "string")
      )
        return;
      onDropModels?.([...new Set(ids)], id === "unfiled" ? null : id);
    } catch {
      setError(
        "Could not read the dragged models. Select them and drag again.",
      );
    }
  };
  const button = (id: string, label: string, icon: string, target = false) => (
    <button
      type="button"
      key={id}
      className={`folder-tab ${selected === id ? "active" : ""} ${over === id ? "drop-over" : ""}`}
      aria-pressed={selected === id}
      onClick={() => onSelect(id)}
      onDragOver={
        target
          ? (e) => {
              if (!acceptsDrop(e)) return;
              e.preventDefault();
              e.dataTransfer.dropEffect = "move";
              setOver(id);
            }
          : undefined
      }
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null))
          setOver(null);
      }}
      onDrop={target ? (e) => drop(e, id) : undefined}
    >
      <Icon name={icon} />
      <span>{label}</span>
      {counts && <small aria-hidden="true">{counts[id] ?? 0}</small>}
    </button>
  );
  return (
    <div className="flat-folders">
      <div className="folder-tabs" aria-label={`${kind} folders`}>
        {smartFolders.map((f) => button(f.id, f.label, f.icon))}
        {button("all", `All ${kind}`, "grid")}
        {data.folders.map((f) =>
          button(
            f.id,
            f.name,
            "folder",
            !(kind === "models" && f.name.toLowerCase() === "active"),
          ),
        )}
        {button("unfiled", "Unfiled", "folder", true)}
        <button
          type="button"
          className="folder-new"
          disabled={readonly || busy}
          onClick={() => open("new")}
        >
          <Icon name="plus" />
          New folder
        </button>
        {current && (
          <>
            <button
              type="button"
              className="folder-edit"
              disabled={readonly || busy}
              onClick={() => open(current)}
            >
              Edit folder
            </button>
            <button
              type="button"
              className="folder-edit"
              disabled={readonly || busy}
              onClick={remove}
            >
              Delete folder
            </button>
          </>
        )}
      </div>
      {editing && (
        <form
          className="folder-inline"
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          <label>
            {editing === "new" ? "New folder name" : "Folder name"}
            <input
              autoFocus
              maxLength={80}
              value={name}
              aria-invalid={!!error}
              disabled={readonly || busy}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              setEditing(null);
              setError(null);
            }}
          >
            Cancel
          </button>
          <button type="submit" className="primary" disabled={readonly || busy}>
            {busy ? "Saving…" : "Save folder"}
          </button>
        </form>
      )}
      {error && (
        <p role="alert" className="bad">
          {error}
        </p>
      )}
    </div>
  );
}

/** keyboard alternative to dragging an item into a folder. */
export function FolderMove({
  kind,
  id,
  value,
  data,
  readonly,
  onMoved,
  onError,
}: {
  kind: "models" | "recipes";
  id: string;
  value: string | null;
  data: Organization;
  readonly: boolean;
  onMoved: () => void;
  onError: (message: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  return (
    <label className="folder-move">
      Move to
      <select
        aria-label={`Move ${id} to folder`}
        value={value ?? ""}
        disabled={readonly || busy}
        onChange={async (e) => {
          setBusy(true);
          try {
            await api(
              `/api/organization/${kind}/items/${encodeURIComponent(id)}`,
              {
                method: "PUT",
                json: { folder_id: e.target.value || null },
              },
            );
            catalogChanged();
            onMoved();
          } catch (error) {
            onError((error as Error).message);
          } finally {
            setBusy(false);
          }
        }}
      >
        <option value="">Unfiled</option>
        {folderOptions(data.folders).map((f) => (
          <option key={f.id} value={f.id}>
            {f.label}
          </option>
        ))}
      </select>
    </label>
  );
}
