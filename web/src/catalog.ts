import { api } from "./api";

export type Compatibility = {
  reason_code?: string;
  runtime_version?: string | null;
  status: "supported" | "unsupported" | "unknown";
  reason: string;
  image: string;
  source?: string;
};
export type CatalogModel = {
  id: string;
  title: string;
  repo: string;
  path: string | null;
  revision: string | null;
  format: string;
  quantization: string | null;
  gguf_file: string | null;
  architecture: string | null;
  size_bytes: number;
  downloaded: boolean;
  recipe_ids: string[];
  folder_id: string | null;
  instances: { recipe_id: string; state: string; role?: "worker" }[];
};
export type RecipeOption = {
  recipe_id: string;
  engine: string;
  title: string;
  image: string;
  draft: string | null;
  draft_tokens: number;
  context: number | null;
  nodes: number;
  fingerprint: string;
  compatibility: Compatibility;
  readiness: {
    ready: boolean;
    problems: string[];
    peer_check_pending: boolean;
  };
};
export type LaunchOptions = {
  model: CatalogModel;
  recipes: RecipeOption[];
  last_used_recipe_id: string | null;
  engines: {
    engine: string;
    compatibility: Compatibility;
    default_image: string;
  }[];
};
export type Folder = { id: string; name: string; parent_id: string | null };
export type Organization = {
  default_folder_id?: string | null;
  folders: Folder[];
  items: Record<string, string | null>;
};
export type LaunchTarget = { model_id?: string; recipe_id?: string };
export const chooseRecipe = (target: LaunchTarget) =>
  window.dispatchEvent(new CustomEvent("dgxkit:launch", { detail: target }));
export const catalogChanged = () =>
  window.dispatchEvent(new Event("dgxkit:catalog-changed"));
export const moveTo = (
  kind: "models" | "recipes",
  id: string,
  folder_id: string | null,
) =>
  api(`/api/organization/${kind}/items/${encodeURIComponent(id)}`, {
    method: "PUT",
    json: { folder_id },
  }).then(catalogChanged);

export function folderOptions(
  folders: Folder[],
): { id: string; label: string }[] {
  return folders.map((f) => ({ id: f.id, label: f.name }));
}
