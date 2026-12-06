import type { Recipe } from '../api'

type FolderItem = { active: boolean; folder_id: string | null }

export function inRecipeFolder(recipe: FolderItem, folder: string): boolean {
  if (folder === 'active') return recipe.active
  if (folder === 'all') return true
  if (folder === 'unfiled') return !recipe.folder_id
  return recipe.folder_id === folder
}

export function recipeFolderCounts(recipes: FolderItem[]): Record<string, number> {
  const counts: Record<string, number> = { all: recipes.length, active: 0, unfiled: 0 }
  for (const recipe of recipes) {
    if (recipe.active) counts.active++
    const folder = recipe.folder_id || 'unfiled'
    counts[folder] = (counts[folder] ?? 0) + 1
  }
  return counts
}

export function initialRecipeFolder(arg?: string): string {
  return arg?.startsWith('model:') ? 'all' : 'active'
}

export function recipeFacts(recipe: Recipe, engineTitle = recipe.engine): { label: string; value: string; title?: string }[] {
  const draft = recipe.draft_repo || recipe.draft_path || recipe.draft_method
  const draftName = recipe.draft_method && recipe.draft_method !== 'auto'
    ? recipe.draft_method.toUpperCase()
    : draft?.split('/').filter(Boolean).pop() || 'Not set'
  const ggufQuant = recipe.gguf_file?.match(/\b(?:IQ|Q)\d(?:_[A-Z0-9]+)*|\b(?:BF16|F16|F32)\b/i)?.[0]
  const quant = recipe.quantization?.toLowerCase() === 'gguf' ? ggufQuant || 'GGUF' : recipe.quantization?.toUpperCase() || 'Not set'
  return [
    { label: 'Engine', value: engineTitle },
    { label: 'Weights', value: quant },
    { label: 'KV cache', value: recipe.kv_cache_dtype?.toUpperCase() || 'Auto' },
    { label: 'Context', value: recipe.max_context ? new Intl.NumberFormat('en').format(recipe.max_context) : recipe.fill_memory ? 'Max that fits' : 'Auto', title: 'Context length in tokens' },
    { label: 'Nodes', value: String(1 + (recipe.cluster?.workers?.length || 0)) },
    { label: 'Draft', value: draft ? `${draftName} / ${recipe.num_speculative_tokens}` : 'Not set', title: draft ? `${draft}; ${recipe.num_speculative_tokens} speculative tokens` : undefined },
  ]
}
