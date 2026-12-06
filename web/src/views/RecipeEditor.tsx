import { kvOptions } from '../components/kv-options'
import { KvCalculator } from '../components/KvCalculator'
import { useState } from 'react'
import { api, type ModelRow, type Recipe } from '../api'
import { Editor } from './Models'
import type { BookRecipe } from './Recipes'

export function RecipeEditor({
  recipe,
  onDone,
}: {
  recipe: BookRecipe
  onDone: (message: string) => void
}) {
  const [advanced, setAdvanced] = useState(false)
  const [text, setText] = useState(() => {
    const {
      id: _id,
      model_id: _model,
      folder_id: _folder,
      compatibility: _compat,
      active: _active,
      ...data
    } = recipe
    return JSON.stringify(data, null, 2)
  })
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  let parsed: Partial<Recipe> | null = null
  try {
    const value: unknown = JSON.parse(text)
    if (value && typeof value === 'object' && !Array.isArray(value)) parsed = value as Partial<Recipe>
  } catch { /* the configuration textarea keeps incomplete JSON while editing */ }
  const save = async () => {
    setBusy(true)
    setError(null)
    try {
      const data: unknown = JSON.parse(text)
      if (!data || typeof data !== 'object' || Array.isArray(data))
        throw new Error('Recipe configuration must be an object.')
      await api(`/api/recipes/${recipe.name}`, { method: 'PUT', json: data })
      onDone('Saved. Applies on the next explicit Start.')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <div className="seg" role="group" aria-label="Recipe editor mode">
        <button
          className={!advanced ? 'active' : ''}
          onClick={() => setAdvanced(false)}
        >
          Form
        </button>
        <button
          className={advanced ? 'active' : ''}
          onClick={() => setAdvanced(true)}
        >
          Complete configuration
        </button>
      </div>
      {advanced ? (
        <div className="catalog-form recipe-config">
          <p className="muted">
            All saved recipe fields as JSON, including advanced options. Unknown
            fields are retained. Rename uses the separate Rename action.
          </p>
          <label>
            Recipe configuration
            <textarea
              className="mono"
              rows={24}
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
          </label>
          {parsed && <KvCalculator recipeId={recipe.name} settings={parsed} options={parsed.options ?? undefined} onApply={(bytes) => setText(JSON.stringify({ ...parsed, kv_cache_bytes: bytes, fill_memory: false, ...(parsed?.options == null ? {} : { options: kvOptions(parsed.options, bytes) }) }, null, 2))} disabled={busy} />}
          {error && (
            <p role="alert" className="bad">
              {error}
            </p>
          )}
          <button className="primary" disabled={busy} onClick={save}>
            {busy ? 'Saving…' : 'Save configuration'}
          </button>
        </div>
      ) : (
        <Editor
          recipeMode
          model={
            {
              ...recipe,
              container: null,
              live: null,
              downloaded: true,
            } as ModelRow
          }
          onDone={onDone}
        />
      )}
    </>
  )
}
