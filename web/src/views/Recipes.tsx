import { useEffect, useState } from 'react'
import { Ellipsis } from 'lucide-react'
import { api, type Recipe } from '../api'
import {
  catalogChanged,
  chooseRecipe,
  type CatalogModel,
  type Compatibility,
  type Organization,
} from '../catalog'
import { Modal, useConfirm } from '../components/Confirm'
import { FolderMove, VirtualFolders } from '../components/VirtualFolders'
import { ENGINES } from '../fleet'
import { go } from '../nav'
import { usePoll } from '../usePoll'
import { NewRecipe } from './NewRecipe'
import { RecipeEditor } from './RecipeEditor'
import { initialRecipeFolder, inRecipeFolder, recipeFacts, recipeFolderCounts } from './recipe-view'
import './recipes-compact.css'

export type BookRecipe = Recipe & {
  id: string
  model_id: string
  folder_id: string | null
  compatibility: Compatibility
  active: boolean
}

export function RecipesPage({
  arg,
  readonly,
}: {
  arg?: string
  readonly: boolean
}) {
  const recipes = usePoll<BookRecipe[]>('/api/recipes', 10000)
  const models = usePoll<CatalogModel[]>('/api/catalog', 10000)
  const folders = usePoll<Organization>('/api/organization/recipes', 10000)
  const [folderState, setFolderState] = useState({ arg, value: initialRecipeFolder(arg) })
  const folder = folderState.arg === arg ? folderState.value : initialRecipeFolder(arg)
  const setFolder = (value: string) => setFolderState({ arg, value })
  const [search, setSearch] = useState('')
  const [engine, setEngine] = useState('')
  const [modelFilterState, setModelFilter] = useState({
    arg,
    value: arg?.startsWith('model:') ? arg.slice(6) : '',
  })
  const modelFilter =
    modelFilterState.arg === arg
      ? modelFilterState.value
      : arg?.startsWith('model:')
        ? arg.slice(6)
        : ''
  const [edit, setEdit] = useState<BookRecipe | null>(null)
  const [create, setCreate] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [naming, setNaming] = useState<{
    recipe: BookRecipe
    action: 'rename' | 'duplicate'
  } | null>(null)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const ask = useConfirm()
  const reload = () => {
    recipes.reload()
    models.reload()
    folders.reload()
  }
  useEffect(() => {
    window.addEventListener('dgxkit:catalog-changed', reload)
    return () => window.removeEventListener('dgxkit:catalog-changed', reload)
  })
  useEffect(() => {
    const closeMenus = (event: PointerEvent) => {
      document.querySelectorAll<HTMLDetailsElement>('.compact-recipes .recipe-menu[open]').forEach(menu => {
        if (!menu.contains(event.target as Node)) menu.open = false
      })
    }
    document.addEventListener('pointerdown', closeMenus)
    return () => document.removeEventListener('pointerdown', closeMenus)
  }, [])
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    setError(null)
    try {
      await fn()
      reload()
      catalogChanged()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const remove = async (r: BookRecipe) => {
    if (
      await ask({
        title: `Delete recipe ${r.name}?`,
        body: 'Only this launch configuration is removed. Model weights stay where they are.',
        label: 'Delete recipe',
        danger: true,
      })
    ) {
      await run(() => api(`/api/recipes/${r.name}`, { method: 'DELETE' }))
    }
  }
  const shown = (recipes.data ?? []).filter(
    (r) =>
      (!engine || r.engine === engine) &&
      (!modelFilter || r.model_id === modelFilter) &&
      inRecipeFolder(r, folder) &&
      [r.name, r.title, r.repo, r.engine]
        .join(' ')
        .toLowerCase()
        .includes(search.trim().toLowerCase()),
  )
  const filtering = !!(search.trim() || engine || modelFilter)
  const closeCreate = () => {
    setCreate(false)
    if (arg?.startsWith('new:')) go({ page: 'recipes' })
  }
  return (
    <div className="page recipe-page compact-recipes">
      <div className="row recipe-page-heading">
        <div className="grow">
          <h1>Recipes</h1>
        </div>
        <button
          className="primary"
          disabled={readonly}
          onClick={() => setCreate(true)}
        >
          New recipe
        </button>
      </div>
      {folders.data && (
        <VirtualFolders
          kind="recipes"
          data={folders.data}
          selected={folder}
          smartFolders={[{ id: 'active', label: 'Active', icon: 'folder' }]}
          counts={recipeFolderCounts(recipes.data ?? [])}
          onSelect={setFolder}
          readonly={readonly}
          onChanged={reload}
        />
      )}
      <div className="recipe-filters">
        <label>
          <span className="recipe-filter-label">Find a recipe</span>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search recipes…"
          />
        </label>
        <label>
          <span className="recipe-filter-label">Engine</span>
          <select value={engine} onChange={(e) => setEngine(e.target.value)}>
            <option value="">All engines</option>
            {Object.entries(ENGINES)
              .filter(
                ([key]) => !['laya', 'lev', 'bekko', 'deberta'].includes(key),
              )
              .map(([key, title]) => (
                <option key={key} value={key}>
                  {title}
                </option>
              ))}
          </select>
        </label>
        <label>
          <span className="recipe-filter-label">Model</span>
          <select
            value={modelFilter}
            onChange={(e) => setModelFilter({ arg, value: e.target.value })}
          >
            <option value="">All models</option>
            {models.data?.map((m) => (
              <option key={m.id} value={m.id}>
                {m.title} · {m.quantization ?? m.format}
                {m.gguf_file ? ` · ${m.gguf_file}` : ''}
              </option>
            ))}
          </select>
        </label>
      </div>
      {(error || recipes.error || folders.error || models.error) && (
        <p role="alert" className="bad">
          {error ?? recipes.error ?? folders.error ?? models.error}{' '}
          <button onClick={reload}>Retry</button>
        </p>
      )}
      {notice && (
        <p role="status" className="note">
          {notice}
        </p>
      )}
      {!recipes.data && !recipes.error && <div className="recipe-book" role="status" aria-label="Loading recipes" aria-busy="true">
        {[0, 1, 2].map(n => <div key={n} className="recipe-skeleton" aria-hidden="true"><i /><i /><i /></div>)}
      </div>}
      {recipes.data && !shown.length && (
        <div className="recipe-empty" role="status">
          <h2>{filtering ? 'No matching recipes' : folder === 'active' ? 'No active recipes' : 'This folder is empty'}</h2>
          <p>{filtering ? 'Try another search or clear the filters.' : folder === 'active' ? 'Recipes appear here while their models are running or starting.' : 'Choose another folder or create a recipe.'}</p>
          <button onClick={() => {
            if (!filtering) setFolder('all')
            setSearch('')
            setEngine('')
            setModelFilter({ arg, value: '' })
          }}>{filtering ? 'Clear filters' : 'View all recipes'}</button>
        </div>
      )}
      <div className="recipe-book" aria-label="Recipes">
        {shown.map((r) => (
          <article key={r.id} className="recipe-book-row">
            <div className="recipe-card-body">
            <div className="recipe-identity">
              <h2 title={r.name}><code>{r.title || r.name}</code></h2>
              {r.active && <span className="recipe-active">Active</span>}
              {r.compatibility.status !== 'supported' && (
                <span className="recipe-compatibility" title={r.compatibility.reason}>
                  {r.compatibility.status === 'unsupported' ? 'Unsupported' : 'Unverified'}
                  <span className="recipe-filter-label">: {r.compatibility.reason}</span>
                </span>
              )}
            </div>
            <button type="button" className="recipe-model" title={`Choose a recipe for ${r.repo}`}
              onClick={() => chooseRecipe({ model_id: r.model_id })}>
              {models.data?.find((m) => m.id === r.model_id)?.title ?? r.repo}
            </button>
            <dl className="recipe-facts">
              {recipeFacts(r, ENGINES[r.engine] ?? r.engine).map(fact => <div key={fact.label}><dt>{fact.label}</dt><dd title={fact.title}>{fact.value}</dd></div>)}
            </dl>
            </div>
            <div className="recipe-card-footer">
            <div className="recipe-tools">
              <button disabled={readonly || busy} onClick={() => setEdit(r)} aria-label="Edit recipe">Edit</button>
              <details className="recipe-menu" onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.currentTarget.open = false
                  e.currentTarget.querySelector('summary')?.focus()
                  e.stopPropagation()
                }
              }}>
                <summary aria-label={`Actions for ${r.name}`} title="More actions"><Ellipsis size={18} aria-hidden="true" /></summary>
                <div className="recipe-menu-panel" onClick={(e) => {
                  if ((e.target as HTMLElement).closest('button')) e.currentTarget.closest('details')?.removeAttribute('open')
                }}>
                  <button disabled={readonly || busy} onClick={() => {
                    setNaming({ recipe: r, action: 'duplicate' })
                    setName(`${r.name}-copy`)
                  }}>Duplicate</button>
                  <button disabled={readonly || busy || r.active} onClick={() => {
                    setNaming({ recipe: r, action: 'rename' })
                    setName(r.name)
                  }}>Rename</button>
                  {folders.data && <FolderMove
                    kind="recipes" id={r.id} value={r.folder_id} data={folders.data}
                    readonly={readonly || busy} onMoved={reload} onError={setError}
                  />}
                  <button className="recipe-delete" disabled={readonly || busy || r.active} onClick={() => remove(r)}>Delete recipe</button>
                </div>
              </details>
            </div>
            </div>
          </article>
        ))}
      </div>
      <Modal
        open={!!edit}
        onClose={() => setEdit(null)}
        title={`Edit recipe ${edit?.name ?? ''}`}
      >
        {edit && !readonly && (
          <RecipeEditor
            key={edit.name}
            recipe={edit}
            onDone={(message) => {
              setEdit(null)
              setNotice(message)
              reload()
              catalogChanged()
            }}
          />
        )}
        <button onClick={() => setEdit(null)}>Close</button>
      </Modal>
      <Modal
        open={!!naming}
        onClose={() => !busy && setNaming(null)}
        title={
          naming?.action === 'rename' ? 'Rename recipe' : 'Duplicate recipe'
        }
      >
        <label>
          Recipe name
          <input
            autoFocus
            maxLength={64}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        {error && (
          <p role="alert" className="bad">
            {error}
          </p>
        )}
        <div className="row modal-actions">
          <button disabled={busy} onClick={() => setNaming(null)}>
            Cancel
          </button>
          <button
            className="primary"
            disabled={readonly || busy || !name.trim()}
            onClick={() =>
              run(async () => {
                if (!naming) return
                await api(
                  `/api/recipes/${naming.recipe.name}/${naming.action}`,
                  { method: 'POST', json: { name: name.trim() } },
                )
                setNaming(null)
              })
            }
          >
            {busy ? 'Saving…' : 'Save'}
          </button>
        </div>
      </Modal>
      <NewRecipe
        key={arg ?? 'new'}
        open={create || !!arg?.startsWith('new:')}
        onClose={closeCreate}
        readonly={readonly}
        models={models.data ?? []}
        loadingModels={models.data === null && !models.error}
        modelError={models.error}
        initialModel={arg?.startsWith('new:') ? arg.split(':')[1] : undefined}
        initialEngine={arg?.startsWith('new:') ? arg.split(':')[2] : undefined}
        onCreated={(r) => {
          closeCreate()
          reload()
          catalogChanged()
          setEdit(r)
        }}
      />
    </div>
  )
}
