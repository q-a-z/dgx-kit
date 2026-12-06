type Cached = { data: unknown; at: number }
type Pending = { promise: Promise<unknown>; controller: AbortController; users: Set<symbol> }
export type PollLease<T> = { promise: Promise<T>; release: () => void }

const reusable = (path: string) => path === '/api/catalog' || /^\/api\/organization\/(models|recipes)$/.test(path)

/** share pending reads; retain navigation metadata while its next refresh runs. */
export class PollCache {
  private cached = new Map<string, Cached>()
  private pending = new Map<string, Pending>()

  private fetcher: (path: string, signal: AbortSignal) => Promise<unknown>
  private timeoutMs: number

  constructor(fetcher: (path: string, signal: AbortSignal) => Promise<unknown>, timeoutMs = 15000) {
    this.fetcher = fetcher
    this.timeoutMs = timeoutMs
  }

  peek<T>(path: string): { data: T; at: number } | undefined {
    return this.cached.get(path) as { data: T; at: number } | undefined
  }

  acquire<T>(path: string): PollLease<T> {
    let entry = this.pending.get(path)
    if (!entry) {
      const started = Date.now()
      const controller = new AbortController()
      const users = new Set<symbol>()
      const timer = setTimeout(() => controller.abort(new Error('Data request timed out. Retry.')), this.timeoutMs)
      const promise = Promise.resolve().then(() => this.fetcher(path, controller.signal)).then(data => {
        if (reusable(path) && !controller.signal.aborted) this.cached.set(path, { data, at: started })
        return data
      }).finally(() => {
        clearTimeout(timer)
        if (this.pending.get(path)?.promise === promise) this.pending.delete(path)
      })
      entry = { promise, controller, users }
      this.pending.set(path, entry)
    }
    const request = entry
    const user = Symbol(path)
    request.users.add(user)
    return {
      promise: request.promise as Promise<T>,
      release: () => {
        request.users.delete(user)
        if (!request.users.size && this.pending.get(path) === request) {
          this.pending.delete(path)
          request.controller.abort()
        }
      },
    }
  }

  clear() {
    this.cached.clear()
    for (const request of this.pending.values()) request.controller.abort()
    this.pending.clear()
  }
}
