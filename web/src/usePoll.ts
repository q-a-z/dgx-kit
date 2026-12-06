import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { PollCache, type PollLease } from './poll-cache'

const reads = new PollCache((path, signal) => api(path, { signal }))
export const clearPollCache = () => reads.clear()
window.addEventListener('dgxkit:signed-out', clearPollCache)

/** GET a path periodically, keeping one pending read and releasing it on unmount. */
export function usePoll<T>(path: string, everyMs = 3000, enabled = true) {
  const [data, setData] = useState<T | null>(() => reads.peek<T>(path)?.data ?? null)
  const [error, setError] = useState<string | null>(null)
  const active = useRef(false)
  const pending = useRef<PollLease<T> | null>(null)
  const queued = useRef(false)
  const load = useCallback(function poll(force: boolean): void {
    if (!enabled || !active.current) return
    if (pending.current) {
      if (force) queued.current = true
      return
    }
    const cached = reads.peek<T>(path)
    const lease: PollLease<T> = !force && cached && Date.now() - cached.at < everyMs
      ? { promise: Promise.resolve(cached.data), release: () => {} }
      : reads.acquire<T>(path)
    pending.current = lease
    lease.promise.then(value => {
      if (!active.current || pending.current !== lease) return
      setData(value)
      setError(null)
    }).catch((e: Error) => {
      if (active.current && pending.current === lease) setError(e.message)
    }).finally(() => {
      lease.release()
      if (pending.current === lease) {
        pending.current = null
        if (queued.current && active.current) {
          queued.current = false
          poll(true)
        }
      }
    })
  }, [path, enabled, everyMs])
  const reload = useCallback(() => load(true), [load])
  useEffect(() => {
    active.current = true
    load(false)
    const id = setInterval(() => load(false), everyMs)
    return () => {
      active.current = false
      clearInterval(id)
      pending.current?.release()
      pending.current = null
      queued.current = false
    }
  }, [load, everyMs, path])
  return { data, error, reload }
}
