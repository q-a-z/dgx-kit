export function kvOptions(text: string, bytes: number | null): string {
  return text.split('\n')
    .filter((line) => !/^\s*--kv-cache-memory-bytes(?:[=\s]|$)/.test(line))
    .concat(bytes == null ? [] : [`--kv-cache-memory-bytes ${bytes}`]).join('\n')
}
