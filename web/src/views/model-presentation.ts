/** Display labels do not change catalog identities or recipe configuration. */
export function modelDisplayName(title: string): string {
  return title
    .replace(/^[\w.]+--(?=Qwen|Gemma|MiniCPM)/i, "")
    .replace(/-(?:exl[23])(?:-[\d.]+bpw)?/gi, "")
    .replace(
      /-(?:nvfp4(?:a\d+)?|mxfp4|fp8|bf16|awq(?:-int4)?|mlx4bit)(?:-fp8head)?$/i,
      "",
    )
    .replace(
      /qwen(25|35|36|38)(?=[^\d]|$)/gi,
      (_, version: string) => `Qwen${version[0]}.${version[1]}`,
    )
    .replace(/^([^-]+)-(qwen)/i, "$1 · $2")
    .replace(/minicpm-v/gi, "MiniCPM-V")
    .replace(/deberta/gi, "DeBERTa")
    .replace(/qwen/gi, "Qwen")
    .replace(/dflash/gi, "DFlash")
    .replace(/[-_]+/g, " ")
    .replace(/\b(\d+(?:\.\d+)?)b\b/gi, "$1B")
    .replace(/\ba(\d+)b\b/gi, "A$1B")
    .replace(/\bheretic\b/gi, "Heretic")
    .replace(/^\w/, (first) => first.toUpperCase())
    .trim();
}
