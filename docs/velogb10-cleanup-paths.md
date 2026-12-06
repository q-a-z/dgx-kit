# veloGB10 — каталоги на gx10-1 и gx10-2 (для уборки)

Рецепт `qwen38-flash-next-heretic-velo`:
- **gx10-1 (head):** `image: dgx-kit/velogb10:0.8.1` (обновлён при апгрейде);
- **gx10-2 (peer):** `image: dgx-kit/velogb10:0.8.0-iproute2` (локальная копия рецепта не обновлялась, осталась рабочей).

Образы 0.8.x с обоих узлов **не удалять**, пока рецепты на них ссылаются. Модель сейчас не запущена. Ничего не удалялось.

Легенда: 🔴 не трогать · 🟡 removable кэш (пересоздаётся, но старт станет медленнее) · 🟢 можно удалять

## gx10-1 (head, 192.168.100.10)

### 🔴 Не удалять

| Путь | Размер | Назначение |
|---|---|---|
| `/var/lib/dgx-kit/models/qwen38-flash-next-heretic-velo.yaml` | ~140 KB | рецепт: engine, image, draft_path, флаги |
| `/home/q/models/.nfs-gx10-2/jeffpeng3--Qwen3.8-Flash-Next-exl3-3.05bpw-heretic/` | 81 GB | веса модели, NFS-вид с gx10-2; `--model-dir` |
| `/home/q/models/.nfs-gx10-2/huggingface/hub/models--incoai--Qwen3.8-Flash-Next-DFlash2/` | 1.2 GB | DFlash2 draft: `snapshots/a22a1744e85c17364dcc54a6a420af7135d4c7f6/` + `blobs/` (симлинки ведут в `../../blobs`) |
| `/home/q/models/` | mount | models_root, монтируется в контейнер `ro` |
| `/var/lib/dgx-kit/models-history/qwen38-flash-next-heretic-velo.*.yaml` |-small | история рецепта |
| `/var/lib/dgx-kit/bench/qwen38-flash-next-heretic-velo-20261129-060202.*` |-small | бенчмарк |
| `/var/lib/dgx-kit/quick/qwen38-flash-next-heretic-velo.json` |-small | быстрый опрос |
| `/home/q/dgx-kit-release-0.1.52/` |-small | рабочие исходники dgx-kit (нужны для rebuild) |
| `dgx-kit:latest`, `dgx-kit/velogb10:0.8.1` | 36 GB | рабочие образы |
| `dgx-kit/velogb10:0.8.0`, `dgx-kit/velogb10:0.8.0-iproute2` | 36 GB каждый | резерв для отката; удалять только если откат не нужен |

### 🟡 Кэш TP (удалять только всё вместе)

| Путь | Размер | Назначение |
|---|---|---|
| `/home/q/.cache/gb10_tp/blobs/` | 58 GB | content-addressed блобы по SHA-256; пересылаются пиру по fabric |
| `/home/q/.cache/gb10_tp/models/jeffpeng3--Qwen3.8-Flash-Next-exl3-3.05bpw-heretic@exl3-w2-r1-interleave/` | 272 KB | симлинки → `blobs/` (`gb10_shard.json`, `seg/*.safetensors`) |
| `/home/q/.cache/gb10_tp/hashcache.json` | 9 KB | memoized hashes |

Удаление не ломает запуск: при старте всё пересоздаётся и по fabric пойдёт ~57.5 GB. Удалять `blobs/`, `models/` и `hashcache.json` вместе, иначе симлинки повиснут.

### 🟢 Можно удалять

| Путь | Назначение |
|---|---|
| `/home/q/velogb10-0.8.1/` | временные файлы сборки 0.8.1 (tar + распакованное + ctx/ctx2) |
| `/home/q/velo-081-ctx.tgz` | архив контекста сборки |
| `/home/q/check_mount.sh`, `/home/q/check_trials.py`, `/home/q/fix_trials.py`, `/home/q/add_velo_trials.py`, `/home/q/inspect_keys.py`, `/home/q/probe_velo_real.sh`, `/home/q/probe_ornith.sh`, `/home/q/update_recipe_081.py` | мои одноразовые скрипты |
| `/home/q/qwen38-flash-next-heretic-velo.yaml.bak-pre081` | бэкап до апгрейда (если не нужен для отката) |
| `/var/lib/dgx-kit/models/minicpm-v-4.7-35b-a3b-velo.yaml`, `/var/lib/dgx-kit/models/ornith-1.5-velo.yaml` | пробные рецепты, stopped, `publish: false` |
| `/tmp/minicpm-probe.log`, `/tmp/ornith-probe.log`, `/tmp/velohelp.txt`, `/tmp/probe_velo.sh` | логи и скрипты проб |
| контейнеры `dgxkit-qwen38-flash-next-heretic-velo`, `dgxkit-qwen38-flash-next-heretic-velo-w1` (Exited 137, `0.8.0-iproute2`) | `docker rm`; рабочий образ 0.8.1 от них не зависит |
| образы `dgx-kit/velogb10:0.8.0` (~36 GB) | `0.8.0-iproute2` не трогать — см.开头 документа |

## gx10-2 (peer, 192.168.100.11)

### 🔴 Не удалять

| Путь | Размер | Назначение |
|---|---|---|
| `/home/q/models/jeffpeng3--Qwen3.8-Flash-Next-exl3-3.05bpw-heretic/` | 81 GB | **оригинал весов**; отсюда NFS-вид на gx10-1. Удаление = потеря модели на обоих узлах |
| `/home/q/models/huggingface/hub/models--incoai--Qwen3.8-Flash-Next-DFlash2/` | 1.2 GB | оригинал draft (`snapshots/` + `blobs/`) |
| `/home/q/models/vllm/` | — | NFS-экспорт на gx10-1 (`ro`) |
| `/home/q/dgx-kit-release-0.1.52/` |-small | рабочие исходники dgx-kit |
| `dgx-kit/velogb10:0.8.0-iproute2` | 36.3 GB | **активный образ в локальном рецепте gx10-2** — удалять нельзя, пока рецепт ссылается на него |
| `dgx-kit/velogb10:0.8.1` | 37 GB | образ апгрейда, подготовлен для head; удалять нельзя |

### 🟡 Кэш TP (удалять только всё вместе)

| Путь | Размер | Назначение |
|---|---|---|
| `/home/q/.cache/gb10_tp/blobs/` | 58 GB | content-addressed блобы |
| `/home/q/.cache/gb10_tp/models/jeffpeng3--Qwen3.8-Flash-Next-exl3-3.05bpw-heretic@exl3-w2-r1-interleave/` | 272 KB | симлинки → `blobs/` |
| `/home/q/.cache/gb10_tp/hashcache.json` | 9 KB | memoized hashes |

Владелец кэша на gx10-2 — `root:root`; для удаления нужен sudo.

### 🟢 Можно удалять

| Путь | Назначение |
|---|---|
| контейнер `dgxkit-qwen38-flash-next-heretic-velo-w1` (Exited 137) | `docker rm` |
| `/home/q/velogb10-0.8.1/`, `/home/q/velo-build-081/`, `/home/q/velo-081-ctx.tgz` | временные файлы сборки 0.8.1 |

## Памятка

1. 81 GB ×2 (оригинал на gx10-2 + NFS-вид на gx10-1) и 1.2 GB draft ×2 — не трогать никогда.
2. 58 GB ×2 в `.cache/gb10_tp` — единственный крупный безопасный кандидат; чистить `blobs/` + `models/` + `hashcache.json` вместе.
3. Все `/home/q/velogb10-0.8.1`, `*probe*`, `check_*.py` — одноразовые файлы апгрейда/проб.
4. Образы `dgx-kit:latest`, `dgx-kit/velogb10:0.8.1`, `dgx-kit/velogb10:0.8.0-iproute2` и `/home/q/dgx-kit-release-0.1.52/` — оставить.
5. Рецепт на gx10-2 всё ещё указывает на `0.8.0-iproute2`; если аген.cleanup видит разницу с gx10-1 — это ожидаемо, не «ошибка».
