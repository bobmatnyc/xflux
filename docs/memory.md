# Memory Management

xgen runs on Apple Silicon's unified memory — the same physical RAM is shared between
CPU, GPU (Metal), and Neural Engine. Large models like `qwen` (~38 GB peak) or
`ideogram` (~29 GB peak) can exhaust memory on smaller machines. xgen provides
several complementary controls to stay within budget.

---

## The Three-Layer Memory Model

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer 3 — OS-level RSS backstop (--max-rss / XGEN_MAX_RSS_GB) │
│  Hard limit on process resident set size; watchdog thread polls  │
│  real RSS via psutil; kills process with exit 137 if exceeded.  │
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ Layer 2 — MLX soft memory cap (--max-memory)             │  │
│  │ mlx.core.set_memory_limit(bytes): raises before any      │  │
│  │ allocation that would exceed this limit.                  │  │
│  │                                                           │  │
│  │  ┌───────────────────────────────────────────────────┐   │  │
│  │  │ Layer 1 — MLX buffer cache (--mlx-cache-limit)   │   │  │
│  │  │ mlx.core.set_cache_limit(bytes): limits how many  │   │  │
│  │  │ freed buffers MLX retains for reuse. Smaller cache │   │  │
│  │  │ = lower peak RAM; more frequent re-allocations.   │   │  │
│  │  └───────────────────────────────────────────────────┘   │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## CLI Flags

### --mlx-cache-limit FLOAT (GB)

Controls the MLX buffer cache — freed tensors that MLX retains for reuse.

- **Effect:** `mlx.core.set_cache_limit(bytes)` — called before model weights load
- **Default:** None (MLX default, typically large)
- **Lower = less peak RAM** at the cost of more re-allocations
- **Tip:** Start with `--mlx-cache-limit 4` on a 16 GB machine

```bash
uv run xgen image "a forest" --model dev --mlx-cache-limit 4
```

### --max-memory FLOAT (GB)

Hard cap on total MLX memory usage (tensor allocations).

- **Effect:** `mlx.core.set_memory_limit(bytes)` — MLX raises before exceeding this
- **Default:** None (no cap — limited only by system RAM)
- **Soft limit:** the OS may allow brief overruns via swap; use `--max-rss` as backstop

```bash
uv run xgen image "a landscape" --model dev --max-memory 18
```

### --max-rss FLOAT (GB)

Hard cap on process RSS (real resident set size). This is the **absolute backstop**.

- **Effect:** A daemon thread polls `psutil.Process().memory_info().rss` every 0.5 s
- **Exceeds limit:** `os._exit(137)` — unconditional process kill, exit code 137
- **Default:** None (auto-derived as `max_memory_gb * 1.1` if `--max-memory` is set)
- **Not catchable:** `os._exit` bypasses all Python exception handlers

```bash
uv run xgen image "a portrait" --model qwen --max-memory 32 --max-rss 36
```

Exit code 137 on the shell means the RSS watchdog fired:
```
FATAL: RSS 36.1 GB exceeded cap 36.0 GB — aborting to protect the system
```

### --low-ram / --no-low-ram

Evicts the model cache and calls `mlx.core.clear_cache()` after each generation.

- **Effect:** Clears `_model_cache` (drops weight references for GC), then `clear_cache()`
- **Default:** `--no-low-ram` for the CLI one-shot/batch commands (model cached
  in-process for speed); `xgen serve` defaults `--low-ram` **on** instead (see below)
- **Trade-off:** Each generation reloads weights (slower) but peak RSS is lower
- **Also:** When `--low-ram` is set and `--mlx-cache-limit` is not, applies a
  conservative 2 GB cache limit automatically

```bash
# Low-RAM batch run
uv run xgen batch prompts.txt --model qwen --low-ram
```

**`xgen serve` and `--low-ram`:** this flag only caps the MLX buffer cache
during generation and evicts the (already per-job, throwaway) generator's own
cache afterward. It is **not** what keeps a server process from holding a
model resident between jobs — that guarantee is unconditional, provided by the
render lock itself (see below), and holds regardless of this flag. `serve`
does not offer a "warm" mode that keeps model weights loaded between requests;
doing so would violate the single-resident-model guarantee once a CLI render
or another `serve` process also needs the GPU.

### --mem-report

Prints MLX memory stats (active, peak, cache) after each generation.

```bash
uv run xgen image "a city" --model dev --mem-report
# Memory: active=8192 MiB  peak=12288 MiB  cache=512 MiB
```

Use this to tune `--mlx-cache-limit` and `--max-memory` values for your machine.

---

## Environment Variables

All CLI flags have corresponding `XGEN_*` env vars:

| CLI flag | Env var | Type | Default |
|---|---|---|---|
| `--max-memory` | `XGEN_MAX_MEMORY_GB` | float | None |
| `--mlx-cache-limit` | `XGEN_MLX_CACHE_LIMIT_GB` | float | None |
| `--max-rss` | `XGEN_MAX_RSS_GB` | float | None |
| `--low-ram` | `XGEN_LOW_RAM` | bool | false |

Set in `.env` or shell:
```bash
export XGEN_MAX_MEMORY_GB=20
export XGEN_MLX_CACHE_LIMIT_GB=4
export XGEN_MAX_RSS_GB=22
```

---

## Apple Silicon Guidance

### Choosing values

| Machine RAM | Recommended settings | Notes |
|---|---|---|
| 16 GB | `--max-memory 12 --max-rss 14 --mlx-cache-limit 3` | Use `zimage-turbo` or `dev` only |
| 32 GB | `--max-memory 24 --max-rss 27 --mlx-cache-limit 6` | All models except `qwen`/`qwen-edit` |
| 64 GB | `--max-memory 48 --max-rss 52 --mlx-cache-limit 8` | All models comfortably |
| 128 GB (M4 Max 128) | No limits needed for any model | `qwen` ~38 GB peak is fine |

### How limits interact

1. **MLX soft cap fires first** (`--max-memory`): raises `RuntimeError` before allocation
2. **RSS backstop fires second** (`--max-rss`): polls real RSS, kills process
3. When you set `--max-memory X`, the backstop auto-derives as `X * 1.1` GB
   (10% headroom for Python runtime, mflux overhead, and non-tensor allocations)
4. Set `--max-rss` explicitly to override the auto-derived backstop

### Memory visibility

MLX reports memory in three categories:
- **Active**: currently allocated tensors (model weights + generation buffers)
- **Peak**: high-water mark since process start
- **Cache**: freed buffers retained for reuse (controlled by `--mlx-cache-limit`)

Use `--mem-report` to see all three after generation.

---

## Render lock cache clearing (single-resident-model guarantee)

The machine-global render lock (`~/.xgen/render.lock`, see `XGEN_RENDER_LOCK_PATH`
in the table above) does more than serialize renders: on the **outermost**
release of the lock (the point where a render — or a whole batch/project run
holding the lock across many renders — finishes), it unconditionally calls
`mlx.core.clear_cache()`. This drops OS-visible RSS from a peak of ~30-37 GB
down to ~4.5 GB within seconds of the render finishing, and keeps it flat for
the rest of the process's life — this is what enforces "at most one process
holds a rendering model resident at a time" even for a long-lived `xgen serve`
process that only rendered once. It fires regardless of `--low-ram`.

**The ~4.5 GB floor is expected, not a leak.** `clear_cache()` frees MLX-tracked
buffers, including model weights, but a GPU-driver residual (Metal /
"IOAccelerator" allocations) is not reclaimable by `clear_cache()` — it persists
until the process exits. Any xgen process that has rendered at least once will
show this floor.

## Implementation Details

- Memory limits are applied **idempotently once per process** (before model weights load)
- The RSS watchdog runs as a **daemon thread** (`xgen-rss-watchdog`)
- The watchdog uses `threading.Event.wait(timeout=0.5)` — can be cleanly stopped
- `os._exit(137)` bypasses all atexit handlers and finalizers — this is intentional
  to avoid hanging during OOM cleanup

See `src/xgen/memory_guard.py` and `src/xgen/config.py` for implementation.
