# REST API

xgen ships an optional local REST API for image generation. It wraps the same
in-process MFLUX/MLX pipeline the CLI uses, behind a small FastAPI server with an
asynchronous job queue: you submit a prompt, get a `job_id` back immediately, then
poll for status and download the finished PNG.

The server is **local-first** — it binds to `127.0.0.1` by default and performs no
cloud calls. It is meant for driving xgen from other tools, scripts, and UIs on the
same machine (or a trusted LAN if you change the bind host).

---

## Install

The API dependencies (FastAPI + uvicorn) are an optional extra, kept out of the
core install so `xgen --help` stays fast and dependency-light.

```bash
# uv (recommended)
uv sync --extra api

# or pip
pip install 'xgen[api]'
```

If you run `xgen serve` without the extra installed, it prints an install hint and
exits non-zero.

---

## Start the server

```bash
xflux serve                       # 127.0.0.1:8000 (defaults)
xflux serve --host 0.0.0.0 --port 9000
xflux serve --reload              # dev auto-reload (do not use in production)
```

Equivalent underlying command: `uv run xgen serve`.

Configuration (all overridable via `XGEN_*` env vars):

| Setting | Flag | Env var | Default |
|---|---|---|---|
| Bind host | `--host` | `XGEN_API_HOST` | `127.0.0.1` |
| Bind port | `--port` | `XGEN_API_PORT` | `8000` |
| Job history | — | `XGEN_API_JOB_HISTORY` | `100` |
| Lightbox UI | `--lightbox` / `--no-lightbox` | `XGEN_API_SERVE_LIGHTBOX` | `true` |
| Lightbox browse root | `--lightbox-root` | `XGEN_API_LIGHTBOX_ROOT` | output dir |

`XGEN_API_JOB_HISTORY` bounds how many completed jobs are retained in memory before
the oldest are evicted. Jobs are in-memory only — restarting the server clears them.

### Lightbox UI co-mount

By default `xflux serve` also mounts the Lightbox image-browser SPA at `/`.
Generated images are immediately browseable at `http://127.0.0.1:8000/` without
additional setup. Disable with `--no-lightbox` or `XGEN_API_SERVE_LIGHTBOX=false`.

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs` once running.

---

## Concurrency model

A single background worker thread processes jobs **one at a time** (FIFO). This is
intentional: on Apple Silicon, MLX holds model weights in unified memory, so two
concurrent generations would load two weight sets and exhaust RAM. Submitting many
jobs is fine — they queue and run in order.

---

## Endpoints

All endpoints live under `/v1`.

### POST /v1/generate

Submit an image generation job. Returns immediately with a `job_id`.

Request body (`prompt` required, min 3 chars; everything else optional):

```json
{
  "prompt": "a red fox in fresh snow, cinematic lighting",
  "model": "dev",
  "seed": 42,
  "steps": 20,
  "width": 1152,
  "height": 1536,
  "guidance": 3.5,
  "controls": {
    "shot_size": "MCU",
    "lighting_style": "rembrandt",
    "color_grade": "teal_orange"
  }
}
```

`controls` is optional. All sub-fields are optional; see [docs/mcp.md](mcp.md) for
valid enum values for each field.

Omitted optional fields fall back to the model's registry defaults. Response:

```json
{ "job_id": "f3c1...", "status": "queued" }
```

Request validation errors (missing prompt, prompt shorter than 3 chars, negative seed,
etc.) return `422` with FastAPI's native validation error shape:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "prompt"],
      "msg": "String should have at least 3 characters",
      "input": "ab"
    }
  ]
}
```

Note: an unknown `model` is **accepted** at submit time and fails later in the
worker — check the job status to see the error (which appears in the job's `error`
field as a generation-time error).

### GET /v1/jobs/{job_id}

Poll job status. Returns `404` for an unknown id.

```json
{
  "job_id": "f3c1...",
  "status": "succeeded",
  "error": null,
  "created_at": "2026-06-30T14:23:35Z",
  "model": "dev",
  "prompt": "a red fox in fresh snow, cinematic lighting",
  "result_available": true
}
```

`status` is one of `queued`, `running`, `succeeded`, `failed`. `error` is non-null
only when `failed`. `result_available` is true only when the job succeeded and the
PNG exists on disk.

### GET /v1/jobs/{job_id}/result

Download the generated PNG (`image/png`).

- `200` — PNG bytes, for a succeeded job.
- `409` — the job is still `queued` or `running`; try again later.
- `404` — unknown id, the job `failed`, or the file is missing.

### GET /v1/models

List the models available for generation (sorted):

```json
[
  { "name": "dev", "kind": "t2i", "default_steps": 20, "default_guidance": 3.5 },
  { "name": "zimage-turbo", "kind": "t2i", "default_steps": 4, "default_guidance": null }
]
```

### GET /v1/health

Liveness probe:

```json
{ "status": "ok", "version": "0.2.0", "worker_running": true }
```

`worker_running` reports whether the background worker thread is alive.

### GET /v1/output/status

Is the configured output directory writable *right now*? The default output root
lives on a removable volume, so this changes while the server runs.

```json
{
  "available": false,
  "reason": "unmounted",
  "path": "/path/to/output/2026-08-05/images",
  "root": "/path/to/output",
  "message": "Volume '/Volumes/Example' is not mounted, so output directory … "
}
```

- `available` — `false` when the pre-flight guard rejects the directory. Always
  HTTP 200: the server answered correctly, it is the disk that is missing.
- `reason` — `ok`, or one of `unmounted`, `hidden`, `unreachable`, `privacy`,
  `not_writable`. **Branch on this, not on `message`** — the prose is expected to
  change; the codes are the contract.
- `path` — the directory a job would write into. `root` — the configured output
  root, i.e. what the Settings page changes.
- `message` — the guard's own text, `null` when available.

The check is `ensure_output_dir_writable`, the same function job submission
calls, so this can never disagree with what a submit would do. It creates
nothing, and costs one `stat` plus a create-and-unlink probe on the happy path —
cheap enough to poll. The Lightbox pages call it on load, on focus and on a
one-minute interval (see `/output-status.js`) to banner an unavailable volume
before you set up a job.

---

## Error Responses

The API returns errors in two main shapes:

### Validation and Not-Found Errors (FastAPI Native)

Request validation errors (422), not-found errors (404), and conflict errors (409)
use FastAPI's native error response shape with a `detail` field:

**422 Validation Error** (e.g., missing or invalid request parameters):
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "prompt"],
      "msg": "String should have at least 3 characters",
      "input": "ab"
    }
  ]
}
```

**404 Not Found** (e.g., unknown job id):
```json
{
  "detail": "Job 'abc123' not found"
}
```

**409 Conflict** (result not yet available; job is still queued or running):
```json
{
  "detail": "Job 'abc123' is still queued — try again later"
}
```

### Generation-Time Errors (Job Status Response)

If a job **fails during processing** (e.g., invalid model, out of memory during
generation), the error does **not** appear as an HTTP error response. Instead, the
job status becomes `failed`, and the error is reported in the job's `error` field
when you poll `GET /v1/jobs/{job_id}`:

```json
{
  "job_id": "abc123...",
  "status": "failed",
  "error": "Model 'unknown-model' not found in registry",
  "created_at": "2026-06-30T14:23:35Z",
  "model": "unknown-model",
  "prompt": "a red fox",
  "result_available": false
}
```

Always poll the job status to detect generation failures.

---

## Example session (curl)

```bash
# 1. Submit
JOB=$(curl -s -X POST http://127.0.0.1:8000/v1/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"a red fox in snow","model":"zimage-turbo","seed":42}' \
  | python -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')

# 2. Poll until done
curl -s http://127.0.0.1:8000/v1/jobs/$JOB

# 3. Download the result
curl -s http://127.0.0.1:8000/v1/jobs/$JOB/result -o fox.png
```

---

## Scope and limitations (v1)

- **Image generation only.** Video and project rendering are not exposed.
- **Text-to-image parameters only.** File-upload modes (style reference, mask /
  inpainting, ControlNet, img2img) are out of scope for v1.
- **In-memory jobs.** No persistence across restarts; bounded by
  `XGEN_API_JOB_HISTORY`.
- **No auth / TLS.** Bind loopback (the default) or place behind your own proxy.

For the design rationale see [design/phase-d-rest-api.md](design/phase-d-rest-api.md).
