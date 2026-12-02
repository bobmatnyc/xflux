# Phase D Implementation Plan: REST API (FastAPI + async job queue)

**Date:** 2026-06-30
**Scope:** Add an HTTP interface to xgen image generation, backed by an in-process
async job queue with a single background worker. Image generation only (v1).

**Safety net:** `make check` = ruff format-check + ruff lint + mypy --strict + pytest.
No step is accepted unless `make check` stays green end-to-end. All tests run OFFLINE
(no mflux, no model weights, no network).

---

## Binding decisions (signed off)

1. **Framework:** FastAPI + uvicorn, shipped as an OPTIONAL extra `api` in
   `pyproject.toml`. The core package must still `import xgen` without fastapi.
2. **Execution:** async in-process job queue. `POST /v1/generate` returns a
   `job_id` immediately; a SINGLE background worker thread processes jobs
   one-at-a-time (FIFO).
3. **Scope:** IMAGE generation only for v1. Video and project rendering are
   deliberately out of scope.

---

## Why a single worker

On Apple Silicon, MLX keeps model weights in unified memory inside the process.
Two concurrent generations would load two weight sets and OOM (or trip the RSS
watchdog → `os._exit(137)`). A single worker thread serialises generation so the
process holds at most one model at a time — the same invariant the CLI render
lock enforces machine-wide. The queue gives fair FIFO ordering and lets the HTTP
layer return instantly instead of blocking a connection for 30–60+ seconds.

---

## Module layout

```
src/xgen/api/
  __init__.py    # re-exports create_app(); friendly ImportError when fastapi absent
  schemas.py     # Pydantic v2 request/response contracts (no Any)
  jobs.py        # JobStatus, Job, _generate_image_seam, JobManager (the core)
  app.py         # create_app() factory: routes, error handlers, JobManager wiring
```

- `schemas.py` imports only pydantic — safe to import anywhere.
- `jobs.py` imports `AppConfig`, `ImageResult`, `GenerateRequest`. The real
  generation call (`xgen._api.generate_image`) is imported lazily inside the seam
  so mflux never loads at import time and tests can monkeypatch the seam.
- `app.py` imports fastapi at module top-level — this is the ONLY module that
  hard-requires the `api` extra. It is reached only via `xgen.api` or `create_app()`.

The CLI gains one command, `xgen serve`, which lazily imports uvicorn +
`xgen.api.create_app`. If the extra is missing it prints an install hint and
exits non-zero — `xgen --help` and every other command stay fastapi-free.

---

## Job lifecycle state machine

```
            submit()                 worker picks up           seam returns
  (none) ───────────► QUEUED ──────────────────► RUNNING ──────────────► SUCCEEDED
                                                     │
                                                     └── seam raises ───► FAILED
```

- `JobStatus` is a `StrEnum` (`queued`, `running`, `succeeded`, `failed`) so values
  compare as plain strings and serialise without `.value`.
- Each `Job` carries a `threading.Event` set once it reaches a terminal state
  (`succeeded`/`failed`). `wait_for_job()` blocks on this event — no sleep loops,
  fully deterministic for tests.
- Terminal states are immutable; the worker never re-runs a job.

`Job` fields: `id`, `status`, `prompt`, `model`, `created_at`, `request`
(the original `GenerateRequest`, so the worker has the full parameter set),
`result_path`, `error`, `started_at`, `finished_at`, and the private `_event`.

---

## Concurrency model

- `JobManager` owns a `dict[str, Job]` guarded by a single `threading.Lock`, a
  `queue.Queue[str]` of job IDs, and ONE daemon worker thread started in
  `__init__`.
- `submit()` creates the Job under the lock, enqueues the ID, returns immediately.
- `_worker_loop()` blocks on `queue.get(timeout=1.0)` (the timeout lets the daemon
  exit cleanly with the process), transitions the job to RUNNING, calls the seam,
  then writes SUCCEEDED/FAILED — all state mutations happen under the lock.
- The worker catches `Exception` around the seam (a job failure must never kill
  the worker) and always `_event.set()` + `task_done()` in a `finally`.
- The daemon thread means no explicit shutdown handshake is needed; when the
  uvicorn process exits the thread dies with it.

---

## Endpoint contracts

All under `/v1`.

| Method | Path | Success | Notes |
|---|---|---|---|
| POST | `/v1/generate` | 200 `JobSubmitResponse` | `{job_id, status:"queued"}`. 422 on bad body. |
| GET | `/v1/jobs/{id}` | 200 `JobStatusResponse` | 404 unknown id. `result_available` true only when succeeded + PNG on disk. |
| GET | `/v1/jobs/{id}/result` | 200 `image/png` | 404 unknown/failed/missing-file; 409 while queued/running. |
| GET | `/v1/models` | 200 `list[ModelInfo]` | Sorted `MODEL_REGISTRY` entries. |
| GET | `/v1/health` | 200 `HealthResponse` | `{status:"ok", version, worker_running}`. |

`GenerateRequest` exposes the safe text-to-image subset of `generate_image()`:
`prompt` (required, min 3 chars), `model` (default `dev`), and optional
`seed`/`steps`/`width`/`height`/`guidance`. File-upload modes (style_ref, mask,
control_image, img2img) are out of v1 scope.

---

## Error mapping

| Source | HTTP | Body |
|---|---|---|
| Pydantic validation (bad request body) | 422 | FastAPI default validation error |
| `InvalidRequestError` (raised from xgen) | 422 | `ErrorResponse(error="invalid_request", detail=...)` |
| `XgenError` (other xgen errors) | 400 | `ErrorResponse(error="xgen_error", detail=...)` |
| Unknown job id | 404 | FastAPI `HTTPException` detail |
| Result requested too early | 409 | FastAPI `HTTPException` detail |
| Unexpected exception | 500 | FastAPI default |

Note: generation runs in the background worker, so a bad model name does NOT
surface as a 4xx at submit time — the job is accepted (queued) and later marked
`failed` with the error message available via `GET /v1/jobs/{id}`. The
`InvalidRequestError`/`XgenError` handlers cover errors raised synchronously in
request handling (kept for forward-compatibility and any future synchronous
validation paths).

---

## Dependency-extra strategy

- `[project.optional-dependencies] api = ["fastapi>=0.115", "uvicorn>=0.32"]`.
- Dev group additionally pins `fastapi`, `uvicorn`, `httpx` (httpx powers
  `fastapi.testclient.TestClient`) so `make check` exercises the API.
- `xgen.api.__init__` wraps the `from xgen.api.app import create_app` in a
  `try/except ImportError` that re-raises with a `uv sync --extra api` hint.
- `xgen serve` imports uvicorn + the factory lazily and degrades to a friendly
  error + exit 1 when the extra is absent.
- Guard test: a subprocess `import xgen` asserts `fastapi not in sys.modules`.

---

## Test strategy

`tests/test_rest_api.py`, all offline:

- Monkeypatch `xgen.api.jobs._generate_image_seam` with a fake that writes a tiny
  1×1 PNG and returns an `ImageResult`. The real worker code path runs; mflux never
  loads.
- Synchronise with `JobManager.wait_for_job()` (threading.Event) — never sleeps.
- Coverage: submit returns job_id; 422 on missing/short prompt and negative seed;
  bad model still queues; full success lifecycle (submit → succeeded → PNG bytes);
  failure path (seam raises → failed → result 404); worker survives a failure;
  `/v1/models` lists registry keys; `/v1/health` ok; single-worker invariant (a job
  submitted while another runs stays QUEUED); bounded-history eviction; and the
  `import xgen` does-not-import-fastapi subprocess guard.

---

## Out of scope (future phases)

- Video / project endpoints.
- Auth, rate limiting, TLS (the server binds loopback by default).
- Persistent job store (jobs are in-memory; restart loses history).
- Multi-worker / multi-GPU fan-out (the single-worker invariant is intentional).
