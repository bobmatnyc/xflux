# Infographic

`xflux infographic` turns a text prompt into a shareable infographic in one of
four formats: **markdown**, **mermaid**, **svg**, or **png**.

> **Network note.** Image and video generation run locally. The infographic
> feature uses the network for **content generation**, drafted by an LLM
> through the [OpenRouter](https://openrouter.ai) API; it is one of four
> optional network providers (see the README). **All rendering stays local** — Markdown→HTML sanitisation
> (nh3), SVG validation, and SVG→PNG rasterisation (resvg-py, a self-contained
> Rust wheel — no system Cairo). When no API key is configured the feature fails
> fast with a clear, actionable error and never silently degrades.

```bash
xflux infographic "history of the internet" --format markdown
xflux infographic "how photosynthesis works" --format mermaid
xflux infographic "the water cycle" --format svg -o ./out
xflux infographic "AI milestones 2015-2026" --format png --width 1600 --json
```

---

## Setup — the OpenRouter API key

Content generation needs an OpenRouter API key. Store it in a **git-ignored**
`.env.local` at the project root (never in a tracked file):

```dotenv
# .env.local  (git-ignored — never committed)
OPENROUTER_API_KEY=sk-or-v1-...
```

The key is read from `.env.local` **or** the `OPENROUTER_API_KEY` /
`XGEN_OPENROUTER_API_KEY` environment variables. It is never logged and never
written to any output. A missing key produces:

```
OpenRouter API key is not configured. Infographic content generation needs a
key: set OPENROUTER_API_KEY in .env.local at the project root (or export
OPENROUTER_API_KEY / XGEN_OPENROUTER_API_KEY).
```

### Choosing the model

The LLM is swappable via `XGEN_INFOGRAPHIC_MODEL` (an OpenRouter model slug) or
the per-run `--model` flag:

```bash
XGEN_INFOGRAPHIC_MODEL=openai/gpt-4o xflux infographic "org chart" --format svg
xflux infographic "org chart" --format svg --model google/gemini-2.5-pro
```

Default: `anthropic/claude-sonnet-4.5`.

---

## Formats

| Format | Output file | What the LLM produces | Local rendering |
|---|---|---|---|
| `markdown` | `.md` | A structured Markdown infographic (headings, tables, light emoji) | Rendered to sanitised HTML in the web UI |
| `mermaid` | `.mmd` | One valid Mermaid diagram source (fences stripped) | Rendered client-side in the web UI (vendored `mermaid.min.js`, offline) |
| `svg` | `.svg` | A complete standalone `<svg>` document (validated as XML, `<script>` stripped) | Displayed inline |
| `png` | `.png` | The same SVG document | Rasterised locally via resvg-py (`--width`/`--height`) |

`svg`/`png` output is validated: the reply must parse as XML with an `<svg>`
root, and any `<script>` element is stripped defensively before the file is
written.

---

## CLI reference

```
xflux infographic generate PROMPT [OPTIONS]
```

| Flag | Default | Notes |
|---|---|---|
| `--format`, `-f` | `markdown` | `markdown`, `mermaid`, `svg`, or `png` |
| `--width` | `1200` (png) | Raster width in px — **png only** |
| `--height` | auto | Raster height in px — **png only** |
| `--model` | `XGEN_INFOGRAPHIC_MODEL` | OpenRouter model slug override |
| `-o`, `--output` | dated output dir | Output directory |
| `--json` | off | Emit machine-readable JSON instead of a Rich panel |

Passing `--width`/`--height` with a non-png format is an error (exit code 1).

### JSON output (for agents)

```bash
xflux infographic "the water cycle" --format svg --json
```

```json
{
  "path": "/…/output/2026-07-10/infographic/the-water-cycle_svg_20260710T142335.svg",
  "format": "svg",
  "model": "anthropic/claude-sonnet-4.5",
  "prompt": "the water cycle"
}
```

Each output has a JSON **sidecar** (same stem, `.json`) recording the prompt,
format, model, and `"source": "openrouter"`.

Output files land under `XGEN_OUTPUT_DIR/YYYY-MM-DD/infographic/` with the stem
`{prompt-slug}_{format}_{timestamp}`.

---

## Web UI

The Lightbox UI (`xflux serve`, or the desktop app) includes an **Infographic**
page at `/infographic`: a prompt textarea, a format selector, and a Generate
button. It POSTs to `/v1/infographic`, polls the job, then displays the result
(Markdown rendered to HTML, Mermaid rendered client-side offline, SVG/PNG shown
inline) with a Download link. Mermaid is rendered from a **locally vendored**
`mermaid.min.js` — no CDN, so it works fully offline.

---

## REST API

`POST /v1/infographic` (JSON body) submits an infographic job onto the shared
single-worker queue and returns `{job_id, status}`. Fetch the result via the
existing job endpoints:

```bash
curl -s localhost:8000/v1/infographic \
  -H 'content-type: application/json' \
  -d '{"prompt":"the water cycle","format":"svg"}'
# -> {"job_id":"…","status":"queued"}

curl -s localhost:8000/v1/jobs/JOB_ID          # poll until status=="succeeded"
curl -s localhost:8000/v1/jobs/JOB_ID/result   # download the .md/.mmd/.svg/.png
```

Request fields: `prompt` (required, ≥3 chars), `format`
(`markdown`/`mermaid`/`svg`/`png`, default `markdown`), `width`/`height` (png
only), `model` (optional slug). A missing API key surfaces as a **FAILED** job
whose `error` carries the actionable message (not an HTTP 500).

---

## MCP tool

The MCP server (`xflux mcp`) exposes `render_infographic`:

| Param | Default | Notes |
|---|---|---|
| `prompt` | — | 3+ characters |
| `format` | `markdown` | `markdown`/`mermaid`/`svg`/`png` |
| `width` / `height` | 1200 / auto | png only |
| `model` | configured | OpenRouter slug override |

Returns `{path, format, model, prompt}`. Domain errors (missing key, HTTP
failure, invalid model output) surface as a clean `ToolError`.

---

## How it works

1. **Draft** — `xgen.infographic.generate` builds a format-specific system
   prompt and calls OpenRouter (`xgen.infographic.client`). The reply is
   fence-stripped; svg/png replies are validated as XML and script-stripped.
2. **Render** — `xgen.infographic.render` renders Markdown → sanitised HTML
   (shared with the Lightbox README renderer) and rasterises SVG → PNG
   (resvg-py, lazily imported).
3. **Save** — `xgen.infographic.pipeline.run_infographic` writes the output file
   plus a JSON sidecar under the dated output directory.

All three surfaces (CLI, REST, MCP) call the same `run_infographic` pipeline.
