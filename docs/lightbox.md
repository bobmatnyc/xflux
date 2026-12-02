# xgen Lightbox

A no-build single-page application (SPA) to browse and review generated images, served locally and reachable from other devices on your network (for example over a VPN).

---

## Install

Lightbox is part of the optional `api` extra:

```bash
uv sync --extra api
```

This installs FastAPI, Uvicorn, and the Markdown renderer alongside xgen.

---

## Run

### Default (browse ~/xflux/output, port 8080)

```bash
xflux lightbox
```

### Custom root and port

```bash
xflux lightbox --root ~/xflux/output --port 9000
```

### All options

```
xflux lightbox [OPTIONS]

Options:
  --root PATH      Browse root directory (read-only)
                   [default: ~/xflux/output]
                   [env: XGEN_LIGHTBOX_ROOT]
  --host TEXT      Bind host  [default: 0.0.0.0]  [env: XGEN_LIGHTBOX_HOST]
  --port INTEGER   Bind port  [default: 8080]       [env: XGEN_LIGHTBOX_PORT]
  --reload         Enable auto-reload (not supported for lightbox; ignored)
```

### Via env vars

```bash
XGEN_LIGHTBOX_ROOT=/path/to/images XGEN_LIGHTBOX_PORT=9090 xflux lightbox
```

---

## Reach it from another device

Because the server binds to `0.0.0.0` by default it is reachable from other
devices on your network (for example over a VPN) without extra configuration.

1. Start the server on your Apple Silicon Mac:
   ```bash
   xflux lightbox --root "$XGEN_OUTPUT_DIR"
   ```
2. From another device on the same network, open:
   ```
   http://<host>:8080
   ```
   Replace `<host>` with the Mac's hostname or IP address on that network.

---

## Features

| Feature | Details |
|---|---|
| Recents landing | The default view (bare URL, no `#/…` hash) is a compact list of the most recently **generated** images across all `YYYY-MM-DD` date folders, newest-first — thumbnail + prompt + `model · date` per row. Click a row for the same lightbox/Save/Delete actions as the grid. "Browse all folders →" (or clicking the logo returns you to Recents) reaches the folder browser. |
| Directory browsing | Click folder chips to navigate deep trees |
| Breadcrumb trail | One-click jump to any ancestor directory |
| README rendering | `README.md` files in any directory are rendered as HTML above the grid |
| Image grid | Lazy-loaded thumbnails; dark responsive layout |
| Lightbox overlay | Click any thumbnail for full-resolution view |
| Prev / Next | Arrow keys or on-screen buttons; Escape to close |
| Metadata panel | Shows prompt, model, seed, steps, guidance, dimensions from JSON sidecar |
| No build step | Pure vanilla JS; no Node, no bundler |

---

## API endpoints

The SPA consumes these JSON/file endpoints:

| Endpoint | Description |
|---|---|
| `GET /api/recent?limit=<N>` | JSON: `{images, limit}` — the `N` most recently generated images (default 20, clamped 1–200) across all `YYYY-MM-DD` date folders, newest-first by file mtime. Each item reuses `/api/list`'s image shape (`name, path, image_url, thumb_url, sidecar`) plus an `mtime` epoch field. Scans the root and its date folders only (short-circuits once `limit` reached); non-date subfolders are reached via `/api/list`. |
| `GET /api/list?path=<relpath>` | JSON: dirs, images (with inlined sidecar), breadcrumbs, readme_html (single level, non-recursive) |
| `GET /api/image?path=<relpath>` | Streams the original image at full resolution |
| `GET /api/thumb?path=<relpath>&size=<px>` | JPEG thumbnail (Pillow, cached, max 1024 px) |

---

## Security

- **Read-only**: the server never writes or deletes files under the browse root.
- **Path confinement**: every `path` query parameter is validated by `_safe_resolve()`:
  - Absolute paths are rejected immediately (HTTP 403).
  - Any component equal to `..` is rejected (HTTP 403).
  - After `Path.resolve()` (which follows symlinks), the result must be
    `is_relative_to(root)` — symlink escapes are blocked (HTTP 403).
- **README sanitisation**: the rendered HTML strips `<script>` tags so a README
  cannot inject JavaScript into the browser.
- **Size cap on thumbnails**: the `size` parameter is clamped to [64, 1024] px;
  values outside that range return HTTP 422.
- **No authentication**: the lightbox is designed for private networks.
  Do not expose it on a public IP without adding a reverse-proxy with auth.
