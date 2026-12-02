# xflux desktop app

A native macOS window wrapping the Lightbox UI — no Terminal, no browser tab,
a real Dock icon. It owns the server lifecycle: starts an in-process REST API
+ Lightbox server on launch, stops it when you quit.

Stack: pywebview (Python, WKWebView-backed) over the same `xgen.api.create_app()`
FastAPI app used by `xflux serve`. No Rust, no Electron, no Tauri — pure Python,
matching the rest of the project.

---

## Two ways to run it

### 1. CLI (fastest for development)

```bash
uv sync --extra desktop      # one-time: installs pywebview + fastapi/uvicorn
xflux app                    # or: uv run xgen app
```

Opens the native window directly in your current shell. Closing the window
exits the process (and the background server with it).

### 2. Double-clickable `xflux.app`

```bash
make app                     # builds + installs /Applications/xflux.app, ad-hoc signed
```

This builds the bundle (staged under `dist/xflux.app` as an intermediate),
then installs it to `/Applications/xflux.app`, replacing any prior copy.
Open it from Finder (`/Applications`), Spotlight, or the Dock.

Installing into `/Applications` may require admin rights on some Macs — if
`make app` fails with a permission error, re-run as `sudo make app`, or
install into your user folder instead: `make app APP_INSTALL_DIR=~/Applications`
(use `$HOME/Applications` instead of `~/Applications` if your shell doesn't
expand `~` in `VAR=value` arguments, e.g. plain zsh without
`MAGIC_EQUAL_SUBST`).

`xflux.app` needs no manual `uv sync --extra desktop` step. The bundle execs
`uv run --project <root> --extra desktop python -m xgen.desktop.launcher`
against your existing project checkout — `uv run` syncs the project first, so
the `--extra desktop` flag re-installs pywebview (+ api/server deps) into the
shared `.venv` on every launch if a prior plain `uv sync` evicted them. It does
not vendor Python or dependencies. (The CLI path above still needs an explicit
`uv sync --extra desktop` because `uv run xgen app` does not pass the extra.)

#### Signing & Gatekeeper

`make app` ad-hoc signs the installed bundle (`codesign --force --deep --sign -`)
— no Apple Developer account needed. Apps built and installed locally are not
quarantined, so they open normally without the "unidentified developer" prompt.
A paid Developer ID certificate + notarization is only required if you want to
DISTRIBUTE the app to other Macs.

#### Privacy permissions (TCC)

macOS keys privacy grants — Files and Folders, Removable Volumes, Automation —
to an app's **code signature**. An ad-hoc signature has no Team ID, so the
designated requirement is the bare content hash of the bundle:

```
$ codesign -d -r- /Applications/xflux.app
# designated => cdhash H"f987cf5d6adb83f216ef4154641b12af355dcd46"
```

That sounds like every rebuild would revoke your grants. It does not, because
the bundle is deterministic. `make app` renders three inputs — the launcher
script (with the project root substituted in), `Info.plist` (with the version
substituted in), and the icon — so two builds from the same checkout produce a
byte-identical bundle and therefore an identical `cdhash`. Verified: two
consecutive `make app` runs into different directories both produced
`CDHash=f520b811f86e2d938e10b5c21442c981d99ca75a`.

**So: a routine `make app` after changing Python source does NOT reset your
permissions.** The app is a thin launcher that runs your checkout live (see
[How it works](#how-it-works)), so ordinary code changes never touch the bundle.

Four things DO change the `cdhash`, and each costs you a one-time re-grant:

- bumping the version (it is written into `Info.plist`),
- editing `packaging/desktop-app/launch.sh.template` or `Info.plist.template`,
- replacing the icon,
- **running `make app` from a different checkout** — the project root is baked
  into the launcher, so building from a second clone or a worktree yields a
  different bundle than building from your usual one.

There is no way to avoid this while ad-hoc signing; a stable identity across
content changes requires a real Developer ID certificate. If a permission
stops working right after a rebuild, re-grant it — that is expected, not a bug.

**Usage descriptions.** `Info.plist` declares `NSRemovableVolumesUsageDescription`,
`NSNetworkVolumesUsageDescription`, `NSDesktopFolderUsageDescription`,
`NSDocumentsFolderUsageDescription`, `NSDownloadsFolderUsageDescription`, and
`NSAppleEventsUsageDescription` (the last for "Save to Photos", which drives
Photos.app via `osascript`). These matter more than they look: without the key
for a given directory class, macOS does not prompt — it just refuses, and the
refusal reaches Python as an ordinary-looking permission error. Declaring a key
grants nothing; it only makes the prompt possible.

If a write to an external disk fails with a message naming Privacy & Security,
open System Settings → Privacy & Security → Files and Folders (and Removable
Volumes) and enable xflux. If xflux is not listed there at all, launch it and
retry the write once so macOS has a reason to prompt.

---

## How it works

- `src/xgen/desktop/launcher.py` — the whole app in one module:
  1. Picks a free ephemeral port on `127.0.0.1`.
  2. Sets `XGEN_API_SERVE_LIGHTBOX=1` and starts `xgen.api.create_app()`
     under `uvicorn` on a background daemon thread.
  3. Immediately creates a `pywebview` window showing an inline branded
     splash (`src/xgen/desktop/splash.html` — the xflux gradient mark, a
     spinner, "Starting…") so there's never a blank window during boot.
  4. Calls `webview.start(func=_finish_boot, ...)`: pywebview blocks the main
     thread (required by Cocoa) showing the window, while `_finish_boot` runs
     on a background thread, polling `GET /v1/health` until it returns 200
     (near-instant — model weights are loaded lazily on first generation
     job, not at server boot) and then navigating the window to
     `http://127.0.0.1:<port>/`. If health never comes up within the 15s
     timeout, it reveals the splash's error panel in place instead of
     hanging.
  5. When the window closes, `webview.start()` returns, the process exits,
     and the daemon server thread dies with it — no explicit shutdown code.
- `xflux.app` has a branded icon (`packaging/desktop-app/xflux.icns`,
  generated from `make_icon.py` + `make_icns.sh` — see below) and is
  generated by `make app` from templates in `packaging/desktop-app/`
  (`launch.sh.template`, `Info.plist.template`), staged at `dist/xflux.app`,
  then installed (and ad-hoc signed) to `/Applications/xflux.app` by default
  (override with `APP_INSTALL_DIR`). The launcher script resolves `uv` from
  `PATH` or common install locations (`~/.local/bin`, `~/.cargo/bin`,
  Homebrew), then execs the same `python -m xgen.desktop.launcher` entry
  point as the CLI path.
- Both `dist/xflux.app` and the installed `xflux.app` are build artifacts
  (`dist/` is git-ignored; the install dir is outside the repo entirely) —
  only the generator (Makefile targets + templates) is committed. Rebuild
  and reinstall any time with `make app`.

### App icon

`packaging/desktop-app/xflux.icns` — the gradient "X" mark (matching
`src/xgen/lightbox/static/favicon.svg`'s brand gradient) on a dark rounded
tile, at all required macOS sizes — is committed pre-built, so `make app`
just copies it into `Contents/Resources/` with no rasterizer needed at build
time. To regenerate it after a design change: `uv run python
packaging/desktop-app/make_icon.py` (writes `icon-1024.png` via Pillow), then
`packaging/desktop-app/make_icns.sh` (packs it into `xflux.icns` via the
stock `sips`/`iconutil` tools). Commit both the updated PNG and `.icns`.

### App discovery (`app.json`)

The desktop app binds its full `/v1` REST API to an ephemeral port chosen at
launch, which makes a running instance hard to find from outside the process.
Once the in-process server responds 200 on `GET /v1/health` (see `_finish_boot`
above), the launcher writes a small discovery file to:

```
~/Library/Application Support/xflux/app.json
```

(honouring `XGEN_SUPPORT_DIR` if set — the same override every other
Application Support path in xgen uses). Shape:

```json
{
  "port": 54213,
  "url": "http://127.0.0.1:54213",
  "pid": 4821,
  "started_at": "2026-07-09T12:34:56.789012+00:00"
}
```

An agent or external tool can read this file to discover and drive the live
app's REST API without spawning a second `xflux serve`. The write is
best-effort — a failure (permissions, disk full) is logged and never blocks
app launch. On a clean quit the file is removed via `atexit`; a stale file
left behind after a crash or force-quit is expected and harmless — **always
verify liveness with `GET /v1/health` on the recorded port** before trusting
the file, since the process it names may no longer be running.

---

## User content (presets, themes, style templates)

The desktop app shares the same backend as the CLI and `xflux serve`, so any
presets/themes/style templates you create or apply through it live in the
same macOS-standard location: `~/Library/Application Support/xflux/{presets,
themes,style-templates}/` (override the base dir with `XGEN_SUPPORT_DIR`).
Style-template CRUD from the app's UI (create/edit/delete) writes there too.
See `docs/deployment.md` for the full install-location reference and
`docs/configuration.md` for `XGEN_SUPPORT_DIR`.

---

## Private vault

The Settings page has a discreet **Private vault** control (under **Output
location**): enter a passphrase to unlock a per-session, AES-256 encrypted space
that all generated output and the gallery are redirected into. The passphrase is
never stored, and closing the app (or a restart) automatically locks the vault —
the desktop server runs on a daemon thread, so the vault is detached via an
`atexit` hook on window-close/process-exit.

While the vault is unlocked the **app window is ringed in purple**, on every
page and in both themes, so the mode is obvious at a glance; the ring clears the
instant you lock.

---

## Troubleshooting

- **"xflux could not find 'uv' on this Mac"** — install uv:
  `curl -LsSf https://astral.sh/uv/install.sh | sh`, then relaunch.
- **"xflux could not find its project at ..."** — the app was built from a
  checkout that has since moved or been deleted. Re-run `make app` from the
  current checkout.
- **App won't open at all** — verify the signature with
  `codesign --verify --verbose /Applications/xflux.app`; if `codesign` was
  unavailable at install time the app is unsigned and may need a one-time
  right-click → Open.
- **Window stays on the splash with an error message** — the health poll
  (15s timeout) failed; run `xflux app` from a terminal instead to see the
  underlying uvicorn error output.
- **A job fails with `[Errno 13] Permission denied: '/Volumes/<name>'`** — the
  volume is almost certainly not mounted; `/Volumes` is root-owned, so creating
  the absent mount point is what gets refused. Check `ls /Volumes/` before
  touching System Settings. See
  [troubleshooting.md](troubleshooting.md#errno-13-permission-denied-volumesname).
- **A permission that used to work stopped after a rebuild** — expected only if
  the rebuild changed the bundle (version bump, template edit, new icon, or a
  build from a different checkout). See
  [Privacy permissions (TCC)](#privacy-permissions-tcc).

See also: [xflux.md](xflux.md) (CLI launcher), [rest-api.md](rest-api.md)
(the REST API the desktop app serves), [lightbox.md](lightbox.md) (the UI
it displays).
