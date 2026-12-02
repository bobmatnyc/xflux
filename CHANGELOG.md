# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- **`xgen --version`.** Prints the installed package version and exits 0 without
  running a subcommand (#5).
- **`xflux tag` — photo tags and captions from a Lemonade vision model.**
  `xgen.vision.lemonade.classify_image()` sends a downscaled in-memory copy of a
  photo to a Lemonade server's OpenAI-compatible `/chat/completions` endpoint
  (default `http://localhost:13305/api/v1`, model `Qwen3-VL-4B-Instruct-GGUF`; the
  base URL is user-set and its host must be local unless remote hosts are
  allowed, see below) and
  returns normalised tags, a caption and the model name. The original file is
  never written. A reply that is not valid JSON, has an empty caption, or leaves
  no tag (including when `--labels-file` filters out every tag) gets one stricter
  retry, then a typed error; no default tags are invented and no empty result is
  returned. `xflux tag` prints one JSON line per
  image and exits 1 if any image failed. Config: `XGEN_LEMONADE_*`. See
  `docs/vision.md`.
  The tag path does not import `psutil` or `xgen.memory_guard`: both are now
  imported only where the RSS watchdog and the Wan subprocess use them.
- **`xflux tag` refuses a non-local Lemonade host unless `--allow-remote`.**
  Before any image is read or sent, the base URL host must be `localhost` or
  `*.localhost`, a `*.local` mDNS name, or a loopback, private (RFC 1918, IPv6
  ULA) or link-local IP literal. DNS is not resolved, so any other hostname
  needs the opt-in. Opt in with `--allow-remote` or
  `XGEN_LEMONADE_ALLOW_REMOTE=1` (`AppConfig.lemonade_allow_remote`). A
  malformed URL is always refused. `classify_image()` raises
  `LemonadeHostError`; `xflux tag` reports it as a usage error (exit 2, no
  JSON lines). See `docs/vision.md` (#2).

- **An "Output folder unavailable" banner, before you do the work** — the output
  root defaults to a removable volume, and until now the only thing that knew it was
  gone was the submit-time guard: you picked a model, wrote a prompt, uploaded a
  photo, pressed the button, and *then* found out. Every work page (Generate,
  Improve, Style, Video, Infographic) plus the launcher, the gallery and Settings now
  check on load, on window focus, and once a minute while the page is visible. When
  the check fails they show a bar naming the configured root, the one-line diagnosis,
  a link to the Settings page and a Re-check button; the bar clears itself when the
  volume comes back, without a reload.

  It stays silent whenever it cannot tell — a 404 (standalone `xgen lightbox` serves
  no `/v1` routes), a failed fetch, an unparseable body. A false alarm on every
  standalone page would be worse than no alarm. The submit-time guard is unchanged
  and is still what refuses the work; this only moves the *notice* earlier.

  New shared module `/output-status.js`, registered in the static-asset table
  alongside `/error-copy.js` and friends — a plain global-scope script, no bundler.

- **`GET /v1/output/status`** — the cheap probe the banner reads: `available`,
  a machine-readable `reason` (`ok`, `unmounted`, `hidden`, `unreachable`, `privacy`,
  `not_writable`), the `path` a job would write into, the configured `root`, and the
  guard's `message`. Always HTTP 200 — an unreachable disk is a correct answer, not a
  server error. The check *is* `ensure_output_dir_writable`, the same function job
  submission calls, so the banner and the submit path cannot disagree; it creates
  nothing and costs one `stat` plus a create-and-unlink probe on the happy path.
  Clients should branch on `reason`, never on the message text.

- **Privacy usage descriptions in the desktop app's `Info.plist`** —
  `NSRemovableVolumesUsageDescription`, `NSNetworkVolumesUsageDescription`,
  `NSDesktopFolderUsageDescription`, `NSDocumentsFolderUsageDescription`,
  `NSDownloadsFolderUsageDescription`, and `NSAppleEventsUsageDescription`. Without
  the key for a directory class macOS never prompts — it refuses outright, and the
  refusal reaches Python looking like an ordinary permission error. The bundle
  previously declared none, so an external-disk write could only ever fail. The last
  key covers "Save to Photos", which drives Photos.app through `osascript`.

  This changes `Info.plist`, and therefore the ad-hoc bundle's `cdhash`, which is the
  designated requirement macOS keys privacy grants to — so the next `make app` costs a
  one-time re-grant. Subsequent rebuilds do not: `make app` is deterministic (two
  consecutive builds both produced `CDHash=f520b811f86e2d938e10b5c21442c981d99ca75a`),
  so only a version bump, a template or icon edit, or a build from a different
  checkout resets a grant. `docs/desktop.md` now documents this.

- **"Reset to defaults" on the Improve page** — the escape hatch from a restored
  session. The page persists every develop setting to IndexedDB and restores it on the
  next visit, with the restore running *after* the shipped defaults are applied so tuned
  values always win. That is the right default (a slider deliberately moved to 0.30 must
  still read 0.30 tomorrow) but it had no exit: anyone who visited before the strengths
  were softened stayed pinned to dehaze 0.35 / clarity 0.25 / acutance 0.40 / tone 0.20
  indefinitely, and Lens upgrade or AI enhance stayed enabled forever once either had
  been ticked once. The new button, at the right-hand end of the develop-settings
  toolbar, restores **both** halves of the shipped state in one click — enablement
  (white balance + dehaze/sharpen on; Lens upgrade, AI enhance, Remove object off) and
  every strength — by calling the same `applyDefaultEnabledSettings()` /
  `applyLensUpgradeDefaults()` the page itself uses, so it can never carry a stale copy
  of a constant. Quality is re-read from the Settings page's persisted
  `default_quality`, exactly as a fresh page load does. The write is scoped to the
  settings half of the session record, so the loaded photo, staged crop, current result
  and any **still-running develop job** all survive a reset — which is also why it asks
  for no confirmation: it destroys no data, and `window.confirm` is reserved here for
  irreversible deletes. It reports through the page's own status line.

- **Copy an image to the clipboard from Improve and the Gallery** — a new `Copy`
  control sits beside the existing Save controls on the Improve toolbar (copies the
  **After** pane's develop result; disabled in lockstep with Save, so it can never
  quietly copy the Before image) and in the Gallery's lightbox detail view (copies the
  **full-resolution** file from `image_url`, not the grid thumbnail). One shared
  implementation, `src/xgen/lightbox/static/copy-image.js`, serves both the browser and
  the `xflux app` desktop shell — unlike Save, this needs **no native bridge**: the
  async Clipboard API was measured working inside a real pywebview WKWebView
  (`navigator.clipboard.write` + `ClipboardItem`, landing `public.png` and
  `public.tiff` on the general pasteboard), so `xgen/desktop/launcher.py` is untouched.
  Two WebKit behaviours are handled explicitly because both fail *silently* rather than
  loudly: a write of a non-PNG-typed image **resolves** while leaving nothing pasteable
  behind (`ClipboardItem.supports('image/jpeg')` is `false`), so every image is
  normalised to real PNG bytes first; and the `ClipboardItem` must be built from a
  **promise** inside the click's own turn, since awaiting the bytes first spends the
  user activation the write requires. Both surfaces report success *and* failure —
  a status line on Improve, a button-label flash plus `window.alert()` in the Gallery —
  and name the byte count, so a large copy is never a silent pause. Very large images
  are copied at full resolution and flagged as large in the message rather than
  downscaled or refused (a 55.8 MB PNG measured 2.5 s and ~132 MB resident on the
  pasteboard, since WebKit also materialises a TIFF flavour).
- **Anatomy-guard detector timeout** — new `XGEN_ANATOMY_DETECTOR_TIMEOUT` environment
  variable (default 5.0 s) sets the connect/probe timeout for the anatomy-guard's
  Ollama/moondream backend (issue #112).
- **Request-body diagnostics on "Field required" 422s** — a 422 for a missing required
  body field now carries a `request_diagnostic` object (content-type, declared
  content-length, bytes actually received, whether the body stream was read at all,
  the multipart part *names* that arrived, and whether that part list was cut short
  by the 8 KiB sniff window) and logs the same at warning level. The `detail` payload
  is unchanged, so no client or test contract moves. The Improve page pairs this with
  a client-side descriptor of the FormData keys and file name/size/type it built,
  surfaced in the error banner itself. Previously a multipart body missing the part,
  a JSON body, an empty body, and a body-less POST all produced a byte-identical
  error, which is why the intermittent `POST /v1/develop` "spec Field required"
  failure could not be reproduced — a recurrence is now self-diagnosing from a
  screenshot alone (`src/xgen/api/diagnostics.py`, issue #113). Only the `name`
  parameter of a part's Content-Disposition header is ever emitted: part *values* and
  *filenames* are not, so no prompt, instruction, or image data can reach a log or a
  response.

### Fixed

- **`make check` no longer exits 139 on a suite where every test passed** (#40).
  PyTorch's global C++ `ThreadPool` destructor races with CPython teardown on Apple
  Silicon, so the process could die with SIGSEGV after pytest had already reported a
  green run — a quality gate that goes red at random. `tests/conftest.py` now hands
  pytest's own exit status straight to the kernel via `os._exit` at
  `pytest_unconfigure`, once every other plugin has finished and only when torch was
  actually loaded, so C++ global destructors never run. A failing suite still exits
  non-zero; `tests/test_conftest_hard_exit.py` pins that in a subprocess.
- **The pre-commit mypy hook is pinned to the project's own mypy, and passes** (#107).
  It ran a bundled mypy 1.11 that cannot parse PEP 695 generics, so shared modules had
  to fall back to classic `TypeVar` + `# noqa: UP047`; it also had no fastapi, so it
  had been failing outright on three unrelated `[misc]` errors. The hook now pins mypy
  2.1.0 plus each typed dependency at the version uv resolves, checks `generators/`
  instead of excluding it, and `src/xgen/cli_config.py` uses
  `def use_config_default[T](...)` with no noqa.
- **A prompt too long for the model is no longer cut in silence** (#114). FLUX.1-dev
  encodes at most 512 T5 tokens; mflux tokenizes with `truncation=True` and an
  explicit `max_length`, which is exactly the call shape that suppresses
  transformers' own "sequence is longer than" warning. Nothing was printed, and the
  JSON sidecar then recorded the full submitted prompt as the one "actually used" —
  so the record contradicted what the encoder saw. Measured on nine real runs,
  36–69% of each prompt was discarded, always from the tail, which is where style
  and colour instructions had been placed.

  xflux now counts the prompt with the model's *own* loaded tokenizer before
  generation starts and warns on stderr when it does not fit, naming the count, the
  limit, how much was dropped and the text at the cut point. The limit is read off
  each encoder rather than hardcoded, so `dev` reports 512, `schnell` 256, CLIP 77
  and ERNIE 2048 without a per-model table. The sidecar keeps `prompt` as the prompt
  you submitted and adds `prompt_truncated`, `prompt_tokens` (per-encoder count,
  limit and discarded count) and `prompt_encoded` (the text that survived). When no
  tokenizer can be inspected `prompt_truncated` is `null`, not `false` — "could not
  measure" is not "it fitted". The check reuses tokenizers already in memory, so it
  costs no download and no network, and any failure inside it is swallowed: a
  diagnostic must never be the reason a generation fails. Limits and the sidecar
  shape are documented in `docs/models.md`.

- **The output guard no longer tells you to mount a volume that is already mounted.**
  The entry below claims that `[Errno 13] Permission denied: '/Volumes/Example'`
  "almost always means the volume is not mounted". That is wrong for the case it was
  written about. `/Volumes/Example` was mounted and writable the whole time
  (`/dev/disk11s1 on /Volumes/Example (apfs, local, …)`, `drwxrwxr-x <user> staff`); the
  desktop app simply could not see it. The diagnosis came from a probe run in a
  sandboxed shell that could not see the volume either, and the guard shipped that
  mistake as user-facing advice: "the volume is not mounted… connect or mount
  'Example'".

  The premise the guard was built on does not hold. A process denied access to a
  mounted volume cannot distinguish it from a missing one — measured on macOS with
  Python 3.13, a denied `/Volumes/Example` gives `os.stat` → `EPERM`,
  `os.path.exists()` → `False`, and `Path.exists()` → *raises `PermissionError`*.
  Reading "my syscall says absent" as "the disk is unplugged" is therefore never
  sound. The system mount table is: it still lists the volume when the calling
  process cannot stat, list or write it (verified under `sandbox-exec` denial, and
  against genuinely TCC-protected directories, where `stat` succeeds and `listdir`
  fails with `EPERM`).

  So the guard now asks the mount table before blaming the hardware. A volume it
  lists gets a new branch naming macOS privacy (TCC) as the cause, with the remedy
  that actually applies — Privacy & Security → Files and Folders / Removable Volumes,
  or Full Disk Access — plus the reason no prompt may ever have appeared: an
  ad-hoc-signed bundle declaring no usage description is never offered the grant, so
  `make app` is needed to pick up the declarations added in this release. The
  not-mounted branch survives for the case where the mount table agrees the volume is
  absent, and now cites that check in its text so the claim can be checked rather
  than believed.

  Two further defects of the same shape, both fixed: the guard reached the mount
  point through `Path.exists()`, so a privacy-denied volume escaped as an unhandled
  `PermissionError` instead of an `OutputDirError` — no caller catches that; and the
  ancestor walk treated a denied directory as absent and stepped over it, so a
  protected `~/Documents` or `~/Desktop` was silently skipped and the write probe
  anchored somewhere harmless higher up. Denied ancestors are now reported by name,
  outermost first, since that is the directory the reader can actually grant.

- **`[Errno 13] Permission denied: '/Volumes/Example'` now explains itself, and every
  pipeline checks the output directory before doing the work instead of after.** The
  #111 guard was wired into image dispatch and video only. Improve/develop,
  infographic, video-extend, cloud video, and the three cloud image providers each
  resolved and `mkdir`'d the output directory as their LAST step, so an unmounted
  output volume killed the run only after the photo had been decoded, the model had
  run, or the API call had been paid for — and reported it as that bare OSError.
  Reproduced against the running desktop app: `POST /v1/generate` returned the guard's
  full explanation, `POST /v1/develop` returned the raw errno. All six now call the
  guard first; `run_develop`, `run_video_extend`, and `run_cloud_video` also reuse the
  directory they validated, so a run spanning midnight can no longer encode into a
  dated directory it never checked.

  The message was the other half of the bug. An *absent* volume surfaces from the
  kernel as errno 13 — `/Volumes` is owned by root, so what actually gets refused is
  creating the missing mount point — which reads as a permissions or macOS-privacy
  failure and sends the reader to System Settings to fix something that was never
  broken. The guard now separates four causes and names the one it is most often
  confused with: volume not mounted (and explicitly *not* a permissions or privacy
  problem, quoting the errno 13 it is about to be blamed for); volume mounted but
  unreachable, which the old guard folded into the generic "not writable" text
  despite needing a different fix; a macOS privacy (TCC) denial; and an ordinary
  filesystem refusal.

  The privacy branch is genuinely new, not just new wording. `os.access` reports POSIX
  permission bits and cannot see TCC, which is enforced above them, so a
  privacy-denied volume passed every check the guard made and failed later during the
  write. The guard now attempts one real zero-byte file creation in the directory
  where `mkdir` would create its first child, and reads the errno: `EPERM` is a TCC
  denial (with the System Settings remedy), anything else is a filesystem refusal
  (which no System Settings trip will fix). The probe is removed in a `finally` block
  and never creates a directory, so the #111 invariant — never populate an unmounted
  mount point — still holds.

- **A `/v1` request that misses its route no longer comes back as the SPA's bare
  `404 {"detail":"Not Found"}`.** The Lightbox is mounted at `/` on the same app that
  serves `/v1/*`, and a `Mount("/")` reports a FULL match for every path — outranking
  the PARTIAL match a real `/v1` route reports when only its **method** disagrees. The
  405 Starlette would have synthesised never happened; the request landed in the SPA
  and returned a bare 404 instead. One response therefore covered three unrelated
  causes — a wrong method, a stray trailing slash, and a route genuinely **absent from
  the running process** — so a vanished route was indistinguishable from a client typo.
  `/v1` now answers for itself: `405` with an accurate `Allow` header when the path
  exists under other methods, and a `404` naming the method and path (and pointing at
  `GET /openapi.json`) when it does not. Registered after every router and before the
  mount, so no real route is shadowed. Verified live against a running `xflux serve`:
  `GET /v1/develop` → `405 Allow: POST`, `DELETE /v1/settings` → `405 Allow: GET, PUT`,
  `POST /v1/nope` → a 404 that names itself, while `POST /v1/develop` still returns
  `200` and the Lightbox keeps serving `/`, `/improve` and `/improve.js`.
- **Two route-reachability regression tests.** Every existing API test builds its client
  with `api_serve_lightbox=False`, and the route-table snapshot in
  `tests/test_api_routers.py` checks registration but not reachability — which is
  exactly how mount-swallowing stayed invisible in the one configuration users run.
  `tests/test_api_v1_namespace_seal.py` drives `create_app()` with the Lightbox
  **mounted** and asserts every expected `/v1` path reaches its own handler (a route
  dropped from `ALL_ROUTERS` now fails by name rather than as a generic "Not Found").
  `tests/test_lightbox_script_assets.py` derives its expectations from the shipped
  pages rather than the asset table, so a `<script src="/…">` with no matching
  `_StaticAsset` entry fails the suite instead of 404ing silently in the console —
  the state `/error-copy.js` was found in during this investigation.
- **The intermittent `POST /v1/develop` "spec Field required" 422 is diagnosed and
  fixed** (issue #113). The diagnostics shipped for this issue captured a live
  recurrence and it identified a purely client-side cause: WKWebView (the `xflux app`
  desktop shell — `AppleWebKit/605.1.15`) emitted a correct
  `multipart/form-data; boundary=----WebKitFormBoundary…` header and then sent
  `Content-Length: 0` with zero body bytes, for a `FormData` the client-side descriptor
  proves held both parts and a real 518,115-byte `image/jpeg` File. Even the plain
  `spec` *string* was lost, so this was never a per-part file-read failure — the whole
  body went missing. A `FormData` carrying a `File` cannot be flattened to an in-memory
  body by WebKit, so it is attached as a single-use, file-backed upload stream; every
  way that stream can come up empty reaches the server as this same body-less POST.

  Two changes, either of which alone prevents the misleading error:

  - **The Improve page reads the file's bytes before building the `FormData`**
    (`src/xgen/lightbox/static/improve.js`). `readFileForUpload()` awaits
    `file.arrayBuffer()` and appends a memory-backed `Blob` (with the original
    filename, which the server still needs to pick the RAW/raster decoder), so the
    request body is an ordinary buffer rather than a file-backed stream. A file that
    cannot be read — a disconnected volume, an un-materialised iCloud placeholder, a
    file moved after it was chosen — now fails *in the page*, before any request is
    sent, with a message naming the file and the recovery step, instead of silently
    serialising nothing. Short and zero-length reads are caught the same way.
  - **A multipart request declaring `Content-Length: 0` is refused with 400, not 422**
    (`src/xgen/api/deps.py`, `src/xgen/api/diagnostics.py`). Such a request is malformed
    by definition — the smallest legal multipart body is still its own closing boundary
    delimiter — so blaming a missing `spec` field named the wrong cause. The new 400
    says the body was empty, says it is *not* a missing field, and carries the same
    `request_diagnostic` object. This guard is shared by every body-accepting route
    (`/v1/generate`, `/v1/develop`, `/v1/style/apply`, `/v1/video/extend`). Existing
    behaviour is preserved in both directions: the 413 size cap and the 415 media-type
    casing rejection still run first, and a body that genuinely arrived without its
    `spec` part keeps its unchanged 422.

- **Every page that uploads a file now buffers its bytes first** (issue #113). The
  WebKit empty-body failure above was never specific to Improve: the Style
  (`/v1/style/apply`), Video Extend (`/v1/video/extend`) and Generate img2img
  (`/v1/generate`) pages each built the same `File`-carrying `FormData` that WebKit
  attaches as a single-use, file-backed upload stream, so each could POST a correct
  multipart header with `Content-Length: 0` and no bytes — surfacing as a 422 blaming
  a field the client demonstrably sent. All four pages now share one
  `readFileForUpload()` in a new `/upload-bytes.js` module, loaded the same way as
  `native-save.js` and `drop-guard.js` (a plain global-scope script, no bundler), and
  an unreadable source fails in the page with a message naming the file and the
  recovery step. Generate buffers *every* image of a multi-image edit, not just the
  first.

- **`make check` now type-checks `generators/` and `develop/`, which it never had**
  (#115). Two `[[tool.mypy.overrides]]` blocks in `pyproject.toml` set
  `ignore_errors = true` for `xgen.generators.*` and `xgen.develop.*`. They were added
  for a pre-commit hook running an old bundled mypy, but `ignore_errors` applies to
  *every* mypy run that reads the file — so the gate's "Success: no issues found in
  117 source files" had been counting both packages while reporting nothing about
  them, across two of the most-edited directories in the repo. The reason for the
  overrides went away with #107; they are gone now, and the five errors they were
  hiding are fixed. The file count is unchanged at 117 — `ignore_errors` never
  excluded the files, it only silenced them, which is what made the gap invisible.

  Three of the five were the same latent defect. `ImageOps.exif_transpose` always
  returns a plain `Image` — a copy, even when there is no orientation tag to apply —
  and `upscale.py` (twice) and `pipeline.py` assigned that back over the `ImageFile`
  that `Image.open` had yielded. The three sites only ever call `.convert()` on the
  result, so nothing was breaking today, but the name's type said `ImageFile` while
  the object was not one: a later `.load_end()`, `.get_format_mimetype()` or `.fp`
  would have passed the type check and failed at run time. All three now bind the
  transposed image to its own name, matching what `lightbox/app.py` and
  `styles/apply.py` — which mypy *was* checking — already did.

  The fourth was a real bug in the #114 prompt-length check. `build_prompts` declared
  `-> tuple[str, str]`, but for `ideogram` the dispatch element is the JSON-caption
  **dict** mflux accepts; the declaration hid that a dict was reaching
  `check_prompt_length`, whose tokenizer needs a string. Ideogram prompts were
  therefore never measured. The signature now tells the truth, and a new
  `prompt_formatter.dispatch_prompt_text()` normalizes the dict with mflux's own
  `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`, so the token count
  matches the caption the encoder actually sees rather than a padded or `repr`-shaped
  approximation. The fifth was `refocus.py` returning `Any` from a function declared
  to return `NDArray[float32]`, because mflux ships no types and `DepthResult`'s
  scalar fields poisoned the normalization arithmetic; they are coerced to `float` at
  the boundary now.

  No `# type: ignore` was added for any of this, and no narrower per-module exemption
  replaces the removed ones.

### Changed

- **CI runs on Linux.** GitHub rejected the `macos-14` runner on this public
  repository, so every CI run was cancelled before any step ran. The
  "Lint + Type-check + Test" job now runs `make ci` on `ubuntu-latest`: the same
  ruff and `mypy --strict src/` checks, and the test suite without the new
  `requires_mlx`, `requires_host_volume` and `timing_sensitive` markers.
  `make check` still runs the full suite on a Mac. See `docs/testing.md`.

- **Path defaults no longer name one machine's volumes.** `output_dir` defaults to
  `~/xflux/output`, `hf_home` to `$HF_HOME` or `~/.cache/huggingface`, the Wan
  model directories to `<hf_home>/wan-t2v-1.3b` and `<hf_home>/wan-i2v-14b`, the
  Wan interpreter to `<project>/.venv-wan/bin/python`, and `lightbox_root` to
  `output_dir`. Each stays overridable with its `XGEN_*` variable. `bin/xflux`
  exits with a message asking for `XGEN_HOME` when it cannot find the project
  root. The README now states which parts run locally and which call a provider;
  `SECURITY.md` describes key handling.

- **The output-directory failure messages are 18–59% shorter.** They had grown to
  five and six lines each, and everything past the second line was already written
  out at greater length in `docs/troubleshooting.md` — the errno-13 red herring, the
  missing-usage-description reason no privacy prompt appears, the code-signature
  reset after `make app`. A reader who has just lost a render does not reach
  paragraph four. Each message is now the sentence that identifies the cause, the
  sentence that says what to do, and a pointer to that document. Worst case
  (mounted-but-privacy-hidden) went from 1301 characters over six lines to 533 over
  three; the plain not-writable case, already short, grew 41 characters for the
  pointer.

  The diagnosis itself is untouched and now has a length fence in
  `tests/test_output_guard.py` so it cannot grow back one helpful sentence at a
  time. Specifically preserved: "not mounted" is still claimed only when the system
  mount table agrees, the message still cites the mount table as its evidence, and a
  process that is merely *denied* a mounted volume is still reported as a privacy
  denial rather than a missing disk (the #118 defect).

- `OutputDirError` now carries a `reason: OutputDirReason`, so callers branch on a
  code instead of grepping prose.

- **Behaviour change: the Improve page's default treatment is now substantially
  gentler — the same photo develops differently.** This is a deliberate change to what
  a default Develop *produces*, not a bug fix: the previous strengths were doing
  exactly what they were set to do, and what they were set to do was too much. Four
  client-side defaults in `src/xgen/lightbox/static/improve.js` were lowered —
  **dehaze 0.35 → 0.15**, **clarity 0.25 → 0.10**, **acutance 0.40 → 0.20**, and
  **tone 0.20 → 0.10**. `sharpen` (0.2), `vibrance` (0.1), `defringe` (0.2) and auto
  white balance (on) are unchanged. Measured on a 2400×1600 dark-subject-on-bright-sky
  fixture: dehaze at 0.35 retained only **78.1%** of source fine detail and darkened
  the sky by **-0.090** luma (the "slightly smeared fine detail" symptom); at 0.15 it
  retains **90.6%** for **-0.039**. Clarity was the largest remaining edge-rim source
  and scales linearly with strength (0.10 → +0.0106, 0.25 → +0.0203, 0.40 → +0.0301)
  against a source baseline of **+0.0089**. The full chain at the new values measures
  rim **+0.0090** (baseline +0.0089), fine detail **94.1%**, sky grain **99.3%** — i.e.
  effectively rim-neutral where it previously was not. Sharpen was left alone because
  it measured clean at any amount once it became luma-only (rim flat, grain 100%,
  chroma exact). Only the **web Improve page** is affected: the CLI, `POST /v1/develop`
  and the MCP `develop_photo` tool all still default every one of these ops to **off**,
  so a bare programmatic call remains a no-op and no scripted pipeline changes output.
  Two caveats for returning users: the page persists your per-tool settings in
  IndexedDB and restores them on your next visit, so an existing session keeps
  whatever strengths (and whichever tools) you last had enabled rather than picking up
  the new defaults; and there is no page-wide "reset to defaults" control — only
  **Apply tuned defaults**, which resets the five Lens-upgrade sliders (and now writes
  the new values). Pinned by `tests/test_serve_improve_defaults.py`; documented in
  `docs/develop.md`.
- **Behaviour change: `POST /v1/generate` now rejects an oversized JSON body with 413
  where it previously accepted it.** This is a deliberate change to what the endpoint
  *does*, not a hardening of something that was already meant to happen — the JSON
  shape was explicitly exempted from the cap before, and a test
  (`test_json_body_is_unaffected`, added by f52949f) pinned that exemption. Three
  request shapes that used to succeed or fail differently now return **413**:
  1. An `application/json` body larger than `XGEN_API_MAX_UPLOAD_MB` (default 512 MiB).
     Previously **200**: the body was buffered whole and the job was queued. Verified
     live at a 1 MiB cap with a structurally valid 2,097,204-byte `GenerateRequest` —
     before: `200 OK` after accepting all 2,097,204 bytes; after: `413` having accepted
     802,140 of them, i.e. refused on the declared `Content-Length` before the read.
  2. An oversized body under any *other* media type (e.g. `text/plain`), which reached
     the same unbounded JSON fallback. Previously **422**, issued only after all
     2,097,152 bytes had been read; now **413** after 589,824.
  3. An oversized body sent with **no `Content-Length`** (`Transfer-Encoding: chunked`),
     which the declared-length check cannot see. Previously **200** with the whole
     2,097,196-byte body buffered; now **413**, because the JSON path reads through a
     bounded stream (`_read_body_bounded`) — the body-stream twin of the
     `_read_upload_bounded` layer the multipart path has always had. Without this,
     the new cap would have been defeatable by omitting a single header.

  Why the exemption was wrong for this application specifically: `await request.json()`
  with no bound buffers an arbitrary body straight into RSS, and unified memory is the
  scarce resource the whole MemoryGuard subsystem exists to defend (`--max-rss`, the
  `os._exit(137)` RSS watchdog, `--low-ram` eviction), because MLX already peaks at
  20–38 GB on the large models. Which *shape* a body claims to be says nothing about
  what buffering it costs.

  No legitimate caller is affected. A normal text-to-image request is untouched
  (verified live: 200, unchanged), the Generate page posts JSON only for scalar
  text-to-image fields and switches to multipart as soon as a source image is attached,
  and the base64 data-URI inlining used for cloud img2img is built server-side from an
  on-disk path (`xgen.providers.base._data_uri`) and is *outbound* only — it is never a
  request body on this route. The MCP server calls `resolve_provider()` in-process and
  puts no body on the route at all.

  Multipart behaviour is unchanged, and so is the 415 media-type-casing rejection: it
  still keys on exact case-insensitive equality with `multipart/form-data`, so a JSON
  body is capped but can never be told its casing is wrong. The 413-before-415 ordering
  is preserved. Internally the two now-identical guards (`generate_upload_size_guard`,
  `multipart_upload_size_guard`) collapse into one `upload_size_guard`; the former
  prefix-vs-equality cap gate is gone entirely, since capping *every* body subsumes it.

- **Behaviour change: the six remaining JSON routes now reject an oversized body with
  413 where they previously accepted it.** `POST /v1/infographic`, `POST
  /v1/video/generate`, `PUT /v1/settings`, `POST /v1/vault/unlock`,
  `POST /v1/style/templates` and `PUT /v1/style/templates/{name}` read their bodies
  unbounded and were left that way by the `/v1/generate` cap above. This is a change to
  what those endpoints *do*, not a hardening: a body over `XGEN_API_MAX_UPLOAD_MB`
  (default 512 MiB) that used to be accepted and acted on is now refused. The reason is
  the same one as for `/v1/generate` — an unbounded body read buffers straight into RSS,
  and unified memory is what MemoryGuard's `os._exit(137)` watchdog exists to defend.
  Verified live at a 1 MiB cap: `PUT /v1/settings` and `POST /v1/infographic` with a
  ~2 MiB body went from **200** (applied / job queued) to **413**, refused on the
  declared `Content-Length` before a byte was read; the same body sent
  `Transfer-Encoding: chunked` with **no `Content-Length`** went from **200** with all
  2,097,455 bytes buffered to **413** after 1 MiB, so the cap cannot be defeated by
  omitting a header. Ordinary requests are untouched (a normal settings PUT still
  persists and round-trips; a normal infographic POST still queues a job), and so are
  the routes' validation errors: the body is still parsed and validated by FastAPI
  itself, so the 422 payload shape is byte-for-byte what it was.

  Two mechanisms, because a `Depends` guard cannot do this job on these routes. FastAPI
  reads a route's declared body *before* it solves that route's dependencies, so a guard
  dependency on a route with a Pydantic body model runs only after the body is already
  in memory — it would return 413 having already paid the cost the cap exists to avoid
  (verified directly against the installed FastAPI). So:
  - `upload_size_guard` splits into two composable dependencies. `body_size_guard` is the
    size cap alone and is mountable anywhere; `multipart_upload_guard` adds the 415
    media-type-casing rejection and the 400 empty-body rejection, and only the four
    multipart-accepting routes (`/v1/generate`, `/v1/develop`, `/v1/style/apply`,
    `/v1/video/extend`) mount it. The coupling was the stated reason the six JSON routes
    were not capped before: a route that never accepts multipart would have answered
    "your media type casing is wrong", a fresh false diagnosis of exactly the issue-#113
    kind. Verified live: an odd-cased multipart body to `/v1/infographic` returns that
    route's ordinary **422**, never 415.
  - A `BoundedBodyRoute` API-route class caps the bodies FastAPI buffers itself, reading
    them through the existing bounded `_read_body_bounded` before FastAPI parses them.
    It selects routes structurally — any route with a non-form body field — so a future
    JSON route is capped without anyone remembering to add it, and form routes (whose
    parts Starlette spools to disk and which already carry the guard plus the per-part
    `_read_upload_bounded`) are excluded by construction.

  Multipart behaviour is unchanged, verified live before/after: the 413 for an oversized
  file part on all four multipart routes, the 415 for odd-cased multipart, the 400 for
  `Content-Length: 0`, and an ordinary small upload's 200 are byte-identical responses.
  `POST /api/clear` on the Lightbox sub-app also reads a JSON body unbounded and is *not*
  covered by this change.

### Fixed

- **Circular import made every `xgen.providers.*` module unimportable on its own** —
  a cold `import xgen.providers.fireworks` (or any of the other ten modules under
  `src/xgen/providers/`) died with `ImportError: cannot import name 'ImageProvider'
  from partially initialized module 'xgen.providers.base'`. `xgen.providers.base`
  imported `GenerateRequest` from `xgen.api.schemas`, but importing *any* `xgen.api.*`
  module runs `xgen/api/__init__.py`, which eagerly builds the FastAPI app, whose
  routers import `xgen.providers.registry` — closing the loop. The whole suite passed
  regardless, because once any earlier test imported the API layer `sys.modules` was
  already populated and the cycle never formed; only a process that reaches the
  provider layer *first* hit it. `GenerateRequest` now lives in the API-independent
  `xgen/generate_request.py` (the same shape as `xgen/media_type.py`) and
  `xgen.api.schemas` re-exports it, so `from xgen.api.schemas import GenerateRequest`
  is unchanged for every route, job, and test, and the provider layer no longer
  imports the API layer at all. A new `tests/test_provider_cold_import.py` imports
  every module under `src/xgen/providers/` in a *fresh interpreter* (an in-process
  import proves nothing here) and is discovered from the filesystem, so a provider
  added later is covered without editing the test. A sweep of all 115 modules under
  `src/xgen/` confirms none of the rest has the same defect. No behaviour, public
  name, or import-time cost changes: `xgen --help` stays at ~0.25 s.
- **`import xgen.api` no longer reports an internal failure as a missing dependency** —
  `xgen/api/__init__.py` wrapped its import in a blanket `except ImportError` and
  re-raised every one of them as *"xgen REST API dependencies are not installed. Install
  them with: uv sync --extra api"*. That message is false whenever the failure is
  internal, and it cost real time: it is what the circular import above actually looked
  like from the outside, so the first thing the error suggested was reinstalling a
  package that was already installed. The handler now re-raises the original exception —
  same object, same message, same traceback, no `__cause__` chaining a framework frame on
  top — unless the module that failed is genuinely absent from the environment. The test
  is on `ImportError.name` (which CPython sets to the *module*, including for a
  `from x import y` circular failure several frames down) plus an `importlib.util
  .find_spec` check, never on the message text: a name rooted at `xgen`, a name that is
  absent entirely, or a third-party package that *is* installed but failed internally all
  propagate untouched. The friendly install message survives for the case it was written
  for — a top-level dependency that really is not installed (`tests/
  test_api_import_errors.py`).
- **Security: upload size cap could be bypassed by changing the Content-Type casing** —
  the API's upload-size guard gated its check on a case-*sensitive*
  `startswith("multipart/form-data")`. HTTP media types are case-**insensitive** per
  RFC 9110 8.3.1, so a request sent as `Content-Type: MULTIPART/FORM-DATA; boundary=…`
  skipped the `XGEN_API_MAX_UPLOAD_MB` cap entirely and went on to an unbounded body
  read — a configured resource limit defeated by a one-character change, requiring no
  credentials. Verified against a live server: a 2 MiB body under a 1 MiB cap returned
  422 (cap never applied) before the fix and 413 after. The media type is now parsed
  properly — only the type/subtype is lowercased for comparison, never the parameters,
  since a `boundary` value *is* case-sensitive. The same parser now backs the
  `POST /v1/generate` JSON-vs-multipart dispatch, so the guard and the route can no
  longer disagree about a request's shape.
- **The upload cap gate stays a prefix match, deliberately** — an earlier revision of
  the fix above also narrowed the cap's gate from `startswith("multipart/form-data")`
  to exact equality and described that as a tightening. It was not: equality is
  *narrower coverage*, and narrowing a resource guard is a regression, not a
  hardening. It reopened the bypass for `Content-Type: multipart/form-data-evil`,
  which is not a parseable form but is still buffered whole by the JSON fallback —
  verified live, a 2 MiB body under a 1 MiB cap went from 413 (capped, ~458 KB read)
  to 422 issued only after all 2,097,373 bytes had been read. The cap gate is
  over-inclusive again: it caps anything whose media type *starts with*
  `multipart/form-data`, because anything it declines to cap gets read unbounded.
  What equality does and does not do: it correctly decides *routing* (which body
  shape to parse) and *the 415 casing rejection* (which media type to blame), where
  misclassifying a neighbouring type would be wrong — and it is the wrong test for a
  size cap, where over-inclusion is free and under-inclusion is a bypass. The two
  comparisons are now separate and separately commented.
- **Odd-cased multipart requests now fail fast with a 415 that names the cause** —
  Starlette's form parser matches the lowercase media type only, so a multipart body
  declaring `MULTIPART/FORM-DATA` was never parsed as a form and surfaced as a
  confusing `"field required"` 422 about a field the client demonstrably sent — the
  same class of self-misdiagnosing error issue #113 was about. Such requests are now
  refused up front with `415 Unsupported Media Type` whose detail names media-type
  casing, echoes back what was sent, and says to lowercase the media type while
  leaving `boundary` alone. The size cap is still applied *before* this rejection, so
  an oversized odd-cased request is refused for being oversized (413). No working
  client is affected: an odd-cased multipart request could never succeed.
- **Cloud provider response headers are now parsed, not substring-matched** — the
  Fireworks reader tested `"application/json" in content_type.lower()`, which also
  matches `application/json-seq` (a record stream, not a single JSON document), and
  the AtlasCloud data-URI strip tested `startswith("data:")` case-sensitively even
  though URI schemes are case-insensitive per RFC 3986 3.1 (a `DATA:` prefix was left
  in place and turned a valid response into a decode error). Both now compare
  properly. Neither was exploitable — each fails closed into a clear `RuntimeError` —
  and the Fireworks provider remains unverified (HTTP 401). The shared parser moved to
  `xgen.media_type` so the provider layer can use it without importing `xgen.api`,
  which would close an import cycle (providers already import `xgen.api.schemas`).
- **422 request diagnostic leaked filenames and part values** — the multipart
  part-name scan free-searched the whole 8 KiB sniff buffer for `name="..."`, so any
  such text inside a *filename* or inside a part's *value* was harvested as a "part
  name" and copied into both the 422 HTTP response and a WARNING log — a real PII
  leak: a filename like `beach name="LEAKED-2019".png` reported
  `form_part_names: ["file", "LEAKED-2019"]`. The scan is now anchored twice over —
  to lines inside a part's header block (delimited by the body's own multipart
  boundary) and, within a `Content-Disposition:` line, to a left-to-right parameter
  parse that returns only the `name` parameter regardless of parameter order. Also in
  the same pass: an over-long part name is clipped and marked rather than silently
  dropped (a dropped name read as "the client omitted that part"), the new
  `form_part_names_truncated` flag says when the part list was cut short by the sniff
  window, and the `client_disconnected` field was removed — a mid-body disconnect
  aborts the request before validation runs, so the flag was structurally always
  `false`, which read as positive evidence the client stayed connected
  (`src/xgen/api/diagnostics.py`, issue #113).
- **Output directory pre-flight guard** — generation now fails fast with a clear,
  actionable error when the resolved output directory is on an unmounted volume or
  is not writable, instead of silently no-op'ing onto a shadowed boot-disk location
  and losing the render. Wired into the shared image dispatch and both video
  generators so the CLI (`image`/`video`/`batch`) and the Python API both benefit
  (`src/xgen/output_guard.py`, issue #111).
- **Anatomy-guard fast-fail** — the Ollama/moondream detector probe now uses a short,
  configurable socket timeout (`XGEN_ANATOMY_DETECTOR_TIMEOUT`, default 5 s) so a
  down or hung backend degrades to the guard's graceful skip within seconds instead
  of stalling every generation past common 120 s automation timeouts (issue #112).
- **Improve page After pane stuck on "Developing…"** — when a develop submission failed
  (non-2xx response or a network error), the Improve page showed the error but left the
  After pane's placeholder reading "Developing…" forever, implying a job was still
  running. Both submit-failure paths now reset the placeholder to "Run Develop to see
  the result", matching the four poll/result failure paths
  (`src/xgen/lightbox/static/improve.js`).

## [0.2.0] - 2026-06-29

This is the first published release of xgen. The 0.1.0 baseline (text-to-image, video,
batch, project pipeline) was never tagged; all features below shipped since that baseline
on the path to this release.

### Added

- **Public Python API** — `import xgen; xgen.generate_image(...)` / `xgen.generate_video(...)`
  / `xgen.render_project(...)` with full type signatures and Pydantic-validated results
  (`src/xgen/_api.py`, exported from `xgen.__init__`).
- **ControlNet Canny conditioning** — `--control-image` + `--controlnet-strength` on
  `dev-controlnet-canny` model; in-process Flux upscaler (`dev-upscaler`) via ControlNet path.
- **FLUX Fill inpainting** — `--mask` flag on `dev-fill` model for masked region in-fill.
- **FLUX Kontext instruction editing** — natural-language edit instructions on `dev-kontext`
  model via `--image` + prompt.
- **Image-to-image** — `--image` + `--strength` (denoising strength 0.0–1.0) on t2i models.
- **FLUX Redux style-reference** — `--style-ref` (one or more reference images) +
  `--redux-strength` on `dev-redux` model.
- **Named themes registry** — `--theme <name>` applies a bundled or project-local theme
  (LoRA paths + prompt fragments + parameter overrides); `xgen theme list/show`.
- **`--preset` system** — 12 built-in presets (`--preset <name>`) covering common
  photographer, illustrator, and storyboarder workflows; `xgen preset list/show`.
- **Persona agents** — photographer, illustrator, and storyboarder persona agent files +
  associated skills; `xflux personas install` to deploy to `~/.claude/agents/`.
- **Priority persona skills** — doctor checks (`xflux doctor`) verify persona agent
  installation and report missing skills.
- **P3.5 interpolate motion tier** — `xgen project tween` command and `--motion` override
  for keyframe interpolation in the project pipeline.

### Changed

- **CLI request-builder extraction** — `cli.py` refactored: resolution logic (theme, preset,
  mode guards, parameter precedence) extracted into `src/xgen/request_builder.py`, shared by
  both the CLI and the new Python API. Dispatch helper `_dispatch_image()` is now a named
  module-level function. CLI behavior is identical; internal coupling is eliminated.
- **`make check` now enforces ruff format** — `ruff format --check` runs as part of the lint
  step, preventing format drift in CI and pre-commit.

### Fixed

- **render-lock cross-thread deadlock** — replaced per-thread depth counter with a
  process-wide counter; eliminates self-deadlock when CLI and generator run on different
  threads (PR #1 / commit `8acd70c`).
- **render-lock sentinel leak** — sentinel is now reset on acquire-setup failure, preventing
  subsequent callers from deadlocking when the lock was never fully acquired (PR #2 / commit
  `ff07bb8`).
- **interpolate 0-frame bug** — `xgen project tween` no longer emits an empty clip when
  `--motion 0` is passed.

---

## [0.1.0] - baseline (untagged)

Initial feature-complete baseline before versioned releases:

- Text-to-image via MFLUX: `dev`, `schnell`, `zimage-turbo`, `qwen`, `ideogram`, `qwen-edit`
- Video: mflux keyframe assembly + ffmpeg; Wan2.1 T2V and I2V backends (`--backend wan`)
- Batch generation from prompt files (`xgen batch`)
- Project / pipeline: `xgen project render`, `xgen project assemble`, clip render, film assembly
- Memory management: `--max-memory`, `--max-rss`, `--low-ram`, `--mlx-cache-limit`, `--mem-report`
- Anatomy guard with auto-retry for deformed anatomy
- Per-model prompt formatting (passthrough + ideogram JSON style)
- pydantic-settings config (`XGEN_*` env vars + `.env` file)
- `xflux` launcher symlink (`make install-cli`)

[0.2.0]: https://github.com/bobmatnyc/xflux/releases/tag/v0.2.0
