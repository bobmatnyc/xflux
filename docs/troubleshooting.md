# Troubleshooting

Common issues and their fixes. If your issue is not listed here, run with
`--mem-report` to see memory stats, or add `-v` to pytest for test output.

---

## Video Issues

### ffmpeg missing

**Symptom:**
```
RuntimeError: ffmpeg is not installed; cannot assemble video frames into an MP4.
Install ffmpeg (e.g. 'brew install ffmpeg' on macOS) and re-run,
or run the helper script manually: /path/to/frames/assemble_video.sh
```

**Fix:**
```bash
brew install ffmpeg
```

**Manual assembly** (if frames are already generated):
```bash
cd /path/to/frames
bash assemble_video.sh
```

---

### Wan backend not set up

**Symptom:**
```
RuntimeError: --backend wan: the mlx-video venv Python was not found at '/path/to/xflux/.venv-wan/bin/python'.
```

**Fix:** Follow the full setup in [docs/video.md](video.md).  The default
venv path is `<project>/.venv-wan/bin/python`; override
with `XGEN_WAN_PYTHON_VENV=/your/path/python`.

```bash
# Create venv at the expected location (Python 3.12 required for mlx-video)
python3.12 -m venv /path/to/xflux/.venv-wan
/path/to/xflux/.venv-wan/bin/pip install git+https://github.com/Blaizzy/mlx-video.git
# Download Wan2.1 MLX weights and set XGEN_WAN_MODEL_DIR
```

---

## Output Directory Issues

### "Output folder unavailable" banner in the web UI / desktop app

Every work page (Generate, Improve, Style, Video, Infographic), the launcher, the
gallery and the Settings page check the output directory on load, whenever the
window regains focus, and once a minute while you are looking at them. If it is
not writable they show a red bar at the top naming the configured root and what
is wrong with it, with a link to the Settings page and a **Re-check** button for
after you plug the disk back in.

This is a *warning*, not a failure — nothing has gone wrong yet, and that is the
point: it fires before you set up a job rather than after. The submit-time guard
below is still what actually refuses the work.

The banner clears itself once the volume is back; you do not need to reload. It
shows nothing at all when it cannot reach the check (for example under the
standalone `xgen lightbox`, which serves no `/v1` routes) — a silent page means
"not known", never "known good".

To query the same check yourself:

```bash
curl -s localhost:8000/v1/output/status
```

See [rest-api.md](rest-api.md#get-v1outputstatus) for the response shape and the
`reason` codes.

### Reading the failure messages

The messages the guard raises are deliberately short — one line naming the cause,
one line naming the action, and a pointer back to this section. Everything they
used to spell out is below: the errno-13 red herring, why no privacy prompt ever
appeared, and why a grant that used to work stopped after `make app`.

### xflux says my volume is missing, but it is mounted

There are **two** different faults behind "xflux cannot reach `/Volumes/<name>`",
they look identical from inside the process, and only one of them is about a
missing disk. Tell them apart with `mount`, not with `ls`:

```bash
mount | grep '/Volumes/<name>'    # authoritative: is it mounted?
ls /Volumes/                      # NOT authoritative — see below
```

- **Listed by `mount`** → the volume is mounted and the disk is fine. xflux is
  being denied access to it by macOS privacy protection (TCC). Jump to
  [macOS is hiding a mounted volume](#macos-is-hiding-a-mounted-volume-from-xflux).
- **Not listed by `mount`** → genuinely unmounted. Connect or mount it, or
  redirect the output (below).

**Why `ls` cannot settle it.** A process denied access to a mounted volume does
not get a "permission denied" it can report — the volume becomes *invisible to
that process*. Measured on macOS with Python 3.13, a denied `/Volumes/Example`
gives `os.stat` → `EPERM`, `os.path.exists()` → `False`, and `Path.exists()` →
*raises*. A missing volume and a forbidden one are indistinguishable from the
inside, which is why xflux now consults the system mount table before claiming
anything is unmounted (issue #118). `mount` keeps reporting the volume even
when the calling process cannot touch it.

### `[Errno 13] Permission denied: '/Volumes/<name>'`

If `mount` does **not** list the volume, this is the absent-volume case and no
privacy permission is involved. `/Volumes` is owned by `root`, so when xflux
tries to create the output directory on an absent volume, the thing macOS
refuses is creating the *mount point* — and it reports that refusal as errno 13.
Mount the volume (or redirect the output, below); do not go to System Settings.

If `mount` **does** list the volume, ignore the errno entirely and read the next
section. Since issue #111 the error text itself explains which case you are in,
and since #118 it is cross-checked against the mount table rather than guessed
from a failed syscall; a bare `[Errno 13]` with no explanation means you are on
an older build.

### macOS is hiding a mounted volume from xflux

**Symptom:** `mount` lists `/Volumes/<name>`, Finder opens it, other apps write
to it — but xflux reports it as unreachable, and the desktop app may have failed
with `[Errno 13] Permission denied: '/Volumes/<name>'`.

**Cause:** macOS privacy protection (TCC). It is enforced above the POSIX
permission bits, so `chmod` cannot help and `ls -l` shows nothing wrong.

**Fix:**

1. System Settings → Privacy & Security → **Files and Folders** → enable
   **xflux**. For an external disk, also enable it under **Removable Volumes**.
2. If xflux is not listed there at all, grant it **Full Disk Access** instead.
3. **If you were never prompted**, that is expected on an older build: macOS
   only shows the access prompt for an app whose bundle declares a *usage
   description* for what it is reaching for, and `xflux.app` declared none until
   the change that added them. Rebuild and relaunch so the prompt can fire:

   ```bash
   make app
   ```

4. A grant that used to work and stopped means the app was rebuilt: macOS keys
   these grants to the code signature, so `make app` re-signs the bundle and
   macOS treats it as a different app. Re-granting after a rebuild is normal —
   see [desktop.md](desktop.md#privacy-permissions-tcc).

This is only about the *desktop app*. The CLI runs as your terminal, so it
inherits your terminal's grants; if `xflux image` works but the app does not,
this section is why.

### Output directory is on an unmounted volume

**Symptom (before issue #111):** Generating with the default output dir on an
external volume that was not mounted would run to completion but leave no
findable file — `mkdir(parents=True)` silently created the directory tree on
the boot disk instead, and the PNG was written there, then shadowed the moment
the real volume remounted.

**Current behavior:** every surface that writes to the output directory — image
generation, video, Improve/develop, infographic, video-extend, cloud video, and
the cloud image providers — validates it *first*, before loading a model,
opening your photo, or spending an API call. These failures are distinguished
(issues #111, #118), each with its own remedy:

| `reason` code | Message contains | Cause | Fix |
|---|---|---|---|
| `hidden` | `IS mounted but is invisible to xflux` | The mount table lists the volume, but macOS privacy protection (TCC) hides it from this process. | Grant access — see [above](#macos-is-hiding-a-mounted-volume-from-xflux). Do **not** go looking for a disk to plug in. |
| `unmounted` | `is not mounted` | The `/Volumes/<name>` mount point does not exist **and the system mount table agrees**. | Connect/mount the volume. Not a permissions problem — see above. |
| `unreachable` | `is mounted but cannot be opened` | The volume is there but its root cannot be entered: a network share still coming up, a volume owned by another account, or one mounted read-only. | Finder → Get Info → Sharing & Permissions; untick "Ignore ownership on this volume" if set. |
| `privacy` | `Privacy & Security` | macOS privacy protection (TCC) refused the write. The file permissions *do* allow it, so `chmod` will not help. | System Settings → Privacy & Security → Files and Folders → enable xflux; for an external disk, also Removable Volumes. See [desktop.md](desktop.md#privacy-permissions-tcc). |
| `not_writable` | `is not writable` | An ordinary filesystem permission refusal. | Grant write access to the directory named in the message. |

The `reason` column is what `GET /v1/output/status` returns and what the UI
banner branches on. Prefer it to matching on the message text, which is prose and
is expected to keep changing.

**Redirect instead:** any of these can be sidestepped by pointing the output
somewhere writable — see
[docs/configuration.md](configuration.md#output-organisation):

```bash
export XGEN_OUTPUT_DIR=/Volumes/External/my-outputs
```

or pass `--output` for one run, or pick a folder on the Settings page (desktop
app / `xflux serve`), which persists it.

---

## Model Issues

### First-time Fill/Kontext (~34 GB) download stalls

**Symptom:** The first `xflux image` call with `--model dev-fill` or
`--model dev-kontext` appears to hang: the Python process is alive but nothing
is logged, and `.incomplete` shards in the HuggingFace cache stop growing.

**What happened:** HuggingFace's xet transfer path (used for large repositories
such as FLUX.1-Fill-dev and FLUX.1-Kontext-dev) can stall mid-download on
Apple Silicon when `hf_transfer` is active. The process stays alive but no
I/O progresses.

**Fix:** Disable the xet and fast-transfer paths before running the first
generation; they are transparent fallbacks and the standard HF downloader
handles the same repos reliably:

```bash
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
xflux image "test" --model dev-fill --image src.png --mask mask.png
```

Or pre-pull the weights explicitly before generating:

```python
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import snapshot_download
snapshot_download("black-forest-labs/FLUX.1-Fill-dev")
```

Once the weights are fully cached you can unset these variables; subsequent
runs load from the local cache and are unaffected.

---

### Model not cached / incomplete download

**Symptom:**
```
OSError: ... .incomplete
```
or generation hangs at model load, or produces corrupted output.

**What happened:** A previous download was interrupted. HuggingFace Hub leaves
`.incomplete` blobs in the cache that confuse `mflux`.

**Fix:**
```bash
# Delete incomplete blobs and re-download
find ~/.cache/huggingface -name "*.incomplete" -delete

# Re-trigger download by running again
uv run xgen image "test" --model dev
```

Or use `hf` CLI to complete the download directly:
```bash
pip install huggingface-hub
hf download black-forest-labs/FLUX.1-dev  # for dev model
```

---

### Unknown model name

**Symptom:**
```
Error: unknown --model 'myfancymodel'.
Supported models: dev, ideogram, qwen, qwen-edit, schnell, zimage-turbo
```

**Fix:** Use one of the listed model names exactly. Model names are case-sensitive.

---

### qwen-edit: --image required

**Symptom:**
```
Error: --model 'qwen-edit' is an image-editing model and requires --image / -i <path>.
```

**Fix:** Provide the input image:
```bash
uv run xgen image "change the sky to sunset" --model qwen-edit --image /path/to/photo.jpg
```

---

### dev/schnell: --image rejected

**Symptom:**
```
Error: --image is not supported for the text-to-image model 'dev'. Use --model qwen-edit for image editing.
```

**Fix:** Remove `--image`, or switch to `--model qwen-edit`.

---

## Memory Issues

### OOM / exit code 137

**Symptom:** Process terminates abruptly, shell reports exit code 137, and stderr shows:
```
FATAL: RSS 36.1 GB exceeded cap 36.0 GB — aborting to protect the system
```

**What happened:** The RSS watchdog fired because process RSS exceeded `--max-rss`.
Exit code 137 = 128 + SIGKILL (conventional OOM termination code).

**Fixes:**

1. **Use a smaller model** (zimage-turbo ~10.5 GB vs qwen ~38 GB)
2. **Lower resolution** (`--width 512 --height 512`)
3. **Fewer steps** (`--steps 4`)
4. **Increase the RSS cap** (if you have the RAM):
   ```bash
   uv run xgen image "..." --model qwen --max-rss 42
   ```
5. **Enable low-RAM mode** to reduce peak usage:
   ```bash
   uv run xgen image "..." --model qwen --low-ram --mlx-cache-limit 4
   ```

---

### MLX memory limit exceeded

**Symptom:**
```
RuntimeError: ... allocation would exceed memory limit ...
```

**What happened:** `mlx.core.set_memory_limit()` (via `--max-memory`) prevented
an allocation. This is the soft MLX limit firing before the RSS backstop.

**Fix:** Increase `--max-memory`, reduce model size, or use a smaller resolution.

---

## Prompt Issues

### Ideogram quality warning

**Symptom:** mflux prints:
```
Ideogram 4 was trained on structured JSON captions; plain text may reduce quality...
```

**What happened:** You used `--raw-prompt` with `--model ideogram`, or there was
a bug in the prompt formatter.

**Fix:** Remove `--raw-prompt` (the default) to let xgen apply the ideogram JSON
wrapping automatically:
```bash
# Good (automatic JSON wrapping)
uv run xgen image "a minimalist logo" --model ideogram

# Triggers warning (raw text to ideogram)
uv run xgen image "a minimalist logo" --model ideogram --raw-prompt
```

---

## Performance Issues

### Slow first run

**Symptom:** First generation with a model takes much longer than subsequent runs.

**What happened:** Model weights (~GB) are being loaded from the HuggingFace cache
into MLX tensors. This is a one-time cost per process session.

**Expected load times (approximate, M4 Max):**
- `zimage-turbo`: a few seconds
- `dev`: ~10-20 seconds
- `qwen` / `qwen-edit`: ~143 seconds (101 GB weights)

Once loaded, subsequent generations reuse the in-process cache and are much faster.

---

### Batch is slow (reloads per prompt)

**What happened:** `--low-ram` is set, evicting weights after each prompt.

**Fix:** Remove `--low-ram` unless you are memory-constrained:
```bash
# Fast: model loaded once, reused per prompt
uv run xgen batch prompts.txt --model zimage-turbo

# Slow: model reloaded per prompt (use only if OOM without it)
uv run xgen batch prompts.txt --model zimage-turbo --low-ram
```

---

## CLI / Flag Issues

### --seed with negative value

**Symptom:**
```
Invalid value for '--seed': -1 is not in the range x>=0.
```
or:
```
pydantic.ValidationError: seed must be >= 0
```

**Fix:** Seeds must be non-negative integers:
```bash
uv run xgen image "..." --seed 42      # OK
uv run xgen image "..." --seed 0       # OK (preserved as 0, not random)
uv run xgen image "..." --seed -1      # Error
```

---

### --model not found in video

**Symptom:**
```
Error: unknown --model 'dev'.
Supported models: dev, ideogram, qwen, qwen-edit, schnell, zimage-turbo
```
when using `xgen video`.

**Fix:** All image models are supported for video keyframes. Check spelling exactly.

---

## Development Issues

### make check fails: mypy errors

**Fix:**
```bash
make format  # auto-fix ruff errors
uv run mypy src/  # see mypy output
```

### Tests fail: import error for mflux

**Expected:** Unit tests patch `sys.modules` so mflux is never imported.
If you see `ImportError: No module named 'mflux'` in unit tests, the test
is incorrectly importing mflux at module level (violates lazy-import rule).

**Fix:** Ensure all mflux imports are inside `generate()` (lazy), never at module top-level.
