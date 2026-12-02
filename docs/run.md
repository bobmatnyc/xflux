# `xflux run` — Batch command runner

`xflux run` executes a file of xflux commands, one command per line, in a single
long-lived process. Because the model cache stays warm across lines, running many
generations through `xflux run` is dramatically faster than launching a fresh
`xflux` process per command — models are loaded once and reused.

It is the recommended entry point for scripted, multi-command generation and for
agent-driven workflows that need machine-readable results.

`xflux run` is also callable as `uv run xgen run`.

---

## Usage

```bash
xflux run <command-file> [OPTIONS]
```

Where `<command-file>` is a plain-text file containing one xflux command per line.

Examples:

```bash
# Execute every command in the file, stopping on the first failure
xflux run commands.txt

# Parse and log commands without running anything
xflux run commands.txt --dry-run

# Emit machine-readable results and keep going past failures
xflux run commands.txt --json --continue-on-error
```

---

## Flags

| Flag | Default | Effect |
|---|---|---|
| `--dry-run` | off | Parse, normalise, and log each command without executing any. Every line reports status `dry-run`. |
| `--json` | off | Emit a JSON array of per-command result objects to stdout (see [JSON output](#json-output)). |
| `--continue-on-error` / `--no-continue-on-error` | `--no-continue-on-error` | Keep processing subsequent lines after a command fails. By default, the run stops at the first failure. |
| `--max-rss FLOAT` | `70.0` | Default max RSS (in GB) injected into `--backend wan` commands that omit `--max-rss`. See [Automatic --max-rss injection](#automatic---max-rss-injection). |

---

## Command file format

The command file is plain text, interpreted line by line:

- **One command per line.** Each non-blank, non-comment line is a single command.
- **Blank lines are ignored.**
- **Comments** start with `#`. A comment line is recorded in the results with
  status `skipped` (it is neither parsed as a command nor executed).
- **Prefixes are stripped automatically.** You may write lines exactly as you would
  type them at the shell, or in shorthand. The following leading prefixes are
  recognised and removed before parsing:
  - `xflux`
  - `xgen`
  - `uv run xgen`
  - `uv run --directory /path/to/xflux xgen`
  - `image`
  - `video`
  - `batch`

  This means `xflux image "a red fox"`, `xgen image "a red fox"`, and
  `image "a red fox"` are all equivalent.
- **Supported subcommands:** `image`, `video`, and `batch`. The remainder of the
  line (prompt and flags) is passed through to that subcommand exactly as the
  regular CLI would parse it, including quoted prompts.

Example command file:

```text
# Warm-up batch — comments and blank lines are fine

xflux image "a red fox in snow" --model zimage-turbo
image "a blue heron at dawn" --model zimage-turbo --steps 6

video "waves rolling in" --backend wan --width 832 --height 480 --tiling
```

---

## Automatic `--max-rss` injection

Wan video generation can consume large amounts of memory, so `xflux run` protects
you by injecting a default RSS ceiling. Any line that contains `--backend wan` but
does **not** already specify `--max-rss` has `--max-rss 70` appended automatically
(the default comes from `--max-rss`, whose default is `70.0` GB).

If a line already specifies `--max-rss`, that value is left untouched. Lines that
do not use `--backend wan` are never modified.

```text
# Auto-injected → runs as: video "..." --backend wan --max-rss 70
video "storm clouds gathering" --backend wan

# Left as-is → your explicit ceiling wins
video "storm clouds gathering" --backend wan --max-rss 55
```

Override the injected default for the whole run with the `--max-rss` flag:

```bash
xflux run commands.txt --max-rss 60
```

---

## JSON output

With `--json`, `xflux run` prints a JSON array to stdout — one object per line of
the command file (including comment lines, which appear as `skipped`).

Each object has the following fields:

| Field | Type | Description |
|---|---|---|
| `line_no` | int | 1-based line number in the command file. |
| `raw` | string | The original line, verbatim. |
| `normalised_args` | list of strings | The parsed argument vector after prefix stripping (empty for skipped lines). |
| `status` | string | One of `ok`, `failed`, `skipped`, `dry-run`. |
| `output_paths` | list of strings | Absolute paths to generated files. Empty for failures, skips, and dry-runs. |
| `error` | string or null | Error message when `status` is `failed`; otherwise `null`. |
| `elapsed_s` | float | Wall-clock seconds spent on the command (`0.0` for skipped/dry-run lines). |

Status values:

- `ok` — the command ran and succeeded.
- `failed` — the command ran and raised an error (`error` is populated).
- `skipped` — a comment or otherwise non-executable line.
- `dry-run` — the command was parsed but not executed because `--dry-run` was set.

Example (`xflux run commands.txt --json`):

```json
[
  {
    "line_no": 1,
    "raw": "xflux image \"a red fox\" --model zimage-turbo",
    "normalised_args": ["image", "a red fox", "--model", "zimage-turbo"],
    "status": "ok",
    "output_paths": ["/path/to/output.png"],
    "error": null,
    "elapsed_s": 43.2
  },
  {
    "line_no": 2,
    "raw": "# comment — skipped",
    "normalised_args": [],
    "status": "skipped",
    "output_paths": [],
    "error": null,
    "elapsed_s": 0.0
  }
]
```

---

## Exit codes

| Exit code | Meaning |
|---|---|
| `0` | All commands succeeded, or the run was a `--dry-run`. |
| non-zero | At least one command failed. |

With `--continue-on-error`, every line is attempted regardless of failures, but the
process still exits non-zero if any command failed. Without it, the run stops at the
first failure and exits non-zero immediately.

---

## Best practices

- **Group commands by model.** The biggest win from `xflux run` is a warm model
  cache. Order your file so all commands using the same `--model` run consecutively;
  this avoids reloading (and re-downloading from disk) large model weights between
  generations.
- **Dry-run first.** Run with `--dry-run` to confirm every line parses and expands
  the way you expect (including prefix stripping and `--max-rss` injection) before
  committing to a long, expensive batch.
- **Use `--json` for agents.** Machine consumers should always pass `--json` and key
  off the `status` field per line, reading `output_paths` for artifacts and `error`
  for diagnostics. Do not scrape human-readable log output.
- **Choose your failure policy deliberately.** Use the default (stop on first
  failure) for pipelines where later steps depend on earlier ones. Use
  `--continue-on-error` for independent batches where you want every command
  attempted and a full report of which succeeded.
- **Set an appropriate `--max-rss` for wan-heavy files.** If you are running high-
  resolution Wan video generation, tune the injected ceiling to your machine rather
  than relying on the 70 GB default.

---

## Example command files

### Quick image batch

```text
# Fox series — all zimage-turbo so the model loads once
xflux image "a red fox in fresh snow" --model zimage-turbo
xflux image "a red fox curled asleep" --model zimage-turbo
xflux image "a red fox mid-leap over a log" --model zimage-turbo --steps 6
```

Run it:

```bash
xflux run fox-series.txt --json
```

### Mixed image + video batch

```text
# Establish the look with stills, then animate

# --- stills (zimage-turbo, grouped together) ---
xflux image "a lighthouse on a rocky coast at dusk" --model zimage-turbo
xflux image "the same lighthouse under a full moon" --model zimage-turbo

# --- motion (wan; --max-rss auto-injected as 70) ---
xflux video "waves crashing against the rocks" --backend wan --width 832 --height 480 --tiling
xflux video "slow drifting storm clouds" --backend wan --max-rss 60
```

Run it, attempting every line and collecting a full report:

```bash
xflux run coast-scene.txt --json --continue-on-error
```
