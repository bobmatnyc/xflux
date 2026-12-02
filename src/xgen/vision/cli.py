"""`xflux tag` — tag and caption photos with a local Lemonade vision model.

Why: Scripts need a stable, machine-readable way to tag a batch of photos
     without importing xgen. One JSON line per image is easy to append to a
     cache or pipe into jq.
What: tag() classifies each path in order, ONE request in flight at a time,
      and prints one JSON line per image:
      {"path", "tags", "caption", "model", "error"}. A success line always has
      at least one tag and a caption. A failed image gets
      tags [] / caption null / a string error and does not stop the batch.
      Exit code 1 when any image failed, 0 otherwise. A refused or malformed
      base URL (#2) is a usage error: exit 2 before any image is read or sent,
      like a bad --labels-file. No httpx/Pillow import at --help time.
Test: tests/test_vision_cli.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

TAG_EPILOG = """\
Examples:
  xflux tag photo1.jpg photo2.jpg
  xflux tag *.jpg --labels-file labels.txt --max-edge 768
  xflux tag photo.jpg --base-url http://localhost:13305/api/v1 --model Qwen3-VL-4B-Instruct-GGUF

Output: one JSON line per image on stdout:
  {"path": "...", "tags": [...], "caption": "...", "model": "...", "error": null}
Exit code 1 if any image failed; 2 for a usage error, including a base URL
host that is not local (loopback, private, link-local, localhost, .local)
without --allow-remote. See docs/vision.md.
"""


def read_labels_file(path: Path) -> list[str]:
    """Return the labels in `path`: one per line, blank lines and `#` comments skipped.

    Raises typer.BadParameter when the file cannot be read or holds no label.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise typer.BadParameter(f"cannot read labels file {path}: {exc}") from exc
    labels = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    if not labels:
        raise typer.BadParameter(f"labels file {path} contains no labels")
    return labels


def tag(
    paths: Annotated[list[Path], typer.Argument(help="Image files to tag, processed in order.")],
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Lemonade API base URL (default: XGEN_LEMONADE_BASE_URL)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Vision model name (default: XGEN_LEMONADE_MODEL)."),
    ] = None,
    labels_file: Annotated[
        Path | None,
        typer.Option(
            "--labels-file", help="Restrict tags to the labels in this file (one per line)."
        ),
    ] = None,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote",
            help="Allow a base URL host that is not loopback, private-network, link-local, "
            "localhost or .local; photos are sent there (default: XGEN_LEMONADE_ALLOW_REMOTE).",
        ),
    ] = False,
    max_edge: Annotated[
        int | None,
        typer.Option(
            "--max-edge",
            min=64,
            help="Long edge (px) of the copy sent (default: XGEN_LEMONADE_MAX_EDGE).",
        ),
    ] = None,
) -> None:
    """Tag and caption photos with a local Lemonade vision model; print JSON lines.

    Why: CLI face of xgen.vision.lemonade.classify_image for scripts and agents.
    What: Applies flag overrides to a fresh AppConfig, then classifies each path
          sequentially and prints one JSON object per line. Exit 1 if any image
          errored; exit 2 for a bad --labels-file or a refused/malformed base
          URL (Typer usage error, raised before any image is read or sent).
    Test: tests/test_vision_cli.py.
    """
    from xgen.cli_config import resolve_config  # noqa: PLC0415
    from xgen.vision.lemonade import (  # noqa: PLC0415
        LemonadeError,
        LemonadeHostError,
        check_base_url,
        classify_image,
    )

    labels = read_labels_file(labels_file) if labels_file is not None else None
    overrides: dict[str, object] = {}
    if base_url is not None:
        overrides["lemonade_base_url"] = base_url
    if model is not None:
        overrides["lemonade_model"] = model
    if max_edge is not None:
        overrides["lemonade_max_edge"] = max_edge
    if allow_remote:
        overrides["lemonade_allow_remote"] = True
    config = resolve_config().model_copy(update=overrides)
    # #2: one usage error for the whole batch, not one error line per image.
    try:
        check_base_url(config.lemonade_base_url, allow_remote=config.lemonade_allow_remote)
    except LemonadeHostError as exc:
        raise typer.BadParameter(str(exc), param_hint="--base-url") from exc

    failed = False
    for path in paths:
        line: dict[str, object] = {
            "path": str(path),
            "tags": [],
            "caption": None,
            "model": config.lemonade_model,
            "error": None,
        }
        try:
            result = classify_image(path, labels=labels, config=config)
        except LemonadeError as exc:
            failed = True
            line["error"] = str(exc)
        else:
            line.update(tags=result["tags"], caption=result["caption"], model=result["model"])
        typer.echo(json.dumps(line, ensure_ascii=False))

    if failed:
        raise typer.Exit(code=1)
