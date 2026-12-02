"""macOS-standard Application Support directory + one-time legacy migration.

Why: User-global preference content (presets, themes, style-templates) used
     to live under the ad-hoc `~/.xgen/` directory alongside process-lifetime
     state (the render lock). Moving user content to the macOS-standard
     `~/Library/Application Support/xflux/` location matches platform
     conventions and separates "user content" from "process coordination
     state". `~/.xgen/render.lock` deliberately stays put — see
     `config.render_lock_path` — because moving it risks cross-process/
     cross-checkout lock version-skew.
What: `_xflux_support_dir()` resolves the Application Support root (honouring
      the `XGEN_SUPPORT_DIR` override, evaluated at call time so tests can
      monkeypatch it). `migrate_legacy_xgen_dirs()` performs a one-time,
      idempotent move of `~/.xgen/{presets,themes,style-templates}` into the
      new location when the new sub-directory is absent and the legacy one
      exists; it never touches `~/.xgen/render.lock` or any other file under
      `~/.xgen/`. The presets/themes/styles loaders call the `*_dir()`
      helpers below for their global search-tier root, which trigger
      migration lazily on first resolution.
Test: `_xflux_support_dir()` with no override returns
      `Path.home() / "Library" / "Application Support" / "xflux"`; with
      `XGEN_SUPPORT_DIR` set, returns that path. `migrate_legacy_xgen_dirs()`
      moves a populated legacy `presets/` dir into the new location and
      returns `["presets"]`; a second call is a no-op and returns `[]`.
      When the new-location dir already exists, the legacy dir is left
      untouched (no clobber) and the subdir name is not reported as moved.
      `render.lock` is never present in the returned list and is never
      touched on disk.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

#: Names of the legacy ~/.xgen sub-directories that migrate to Application
#: Support. Deliberately excludes "render.lock" (a file, not a directory,
#: and explicitly out of scope for migration).
_MIGRATED_SUBDIRS: tuple[str, ...] = ("presets", "themes", "style-templates")


def _xflux_support_dir() -> Path:
    """Return the xflux Application Support root, honouring XGEN_SUPPORT_DIR.

    Why: Centralises the macOS-standard base directory for user-global
         content so presets/themes/styles loaders (and the migration helper)
         all agree on exactly one location. Evaluated at call time (not
         cached at import time) so tests can monkeypatch os.environ or
         Path.home() before resolution, mirroring config._get_dotenv_path().
    What: Returns Path(XGEN_SUPPORT_DIR) when that env var is set (non-empty),
          otherwise Path.home() / "Library" / "Application Support" / "xflux".
          Does not create the directory.
    Test: With XGEN_SUPPORT_DIR unset, assert result ==
          Path.home() / "Library" / "Application Support" / "xflux".
          With XGEN_SUPPORT_DIR=/tmp/foo, assert result == Path("/tmp/foo").
    """
    override = os.environ.get("XGEN_SUPPORT_DIR", "")
    if override:
        return Path(override)
    return Path.home() / "Library" / "Application Support" / "xflux"


def presets_dir() -> Path:
    """Return the global (user-tier) presets root under Application Support.

    Why: Single source of truth for the presets loader's global search-tier
         root, replacing the previous hardcoded ~/.xgen/presets.
    What: Returns _xflux_support_dir() / "presets". Does not create it or
          run migration — callers that need migration call
          migrate_legacy_xgen_dirs() first (the loader does this).
    Test: assert presets_dir() == _xflux_support_dir() / "presets".
    """
    return _xflux_support_dir() / "presets"


def themes_dir() -> Path:
    """Return the global (user-tier) themes root under Application Support.

    Why: Single source of truth for the themes loader's global search-tier
         root, replacing the previous hardcoded ~/.xgen/themes.
    What: Returns _xflux_support_dir() / "themes".
    Test: assert themes_dir() == _xflux_support_dir() / "themes".
    """
    return _xflux_support_dir() / "themes"


def style_templates_dir() -> Path:
    """Return the global (user-tier) style-templates root under Application Support.

    Why: Single source of truth for the styles loader's global search-tier
         root and CRUD write target, replacing the previous hardcoded
         ~/.xgen/style-templates.
    What: Returns _xflux_support_dir() / "style-templates".
    Test: assert style_templates_dir() == _xflux_support_dir() / "style-templates".
    """
    return _xflux_support_dir() / "style-templates"


def _xflux_logs_dir() -> Path:
    """Return the xflux debug-log directory, honouring XGEN_LOGS_DIR.

    Why: The develop pipeline's per-run debug log (gated by settings_store's
         debug_logs flag) needs a stable, macOS-standard home separate from
         Application Support (which holds user *content*, not diagnostic
         logs) — ``~/Library/Logs/xflux`` matches where macOS apps
         conventionally write logs. Evaluated at call time (not cached at
         import time), mirroring _xflux_support_dir, so tests can monkeypatch
         XGEN_LOGS_DIR or Path.home() before resolution.
    What: Returns Path(XGEN_LOGS_DIR) when that env var is set (non-empty),
          otherwise Path.home() / "Library" / "Logs" / "xflux". Does not
          create the directory — callers create it on first write.
    Test: With XGEN_LOGS_DIR unset, assert result ==
          Path.home() / "Library" / "Logs" / "xflux". With
          XGEN_LOGS_DIR=/tmp/foo-logs, assert result == Path("/tmp/foo-logs").
    """
    override = os.environ.get("XGEN_LOGS_DIR", "")
    if override:
        return Path(override)
    return Path.home() / "Library" / "Logs" / "xflux"


def _legacy_xgen_dir() -> Path:
    """Return the legacy ~/.xgen root that used to hold user-global content.

    Why: Shared by migrate_legacy_xgen_dirs so the "old" side of the move is
         defined in exactly one place. Deliberately NOT XGEN_SUPPORT_DIR-aware
         — the legacy location was always home-anchored.
    What: Returns Path.home() / ".xgen". Does not create it.
    Test: assert _legacy_xgen_dir() == Path.home() / ".xgen".
    """
    return Path.home() / ".xgen"


def migrate_legacy_xgen_dirs() -> list[str]:
    """One-time, idempotent move of legacy ~/.xgen content dirs to Application Support.

    Why: Existing users have presets/themes/style-templates under the old
         ~/.xgen location; auto-migrating on first run means they keep their
         content without a manual step, while new installs go straight to
         the macOS-standard location. Idempotent and safe by construction:
         re-running after a successful migration is a no-op because the
         "new absent" guard fails once the new directory exists.
    What: For each of "presets", "themes", "style-templates": if the new
          Application Support sub-directory does NOT exist and the legacy
          ~/.xgen/<name> directory DOES exist, moves the legacy directory to
          the new location with shutil.move (creating the Application
          Support parent directory first) and logs the move. If the new
          directory already exists, the legacy directory is left untouched
          (never clobbers, never merges — conservative skip). Never inspects
          or touches ~/.xgen/render.lock or any other sibling of the three
          named sub-directories, and never deletes ~/.xgen itself. Returns
          the list of sub-directory names actually moved, in the fixed order
          above.
    Test: Legacy presets/ populated, new absent -> moved, returns
          ["presets"]; re-running returns []. Legacy AND new both present ->
          not moved (no clobber), legacy untouched, not in returned list.
          Neither present -> returns []. render.lock in the legacy ~/.xgen
          directory is untouched and ~/.xgen itself is not removed even when
          all three subdirs are migrated out of it.
    """
    moved: list[str] = []
    legacy_root = _legacy_xgen_dir()
    new_root = _xflux_support_dir()

    for name in _MIGRATED_SUBDIRS:
        legacy_path = legacy_root / name
        new_path = new_root / name

        if new_path.exists():
            continue  # new location already present — never clobber
        if not legacy_path.is_dir():
            continue  # nothing to migrate

        new_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_path), str(new_path))
        logger.info("Migrated legacy %s -> %s", legacy_path, new_path)
        moved.append(name)

    return moved


__all__ = [
    "migrate_legacy_xgen_dirs",
    "presets_dir",
    "style_templates_dir",
    "themes_dir",
    "_xflux_logs_dir",
]
