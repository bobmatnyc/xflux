"""Unit tests for xgen.paths — Application Support base dir + legacy migration.

All tests are offline: no MLX, no model downloads, no network. Home resolution
is monkeypatched via Path.home (module-shared, so patching it on any imported
module's Path affects every module — see test_styles.py for the same pattern)
so tests never touch the real ~/.xgen or ~/Library/Application Support/xflux.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import xgen.paths as paths_mod


@pytest.fixture()
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect Path.home() to an isolated tmp_path directory for this test."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(paths_mod.Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("XGEN_SUPPORT_DIR", raising=False)
    return home


# ---------------------------------------------------------------------------
# _xflux_support_dir()
# ---------------------------------------------------------------------------


def test_support_dir_default(fake_home: Path) -> None:
    """With no override, the support dir is under Library/Application Support."""
    assert paths_mod._xflux_support_dir() == fake_home / "Library" / "Application Support" / "xflux"


def test_support_dir_honors_env_override(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """XGEN_SUPPORT_DIR, when set, overrides the default Application Support path."""
    override = tmp_path / "custom-support"
    monkeypatch.setenv("XGEN_SUPPORT_DIR", str(override))
    assert paths_mod._xflux_support_dir() == override


def test_presets_themes_styles_dir_helpers(fake_home: Path) -> None:
    """presets_dir/themes_dir/style_templates_dir nest under the support dir."""
    base = paths_mod._xflux_support_dir()
    assert paths_mod.presets_dir() == base / "presets"
    assert paths_mod.themes_dir() == base / "themes"
    assert paths_mod.style_templates_dir() == base / "style-templates"


# ---------------------------------------------------------------------------
# migrate_legacy_xgen_dirs()
# ---------------------------------------------------------------------------


def test_migration_moves_legacy_dirs_when_new_absent(fake_home: Path) -> None:
    """A populated legacy ~/.xgen/presets is moved into Application Support."""
    legacy = fake_home / ".xgen" / "presets" / "golden-hour"
    legacy.mkdir(parents=True)
    (legacy / "preset.yaml").write_text("name: golden-hour\n", encoding="utf-8")

    moved = paths_mod.migrate_legacy_xgen_dirs()

    assert moved == ["presets"]
    new_path = fake_home / "Library" / "Application Support" / "xflux" / "presets"
    assert (new_path / "golden-hour" / "preset.yaml").is_file()
    assert not (fake_home / ".xgen" / "presets").exists()


def test_migration_moves_all_three_subdirs(fake_home: Path) -> None:
    """presets, themes, and style-templates all migrate in one pass."""
    for name in ("presets", "themes", "style-templates"):
        d = fake_home / ".xgen" / name / "sample"
        d.mkdir(parents=True)
        (d / "marker.txt").write_text(name, encoding="utf-8")

    moved = paths_mod.migrate_legacy_xgen_dirs()

    assert set(moved) == {"presets", "themes", "style-templates"}
    support = fake_home / "Library" / "Application Support" / "xflux"
    for name in ("presets", "themes", "style-templates"):
        assert (support / name / "sample" / "marker.txt").is_file()


def test_migration_is_noop_second_call(fake_home: Path) -> None:
    """Calling migrate_legacy_xgen_dirs a second time is a no-op (idempotent)."""
    legacy = fake_home / ".xgen" / "themes" / "noir"
    legacy.mkdir(parents=True)

    first = paths_mod.migrate_legacy_xgen_dirs()
    second = paths_mod.migrate_legacy_xgen_dirs()

    assert first == ["themes"]
    assert second == []


def test_migration_noop_when_neither_present(fake_home: Path) -> None:
    """No legacy dirs and no new dirs -> nothing to migrate."""
    assert paths_mod.migrate_legacy_xgen_dirs() == []


def test_migration_never_clobbers_existing_new_location(fake_home: Path) -> None:
    """When the new-location dir already exists, the legacy dir is left untouched."""
    legacy = fake_home / ".xgen" / "presets" / "old-only"
    legacy.mkdir(parents=True)
    new_dir = fake_home / "Library" / "Application Support" / "xflux" / "presets"
    new_dir.mkdir(parents=True)
    (new_dir / "new-only").mkdir()

    moved = paths_mod.migrate_legacy_xgen_dirs()

    assert moved == []
    # Legacy content is untouched (no clobber, no merge).
    assert (fake_home / ".xgen" / "presets" / "old-only").is_dir()
    # New-location content is untouched too.
    assert (new_dir / "new-only").is_dir()
    assert not (new_dir / "old-only").exists()


def test_migration_never_touches_render_lock(fake_home: Path) -> None:
    """render.lock and the ~/.xgen directory itself are never touched or removed."""
    xgen_dir = fake_home / ".xgen"
    xgen_dir.mkdir()
    lock_file = xgen_dir / "render.lock"
    lock_file.write_text("", encoding="utf-8")
    (xgen_dir / "presets").mkdir()
    (xgen_dir / "presets" / "p1").mkdir()

    paths_mod.migrate_legacy_xgen_dirs()

    assert lock_file.is_file()
    assert xgen_dir.is_dir()


# ---------------------------------------------------------------------------
# Loader integration: global tier resolves to the new location
# ---------------------------------------------------------------------------


def test_presets_loader_resolves_new_global_tier(fake_home: Path, tmp_path: Path) -> None:
    """presets/loader.py's global search root points at Application Support."""
    import xgen.presets.loader as presets_loader

    global_dir = fake_home / "Library" / "Application Support" / "xflux" / "presets" / "custom"
    global_dir.mkdir(parents=True)
    (global_dir / "preset.yaml").write_text(
        "name: custom\nstyle_prompt_fragment: test\n", encoding="utf-8"
    )

    empty_project = tmp_path / "empty-project"
    empty_project.mkdir()
    resolved = presets_loader.find_preset("custom", project_root=empty_project)

    assert resolved is not None
    assert resolved.source_root == "global"


def test_themes_loader_resolves_new_global_tier(fake_home: Path, tmp_path: Path) -> None:
    """themes/loader.py's global search root points at Application Support."""
    import xgen.themes.loader as themes_loader

    global_dir = fake_home / "Library" / "Application Support" / "xflux" / "themes" / "custom"
    global_dir.mkdir(parents=True)
    (global_dir / "theme.yaml").write_text(
        "name: custom\nstyle_prompt_fragment: test\n", encoding="utf-8"
    )

    empty_project = tmp_path / "empty-project"
    empty_project.mkdir()
    resolved = themes_loader.find_theme("custom", project_root=empty_project)

    assert resolved is not None
    assert resolved.source_root == "global"


def test_styles_loader_resolves_new_global_tier(fake_home: Path, tmp_path: Path) -> None:
    """styles/loader.py's global search root points at Application Support."""
    import xgen.styles.loader as styles_loader

    global_dir = (
        fake_home / "Library" / "Application Support" / "xflux" / "style-templates" / "custom"
    )
    global_dir.mkdir(parents=True)
    (global_dir / "template.yaml").write_text(
        "name: custom\ninstruction: draw as ink art\nmodel: dev-kontext\n",
        encoding="utf-8",
    )

    empty_project = tmp_path / "empty-project"
    empty_project.mkdir()
    resolved = styles_loader.find_style_template("custom", project_root=empty_project)

    assert resolved is not None
    assert resolved.source_root == "global"
