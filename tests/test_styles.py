"""Offline unit tests for the xgen.styles sub-package (schema, loader, CLI).

Why: Validates style-template schema, loader discovery/precedence, asset path
     resolution, user-tier CRUD writes, and CLI commands without any model
     downloads or MLX imports. Mirrors tests/test_presets.py's structure.
What: Tests StyleTemplateSpec validation rules, loader find/list with mock
     directories (project/global/builtin tiers), save/delete_style_template
     (user-tier CRUD), the 3 built-in templates, and the style_app CLI
     (template list/show/validate, apply with a monkeypatched apply_style).
Test: Run with 'pytest tests/test_styles.py -v' — all tests pass without network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from xgen.styles.loader import (
    StyleTemplateLoadError,
    delete_style_template,
    find_style_template,
    list_style_templates,
    save_style_template,
)
from xgen.styles.schema import StyleTemplateSpec

runner = CliRunner()

# ---------------------------------------------------------------------------
# StyleTemplateSpec validation
# ---------------------------------------------------------------------------


def test_style_template_spec_valid_instruction() -> None:
    """A template with only instruction set is valid; model defaults to dev-kontext."""
    spec = StyleTemplateSpec(name="test", instruction="draw it as ink art")
    assert spec.instruction == "draw it as ink art"
    assert spec.model == "dev-kontext"


def test_style_template_spec_missing_instruction_raises() -> None:
    """A template with no instruction raises ValidationError (min_length)."""
    with pytest.raises(ValidationError):
        StyleTemplateSpec(name="test")  # type: ignore[call-arg]


def test_style_template_spec_whitespace_instruction_raises() -> None:
    """A whitespace-only instruction (passes char-count but not content) raises ValidationError."""
    with pytest.raises(ValidationError, match="must do something"):
        StyleTemplateSpec(name="test", instruction="   ")


def test_style_template_spec_image_strength_out_of_range_raises() -> None:
    """image_strength outside [0.0, 1.0] raises ValidationError."""
    with pytest.raises(ValidationError, match="image_strength"):
        StyleTemplateSpec(name="test", instruction="draw it as ink art", image_strength=1.5)


def test_style_template_spec_image_strength_valid() -> None:
    """image_strength in [0.0, 1.0] is accepted."""
    spec = StyleTemplateSpec(name="test", instruction="draw it as ink art", image_strength=0.4)
    assert spec.image_strength == 0.4


def test_style_template_spec_target_long_edge_default_none() -> None:
    """target_long_edge is None by default (defers to apply_style's own precedence)."""
    spec = StyleTemplateSpec(name="test", instruction="draw it as ink art")
    assert spec.target_long_edge is None


def test_style_template_spec_target_long_edge_valid() -> None:
    """target_long_edge within [256, 2048] is accepted."""
    spec = StyleTemplateSpec(name="test", instruction="draw it as ink art", target_long_edge=1024)
    assert spec.target_long_edge == 1024


def test_style_template_spec_target_long_edge_too_small_raises() -> None:
    """target_long_edge below 256 raises ValidationError."""
    with pytest.raises(ValidationError, match="target_long_edge"):
        StyleTemplateSpec(name="test", instruction="draw it as ink art", target_long_edge=100)


def test_style_template_spec_target_long_edge_too_large_raises() -> None:
    """target_long_edge above 2048 raises ValidationError."""
    with pytest.raises(ValidationError, match="target_long_edge"):
        StyleTemplateSpec(name="test", instruction="draw it as ink art", target_long_edge=4000)


def test_style_template_spec_absolute_reference_thumbnail_raises() -> None:
    """An absolute reference_thumbnail path raises ValidationError."""
    with pytest.raises(ValidationError, match="absolute"):
        StyleTemplateSpec(
            name="test", instruction="draw it as ink art", reference_thumbnail="/etc/passwd.png"
        )


def test_style_template_spec_absolute_example_image_raises() -> None:
    """An absolute example_image path raises ValidationError."""
    with pytest.raises(ValidationError, match="absolute"):
        StyleTemplateSpec(name="test", instruction="draw it as ink art", example_image="/tmp/x.png")


def test_style_template_spec_relative_thumbnail_valid() -> None:
    """A relative reference_thumbnail path is accepted."""
    spec = StyleTemplateSpec(
        name="test", instruction="draw it as ink art", reference_thumbnail="preview.png"
    )
    assert spec.reference_thumbnail == "preview.png"


def test_style_template_spec_all_fields_valid() -> None:
    """A template with all fields set is valid."""
    spec = StyleTemplateSpec(
        name="x",
        description="desc",
        instruction="draw it as ink art",
        model="dev-kontext",
        steps=28,
        guidance=2.8,
        image_strength=0.5,
        reference_thumbnail="preview.png",
        example_image="example.png",
        tags=["a", "b"],
    )
    assert spec.name == "x"
    assert spec.tags == ["a", "b"]


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _write_template(root: Path, name: str, extra: dict[str, Any] | None = None) -> Path:
    """Write a minimal valid template.yaml to root/name/template.yaml."""
    template_dir = root / name
    template_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"name": name, "instruction": f"draw {name} as ink art"}
    if extra:
        data.update(extra)
    (template_dir / "template.yaml").write_text(yaml.dump(data), encoding="utf-8")
    return template_dir


# ---------------------------------------------------------------------------
# Loader: find_style_template — three-tier search path
# ---------------------------------------------------------------------------


def test_find_style_template_returns_none_for_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_style_template returns None when no root contains the named template."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [
            StyleTemplateRoot(path=tmp_path / "style-templates", label="project"),
            StyleTemplateRoot(path=tmp_path / "global", label="global"),
            StyleTemplateRoot(path=tmp_path / "builtin", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    assert find_style_template("nonexistent") is None


def test_find_style_template_discovers_project_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_style_template returns a ResolvedStyleTemplate from the project dir."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    _write_template(tmp_path / "style-templates", "myink")

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    result = find_style_template("myink", project_root=tmp_path)
    assert result is not None
    assert result.spec.name == "myink"
    assert result.source_root == "project"


def test_find_style_template_project_wins_over_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project-local template takes precedence over a global template with same name."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    project_root = tmp_path / "proj" / "style-templates"
    global_root = tmp_path / "glob" / "style-templates"
    _write_template(project_root, "mystyle")
    _write_template(global_root, "mystyle")

    def patched(project_root_arg: Path | None = None) -> list[StyleTemplateRoot]:
        return [
            StyleTemplateRoot(path=project_root, label="project"),
            StyleTemplateRoot(path=global_root, label="global"),
        ]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    result = find_style_template("mystyle")
    assert result is not None
    assert result.source_root == "project"


def test_find_style_template_resolves_thumbnail_to_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative reference_thumbnail in template.yaml is resolved to an absolute path."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    _write_template(
        tmp_path / "style-templates", "thumbstyle", extra={"reference_thumbnail": "preview.png"}
    )

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    result = find_style_template("thumbstyle")
    assert result is not None
    assert result.reference_thumbnail is not None
    assert result.reference_thumbnail.is_absolute()
    assert result.reference_thumbnail.name == "preview.png"


def test_find_style_template_raises_on_broken_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_style_template raises StyleTemplateLoadError on invalid YAML."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    template_dir = tmp_path / "style-templates" / "broken"
    template_dir.mkdir(parents=True)
    (template_dir / "template.yaml").write_text(": invalid: yaml: [", encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    with pytest.raises(StyleTemplateLoadError, match="YAML"):
        find_style_template("broken")


def test_find_style_template_raises_on_missing_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_style_template raises StyleTemplateLoadError for a dir with no template.yaml."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    template_dir = tmp_path / "style-templates" / "empty"
    template_dir.mkdir(parents=True)

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    with pytest.raises(StyleTemplateLoadError, match="template.yaml"):
        find_style_template("empty")


def test_loader_rejects_invalid_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loader raises StyleTemplateLoadError when template.yaml specifies an unknown model.

    Why: A template with model='bogus' would crash at apply time without this check.
    """
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    _write_template(tmp_path / "style-templates", "badmodel", extra={"model": "bogus-xyz"})

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    with pytest.raises(StyleTemplateLoadError, match="bogus-xyz"):
        find_style_template("badmodel")


def test_loader_rejects_absolute_thumbnail_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loader raises StyleTemplateLoadError when reference_thumbnail is absolute."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    template_dir = tmp_path / "style-templates" / "abspath"
    template_dir.mkdir(parents=True)
    data = {
        "name": "abspath",
        "instruction": "draw it as ink art",
        "reference_thumbnail": "/abs/preview.png",
    }
    (template_dir / "template.yaml").write_text(yaml.dump(data), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    with pytest.raises(StyleTemplateLoadError, match="absolute"):
        find_style_template("abspath")


# ---------------------------------------------------------------------------
# Loader: list_style_templates
# ---------------------------------------------------------------------------


def test_list_style_templates_empty_when_no_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_style_templates returns [] when no template dirs exist."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "nonexistent", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    assert list_style_templates() == []


def test_list_style_templates_skips_broken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """list_style_templates returns valid templates and silently skips broken ones."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.loader import StyleTemplateRoot

    project_templates = tmp_path / "style-templates"
    _write_template(project_templates, "alpha")
    _write_template(project_templates, "beta")
    bad_dir = project_templates / "broken"
    bad_dir.mkdir()
    (bad_dir / "template.yaml").write_text("not: valid: yaml: [", encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=project_templates, label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    names = [t.spec.name for t in list_style_templates()]
    assert "alpha" in names
    assert "beta" in names
    assert "broken" not in names


# ---------------------------------------------------------------------------
# Built-in templates: all 3 load and validate
# ---------------------------------------------------------------------------

EXPECTED_BUILTIN_TEMPLATES = [
    "pen-ink-crosshatch-portrait",
    "watercolor-portrait",
    "vintage-comic-ink",
]


@pytest.mark.parametrize("template_name", EXPECTED_BUILTIN_TEMPLATES)
def test_builtin_template_loads_and_validates(template_name: str) -> None:
    """Each built-in template loads cleanly via find_style_template from the package path."""
    result = find_style_template(template_name)
    assert result is not None, f"Built-in style template {template_name!r} not found"
    assert result.source_root == "builtin"
    assert result.spec.name == template_name
    assert result.spec.model == "dev-kontext"
    assert result.spec.instruction.strip()


def test_builtin_list_contains_all_3() -> None:
    """list_style_templates() returns at least 3 built-in templates from the builtin tier."""
    all_templates = list_style_templates()
    builtin_names = {t.spec.name for t in all_templates if t.source_root == "builtin"}
    for name in EXPECTED_BUILTIN_TEMPLATES:
        assert name in builtin_names, f"Missing built-in style template: {name!r}"


# ---------------------------------------------------------------------------
# save_style_template / delete_style_template (user-tier CRUD)
# ---------------------------------------------------------------------------


def test_save_style_template_writes_to_global_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_style_template writes under Application Support/style-templates/<name>/template.yaml."""
    import xgen.styles.loader as loader_mod

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("XGEN_SUPPORT_DIR", raising=False)
    monkeypatch.setattr(loader_mod.Path, "home", classmethod(lambda cls: fake_home))

    spec = StyleTemplateSpec(name="crud-test", instruction="draw it as ink art")
    saved_path = save_style_template(spec)

    assert (
        saved_path
        == fake_home
        / "Library"
        / "Application Support"
        / "xflux"
        / "style-templates"
        / "crud-test"
        / "template.yaml"
    )
    assert saved_path.is_file()
    loaded = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    assert loaded["name"] == "crud-test"
    assert loaded["instruction"] == "draw it as ink art"


def test_save_style_template_overwrites_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second save_style_template call for the same name overwrites the file (update path)."""
    import xgen.styles.loader as loader_mod

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(loader_mod.Path, "home", classmethod(lambda cls: fake_home))

    save_style_template(StyleTemplateSpec(name="crud-test", instruction="first version"))
    saved_path = save_style_template(
        StyleTemplateSpec(name="crud-test", instruction="second version")
    )
    loaded = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    assert loaded["instruction"] == "second version"


def test_delete_style_template_removes_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """delete_style_template removes the user-tier template directory."""
    import xgen.styles.loader as loader_mod

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(loader_mod.Path, "home", classmethod(lambda cls: fake_home))

    saved_path = save_style_template(StyleTemplateSpec(name="crud-del", instruction="draw it"))
    assert saved_path.parent.is_dir()

    delete_style_template("crud-del")
    assert not saved_path.parent.exists()


def test_delete_style_template_missing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """delete_style_template raises FileNotFoundError for a name with no user-tier template."""
    import xgen.styles.loader as loader_mod

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(loader_mod.Path, "home", classmethod(lambda cls: fake_home))

    with pytest.raises(FileNotFoundError):
        delete_style_template("does-not-exist")


# ---------------------------------------------------------------------------
# CLI commands (style_app sub-app)
# ---------------------------------------------------------------------------


def test_style_apply_help() -> None:
    """'style apply --help' exits 0 and documents the --long-edge resolution flag."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["apply", "--help"])
    assert result.exit_code == 0
    assert "--long-edge" in result.output


def test_style_template_list_help() -> None:
    """'style template list --help' exits 0."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "list", "--help"])
    assert result.exit_code == 0


def test_style_template_show_help() -> None:
    """'style template show --help' exits 0."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "show", "--help"])
    assert result.exit_code == 0


def test_style_template_validate_help() -> None:
    """'style template validate --help' exits 0."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "validate", "--help"])
    assert result.exit_code == 0


def test_style_template_list_shows_builtins() -> None:
    """'style template list' shows built-in templates with 'builtin' as the source root."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "list"])
    assert result.exit_code == 0, result.output
    assert "builtin" in result.output


def test_style_template_list_json_contains_builtins() -> None:
    """'style template list --json' returns valid JSON containing built-in templates."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "list", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    names = [t["name"] for t in data]
    assert "pen-ink-crosshatch-portrait" in names


def test_style_template_show_pen_ink() -> None:
    """'style template show pen-ink-crosshatch-portrait' exits 0 and shows dev-kontext."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "show", "pen-ink-crosshatch-portrait"])
    assert result.exit_code == 0, result.output
    assert "dev-kontext" in result.output


def test_style_template_show_displays_long_edge() -> None:
    """'style template show' displays the resolved target_long_edge (1024 for pen-ink)."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "show", "pen-ink-crosshatch-portrait"])
    assert result.exit_code == 0, result.output
    assert "Long edge" in result.output
    assert "1024" in result.output


def test_style_template_show_json() -> None:
    """'style template show --json pen-ink-crosshatch-portrait' returns JSON with spec key."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "show", "--json", "pen-ink-crosshatch-portrait"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "spec" in data
    assert data["name"] == "pen-ink-crosshatch-portrait"


def test_style_template_show_unknown_exits_1() -> None:
    """'style template show nonexistent' exits 1."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "show", "nonexistent-xyz-abc"])
    assert result.exit_code == 1


def test_style_template_validate_pen_ink() -> None:
    """'style template validate pen-ink-crosshatch-portrait' exits 0 (no assets to check)."""
    from xgen.styles.cli import style_app as _app

    result = runner.invoke(_app, ["template", "validate", "pen-ink-crosshatch-portrait"])
    assert result.exit_code == 0, result.output


def test_style_template_validate_missing_thumbnail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'style template validate' exits 1 when reference_thumbnail is missing on disk."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.cli import style_app as _app
    from xgen.styles.loader import StyleTemplateRoot

    _write_template(
        tmp_path / "style-templates", "missingthumb", extra={"reference_thumbnail": "nope.png"}
    )

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)
    result = runner.invoke(_app, ["template", "validate", "missingthumb"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_style_apply_unknown_template_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'style apply' with an unknown template name exits 1."""
    import xgen.styles.loader as loader_mod
    from xgen.styles.cli import style_app as _app
    from xgen.styles.loader import StyleTemplateRoot

    def patched(project_root: Path | None = None) -> list[StyleTemplateRoot]:
        return [StyleTemplateRoot(path=tmp_path / "style-templates", label="project")]

    monkeypatch.setattr(loader_mod, "_style_template_search_roots", patched)

    fake_img = tmp_path / "input.png"
    fake_img.write_bytes(b"fakeimage")

    result = runner.invoke(_app, ["apply", "nonexistent-xyz", "--image", str(fake_img)])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_style_apply_calls_apply_style(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """'style apply' resolves the template and calls apply_style with the resolved template."""
    from xgen.models import ImageResult
    from xgen.styles.cli import style_app as _app

    fake_img = tmp_path / "input.png"
    fake_img.write_bytes(b"fakeimage")

    captured: dict[str, Any] = {}

    def _fake_apply_style(
        image_path: Path,
        *,
        template: Any,
        instruction_override: str | None,
        guidance: float | None,
        steps: int | None,
        target_long_edge: int | None,
        config: Any,
    ) -> ImageResult:
        captured["image_path"] = image_path
        captured["template_name"] = template.spec.name
        captured["instruction_override"] = instruction_override
        captured["target_long_edge"] = target_long_edge
        return ImageResult(
            path=tmp_path / "out.png",
            prompt=template.spec.instruction,
            seed=7,
            model=template.spec.model,
            steps=28,
            guidance=2.8,
            width=512,
            height=512,
        )

    import xgen.styles.apply as apply_mod

    monkeypatch.setattr(apply_mod, "apply_style", _fake_apply_style)

    result = runner.invoke(
        _app,
        ["apply", "pen-ink-crosshatch-portrait", "--image", str(fake_img), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert captured["template_name"] == "pen-ink-crosshatch-portrait"
    assert captured["image_path"] == fake_img
    assert captured["target_long_edge"] is None
    data = json.loads(result.output)
    assert data["seed"] == 7


def test_style_apply_forwards_long_edge_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'style apply --long-edge 512' forwards target_long_edge=512 to apply_style."""
    from xgen.models import ImageResult
    from xgen.styles.cli import style_app as _app

    fake_img = tmp_path / "input.png"
    fake_img.write_bytes(b"fakeimage")

    captured: dict[str, Any] = {}

    def _fake_apply_style(
        image_path: Path,
        *,
        template: Any,
        instruction_override: str | None,
        guidance: float | None,
        steps: int | None,
        target_long_edge: int | None,
        config: Any,
    ) -> ImageResult:
        captured["target_long_edge"] = target_long_edge
        return ImageResult(
            path=tmp_path / "out.png",
            prompt=template.spec.instruction,
            seed=7,
            model=template.spec.model,
            steps=28,
            guidance=2.8,
            width=512,
            height=512,
        )

    import xgen.styles.apply as apply_mod

    monkeypatch.setattr(apply_mod, "apply_style", _fake_apply_style)

    result = runner.invoke(
        _app,
        [
            "apply",
            "pen-ink-crosshatch-portrait",
            "--image",
            str(fake_img),
            "--long-edge",
            "512",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["target_long_edge"] == 512
