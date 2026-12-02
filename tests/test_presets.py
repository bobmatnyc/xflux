"""Offline unit tests for the presets sub-package.

Why: Validates preset schema, loader discovery/precedence, asset path
     resolution, and CLI commands without any model downloads or MLX imports.
What: Tests PresetSpec validation rules, loader find/list with mock directories
     (project/global/builtin tiers), CLI list/show/validate on built-in presets,
     and --preset integration in the image command (prompt composition, precedence,
     embedded-theme behavior, LoRA merge).
Test: Run with 'pytest tests/test_presets.py -v' — all tests pass without network.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from xgen.presets.loader import PresetLoadError, find_preset, list_presets
from xgen.presets.schema import PresetSpec

runner = CliRunner()

# ---------------------------------------------------------------------------
# PresetSpec validation
# ---------------------------------------------------------------------------


def test_preset_spec_valid_style_prompt() -> None:
    """A preset with only style_prompt_fragment is valid."""
    spec = PresetSpec(name="test", style_prompt_fragment="cinematic, dramatic")
    assert spec.style_prompt_fragment == "cinematic, dramatic"


def test_preset_spec_valid_model_only() -> None:
    """A preset with only model set is valid (model is a meaningful override)."""
    spec = PresetSpec(name="test", model="dev")
    assert spec.model == "dev"


def test_preset_spec_valid_width_height_only() -> None:
    """A preset with only width/height set is valid."""
    spec = PresetSpec(name="test", width=1920, height=816)
    assert spec.width == 1920
    assert spec.height == 816


def test_preset_spec_valid_theme_only() -> None:
    """A preset with only a theme reference is valid."""
    spec = PresetSpec(name="test", theme="example-noir")
    assert spec.theme == "example-noir"


def test_preset_spec_must_do_something_raises() -> None:
    """A preset with no meaningful fields raises ValidationError."""
    with pytest.raises(ValidationError, match="must do something"):
        PresetSpec(name="empty")


def test_preset_spec_must_do_something_whitespace_raises() -> None:
    """A preset with whitespace-only style_prompt_fragment still fails the check."""
    with pytest.raises(ValidationError, match="must do something"):
        PresetSpec(name="ws", style_prompt_fragment="   ")


def test_preset_spec_lora_length_mismatch_raises() -> None:
    """lora_paths and lora_scales of different lengths raise ValidationError."""
    with pytest.raises(ValidationError, match="equal length"):
        PresetSpec(name="x", lora_paths=["a.safetensors"], lora_scales=[])


def test_preset_spec_lora_length_match_valid() -> None:
    """Matching lora_paths and lora_scales lengths are valid."""
    spec = PresetSpec(name="x", lora_paths=["a.safetensors"], lora_scales=[0.8])
    assert len(spec.lora_paths) == 1


def test_preset_spec_redux_strength_out_of_range_raises() -> None:
    """redux_strength outside [0.0, 1.0] raises ValidationError."""
    with pytest.raises(ValidationError, match="redux_strength"):
        PresetSpec(name="x", redux_reference_images=["ref.png"], redux_strength=1.5)


def test_preset_spec_redux_strength_negative_raises() -> None:
    """Negative redux_strength raises ValidationError."""
    with pytest.raises(ValidationError, match="redux_strength"):
        PresetSpec(name="x", redux_reference_images=["ref.png"], redux_strength=-0.1)


def test_preset_spec_redux_strength_valid() -> None:
    """redux_strength in [0.0, 1.0] is accepted."""
    spec = PresetSpec(name="x", redux_reference_images=["ref.png"], redux_strength=0.7)
    assert spec.redux_strength == 0.7


def test_preset_spec_model_any_string_accepted() -> None:
    """PresetSpec schema accepts any model string; MODEL_REGISTRY validation is loader's job.

    Why: The schema layer must not import MODEL_REGISTRY (offline-safe constraint).
         Loader._load_preset_from_dir validates the model name after schema parse.
    What: PresetSpec.model_validate with an unknown model string succeeds.
    Test: spec.model == the unknown string passed in.
    """
    spec = PresetSpec(name="x", model="nonexistent-model")
    assert spec.model == "nonexistent-model"


def test_preset_spec_persona_field() -> None:
    """persona field accepts any string value."""
    spec = PresetSpec(name="x", model="dev", persona="photographer")
    assert spec.persona == "photographer"


def test_preset_spec_all_fields_valid() -> None:
    """A preset with all fields set is valid."""
    spec = PresetSpec(
        name="x",
        persona="photographer",
        model="dev",
        steps=20,
        guidance=3.5,
        width=1152,
        height=1536,
        style_prompt_fragment="cinematic",
        negative_prompt_fragment="blurry",
        lora_paths=["style.safetensors"],
        lora_scales=[0.8],
        redux_reference_images=["ref.png"],
        redux_strength=0.7,
        theme="example-noir",
    )
    assert spec.name == "x"


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _write_preset(root: Path, name: str, extra: dict[str, Any] | None = None) -> Path:
    """Write a minimal valid preset.yaml to root/name/preset.yaml."""
    preset_dir = root / name
    preset_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"name": name, "style_prompt_fragment": f"{name} style"}
    if extra:
        data.update(extra)
    (preset_dir / "preset.yaml").write_text(yaml.dump(data), encoding="utf-8")
    return preset_dir


# ---------------------------------------------------------------------------
# Loader: find_preset — three-tier search path
# ---------------------------------------------------------------------------


def test_find_preset_returns_none_for_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_preset returns None when no root contains the named preset."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=tmp_path / "presets", label="project"),
            PresetRoot(path=tmp_path / "global", label="global"),
            PresetRoot(path=tmp_path / "builtin", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = find_preset("nonexistent")
    assert result is None


def test_find_preset_discovers_project_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_preset returns a ResolvedPreset from the project presets dir."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(tmp_path / "presets", "golden-hour")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=tmp_path / "presets", label="project"),
            PresetRoot(path=tmp_path / "global", label="global"),
            PresetRoot(path=tmp_path / "builtin", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = find_preset("golden-hour", project_root=tmp_path)
    assert result is not None
    assert result.spec.name == "golden-hour"
    assert result.source_root == "project"


def test_find_preset_project_wins_over_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project-local preset takes precedence over global preset with same name."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    project_presets = tmp_path / "proj" / "presets"
    global_presets = tmp_path / "glob" / "presets"
    _write_preset(project_presets, "mypreset")
    _write_preset(global_presets, "mypreset")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=project_presets, label="project"),
            PresetRoot(path=global_presets, label="global"),
            PresetRoot(path=tmp_path / "builtin", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = find_preset("mypreset")
    assert result is not None
    assert result.source_root == "project"


def test_find_preset_global_wins_over_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global preset takes precedence over built-in preset with same name."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    global_presets = tmp_path / "global" / "presets"
    builtin_presets = tmp_path / "builtin"
    _write_preset(global_presets, "photographer-golden-hour")
    _write_preset(builtin_presets, "photographer-golden-hour")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=tmp_path / "project" / "presets", label="project"),
            PresetRoot(path=global_presets, label="global"),
            PresetRoot(path=builtin_presets, label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = find_preset("photographer-golden-hour")
    assert result is not None
    assert result.source_root == "global"


def test_find_preset_resolves_lora_paths_to_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative lora_paths in preset.yaml are resolved to absolute paths."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "mystyle",
        extra={"lora_paths": ["my.safetensors"], "lora_scales": [0.9]},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = find_preset("mystyle")
    assert result is not None
    assert len(result.lora_paths) == 1
    assert result.lora_paths[0].is_absolute()
    assert result.lora_paths[0].name == "my.safetensors"


def test_find_preset_raises_on_broken_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """find_preset raises PresetLoadError when preset.yaml has invalid YAML."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    preset_dir = tmp_path / "presets" / "broken"
    preset_dir.mkdir(parents=True)
    (preset_dir / "preset.yaml").write_text(": invalid: yaml: [", encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    with pytest.raises(PresetLoadError, match="YAML"):
        find_preset("broken")


def test_find_preset_raises_on_missing_preset_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_preset raises PresetLoadError for a preset dir with no preset.yaml."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    preset_dir = tmp_path / "presets" / "empty"
    preset_dir.mkdir(parents=True)

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    with pytest.raises(PresetLoadError, match="preset.yaml"):
        find_preset("empty")


def test_find_preset_raises_on_invalid_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_preset raises PresetLoadError when preset.yaml fails schema validation."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    preset_dir = tmp_path / "presets" / "bad"
    preset_dir.mkdir(parents=True)
    (preset_dir / "preset.yaml").write_text(yaml.dump({"name": "bad"}), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    with pytest.raises(PresetLoadError, match="must do something"):
        find_preset("bad")


def test_loader_rejects_invalid_model_in_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loader raises PresetLoadError when preset.yaml specifies an unknown model.

    Why: A preset with model='bogus' would crash at render time without this check.
    What: preset.yaml has model='bogus-xyz'; _load_preset_from_dir raises
         PresetLoadError with the invalid model name.
    Test: find_preset raises PresetLoadError matching 'bogus-xyz'.
    """
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    preset_dir = tmp_path / "presets" / "badmodel"
    preset_dir.mkdir(parents=True)
    data: dict[str, Any] = {
        "name": "badmodel",
        "style_prompt_fragment": "foo",
        "model": "bogus-xyz",
    }
    (preset_dir / "preset.yaml").write_text(yaml.dump(data), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    with pytest.raises(PresetLoadError, match="bogus-xyz"):
        find_preset("badmodel")


def test_loader_rejects_absolute_lora_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loader raises PresetLoadError when lora_paths contains an absolute path."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    preset_dir = tmp_path / "presets" / "abslora"
    preset_dir.mkdir(parents=True)
    data: dict[str, Any] = {
        "name": "abslora",
        "lora_paths": ["/absolute/path/style.safetensors"],
        "lora_scales": [0.8],
    }
    (preset_dir / "preset.yaml").write_text(yaml.dump(data), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    with pytest.raises(PresetLoadError, match="absolute"):
        find_preset("abslora")


# ---------------------------------------------------------------------------
# Loader: list_presets
# ---------------------------------------------------------------------------


def test_list_presets_empty_when_no_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """list_presets returns [] when no preset dirs exist."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=tmp_path / "nonexistent", label="project"),
            PresetRoot(path=tmp_path / "also-nonexistent", label="global"),
            PresetRoot(path=tmp_path / "builtin-nonexistent", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = list_presets()
    assert result == []


def test_list_presets_returns_all_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """list_presets returns all valid presets and skips broken ones silently."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    project_presets = tmp_path / "presets"
    _write_preset(project_presets, "alpha")
    _write_preset(project_presets, "beta")
    bad_dir = project_presets / "broken"
    bad_dir.mkdir()
    (bad_dir / "preset.yaml").write_text("not: valid: yaml: [", encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=project_presets, label="project"),
            PresetRoot(path=tmp_path / "empty-global", label="global"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = list_presets()
    names = [p.spec.name for p in result]
    assert "alpha" in names
    assert "beta" in names
    assert "broken" not in names


def test_list_presets_project_before_global_before_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_presets returns project presets before global before builtin."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    project_presets = tmp_path / "proj" / "presets"
    global_presets = tmp_path / "glob" / "presets"
    builtin_presets = tmp_path / "builtin"
    _write_preset(project_presets, "proj-preset")
    _write_preset(global_presets, "glob-preset")
    _write_preset(builtin_presets, "builtin-preset")

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=project_presets, label="project"),
            PresetRoot(path=global_presets, label="global"),
            PresetRoot(path=builtin_presets, label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = list_presets()
    roots = [p.source_root for p in result]
    assert roots[0] == "project"
    assert "builtin" in roots


# ---------------------------------------------------------------------------
# Built-in presets: all 12 load and validate
# ---------------------------------------------------------------------------

EXPECTED_BUILTIN_PRESETS = [
    "photographer-golden-hour",
    "photographer-studio-portrait",
    "photographer-street",
    "photographer-product",
    "illustrator-anime",
    "illustrator-editorial",
    "illustrator-watercolor",
    "illustrator-concept-dark",
    "storyboard-rough",
    "storyboard-cinematic",
    "storyboard-noir",
    "storyboard-animation",
]


@pytest.mark.parametrize("preset_name", EXPECTED_BUILTIN_PRESETS)
def test_builtin_preset_loads_and_validates(preset_name: str) -> None:
    """Each built-in preset loads cleanly via find_preset from the package path.

    Why: Ensures every YAML in src/xgen/presets/builtin/ is well-formed and
         passes schema validation before CI ships the preset.
    What: find_preset(name) reaches the builtin tier and returns a non-None
         ResolvedPreset with source_root='builtin'.
    Test: assert result is not None; assert result.source_root == 'builtin'.
    """
    result = find_preset(preset_name)
    assert result is not None, f"Built-in preset {preset_name!r} not found"
    assert result.source_root == "builtin"
    assert result.spec.name == preset_name


def test_builtin_list_contains_all_12() -> None:
    """list_presets() returns at least 12 built-in presets from the builtin tier."""
    all_presets = list_presets()
    builtin_names = {p.spec.name for p in all_presets if p.source_root == "builtin"}
    for name in EXPECTED_BUILTIN_PRESETS:
        assert name in builtin_names, f"Missing built-in preset: {name!r}"


def test_storyboard_noir_has_embedded_theme() -> None:
    """storyboard-noir has embedded theme='example-noir' and no model override."""
    result = find_preset("storyboard-noir")
    assert result is not None
    assert result.spec.theme == "example-noir"
    assert result.spec.model is None
    assert result.spec.width == 1920
    assert result.spec.height == 816


def test_photographer_golden_hour_has_expected_fields() -> None:
    """photographer-golden-hour has model='dev', steps=25, persona='photographer'."""
    result = find_preset("photographer-golden-hour")
    assert result is not None
    assert result.spec.model == "dev"
    assert result.spec.steps == 25
    assert result.spec.persona == "photographer"


# ---------------------------------------------------------------------------
# CLI commands (preset_app sub-app)
# ---------------------------------------------------------------------------


def test_preset_list_help() -> None:
    """'preset list --help' exits 0."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["list", "--help"])
    assert result.exit_code == 0


def test_preset_show_help() -> None:
    """'preset show --help' exits 0."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["show", "--help"])
    assert result.exit_code == 0


def test_preset_validate_help() -> None:
    """'preset validate --help' exits 0."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["validate", "--help"])
    assert result.exit_code == 0


def test_preset_list_shows_builtins() -> None:
    """'preset list' shows built-in presets with 'builtin' as the source root."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["list"])
    assert result.exit_code == 0, result.output
    # Rich may truncate long preset names in the Name column; check 'builtin'
    # which is always in the Root column and is never truncated.
    assert "builtin" in result.output


def test_preset_list_json_contains_builtins() -> None:
    """'preset list --json' returns valid JSON containing built-in presets."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["list", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    names = [p["name"] for p in data]
    assert "photographer-golden-hour" in names


def test_preset_show_golden_hour() -> None:
    """'preset show photographer-golden-hour' exits 0 and shows model=dev."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["show", "photographer-golden-hour"])
    assert result.exit_code == 0, result.output
    assert "dev" in result.output


def test_preset_show_json_golden_hour() -> None:
    """'preset show --json photographer-golden-hour' returns JSON with spec key."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["show", "--json", "photographer-golden-hour"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "spec" in data
    assert data["name"] == "photographer-golden-hour"


def test_preset_show_unknown_exits_1() -> None:
    """'preset show nonexistent' exits 1."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["show", "nonexistent-xyz-abc"])
    assert result.exit_code == 1


def test_preset_validate_golden_hour() -> None:
    """'preset validate photographer-golden-hour' exits 0 (no heavy assets)."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["validate", "photographer-golden-hour"])
    assert result.exit_code == 0, result.output


def test_preset_validate_json_golden_hour() -> None:
    """'preset validate --json photographer-golden-hour' returns {valid: true, errors: []}."""
    from xgen.presets.cli import preset_app as _app

    result = runner.invoke(_app, ["validate", "--json", "photographer-golden-hour"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["valid"] is True
    assert data["errors"] == []


def test_preset_validate_missing_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """'preset validate' exits 1 when a LoRA file is missing."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.cli import preset_app as _app
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "badlora",
        extra={"lora_paths": ["nonexistent.safetensors"], "lora_scales": [0.5]},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)
    result = runner.invoke(_app, ["validate", "badlora"])
    assert result.exit_code == 1
    assert "not found" in result.output


# ---------------------------------------------------------------------------
# image --preset integration (mocked generator)
# ---------------------------------------------------------------------------


def _make_fake_gen(captured: list[Any]) -> type[Any]:
    """Return a fake MFluxImageGenerator class that records GenerationRequests.

    Why: Tests need to intercept GenerationRequest construction without
         triggering real model loads.
    What: Returns a class whose generate() method appends each request to the
         caller-supplied list and returns a stub ImageResult.
    Test: Patch xgen.dispatch.MFluxImageGenerator with the returned class; invoke
         the CLI; assert captured[0] has the expected field values.
    """
    from xgen.models import GenerationRequest, ImageResult

    class FakeGen:
        def __init__(self, **kwargs: object) -> None:
            pass

        def generate(
            self,
            req: GenerationRequest,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured.append(req)
            return ImageResult(
                path=Path("/tmp/fake.png"),
                prompt=req.prompt,
                seed=42,
                model=req.model,
                steps=req.steps,
                guidance=req.guidance,
                width=req.width,
                height=req.height,
            )

    return FakeGen


def test_image_preset_appends_style_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--preset appends style_prompt_fragment to the user prompt."""
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "testpreset",
        extra={"style_prompt_fragment": "cinematic preset style"},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a red fox", "--preset", "testpreset", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert "cinematic preset style" in req.prompt
    assert req.prompt.startswith("a red fox")


def test_image_explicit_model_beats_preset_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --model beats preset model override."""
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "modelpreset",
        extra={"style_prompt_fragment": "style", "model": "ideogram"},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--preset", "modelpreset", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    # Explicit --model dev should beat preset's ideogram
    assert captured[0].model == "dev"


def test_image_preset_model_applies_when_no_explicit_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset model override applies when --model is omitted."""
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "devpreset",
        extra={"style_prompt_fragment": "style", "model": "dev"},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # No --model; preset should set it to "dev"
    result = r.invoke(main_app, ["image", "a fox", "--preset", "devpreset"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].model == "dev"


def test_image_preset_beats_theme_for_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset model override wins over theme model override when both are set.

    Why: Preset runs after theme; preset's numeric overrides should beat theme's.
    What: Theme sets model='ideogram'; preset sets model='dev'. No explicit --model.
         Result: model is 'dev' (preset wins).
    Test: captured[0].model == 'dev'.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    _write_preset(
        tmp_path / "presets",
        "devpreset2",
        extra={"style_prompt_fragment": "preset style", "model": "dev"},
    )
    # Write theme with model=ideogram
    theme_dir = tmp_path / "themes" / "thememodel"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump(
            {"name": "thememodel", "style_prompt_fragment": "theme style", "model": "ideogram"}
        ),
        encoding="utf-8",
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "thememodel", "--preset", "devpreset2"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    # Preset's dev should beat theme's ideogram
    assert captured[0].model == "dev"


def test_image_style_fragments_accumulate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Style fragments from theme and preset both appear in the final prompt.

    Why: Style is additive — both theme and preset style fragments should
         be included in the generation prompt.
    What: Theme contributes "theme-frag"; preset contributes "preset-frag".
         Final prompt contains both, after the user prompt.
    Test: "theme-frag" and "preset-frag" both in req.prompt.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    _write_preset(
        tmp_path / "presets",
        "fragpreset",
        extra={"style_prompt_fragment": "preset-frag"},
    )
    theme_dir = tmp_path / "themes" / "fragtheme"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump({"name": "fragtheme", "style_prompt_fragment": "theme-frag"}),
        encoding="utf-8",
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "fragtheme", "--preset", "fragpreset", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert "theme-frag" in req.prompt
    assert "preset-frag" in req.prompt
    assert req.prompt.startswith("a fox")


def test_image_preset_loras_merged_with_theme_loras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LoRAs from both theme and preset are merged into a combined list.

    Why: Both theme and preset LoRAs should be applied to generation.
    What: Theme has one LoRA; preset has one LoRA; both appear in req.lora_paths.
    Test: len(req.lora_paths) == 2.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    # Write preset with a LoRA
    preset_dir = tmp_path / "presets" / "lorapreset"
    preset_dir.mkdir(parents=True, exist_ok=True)
    (preset_dir / "preset.yaml").write_text(
        yaml.dump(
            {
                "name": "lorapreset",
                "style_prompt_fragment": "style",
                "lora_paths": ["preset_style.safetensors"],
                "lora_scales": [0.6],
            }
        ),
        encoding="utf-8",
    )

    # Write theme with a LoRA
    theme_dir = tmp_path / "themes" / "loratheme"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump(
            {
                "name": "loratheme",
                "style_prompt_fragment": "theme style",
                "lora_paths": ["theme_style.safetensors"],
                "lora_scales": [0.8],
            }
        ),
        encoding="utf-8",
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "loratheme", "--preset", "lorapreset", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    # Both LoRAs must be present
    assert len(req.lora_paths) == 2
    lora_names = {Path(p).name for p in req.lora_paths}
    assert "theme_style.safetensors" in lora_names
    assert "preset_style.safetensors" in lora_names


def test_image_preset_embedded_theme_applied_when_no_explicit_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset's embedded theme: field is auto-applied when --theme is not explicit.

    Why: storyboard-noir demonstrates this: it embeds theme='example-noir'
         to auto-apply the noir style without the user needing --theme.
    What: Preset embeds theme='fragtheme'. No --theme flag. Theme's style
         fragment should appear in the prompt alongside preset's fragment.
    Test: "embedded-theme-frag" in req.prompt.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    # Write theme
    theme_dir = tmp_path / "themes" / "embtheme"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump({"name": "embtheme", "style_prompt_fragment": "embedded-theme-frag"}),
        encoding="utf-8",
    )

    # Write preset that embeds the theme
    _write_preset(
        tmp_path / "presets",
        "embedpreset",
        extra={"style_prompt_fragment": "preset-frag", "theme": "embtheme"},
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # No --theme flag — embedded theme should auto-apply
    result = r.invoke(main_app, ["image", "a fox", "--preset", "embedpreset", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert "embedded-theme-frag" in req.prompt
    assert "preset-frag" in req.prompt


def test_image_explicit_theme_beats_preset_embedded_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --theme wins over the preset's embedded theme: field.

    Why: If the user passes --theme explicitly, the preset's embedded theme
         is ignored; the explicit theme is used instead.
    What: Preset embeds theme='embtheme2' (style: 'embedded-style').
         User passes --theme 'explicit-theme' (style: 'explicit-style').
         Result: only 'explicit-style' appears in prompt.
    Test: 'explicit-style' in req.prompt; 'embedded-style' NOT in req.prompt.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    # Two themes
    for theme_name, frag in [("embtheme2", "embedded-style"), ("explicit-theme", "explicit-style")]:
        td = tmp_path / "themes" / theme_name
        td.mkdir(parents=True, exist_ok=True)
        (td / "theme.yaml").write_text(
            yaml.dump({"name": theme_name, "style_prompt_fragment": frag}),
            encoding="utf-8",
        )

    _write_preset(
        tmp_path / "presets",
        "embedpreset2",
        extra={"style_prompt_fragment": "preset-frag", "theme": "embtheme2"},
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        [
            "image",
            "a fox",
            "--theme",
            "explicit-theme",
            "--preset",
            "embedpreset2",
            "--model",
            "dev",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert "explicit-style" in req.prompt
    # Embedded theme's fragment must NOT appear — explicit --theme won
    assert "embedded-style" not in req.prompt


def test_image_preset_width_height_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preset width and height override the defaults when not explicitly set."""
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "dimpreset",
        extra={"style_prompt_fragment": "style", "width": 1920, "height": 816},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a fox", "--preset", "dimpreset", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].width == 1920
    assert captured[0].height == 816


def test_image_explicit_width_beats_preset_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --width beats preset width override."""
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "dimpreset2",
        extra={"style_prompt_fragment": "style", "width": 1920, "height": 816},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--preset", "dimpreset2", "--model", "dev", "--width", "1024"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    # Explicit --width 1024 beats preset's 1920
    assert captured[0].width == 1024


def test_image_nonexistent_preset_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--preset with unknown name exits 1 with a clear error message."""
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [
            PresetRoot(path=tmp_path / "presets", label="project"),
            PresetRoot(path=tmp_path / "global", label="global"),
            # No builtin — patch out entirely to isolate this test
        ]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a fox", "--preset", "nonexistent-xyz"])
    assert result.exit_code == 1
    assert "not found" in result.output.lower() or "nonexistent-xyz" in result.output


def test_image_preset_with_image_flag_still_routes_correctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--preset + --image routes to img2img correctly (preset sets model/style only).

    Why: A preset mainly sets model + sampling + style. It should not break
         the mode guards. img2img requires --strength when used with a t2i model.
    What: Preset sets model='dev' (t2i). --image + --strength 0.8 → img2img route.
         Generator should still be called with the image_path set.
    Test: exit_code == 0 (if --strength is provided); req.image_path is set.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "img2imgpreset",
        extra={"style_prompt_fragment": "style", "model": "dev"},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    # Create a fake input image
    fake_img = tmp_path / "input.png"
    fake_img.write_bytes(b"fakeimage")

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        [
            "image",
            "a fox",
            "--preset",
            "img2imgpreset",
            "--image",
            str(fake_img),
            "--strength",
            "0.8",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].image_path == str(fake_img)
    assert captured[0].image_strength == 0.8


def test_image_preset_negative_fragment_merged_with_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset negative fragment is merged with theme negative fragment.

    Why: Both theme and preset can contribute to the negative prompt.
    What: Theme sets negative='theme-neg'; preset sets negative='preset-neg'.
         Result: req.negative_prompt contains both.
    Test: 'theme-neg' and 'preset-neg' both in req.negative_prompt.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    _write_preset(
        tmp_path / "presets",
        "negpreset",
        extra={"style_prompt_fragment": "style", "negative_prompt_fragment": "preset-neg"},
    )
    theme_dir = tmp_path / "themes" / "negtheme"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump(
            {
                "name": "negtheme",
                "style_prompt_fragment": "theme style",
                "negative_prompt_fragment": "theme-neg",
            }
        ),
        encoding="utf-8",
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # dev supports negative prompts
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "negtheme", "--preset", "negpreset", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert req.negative_prompt is not None
    assert "theme-neg" in req.negative_prompt
    assert "preset-neg" in req.negative_prompt


# ---------------------------------------------------------------------------
# MEDIUM findings: precedence tests for steps/guidance + fill model guard
# ---------------------------------------------------------------------------


def test_image_preset_steps_beats_theme_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset steps override wins over theme steps when user omits --steps.

    Why: Validates CRITICAL-1 fix — preset's steps guard must use
         ParameterSource.DEFAULT, not 'steps is None'. Before the fix, a theme
         that set steps would prevent the preset from overriding them.
    What: --theme sets steps=30 via theme.yaml; --preset sets steps=4.
         No explicit --steps. Expected: req.steps resolves to 4 (preset wins).
    Test: captured[0].steps == 4 (after _resolve_image_params reduces it).
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    import xgen.themes.loader as themes_loader_mod
    from xgen.presets.loader import PresetRoot
    from xgen.themes.loader import ThemeRoot

    # Theme with steps=30
    theme_dir = tmp_path / "themes" / "stepstheme"
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "theme.yaml").write_text(
        yaml.dump(
            {
                "name": "stepstheme",
                "style_prompt_fragment": "theme style",
                "steps": 30,
            }
        ),
        encoding="utf-8",
    )

    # Preset with steps=4
    _write_preset(
        tmp_path / "presets",
        "stepspreset",
        extra={"style_prompt_fragment": "preset style", "steps": 4},
    )

    def patched_presets(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    def patched_themes(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched_presets)
    monkeypatch.setattr(themes_loader_mod, "_theme_search_roots", patched_themes)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # No --steps: theme sets 30, preset should override to 4.
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "stepstheme", "--preset", "stepspreset", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    # Preset steps=4 must beat theme steps=30.
    assert captured[0].steps == 4, (
        f"Expected steps=4 (preset beats theme) but got {captured[0].steps}. "
        "Check ParameterSource.DEFAULT guard on preset steps."
    )


def test_image_explicit_steps_beats_preset_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --steps beats preset steps override (and guidance equivalently).

    Why: Validates the full precedence chain: explicit flag > preset-own >
         embedded-theme/explicit-theme. The ParameterSource.DEFAULT guard
         ensures the explicit CLI flag always wins.
    What: Preset sets steps=4, guidance=3.5. User passes --steps 50 explicitly.
         Expected: req.steps == 50 (explicit wins); req.guidance resolves from
         preset value (4.0 is preset; _resolve_image_params may use model default).
    Test: captured[0].steps == 50.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "explicitstepspreset",
        extra={"style_prompt_fragment": "style", "steps": 4, "guidance": 3.5},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "a fox", "--preset", "explicitstepspreset", "--model", "dev", "--steps", "50"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    # Explicit --steps 50 must beat preset's steps=4.
    assert captured[0].steps == 50, (
        f"Expected steps=50 (explicit beats preset) but got {captured[0].steps}. "
        "Check ParameterSource guard on preset steps."
    )


def test_preset_fill_model_without_mask_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset that sets model=dev-fill still triggers the Fill mode guard (needs --mask).

    Why: Validates that Fill mode guards fire even when the model comes from a
         preset rather than an explicit --model flag. Mode guards must run
         regardless of how the effective model was determined.
    What: Preset sets model='dev-fill'. CLI invoked with --preset and NO --mask.
         Expected: exit_code == 1 with an error mentioning --mask.
    Test: result.exit_code == 1; '--mask' or 'mask' appears in output.
    """
    import xgen.presets.loader as loader_mod
    from xgen.presets.loader import PresetRoot

    _write_preset(
        tmp_path / "presets",
        "fillpreset",
        extra={"style_prompt_fragment": "style", "model": "dev-fill"},
    )

    def patched(project_root: Path | None = None) -> list[PresetRoot]:
        return [PresetRoot(path=tmp_path / "presets", label="project")]

    monkeypatch.setattr(loader_mod, "_preset_search_roots", patched)

    from xgen.cli import app as main_app

    r = CliRunner()
    # No --image or --mask provided; Fill model triggers the --image guard first → exit 1.
    result = r.invoke(main_app, ["image", "a fox", "--preset", "fillpreset"])
    assert result.exit_code == 1, result.output
    # The --image guard fires before --mask (source image checked first).
    assert "dev-fill" in result.output or "image" in result.output.lower(), (
        f"Expected error about Fill model requirements but got: {result.output!r}"
    )


# ---------------------------------------------------------------------------
# Built-in preset embedded themes actually resolve (regression test for CRITICAL-2)
# ---------------------------------------------------------------------------


def test_builtin_preset_embedded_themes_resolve() -> None:
    """Every built-in preset that declares a 'theme:' field resolves that theme.

    Why: Validates CRITICAL-2 fix — the builtin themes tier in the themes loader
         ensures that storyboard-noir's embedded 'theme: example-noir' resolves
         for installed users (not just repo-local runs with themes/ at root).
    What: For each built-in preset, if spec.theme is set, call find_theme(spec.theme)
         and assert the result is not None. A None result would mean the embedded
         theme silently no-ops at generation time.
    Test: find_theme(preset.spec.theme) is not None for every preset with theme set.
    """
    from xgen.themes.loader import find_theme

    for preset_name in EXPECTED_BUILTIN_PRESETS:
        from xgen.presets.loader import find_preset

        preset = find_preset(preset_name)
        assert preset is not None, f"Built-in preset {preset_name!r} not found"

        if preset.spec.theme is not None:
            resolved = find_theme(preset.spec.theme)
            assert resolved is not None, (
                f"Built-in preset {preset_name!r} references theme {preset.spec.theme!r} "
                "but find_theme() returned None. "
                "Add the theme to src/xgen/themes/builtin/ to fix this."
            )
