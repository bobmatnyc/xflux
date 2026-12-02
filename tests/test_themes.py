"""Offline unit tests for the themes sub-package.

Why: Validates theme schema, loader discovery/precedence, asset path
     resolution, and CLI commands without any model downloads or MLX imports.
What: Tests ThemeSpec validation rules, loader find/list with mock directories,
     CLI list/show/validate on the example-noir fixture, and --theme integration
     in the image command (prompt composition, precedence, Redux routing).
Test: Run with 'pytest tests/test_themes.py -v' — all tests pass without network.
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

from xgen.themes.loader import ThemeLoadError, find_theme, list_themes
from xgen.themes.schema import ThemeSpec

runner = CliRunner()

# ---------------------------------------------------------------------------
# ThemeSpec validation
# ---------------------------------------------------------------------------


def test_theme_spec_valid_style_prompt() -> None:
    """A theme with only style_prompt_fragment is valid."""
    spec = ThemeSpec(name="noir", style_prompt_fragment="black and white, dramatic")
    assert spec.style_prompt_fragment == "black and white, dramatic"


def test_theme_spec_must_do_something_raises() -> None:
    """A theme with no style, no LoRAs, no Redux refs raises ValidationError."""
    with pytest.raises(ValidationError, match="must do something"):
        ThemeSpec(name="empty")


def test_theme_spec_must_do_something_whitespace_only_raises() -> None:
    """A theme with whitespace-only style_prompt_fragment still fails the check."""
    with pytest.raises(ValidationError, match="must do something"):
        ThemeSpec(name="ws", style_prompt_fragment="   ")


def test_theme_spec_lora_length_mismatch_raises() -> None:
    """lora_paths and lora_scales of different lengths raise ValidationError."""
    with pytest.raises(ValidationError, match="equal length"):
        ThemeSpec(name="x", lora_paths=["a.safetensors"], lora_scales=[])


def test_theme_spec_lora_length_match_valid() -> None:
    """Matching lora_paths and lora_scales lengths are valid."""
    spec = ThemeSpec(name="x", lora_paths=["a.safetensors"], lora_scales=[0.8])
    assert len(spec.lora_paths) == 1


def test_theme_spec_redux_strength_out_of_range_raises() -> None:
    """redux_strength outside [0.0, 1.0] raises ValidationError."""
    with pytest.raises(ValidationError, match="redux_strength"):
        ThemeSpec(
            name="x",
            redux_reference_images=["ref.png"],
            redux_strength=1.5,
        )


def test_theme_spec_redux_strength_negative_raises() -> None:
    """Negative redux_strength raises ValidationError."""
    with pytest.raises(ValidationError, match="redux_strength"):
        ThemeSpec(
            name="x",
            redux_reference_images=["ref.png"],
            redux_strength=-0.1,
        )


def test_theme_spec_redux_strength_valid() -> None:
    """redux_strength in [0.0, 1.0] is accepted."""
    spec = ThemeSpec(name="x", redux_reference_images=["ref.png"], redux_strength=0.7)
    assert spec.redux_strength == 0.7


def test_theme_spec_model_any_string_accepted() -> None:
    """ThemeSpec schema accepts any model string; validation against MODEL_REGISTRY is a loader concern.

    Why: The schema layer should not import MODEL_REGISTRY (MLX-import-free constraint).
         Loader._load_theme_from_dir validates the model name after schema parse.
    What: ThemeSpec.model_validate with an unknown model string succeeds.
    Test: spec.model == the unknown string passed in.
    """
    spec = ThemeSpec(name="x", style_prompt_fragment="foo", model="nonexistent-model")
    assert spec.model == "nonexistent-model"


def test_theme_spec_only_redux_refs_valid() -> None:
    """A theme with only redux_reference_images (no style prompt) is valid."""
    spec = ThemeSpec(name="x", redux_reference_images=["ref.png"])
    assert spec.redux_reference_images == ["ref.png"]


def test_theme_spec_only_loras_valid() -> None:
    """A theme with only lora_paths (and matching scales) is valid."""
    spec = ThemeSpec(name="x", lora_paths=["style.safetensors"], lora_scales=[0.9])
    assert spec.lora_paths == ["style.safetensors"]


def test_theme_spec_all_three_fields_valid() -> None:
    """A theme with all three style fields set is valid."""
    spec = ThemeSpec(
        name="x",
        style_prompt_fragment="noir",
        lora_paths=["a.safetensors"],
        lora_scales=[0.5],
        redux_reference_images=["ref.png"],
        redux_strength=0.8,
    )
    assert spec.name == "x"


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _write_theme(root: Path, name: str, extra: dict[str, Any] | None = None) -> Path:
    """Write a minimal valid theme.yaml to root/name/theme.yaml."""
    theme_dir = root / name
    theme_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"name": name, "style_prompt_fragment": f"{name} style"}
    if extra:
        data.update(extra)
    (theme_dir / "theme.yaml").write_text(yaml.dump(data), encoding="utf-8")
    return theme_dir


# ---------------------------------------------------------------------------
# Loader: find_theme
# ---------------------------------------------------------------------------


def test_find_theme_returns_none_for_missing(tmp_path: Path) -> None:
    """find_theme returns None when no root contains the named theme."""
    result = find_theme("nonexistent", project_root=tmp_path)
    assert result is None


def test_find_theme_discovers_project_theme(tmp_path: Path) -> None:
    """find_theme returns a ResolvedTheme from the project themes dir."""
    _write_theme(tmp_path / "themes", "noir")
    result = find_theme("noir", project_root=tmp_path)
    assert result is not None
    assert result.spec.name == "noir"
    assert result.source_root == "project"


def test_find_theme_project_wins_over_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project-local theme takes precedence over global theme with same name."""
    project_themes = tmp_path / "proj" / "themes"
    global_themes = tmp_path / "glob" / "themes"
    _write_theme(project_themes, "noir")
    _write_theme(global_themes, "noir")

    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [
            ThemeRoot(path=project_themes, label="project"),
            ThemeRoot(path=global_themes, label="global"),
        ]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = find_theme("noir", project_root=tmp_path / "proj")
    assert result is not None
    assert result.source_root == "project"


def test_find_theme_resolves_lora_paths_to_absolute(tmp_path: Path) -> None:
    """Relative lora_paths in theme.yaml are resolved to absolute paths."""
    _write_theme(
        tmp_path / "themes",
        "mystyle",
        extra={"lora_paths": ["my.safetensors"], "lora_scales": [0.9]},
    )
    result = find_theme("mystyle", project_root=tmp_path)
    assert result is not None
    assert len(result.lora_paths) == 1
    assert result.lora_paths[0].is_absolute()
    assert result.lora_paths[0].name == "my.safetensors"


def test_find_theme_raises_on_broken_yaml(tmp_path: Path) -> None:
    """find_theme raises ThemeLoadError when theme.yaml has invalid YAML."""
    theme_dir = tmp_path / "themes" / "broken"
    theme_dir.mkdir(parents=True)
    (theme_dir / "theme.yaml").write_text(": invalid: yaml: [", encoding="utf-8")
    with pytest.raises(ThemeLoadError, match="YAML"):
        find_theme("broken", project_root=tmp_path)


def test_find_theme_raises_on_missing_theme_yaml(tmp_path: Path) -> None:
    """find_theme raises ThemeLoadError for a theme dir with no theme.yaml."""
    theme_dir = tmp_path / "themes" / "empty"
    theme_dir.mkdir(parents=True)
    with pytest.raises(ThemeLoadError, match="theme.yaml"):
        find_theme("empty", project_root=tmp_path)


def test_find_theme_raises_on_invalid_schema(tmp_path: Path) -> None:
    """find_theme raises ThemeLoadError when theme.yaml fails schema validation."""
    theme_dir = tmp_path / "themes" / "bad"
    theme_dir.mkdir(parents=True)
    # name present but no style fields → must do something
    (theme_dir / "theme.yaml").write_text(yaml.dump({"name": "bad"}), encoding="utf-8")
    with pytest.raises(ThemeLoadError, match="must do something"):
        find_theme("bad", project_root=tmp_path)


# ---------------------------------------------------------------------------
# Loader: list_themes
# ---------------------------------------------------------------------------


def test_list_themes_empty_when_no_user_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_themes returns [] when no project/global/builtin theme dirs exist.

    Why: The builtin tier now always contributes package-shipped themes (e.g.
         example-noir), so a pure project_root=tmp_path call is no longer empty.
         This test patches _theme_search_roots to truly simulate "no themes at all",
         verifying that the loader handles fully-absent roots gracefully.
    What: Patches search roots to point at non-existent directories; asserts
         list_themes returns an empty list (no crashes, no phantom results).
    Test: monkeypatch _theme_search_roots to return only non-existent paths;
         assert list_themes() == [].
    """
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [
            ThemeRoot(path=tmp_path / "no-project-themes", label="project"),
            ThemeRoot(path=tmp_path / "no-global-themes", label="global"),
            ThemeRoot(path=tmp_path / "no-builtin-themes", label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = list_themes()
    assert result == []


def test_list_themes_returns_all_valid(tmp_path: Path) -> None:
    """list_themes returns all valid themes and skips broken ones silently."""
    _write_theme(tmp_path / "themes", "noir")
    _write_theme(tmp_path / "themes", "pastel")
    bad_dir = tmp_path / "themes" / "broken"
    bad_dir.mkdir()
    (bad_dir / "theme.yaml").write_text("not: valid: yaml: [", encoding="utf-8")
    result = list_themes(project_root=tmp_path)
    names = [t.spec.name for t in result]
    assert "noir" in names
    assert "pastel" in names
    assert "broken" not in names


def test_list_themes_project_before_global(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """list_themes returns project themes before global themes."""
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    project_themes = tmp_path / "proj" / "themes"
    global_themes = tmp_path / "glob" / "themes"
    _write_theme(project_themes, "alpha")
    _write_theme(global_themes, "zeta")

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [
            ThemeRoot(path=project_themes, label="project"),
            ThemeRoot(path=global_themes, label="global"),
        ]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = list_themes()
    assert result[0].source_root == "project"
    assert result[-1].source_root == "global"


def test_builtin_example_noir_resolves_without_project_themes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_theme('example-noir') returns source_root='builtin' when no local themes exist.

    Why: Validates the CRITICAL-2 fix — the builtin themes tier in the loader
         ensures that storyboard-noir's embedded theme: example-noir resolves for
         installed users who have no project-local themes/ directory.
    What: Patches _theme_search_roots to exclude project/global tiers (both
         non-existent tmp dirs); asserts find_theme returns from the builtin tier.
    Test: find_theme('example-noir').source_root == 'builtin'.
    """
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        # Omit project and global tiers; only expose the real builtin dir.
        from pathlib import Path as P

        builtin_path = P(__file__).parent.parent / "src" / "xgen" / "themes" / "builtin"
        return [
            ThemeRoot(path=tmp_path / "no-project", label="project"),
            ThemeRoot(path=tmp_path / "no-global", label="global"),
            ThemeRoot(path=builtin_path, label="builtin"),
        ]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = find_theme("example-noir")
    assert result is not None, "example-noir not found in builtin tier"
    assert result.source_root == "builtin", (
        f"Expected source_root='builtin' but got {result.source_root!r}"
    )


# ---------------------------------------------------------------------------
# CLI commands (theme_app sub-app)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent
EXAMPLE_THEME_NAME = "example-noir"


def test_theme_list_help() -> None:
    """'theme list --help' exits 0."""
    from xgen.themes.cli import theme_app as _app

    result = runner.invoke(_app, ["list", "--help"])
    assert result.exit_code == 0


def test_theme_show_help() -> None:
    """'theme show --help' exits 0."""
    from xgen.themes.cli import theme_app as _app

    result = runner.invoke(_app, ["show", "--help"])
    assert result.exit_code == 0


def test_theme_validate_help() -> None:
    """'theme validate --help' exits 0."""
    from xgen.themes.cli import theme_app as _app

    result = runner.invoke(_app, ["validate", "--help"])
    assert result.exit_code == 0


def test_theme_list_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme list' discovers example-noir from the repo themes/ dir."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["list"])
    assert result.exit_code == 0, result.output
    assert EXAMPLE_THEME_NAME in result.output


def test_theme_list_json_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme list --json' returns valid JSON containing example-noir."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["list", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    names = [t["name"] for t in data]
    assert EXAMPLE_THEME_NAME in names


def test_theme_show_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme show example-noir' exits 0 and shows the style prompt."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["show", EXAMPLE_THEME_NAME])
    assert result.exit_code == 0, result.output
    assert "noir" in result.output.lower()


def test_theme_show_json_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme show --json example-noir' returns valid JSON with spec key."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["show", "--json", EXAMPLE_THEME_NAME])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "spec" in data
    assert data["name"] == EXAMPLE_THEME_NAME


def test_theme_show_unknown_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme show nonexistent' exits 1."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["show", "nonexistent-xyz-abc"])
    assert result.exit_code == 1


def test_theme_validate_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme validate example-noir' exits 0 (asset-light theme)."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["validate", EXAMPLE_THEME_NAME])
    assert result.exit_code == 0, result.output


def test_theme_validate_json_example_noir(monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme validate --json example-noir' returns {"valid": true, "errors": []}."""
    from xgen.themes.cli import theme_app as _app

    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(_app, ["validate", "--json", EXAMPLE_THEME_NAME])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["valid"] is True
    assert data["errors"] == []


def test_theme_validate_missing_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """'theme validate' exits 1 when a LoRA file is missing."""
    import xgen.themes.loader as loader_mod
    from xgen.themes.cli import theme_app as _app
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "badlora",
        extra={"lora_paths": ["nonexistent.safetensors"], "lora_scales": [0.5]},
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = runner.invoke(_app, ["validate", "badlora"])
    assert result.exit_code == 1
    assert "not found" in result.output


# ---------------------------------------------------------------------------
# image --theme integration (mocked generator)
# ---------------------------------------------------------------------------


def _make_fake_gen(
    captured: list[Any],
) -> type[Any]:
    """Return a fake MFluxImageGenerator class that records GenerationRequests.

    Why: Tests need to intercept GenerationRequest construction without
         triggering real model loads. The returned class appends each request
         to the caller-supplied list for assertion.
    What: Returns a class (not an instance) whose generate() method appends
         the incoming GenerationRequest to captured and returns a stub ImageResult.
    Test: Patch xgen.cli.MFluxImageGenerator with the returned class; invoke the
         CLI; assert captured[0] has the expected field values.

    NOTE: Always patch xgen.dispatch.MFluxImageGenerator (not xgen.generators.image
    or xgen.cli) because dispatch.py is where the generator is instantiated after
    Phase C refactoring. Patching xgen.cli has no effect on the dispatch module's
    local reference.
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


def test_image_theme_appends_style_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--theme appends style_prompt_fragment to the user prompt."""
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes", "testfrag", extra={"style_prompt_fragment": "dramatic noir style"}
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    # Patch on xgen.cli where the name is actually resolved at call time.
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a red fox", "--theme", "testfrag", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    req = captured[0]
    assert "dramatic noir style" in req.prompt
    assert req.prompt.startswith("a red fox")


def test_image_explicit_steps_beats_theme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit --steps beats theme steps override."""
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "steptheme",
        extra={"style_prompt_fragment": "foo style", "steps": 99},
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        ["image", "prompt here", "--theme", "steptheme", "--steps", "5", "--model", "dev"],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].steps == 5  # explicit 5, not theme's 99


def test_image_theme_redux_routes_to_redux_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--theme with redux_reference_images routes to ReduxImageGenerator."""
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    # Create a fake reference image so the file exists on disk
    ref_img = tmp_path / "themes" / "reduxtheme" / "ref.png"
    ref_img.parent.mkdir(parents=True, exist_ok=True)
    ref_img.write_bytes(b"fakeimage")
    data: dict[str, Any] = {
        "name": "reduxtheme",
        "redux_reference_images": ["ref.png"],
        "redux_strength": 0.8,
    }
    (ref_img.parent / "theme.yaml").write_text(yaml.dump(data), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    from xgen.models import GenerationRequest, ImageResult

    captured_redux: list[Any] = []

    class FakeReduxGen:
        def __init__(self, **kwargs: object) -> None:
            pass

        def generate(self, req: GenerationRequest) -> ImageResult:
            captured_redux.append(req)
            return ImageResult(
                path=Path("/tmp/fake_redux.png"),
                prompt=req.prompt,
                seed=0,
                model=req.model,
                steps=req.steps,
                guidance=req.guidance,
                width=req.width,
                height=req.height,
            )

    # Patch on xgen.cli so the name is resolved at call time.
    monkeypatch.setattr(dispatch_mod, "ReduxImageGenerator", FakeReduxGen)

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a fox", "--theme", "reduxtheme", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured_redux, "ReduxImageGenerator was never called"
    req = captured_redux[0]
    assert req.style_ref_images is not None
    assert len(req.style_ref_images) == 1
    assert req.redux_strength == 0.8


def test_image_explicit_style_ref_wins_over_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --style-ref wins: theme Redux refs are ignored."""
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    # Theme with redux refs
    ref_img = tmp_path / "themes" / "rxtheme" / "theme_ref.png"
    ref_img.parent.mkdir(parents=True)
    ref_img.write_bytes(b"x")
    data2: dict[str, Any] = {
        "name": "rxtheme",
        "redux_reference_images": ["theme_ref.png"],
    }
    (ref_img.parent / "theme.yaml").write_text(yaml.dump(data2), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    from xgen.models import GenerationRequest, ImageResult

    captured_explicit: list[Any] = []

    class FakeRedux2:
        def __init__(self, **kwargs: object) -> None:
            pass

        def generate(self, req: GenerationRequest) -> ImageResult:
            captured_explicit.append(req)
            return ImageResult(
                path=Path("/tmp/x.png"),
                prompt=req.prompt,
                seed=0,
                model=req.model,
                steps=req.steps,
                guidance=req.guidance,
                width=req.width,
                height=req.height,
            )

    monkeypatch.setattr(dispatch_mod, "ReduxImageGenerator", FakeRedux2)

    explicit_ref = tmp_path / "explicit_ref.png"
    explicit_ref.write_bytes(b"x")

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(
        main_app,
        [
            "image",
            "a fox",
            "--theme",
            "rxtheme",
            "--style-ref",
            str(explicit_ref),
            "--model",
            "dev",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured_explicit, "ReduxImageGenerator was never called"
    req = captured_explicit[0]
    # Explicit ref used, not the theme ref
    assert req.style_ref_images == [str(explicit_ref)]


# ---------------------------------------------------------------------------
# HIGH-1: model override — ctx.get_parameter_source detects explicit --model
# ---------------------------------------------------------------------------


def test_image_explicit_model_beats_theme_model_even_when_equal_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --model beats theme model override even when the value equals the default.

    Why: The old string-comparison guard (model == _config.default_model) cannot
         distinguish 'user omitted --model' from 'user passed --model <default-value>'.
         HIGH-1 fix uses ctx.get_parameter_source to detect the explicit CLI flag.
    What: Theme overrides model to 'ideogram'; user explicitly passes
         --model zimage-turbo (the default). Result: zimage-turbo is used, NOT ideogram.
    Test: Captured request.model == "zimage-turbo", not "ideogram".
    """
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "withmodel",
        extra={"style_prompt_fragment": "cinematic", "model": "ideogram"},
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # zimage-turbo is also the CLI default — but explicitly passed here.
    result = r.invoke(
        main_app, ["image", "a fox", "--theme", "withmodel", "--model", "zimage-turbo"]
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].model == "zimage-turbo"  # NOT overridden to ideogram


def test_image_omitted_model_lets_theme_override_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When --model is omitted entirely, theme model override IS applied.

    Why: Confirms the positive case: if the user doesn't pass --model, the theme's
         model field should take effect.
    What: Theme sets model='dev'. User omits --model. Result: model is 'dev'.
    Test: Captured request.model == "dev".
    """
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "withmodel2",
        extra={"style_prompt_fragment": "cinematic", "model": "dev"},
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # No --model passed — theme override should apply.
    result = r.invoke(main_app, ["image", "a fox", "--theme", "withmodel2"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].model == "dev"


# ---------------------------------------------------------------------------
# HIGH-2: negative_prompt_fragment applied / skipped by model support
# ---------------------------------------------------------------------------


def test_image_theme_negative_fragment_applied_for_supporting_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Theme negative_prompt_fragment is passed to GenerationRequest for models that support it.

    Why: negative_prompt_fragment was defined in ThemeSpec but never read — HIGH-2 fix.
    What: Theme sets negative_prompt_fragment='blurry, low quality'; model='dev'
         supports negative prompts. Result: req.negative_prompt == fragment.
    Test: Captured request.negative_prompt matches the theme fragment.
    """
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "negtest",
        extra={
            "style_prompt_fragment": "cinematic",
            "negative_prompt_fragment": "blurry, low quality",
        },
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # Disable the image system-prompt negative for this run so the exact-match
    # assertion isolates the theme fragment (the system negative has its own
    # dedicated tests in test_request_builder.py).
    result = r.invoke(
        main_app,
        ["image", "a fox", "--theme", "negtest", "--model", "dev", "--system-negative-prompt", ""],
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].negative_prompt == "blurry, low quality"


def test_image_theme_negative_fragment_skipped_for_non_supporting_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Theme negative_prompt_fragment is silently skipped for models that don't support negatives.

    Why: flux2-klein-4b has supports_negative_prompt=False; passing a negative
         kwarg to its generator raises a TypeError deep in mflux.
    What: Theme sets negative_prompt_fragment='blurry'; model='flux2-klein-4b'.
         Result: req.negative_prompt is None (fragment not applied).
    Test: Captured request.negative_prompt is None; exit_code == 0 (no error).
    """
    import xgen.dispatch as dispatch_mod
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    _write_theme(
        tmp_path / "themes",
        "negskip",
        extra={
            "style_prompt_fragment": "cinematic",
            "negative_prompt_fragment": "blurry, low quality",
        },
    )

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    # flux2-klein-4b has supports_negative_prompt=False
    result = r.invoke(
        main_app, ["image", "a fox", "--theme", "negskip", "--model", "flux2-klein-4b"]
    )
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called"
    assert captured[0].negative_prompt is None


# ---------------------------------------------------------------------------
# HIGH-3: model validated against MODEL_REGISTRY at load time
# ---------------------------------------------------------------------------


def test_loader_rejects_invalid_model_in_theme(tmp_path: Path) -> None:
    """Loader raises ThemeLoadError when theme.yaml specifies an unknown model.

    Why: A theme with model='bogus' would crash at render time without this check.
    What: theme.yaml has model='bogus-xyz'; _load_theme_from_dir raises ThemeLoadError
         with a message containing the invalid model name.
    Test: find_theme raises ThemeLoadError matching 'bogus-xyz'.
    """
    theme_dir = tmp_path / "themes" / "badmodel"
    theme_dir.mkdir(parents=True)
    data: dict[str, Any] = {
        "name": "badmodel",
        "style_prompt_fragment": "foo",
        "model": "bogus-xyz",
    }
    (theme_dir / "theme.yaml").write_text(yaml.dump(data), encoding="utf-8")
    with pytest.raises(ThemeLoadError, match="bogus-xyz"):
        find_theme("badmodel", project_root=tmp_path)


def test_theme_validate_bad_model_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'theme validate' exits 1 when the theme specifies an unknown model.

    Why: Users should get a clear error from 'theme validate', not a crash at render time.
    What: Invokes 'theme validate badmodel2'; expects exit_code==1 and the invalid
         model name to appear in the error output.
    Test: exit_code == 1; output mentions 'not-a-real-model'.
    """
    import xgen.themes.loader as loader_mod
    from xgen.themes.cli import theme_app as _app
    from xgen.themes.loader import ThemeRoot

    theme_dir = tmp_path / "themes" / "badmodel2"
    theme_dir.mkdir(parents=True)
    data2: dict[str, Any] = {
        "name": "badmodel2",
        "style_prompt_fragment": "foo",
        "model": "not-a-real-model",
    }
    (theme_dir / "theme.yaml").write_text(yaml.dump(data2), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)
    result = runner.invoke(_app, ["validate", "badmodel2"])
    assert result.exit_code == 1
    assert "not-a-real-model" in result.output


# ---------------------------------------------------------------------------
# MEDIUM-4: absolute asset paths rejected at load time
# ---------------------------------------------------------------------------


def test_loader_rejects_absolute_lora_path(tmp_path: Path) -> None:
    """Loader raises ThemeLoadError when lora_paths contains an absolute path.

    Why: Path(theme_dir) / "/abs/path" silently discards theme_dir, causing the
         resolved path to point outside the theme directory.
    What: theme.yaml has lora_paths=['/absolute/style.safetensors']; loader raises
         ThemeLoadError with a message containing 'absolute'.
    Test: find_theme raises ThemeLoadError matching 'absolute'.
    """
    theme_dir = tmp_path / "themes" / "abslora"
    theme_dir.mkdir(parents=True)
    data3: dict[str, Any] = {
        "name": "abslora",
        "lora_paths": ["/absolute/path/style.safetensors"],
        "lora_scales": [0.8],
    }
    (theme_dir / "theme.yaml").write_text(yaml.dump(data3), encoding="utf-8")
    with pytest.raises(ThemeLoadError, match="absolute"):
        find_theme("abslora", project_root=tmp_path)


def test_loader_rejects_absolute_redux_reference_path(tmp_path: Path) -> None:
    """Loader raises ThemeLoadError when redux_reference_images contains an absolute path.

    Why: Same scoping bypass as absolute lora_paths (MEDIUM-4).
    What: theme.yaml has redux_reference_images=['/absolute/ref.png']; loader raises
         ThemeLoadError with 'absolute' in the message.
    Test: find_theme raises ThemeLoadError matching 'absolute'.
    """
    theme_dir = tmp_path / "themes" / "absredux"
    theme_dir.mkdir(parents=True)
    data4: dict[str, Any] = {
        "name": "absredux",
        "redux_reference_images": ["/absolute/path/ref.png"],
    }
    (theme_dir / "theme.yaml").write_text(yaml.dump(data4), encoding="utf-8")
    with pytest.raises(ThemeLoadError, match="absolute"):
        find_theme("absredux", project_root=tmp_path)


# ---------------------------------------------------------------------------
# MEDIUM-5: theme search uses project root, not cwd
# ---------------------------------------------------------------------------


def test_image_theme_resolves_from_project_root_when_invoked_from_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--theme finds themes/<name> relative to project root, not the current directory.

    Why: Running 'xgen image --theme foo' from a project subdir should find
         <project-root>/themes/foo/, not <cwd>/themes/foo/.
    What: Creates project root with xgen-project.yaml + themes/subtheme/; chdir
         to a subdir; invokes image command. Theme is found and generation succeeds.
    Test: exit_code == 0 and generator was called (theme was found from project root).
    """
    import xgen.dispatch as dispatch_mod

    # Create project root structure
    project_root = tmp_path / "myproject"
    project_root.mkdir()
    (project_root / "xgen-project.yaml").write_text(
        "name: test\nscenes: []\ncharacters: {}\n", encoding="utf-8"
    )
    _write_theme(project_root / "themes", "subtheme")

    # Chdir into a subdirectory — theme NOT present at subdir/themes/subtheme/
    subdir = project_root / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)

    captured: list[Any] = []
    monkeypatch.setattr(dispatch_mod, "MFluxImageGenerator", _make_fake_gen(captured))

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a fox", "--theme", "subtheme", "--model", "dev"])
    assert result.exit_code == 0, result.output
    assert captured, "Generator was never called — theme was not discovered from project root"


# ---------------------------------------------------------------------------
# MEDIUM-6: theme redux refs + non-Redux model override → clear error
# ---------------------------------------------------------------------------


def test_image_theme_redux_refs_with_non_redux_model_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Theme with redux_reference_images + non-Redux model override exits 1 with clear error.

    Why: Routing a non-Redux model (e.g. 'qwen') to ReduxImageGenerator fails with a
         cryptic GPU error. The MEDIUM-6 fix adds an early theme-specific guard.
    What: Theme sets redux_reference_images=['ref.png'] and model='qwen'. CLI exits 1
         with a message mentioning both 'redux' and the theme name.
    Test: exit_code == 1; 'redux' appears in output (case-insensitive).
    """
    import xgen.themes.loader as loader_mod
    from xgen.themes.loader import ThemeRoot

    theme_dir = tmp_path / "themes" / "badredux"
    theme_dir.mkdir(parents=True)
    (theme_dir / "ref.png").write_bytes(b"x")
    data5: dict[str, Any] = {
        "name": "badredux",
        "redux_reference_images": ["ref.png"],
        "model": "qwen",
    }
    (theme_dir / "theme.yaml").write_text(yaml.dump(data5), encoding="utf-8")

    def patched(project_root: Path | None = None) -> list[ThemeRoot]:
        return [ThemeRoot(path=tmp_path / "themes", label="project")]

    monkeypatch.setattr(loader_mod, "_theme_search_roots", patched)

    from xgen.cli import app as main_app

    r = CliRunner()
    result = r.invoke(main_app, ["image", "a fox", "--theme", "badredux"])
    assert result.exit_code == 1
    assert "redux" in result.output.lower()
