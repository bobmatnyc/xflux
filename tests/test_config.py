"""Unit tests for AppConfig defaults, get_output_dir logic, and output root.

No env-var manipulation needed for basic defaults; monkeypatch is used to test
env-override behaviour. No model downloads or generation happen here.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from xgen.config import AppConfig


def test_default_model() -> None:
    """AppConfig defaults to model 'dev'.

    Why: Sanity-checks the most important default so regressions are caught early.
    What: Instantiates AppConfig with no env overrides; asserts default_model.
    Test: assert cfg.default_model == "dev"
    """
    cfg = AppConfig()
    assert cfg.default_model == "dev"


def test_default_steps() -> None:
    """AppConfig defaults to 30 inference steps.

    Why: 30 is the calibrated quality/speed sweet spot for Flux.1-dev at 8-bit.
    What: Asserts default_steps value.
    Test: assert cfg.default_steps == 30
    """
    cfg = AppConfig()
    assert cfg.default_steps == 30


def test_default_quantize() -> None:
    """AppConfig defaults to 8-bit quantisation.

    Why: 8-bit is the best quality/VRAM trade-off for 24 GB Apple Silicon.
    What: Asserts default_quantize == 8.
    Test: assert cfg.default_quantize == 8
    """
    cfg = AppConfig()
    assert cfg.default_quantize == 8


def test_default_dimensions() -> None:
    """AppConfig defaults to 1152x1536 (portrait, Flux native ratio).

    Why: Portrait (2:3) is the natural orientation for character/figure images.
    What: Asserts default_width and default_height.
    Test: assert cfg.default_width == 1152 and cfg.default_height == 1536
    """
    cfg = AppConfig()
    assert cfg.default_width == 1152
    assert cfg.default_height == 1536


def test_get_output_dir_with_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_output_dir returns a dated path when organize_by_date is True.

    Why: Date-organised output is the default UX; this test locks that behaviour.
    What: Freezes today's date via monkeypatch; asserts the result contains the
          frozen date string and the requested sub-directory name.
    Test: assert "2026-06-26" in str(result) and result ends with "/images"
    """
    frozen = date(2026, 6, 26)
    with patch("xgen.config.date") as mock_date:
        mock_date.today.return_value = frozen
        cfg = AppConfig()
        result = cfg.get_output_dir("images")

    assert "2026-06-26" in str(result)
    assert result.name == "images"


def test_get_output_dir_without_date() -> None:
    """get_output_dir returns a flat path when organize_by_date is False.

    Why: Some workflows prefer a flat directory without date nesting.
    What: Instantiates AppConfig with organize_by_date=False; checks result structure.
    Test: assert result parent == output_dir and result.name == "videos"
    """
    cfg = AppConfig(organize_by_date=False)
    result = cfg.get_output_dir("videos")
    assert result.name == "videos"
    assert result.parent == cfg.output_dir


def test_env_override_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGEN_DEFAULT_MODEL env var overrides the default model.

    Why: Env-var overrides are the production configuration mechanism; must work.
    What: Sets XGEN_DEFAULT_MODEL=schnell via monkeypatch; asserts the config
          picks it up.
    Test: assert cfg.default_model == "schnell"
    """
    monkeypatch.setenv("XGEN_DEFAULT_MODEL", "schnell")
    cfg = AppConfig()
    assert cfg.default_model == "schnell"


def test_output_dir_is_path() -> None:
    """output_dir is a Path instance, not a raw string.

    Why: Type safety — callers do / operator on output_dir without casting.
    What: Asserts isinstance(cfg.output_dir, Path).
    Test: isinstance check.
    """
    cfg = AppConfig()
    assert isinstance(cfg.output_dir, Path)


def test_lora_defaults_are_empty_lists() -> None:
    """Default LoRA lists are empty (no-op by default).

    Why: LoRAs are optional; non-empty defaults would break bare-bones generation.
    What: Asserts default_lora_paths == [] and default_lora_scales == [].
    Test: equality checks.
    """
    cfg = AppConfig()
    assert cfg.default_lora_paths == []
    assert cfg.default_lora_scales == []


# ---------------------------------------------------------------------------
# Part B: output root defaults and XGEN_OUTPUT_DIR override
# ---------------------------------------------------------------------------


def test_default_output_dir_is_xgen_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Default output_dir is ~/xflux/output.

    Why: The default must work on any machine without configuration.
    What: Points HOME at tmp_path, instantiates AppConfig with no env overrides
         and no .env file loaded; asserts output_dir resolves under that home.
         lightbox_root follows output_dir by default.
    Test: Ensure XGEN_OUTPUT_DIR is absent; assert cfg.output_dir matches default.
    """
    # Remove any ambient env var or .env file that would override the default.
    monkeypatch.delenv("XGEN_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("XGEN_LIGHTBOX_ROOT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
    assert cfg.output_dir == tmp_path / "xflux" / "output"
    assert cfg.lightbox_root == cfg.output_dir


def test_wan_python_venv_default_under_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default wan_python_venv is <project>/.venv-wan/bin/python.

    Why: `xflux setup-wan` creates the Wan venv inside the project checkout.
    What: Sets XGEN_HOME to tmp_path; asserts the default interpreter path.
    Test: cfg.wan_python_venv == str(tmp_path / ".venv-wan/bin/python").
    """
    monkeypatch.delenv("XGEN_WAN_PYTHON_VENV", raising=False)
    monkeypatch.setenv("XGEN_HOME", str(tmp_path))
    cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
    assert cfg.wan_python_venv == str(tmp_path / ".venv-wan" / "bin" / "python")


def test_xgen_output_dir_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGEN_OUTPUT_DIR env var overrides the default output root.

    Why: Users on different machines or storage setups must be able to redirect
         output without editing source code.
    What: Sets XGEN_OUTPUT_DIR=/tmp/xgen-test; asserts output_dir is updated.
    Test: assert cfg.output_dir == Path("/tmp/xgen-test")
    """
    monkeypatch.setenv("XGEN_OUTPUT_DIR", "/tmp/xgen-test")
    cfg = AppConfig()
    assert cfg.output_dir == Path("/tmp/xgen-test")


def test_image_output_is_under_output_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_output_dir('images') returns a path under the configured output_dir.

    Why: All generated content must land under the configured output root —
         verifies end-to-end path construction from root to sub-directory.
    What: Sets a custom XGEN_OUTPUT_DIR; calls get_output_dir("images"); asserts
          the result starts with the custom root.
    Test: str(result).startswith("/tmp/xgen-root-test") is True.
    """
    monkeypatch.setenv("XGEN_OUTPUT_DIR", "/tmp/xgen-root-test")
    cfg = AppConfig()
    result = cfg.get_output_dir("images")
    assert str(result).startswith("/tmp/xgen-root-test"), (
        f"Expected path under /tmp/xgen-root-test, got: {result}"
    )
    assert result.name == "images"


def test_xgen_home_dotenv_loaded_from_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """AppConfig loads .env from XGEN_HOME even when CWD is a different directory.

    Why: xflux uses `uv run --project` (not `--directory`), so the user's CWD
         is preserved and is NOT the project root.  The .env must still load.
    What: Writes a .env with XGEN_DEFAULT_STEPS=7 to tmp_path; points XGEN_HOME
          there; moves CWD to a sibling directory; asserts AppConfig picks up 7.
    Test: assert AppConfig().default_steps == 7 from a directory with no .env.
    """
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    (fake_root / ".env").write_text("XGEN_DEFAULT_STEPS=7\n", encoding="utf-8")

    other_dir = tmp_path / "user_cwd"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    monkeypatch.setenv("XGEN_HOME", str(fake_root))
    monkeypatch.delenv("XGEN_DEFAULT_STEPS", raising=False)

    cfg = AppConfig()
    assert cfg.default_steps == 7, (
        f"Expected 7 from XGEN_HOME/.env but got {cfg.default_steps}; "
        f"XGEN_HOME={fake_root}, CWD={other_dir}"
    )


def test_dotenv_fallback_to_module_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """When XGEN_HOME is unset, _get_dotenv_path() resolves via module location.

    Why: Direct invocations (uv run --directory /path xgen ...) don't set
         XGEN_HOME; the fallback must find the project root from config.py's path.
    What: Unsets XGEN_HOME; calls _get_dotenv_path(); asserts the returned path
          equals Path(config.__file__).parent.parent.parent / ".env".
    Test: Path equality — deterministic from module location regardless of CWD.
    """
    import xgen.config as cfg_module
    from xgen.config import _get_dotenv_path

    monkeypatch.delenv("XGEN_HOME", raising=False)

    expected = Path(cfg_module.__file__).resolve().parent.parent.parent / ".env"
    assert _get_dotenv_path() == expected


def test_xgen_home_overrides_module_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """XGEN_HOME takes precedence over module-relative fallback in _get_dotenv_path().

    Why: The launcher always exports XGEN_HOME; any value it sets must win over
         the fallback so two different project clones can coexist on the same
         machine.
    What: Sets XGEN_HOME to a tmp_path; asserts _get_dotenv_path() returns
          tmp_path / ".env" even though the module is elsewhere.
    Test: Path equality against the injected XGEN_HOME.
    """
    from xgen.config import _get_dotenv_path

    monkeypatch.setenv("XGEN_HOME", str(tmp_path))
    assert _get_dotenv_path() == tmp_path / ".env"


def test_env_file_none_suppresses_dotenv_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Passing _env_file=None to AppConfig() suppresses .env loading.

    Why: Some tests (and direct callers) need clean defaults without any .env
         interference; settings_customise_sources must honour that signal.
    What: Deletes XGEN_OUTPUT_DIR from env; calls AppConfig(_env_file=None);
          asserts the compiled-in default is returned even though the project's
          .env has XGEN_OUTPUT_DIR set to a different path.
    Test: assert cfg.output_dir == ~/xflux/output (HOME pointed at tmp_path)
    """
    monkeypatch.delenv("XGEN_OUTPUT_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
    assert cfg.output_dir == tmp_path / "xflux" / "output"


def test_get_output_dir_dated_under_custom_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Date-nested get_output_dir path sits under the configured output root.

    Why: Verifies organize_by_date=True still roots under output_dir.
    What: Sets custom root and frozen date; asserts result is
          <root>/2026-06-26/videos.
    Test: result == Path("/tmp/myroot/2026-06-26/videos")
    """
    monkeypatch.setenv("XGEN_OUTPUT_DIR", "/tmp/myroot")
    frozen = date(2026, 6, 26)
    with patch("xgen.config.date") as mock_date:
        mock_date.today.return_value = frozen
        cfg = AppConfig(organize_by_date=True)
        result = cfg.get_output_dir("videos")

    assert result == Path("/tmp/myroot/2026-06-26/videos")


# ---------------------------------------------------------------------------
# Persisted output_root override (xgen.settings_store.Settings.output_root)
# ---------------------------------------------------------------------------


def _cfg_with_output_root(
    tmp_path: Path, output_root: str | None, *, organize_by_date: bool
) -> AppConfig:
    """Build an AppConfig whose settings.json has the given output_root persisted.

    Why: get_output_dir consults a SettingsStore bound to settings_path; a test
         needs an isolated settings.json (never the real one) with a known
         output_root to assert the override precedence.
    """
    from xgen.settings_store import SettingsStore

    settings_path = tmp_path / "settings.json"
    store = SettingsStore(path=settings_path)
    if output_root is not None:
        store.update({"output_root": output_root})
    return AppConfig(
        _env_file=None,
        output_dir=tmp_path / "fallback-output",
        organize_by_date=organize_by_date,
        settings_path=settings_path,
    )


def test_get_output_dir_honors_persisted_output_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A persisted output_root wins over both output_dir and XGEN_OUTPUT_DIR.

    Why: The Settings-page override must take precedence over the env var.
    What: Sets XGEN_OUTPUT_DIR, then persists a different output_root; asserts
          get_output_dir roots under output_root, not the env value.
    Test: result is under <output_root>, not /tmp/env-root or fallback-output.
    """
    monkeypatch.setenv("XGEN_OUTPUT_DIR", "/tmp/env-root")
    override = tmp_path / "override-root"
    cfg = _cfg_with_output_root(tmp_path, str(override), organize_by_date=False)
    result = cfg.get_output_dir("images")
    assert result == override.resolve() / "images"


def test_get_output_dir_output_root_with_date_nesting(tmp_path: Path) -> None:
    """output_root override still date-nests when organize_by_date is True."""
    override = tmp_path / "override-root"
    cfg = _cfg_with_output_root(tmp_path, str(override), organize_by_date=True)
    frozen = date(2026, 6, 26)
    with patch("xgen.config.date") as mock_date:
        mock_date.today.return_value = frozen
        result = cfg.get_output_dir("videos")
    assert result == override.resolve() / "2026-06-26" / "videos"


def test_get_output_dir_falls_back_when_output_root_unset(tmp_path: Path) -> None:
    """With output_root unset (settings.json present, key absent) -> output_dir."""
    cfg = _cfg_with_output_root(tmp_path, None, organize_by_date=False)
    result = cfg.get_output_dir("images")
    assert result == (tmp_path / "fallback-output") / "images"


def test_get_output_dir_falls_back_when_settings_missing(tmp_path: Path) -> None:
    """A missing settings.json never crashes get_output_dir -> uses output_dir."""
    settings_path = tmp_path / "does-not-exist" / "settings.json"
    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "fallback-output",
        organize_by_date=False,
        settings_path=settings_path,
    )
    result = cfg.get_output_dir("images")
    assert result == (tmp_path / "fallback-output") / "images"


def test_resolve_output_base_redirects_to_unlocked_vault(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unlocked private vault redirects the output base over everything else.

    Why: While the vault is open, ALL writes (and the Lightbox browse root) must
         land inside the encrypted volume — it wins over the output_root
         override and output_dir.
    What: Persist an output_root, then simulate an unlocked vault by pointing
         xgen.vault._active_root at a mount dir; assert _resolve_output_base
         returns the vault root, and that clearing the flag restores the
         output_root precedence.
    Test: vault unlocked -> vault root; locked -> output_root override.
    """
    import xgen.vault as vault

    override = tmp_path / "override-root"
    cfg = _cfg_with_output_root(tmp_path, str(override), organize_by_date=False)

    vault_mount = tmp_path / "vault-mnt"
    monkeypatch.setattr(vault, "_active_root", vault_mount)
    assert cfg._resolve_output_base() == vault_mount

    monkeypatch.setattr(vault, "_active_root", None)
    assert cfg._resolve_output_base() == override.resolve()


def test_render_lock_path_default_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """render_lock_path still defaults to ~/.xgen/render.lock (NOT migrated).

    Why: The mac-standard Application Support migration (xgen.paths) moves
         presets/themes/style-templates only. The render lock deliberately
         stays home-anchored to avoid cross-process/cross-checkout lock
         version-skew — this regression test locks that decision in place.
    What: Asserts AppConfig().render_lock_path == Path.home() / ".xgen" /
          "render.lock", independent of XGEN_SUPPORT_DIR. Explicitly clears
          XGEN_RENDER_LOCK_PATH (set by the suite-wide
          _isolate_render_lock_path autouse fixture in tests/conftest.py —
          see its docstring) so this test exercises the TRUE unset-env-var
          default, not that fixture's per-test isolation override.
    Test: assert cfg.render_lock_path == Path.home() / ".xgen" / "render.lock"
    """
    monkeypatch.delenv("XGEN_RENDER_LOCK_PATH", raising=False)
    cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
    assert cfg.render_lock_path == Path.home() / ".xgen" / "render.lock"


# ---------------------------------------------------------------------------
# Infographic: OpenRouter key + model config (.env.local support)
# ---------------------------------------------------------------------------


def test_infographic_model_default() -> None:
    """infographic_model defaults to the configured OpenRouter slug.

    Test: AppConfig(_env_file=None).infographic_model == "anthropic/claude-sonnet-4.5".
    """
    cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
    assert cfg.infographic_model == "anthropic/claude-sonnet-4.5"


def test_infographic_model_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGEN_INFOGRAPHIC_MODEL overrides the default infographic model.

    Test: With XGEN_INFOGRAPHIC_MODEL=openai/gpt-4o, infographic_model == that.
    """
    monkeypatch.setenv("XGEN_INFOGRAPHIC_MODEL", "openai/gpt-4o")
    assert AppConfig(_env_file=None).infographic_model == "openai/gpt-4o"  # type: ignore[call-arg]


def test_openrouter_key_default_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """With dotenv suppressed and no env var, openrouter_api_key is None.

    Test: openrouter_api_key is None (feature unconfigured; client raises later).
    """
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("XGEN_OPENROUTER_API_KEY", raising=False)
    assert AppConfig(_env_file=None).openrouter_api_key is None  # type: ignore[call-arg]


def test_openrouter_key_from_bare_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENROUTER_API_KEY (no XGEN_ prefix) is honoured via AliasChoices.

    Test: With OPENROUTER_API_KEY set, openrouter_api_key picks it up.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-from-env")
    assert AppConfig(_env_file=None).openrouter_api_key == "test-key-from-env"  # type: ignore[call-arg]


def test_openrouter_key_from_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGEN_OPENROUTER_API_KEY is ALSO honoured via AliasChoices.

    Test: With XGEN_OPENROUTER_API_KEY set (and the bare form unset), it wins.
    """
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("XGEN_OPENROUTER_API_KEY", "test-key-prefixed")
    assert AppConfig(_env_file=None).openrouter_api_key == "test-key-prefixed"  # type: ignore[call-arg]


def test_openrouter_key_from_env_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A .env.local at the project root supplies OPENROUTER_API_KEY.

    Why: .env.local is the git-ignored home for the machine-local secret; it must
         load with the same XGEN_HOME/module-location logic as .env, and a
         missing .env.local must never error.
    What: Writes .env.local (only) to a fake XGEN_HOME; asserts the key loads.
    Test: AppConfig().openrouter_api_key == the value written to .env.local.
    """
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    (fake_root / ".env.local").write_text(
        "OPENROUTER_API_KEY=test-key-from-local\n",  # pragma: allowlist secret
        encoding="utf-8",
    )
    monkeypatch.setenv("XGEN_HOME", str(fake_root))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("XGEN_OPENROUTER_API_KEY", raising=False)

    cfg = AppConfig()
    assert cfg.openrouter_api_key == "test-key-from-local"  # pragma: allowlist secret


def test_env_local_overrides_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """.env.local takes precedence over .env for the same key.

    Test: With XGEN_DEFAULT_STEPS in BOTH files, the .env.local value wins.
    """
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    (fake_root / ".env").write_text("XGEN_DEFAULT_STEPS=5\n", encoding="utf-8")
    (fake_root / ".env.local").write_text("XGEN_DEFAULT_STEPS=9\n", encoding="utf-8")
    monkeypatch.setenv("XGEN_HOME", str(fake_root))
    monkeypatch.delenv("XGEN_DEFAULT_STEPS", raising=False)

    assert AppConfig().default_steps == 9


def test_env_file_none_suppresses_env_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AppConfig(_env_file=None) suppresses .env.local too (test-isolation).

    Test: With a .env.local present under XGEN_HOME, _env_file=None still yields
          openrouter_api_key is None (no ambient secret leaks into tests).
    """
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    (fake_root / ".env.local").write_text(
        "OPENROUTER_API_KEY=test-key-shouldnotload\n",  # pragma: allowlist secret
        encoding="utf-8",
    )
    monkeypatch.setenv("XGEN_HOME", str(fake_root))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("XGEN_OPENROUTER_API_KEY", raising=False)

    assert AppConfig(_env_file=None).openrouter_api_key is None  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Fireworks / cloud-provider config (mirrors openrouter_api_key)
# --------------------------------------------------------------------------- #


def test_fireworks_defaults() -> None:
    """Fireworks provider config has the documented defaults when unset.

    Why: The Generate UI and FireworksProvider rely on these defaults.
    What: fireworks_api_key defaults to None (unconfigured); fireworks_model to
          "flux-1-schnell-fp8"; disable_moderation to True (DEFAULT DISABLED per
          user directive).
    Test: assert the three defaults on a config with no env/.env.local.
    """
    cfg = AppConfig(_env_file=None)
    assert cfg.fireworks_api_key is None
    assert cfg.fireworks_model == "flux-1-schnell-fp8"
    assert cfg.disable_moderation is True


def test_fireworks_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """FIREWORKS_API_KEY (and its XGEN_ alias) populate fireworks_api_key.

    Test: setenv FIREWORKS_API_KEY -> cfg.fireworks_api_key matches; the
          XGEN_FIREWORKS_API_KEY alias works too.
    """
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_from_env")  # pragma: allowlist secret
    assert (
        AppConfig(_env_file=None).fireworks_api_key == "fw_from_env"  # pragma: allowlist secret
    )
    monkeypatch.delenv("FIREWORKS_API_KEY")
    monkeypatch.setenv("XGEN_FIREWORKS_API_KEY", "fw_alias")  # pragma: allowlist secret
    assert AppConfig(_env_file=None).fireworks_api_key == "fw_alias"  # pragma: allowlist secret


def test_fireworks_model_and_moderation_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGEN_FIREWORKS_MODEL and XGEN_DISABLE_MODERATION override the defaults."""
    monkeypatch.setenv("XGEN_FIREWORKS_MODEL", "flux-1-dev")
    monkeypatch.setenv("XGEN_DISABLE_MODERATION", "false")
    cfg = AppConfig(_env_file=None)
    assert cfg.fireworks_model == "flux-1-dev"
    assert cfg.disable_moderation is False
