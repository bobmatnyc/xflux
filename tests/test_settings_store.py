"""Unit tests for xgen.settings_store — persisted keep_warm/idle_ttl/debug_logs.

All tests are offline: no MLX, no model downloads, no network. Every store is
constructed with an explicit tmp_path file so the real Application Support
settings.json is never touched.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from xgen.settings_store import (
    DEFAULT_AI_ENHANCE_MAX_LONG_EDGE,
    DEFAULT_IDLE_TTL_SECONDS,
    DEFAULT_IMAGE_NEGATIVE_PROMPT,
    DEFAULT_IMAGE_SYSTEM_PROMPT,
    DEFAULT_QUALITY,
    DEFAULT_THEME,
    MAX_AI_ENHANCE_MAX_LONG_EDGE,
    MAX_IDLE_TTL_SECONDS,
    MIN_AI_ENHANCE_MAX_LONG_EDGE,
    MIN_IDLE_TTL_SECONDS,
    Settings,
    SettingsStore,
)


@pytest.fixture()
def store_path(tmp_path: Path) -> Path:
    """Return a per-test settings.json path inside tmp_path (parent absent)."""
    return tmp_path / "support" / "settings.json"


class TestSettingsDefaults:
    """Settings' own default values and bounds."""

    def test_defaults(self) -> None:
        settings = Settings()
        assert settings.keep_warm is True
        assert settings.idle_ttl_seconds == DEFAULT_IDLE_TTL_SECONDS
        assert settings.debug_logs is False
        assert settings.default_quality == "balanced"
        assert settings.default_quality == DEFAULT_QUALITY
        assert settings.ai_enhance_max_long_edge == DEFAULT_AI_ENHANCE_MAX_LONG_EDGE
        assert settings.ai_enhance_max_long_edge == 4096
        assert settings.theme == "system"
        assert settings.theme == DEFAULT_THEME
        assert settings.image_system_prompt == DEFAULT_IMAGE_SYSTEM_PROMPT
        assert settings.image_negative_prompt == DEFAULT_IMAGE_NEGATIVE_PROMPT
        assert settings.image_system_prompt_enabled is True

    def test_image_negative_default_seeded_from_anatomy_tuple(self) -> None:
        """Why: The negative default must reuse the anatomy-guard tuple (one
             source of truth), not a hand-written near-duplicate.
        What: DEFAULT_IMAGE_NEGATIVE_PROMPT is ", ".join(ANATOMY_NEGATIVE_PROMPTS).
        Test: Equality with the joined tuple; a sample token is present.
        """
        from xgen.anatomy_guard import ANATOMY_NEGATIVE_PROMPTS

        assert DEFAULT_IMAGE_NEGATIVE_PROMPT == ", ".join(ANATOMY_NEGATIVE_PROMPTS)
        assert "six fingers" in DEFAULT_IMAGE_NEGATIVE_PROMPT

    def test_image_system_prompt_round_trips_via_store(self, store_path: Path) -> None:
        """Why: The three fields must persist and reload like default_quality.
        What: Update all three, reload a fresh store, assert the values stuck.
        Test: Round-trip through SettingsStore.
        """
        store = SettingsStore(path=store_path)
        store.update(
            {
                "image_system_prompt": "custom positive",
                "image_negative_prompt": "custom negative",
                "image_system_prompt_enabled": False,
            }
        )
        reloaded = SettingsStore(path=store_path).get()
        assert reloaded.image_system_prompt == "custom positive"
        assert reloaded.image_negative_prompt == "custom negative"
        assert reloaded.image_system_prompt_enabled is False

    def test_image_system_prompt_accepts_empty_string(self) -> None:
        """Why: "" is a valid persisted value meaning "no directive".
        What: Settings(image_system_prompt="") validates (no min_length).
        Test: The empty value is preserved.
        """
        assert Settings(image_system_prompt="", image_negative_prompt="").image_system_prompt == ""

    def test_default_quality_rejects_non_quality_level(self) -> None:
        with pytest.raises(ValidationError):
            Settings(default_quality="ultra")  # type: ignore[arg-type]

    def test_theme_accepts_each_valid_mode(self) -> None:
        for mode in ("light", "dark", "system"):
            assert Settings(theme=mode).theme == mode  # type: ignore[arg-type]

    def test_theme_rejects_non_theme_mode(self) -> None:
        with pytest.raises(ValidationError):
            Settings(theme="bogus")  # type: ignore[arg-type]

    def test_idle_ttl_below_minimum_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(idle_ttl_seconds=MIN_IDLE_TTL_SECONDS - 1)

    def test_idle_ttl_above_maximum_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(idle_ttl_seconds=MAX_IDLE_TTL_SECONDS + 1)

    def test_unknown_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings.model_validate({"bogus_field": 1})

    def test_ai_enhance_max_long_edge_zero_is_accepted_as_uncapped(self) -> None:
        settings = Settings(ai_enhance_max_long_edge=0)
        assert settings.ai_enhance_max_long_edge == 0

    def test_ai_enhance_max_long_edge_below_minimum_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(ai_enhance_max_long_edge=MIN_AI_ENHANCE_MAX_LONG_EDGE - 1)

    def test_ai_enhance_max_long_edge_above_maximum_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(ai_enhance_max_long_edge=MAX_AI_ENHANCE_MAX_LONG_EDGE + 1)

    def test_ai_enhance_max_long_edge_within_bounds_accepted(self) -> None:
        settings = Settings(ai_enhance_max_long_edge=MIN_AI_ENHANCE_MAX_LONG_EDGE)
        assert settings.ai_enhance_max_long_edge == MIN_AI_ENHANCE_MAX_LONG_EDGE
        settings = Settings(ai_enhance_max_long_edge=MAX_AI_ENHANCE_MAX_LONG_EDGE)
        assert settings.ai_enhance_max_long_edge == MAX_AI_ENHANCE_MAX_LONG_EDGE


class TestSettingsStoreCreation:
    """SettingsStore's first-load behaviour: create defaults, or load an existing file."""

    def test_creates_defaults_when_absent(self, store_path: Path) -> None:
        assert not store_path.exists()
        store = SettingsStore(path=store_path)
        assert store_path.exists()
        assert store.get() == Settings()

    def test_loads_existing_valid_file(self, store_path: Path) -> None:
        store_path.parent.mkdir(parents=True)
        store_path.write_text(
            json.dumps({"keep_warm": False, "idle_ttl_seconds": 60, "debug_logs": True})
        )
        store = SettingsStore(path=store_path)
        settings = store.get()
        assert settings.keep_warm is False
        assert settings.idle_ttl_seconds == 60
        assert settings.debug_logs is True

    def test_corrupt_file_falls_back_to_defaults(self, store_path: Path) -> None:
        store_path.parent.mkdir(parents=True)
        store_path.write_text("{not valid json")
        store = SettingsStore(path=store_path)
        assert store.get() == Settings()
        # The corrupt file was overwritten with valid defaults on disk.
        assert Settings.model_validate_json(store_path.read_text()) == Settings()


class TestSettingsStoreUpdate:
    """update() persists atomically, validates, and round-trips."""

    def test_update_persists_and_round_trips(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        new_state = store.update({"idle_ttl_seconds": 90})
        assert new_state.idle_ttl_seconds == 90
        # A fresh store instance reading the same path sees the persisted value.
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().idle_ttl_seconds == 90

    def test_default_quality_round_trips(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        new_state = store.update({"default_quality": "fast"})
        assert new_state.default_quality == "fast"
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().default_quality == "fast"

    def test_theme_round_trips(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        new_state = store.update({"theme": "dark"})
        assert new_state.theme == "dark"
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().theme == "dark"

    def test_theme_invalid_raises_and_does_not_persist(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        with pytest.raises(ValidationError):
            store.update({"theme": "bogus"})
        assert store.get().theme == DEFAULT_THEME

    def test_ai_enhance_max_long_edge_round_trips(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        new_state = store.update({"ai_enhance_max_long_edge": 2048})
        assert new_state.ai_enhance_max_long_edge == 2048
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().ai_enhance_max_long_edge == 2048

    def test_ai_enhance_max_long_edge_uncapped_round_trips(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        new_state = store.update({"ai_enhance_max_long_edge": 0})
        assert new_state.ai_enhance_max_long_edge == 0
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().ai_enhance_max_long_edge == 0

    def test_ai_enhance_max_long_edge_out_of_range_raises_and_does_not_persist(
        self, store_path: Path
    ) -> None:
        store = SettingsStore(path=store_path)
        with pytest.raises(ValidationError):
            store.update({"ai_enhance_max_long_edge": MIN_AI_ENHANCE_MAX_LONG_EDGE - 1})
        assert store.get().ai_enhance_max_long_edge == DEFAULT_AI_ENHANCE_MAX_LONG_EDGE

    def test_update_partial_leaves_other_fields_unchanged(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        store.update({"keep_warm": False})
        state = store.update({"idle_ttl_seconds": 120})
        assert state.keep_warm is False
        assert state.idle_ttl_seconds == 120

    def test_update_out_of_range_raises_and_does_not_persist(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        with pytest.raises(ValidationError):
            store.update({"idle_ttl_seconds": 1})
        assert store.get().idle_ttl_seconds == DEFAULT_IDLE_TTL_SECONDS

    def test_atomic_write_no_temp_file_left_behind(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)
        store.update({"keep_warm": False})
        siblings = list(store_path.parent.iterdir())
        assert siblings == [store_path]


class TestOutputRoot:
    """Settings.output_root: None sentinel, normalisation, round-trip, clear."""

    def test_default_is_none(self) -> None:
        assert Settings().output_root is None

    def test_normalises_to_absolute_expanded_path(self) -> None:
        settings = Settings(output_root="~/some-output")
        assert settings.output_root is not None
        assert settings.output_root.startswith("/")
        assert "~" not in settings.output_root
        assert settings.output_root == str((Path.home() / "some-output").resolve())

    def test_empty_string_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(output_root="   ")

    def test_none_passes_through(self) -> None:
        assert Settings(output_root=None).output_root is None

    def test_round_trip_via_store(self, store_path: Path, tmp_path: Path) -> None:
        target = tmp_path / "my-outputs"
        store = SettingsStore(path=store_path)
        new_state = store.update({"output_root": str(target)})
        assert new_state.output_root == str(target.resolve())
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().output_root == str(target.resolve())

    def test_clear_round_trip_via_store(self, store_path: Path, tmp_path: Path) -> None:
        store = SettingsStore(path=store_path)
        store.update({"output_root": str(tmp_path / "x")})
        assert store.get().output_root is not None
        cleared = store.update({"output_root": None})
        assert cleared.output_root is None
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().output_root is None

    def test_corrupt_file_falls_back_to_default_none(self, store_path: Path) -> None:
        store_path.parent.mkdir(parents=True)
        store_path.write_text('{"output_root": ')  # truncated / corrupt
        store = SettingsStore(path=store_path)
        assert store.get().output_root is None
        assert store.get() == Settings()


class TestVaultFields:
    """Settings.vault_enabled / vault_image_path — bookkeeping only, no secret."""

    def test_defaults(self) -> None:
        s = Settings()
        assert s.vault_enabled is False
        assert s.vault_image_path is None

    def test_vault_image_path_normalises_like_output_root(self) -> None:
        s = Settings(vault_image_path="~/v.sparsebundle")
        assert s.vault_image_path is not None
        assert s.vault_image_path.startswith("/")
        assert "~" not in s.vault_image_path
        assert s.vault_image_path == str((Path.home() / "v.sparsebundle").resolve())

    def test_vault_image_path_empty_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(vault_image_path="   ")

    def test_round_trip_via_store(self, store_path: Path, tmp_path: Path) -> None:
        target = tmp_path / "vault.sparsebundle"
        store = SettingsStore(path=store_path)
        new_state = store.update({"vault_enabled": True, "vault_image_path": str(target)})
        assert new_state.vault_enabled is True
        assert new_state.vault_image_path == str(target.resolve())
        reloaded = SettingsStore(path=store_path)
        assert reloaded.get().vault_enabled is True
        assert reloaded.get().vault_image_path == str(target.resolve())


class TestSettingsStoreConcurrency:
    """Concurrent get()/update() calls never corrupt the stored value."""

    def test_concurrent_updates_all_land(self, store_path: Path) -> None:
        store = SettingsStore(path=store_path)

        def _bump(n: int) -> None:
            store.update({"idle_ttl_seconds": MIN_IDLE_TTL_SECONDS + n})

        threads = [threading.Thread(target=_bump, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        final = store.get()
        assert MIN_IDLE_TTL_SECONDS <= final.idle_ttl_seconds <= MIN_IDLE_TTL_SECONDS + 19
        # The on-disk file matches the in-memory state exactly (no torn write).
        on_disk = Settings.model_validate_json(store_path.read_text())
        assert on_disk == final
