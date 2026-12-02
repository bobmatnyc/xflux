"""Tests for xgen.project.orchestrator — P2 still-render path (offline).

Why: The orchestrator is the compute-driving core of P2; every branch (Strategy
     A/B dispatch, cache hit/miss, --force, --dry-run, continuity) must be proven
     correct without loading any model or touching a GPU.
What: Exercises _build_still_request, _ref_strength_to_params, and
     render_shot_still with MFluxImageGenerator patched out. All tests are offline.
Test: See individual test docstrings.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from xgen.config import AppConfig
from xgen.models import GenerationRequest, ImageResult
from xgen.project.hashing import hash_resolved_shot, hash_short
from xgen.project.lockfile import LockFile, ShotArtifact, ShotLockEntry
from xgen.project.orchestrator import (
    _build_still_request,
    _ref_strength_to_params,
    render_shot_still,
    render_stills,
)
from xgen.project.output import still_path
from xgen.project.resolve import ResolvedShot
from xgen.project.schema import (
    Character,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    VideoDefaults,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_resolved(
    *,
    shot_id: str = "s01",
    shot_index: int = 0,
    model: str = "zimage-turbo",
    edit_model: str = "qwen-edit",
    prompt: str = "a red fox in snow",
    ref_paths: list[Path] | None = None,
    ref_strength: float = 0.75,
    continuity_from: str | None = None,
    seed: int = 1000,
) -> ResolvedShot:
    """Construct a ResolvedShot for orchestrator tests."""
    return ResolvedShot(
        shot_id=shot_id,
        shot_index=shot_index,
        scene_id="town",
        character_ids=["ada"],
        model=model,
        edit_model=edit_model,
        width=512,
        height=512,
        seed=seed,
        video_backend="mflux",
        video_frames=4,
        video_fps=8,
        prompt=prompt,
        ref_paths=ref_paths or [],
        ref_strength=ref_strength,
        continuity_from=continuity_from,
        preview_width=256,
        preview_height=256,
        preview_model="zimage-turbo",
        preview_steps=4,
    )


def _make_image_result(path: Path, model: str = "qwen-edit") -> ImageResult:
    """Build a synthetic ImageResult for a mocked generator."""
    return ImageResult(
        path=path,
        prompt="test",
        seed=42,
        model=model,
        steps=4,
        guidance=4.0,
        width=512,
        height=512,
    )


def _fake_generate_factory(captured: list[GenerationRequest]):
    """Return a side_effect that records the request and writes a stub PNG."""

    def fake_generate(req: GenerationRequest) -> ImageResult:
        captured.append(req)
        out_path = req.output_dir / "generated_img.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"PNG")
        return _make_image_result(out_path, req.model)

    return fake_generate


def _config() -> AppConfig:
    """Build an offline AppConfig (no .env, no MLX)."""
    return AppConfig(_env_file=None, render_lock_enabled=False)


# ---------------------------------------------------------------------------
# _ref_strength_to_params recipe
# ---------------------------------------------------------------------------


class TestRefStrengthRecipe:
    def test_high_strength(self) -> None:
        """High ref_strength → 6 steps and a non-empty identity prefix."""
        steps, guidance, prefix = _ref_strength_to_params(0.9)
        assert steps == 6
        assert guidance == 5.0
        assert prefix != ""

    def test_medium_strength(self) -> None:
        """Medium ref_strength → 4 steps, no prefix."""
        steps, _guidance, prefix = _ref_strength_to_params(0.5)
        assert steps == 4
        assert prefix == ""

    def test_low_strength(self) -> None:
        """Low ref_strength → 3 steps, no prefix."""
        steps, _guidance, prefix = _ref_strength_to_params(0.1)
        assert steps == 3
        assert prefix == ""


# ---------------------------------------------------------------------------
# _build_still_request — Strategy A vs B
# ---------------------------------------------------------------------------


class TestBuildStillRequest:
    def test_strategy_a_with_refs(self, tmp_path: Path) -> None:
        """With ref_paths and preview=False → qwen-edit, image_path set."""
        resolved = _make_resolved(ref_paths=[Path("refs/ada.png")])
        req = _build_still_request(resolved, tmp_path, tmp_path / "out")
        assert req.model == "qwen-edit"
        assert req.image_path is not None
        assert req.image_path.endswith("refs/ada.png")

    def test_strategy_a_high_strength_prefix(self, tmp_path: Path) -> None:
        """Strategy A prompt includes the identity prefix when ref_strength is high."""
        resolved = _make_resolved(ref_paths=[Path("refs/ada.png")], ref_strength=0.9)
        req = _build_still_request(resolved, tmp_path, tmp_path / "out")
        assert req.prompt.startswith("keep the same character identity")

    def test_strategy_b_without_refs(self, tmp_path: Path) -> None:
        """Without ref_paths → t2i model==resolved.model, image_path None."""
        resolved = _make_resolved(ref_paths=[], model="zimage-turbo")
        req = _build_still_request(resolved, tmp_path, tmp_path / "out")
        assert req.model == "zimage-turbo"
        assert req.image_path is None

    def test_preview_uses_preview_model(self, tmp_path: Path) -> None:
        """preview=True → preview model, no image_path even with refs."""
        resolved = _make_resolved(ref_paths=[Path("refs/ada.png")])
        req = _build_still_request(resolved, tmp_path, tmp_path / "out", preview=True)
        assert req.model == "zimage-turbo"
        assert req.image_path is None
        assert req.width == 256


# ---------------------------------------------------------------------------
# render_shot_still — cache / dry-run / force / continuity
# ---------------------------------------------------------------------------


class TestRenderShotStill:
    def test_cache_hit_skips_generator(self, tmp_path: Path) -> None:
        """Fresh lockfile entry + existing still → cached, generator NOT called."""
        resolved = _make_resolved()
        h = hash_resolved_shot(resolved, tmp_path)
        canon = still_path(resolved.shot_id, hash_short(h), tmp_path)
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_bytes(b"PNG")

        entry = ShotLockEntry(
            planned_hash=h,
            planned_seed=resolved.seed,
            status="stills-ready",
            still=ShotArtifact(path=canon.relative_to(tmp_path), hash=h),
        )
        lockfile = LockFile(shots={resolved.shot_id: entry})

        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            result = render_shot_still(resolved, tmp_path, lockfile, _config())
            mock_gen.assert_not_called()

        assert result.status == "cached"
        assert result.cached is True

    def test_cache_miss_calls_generator(self, tmp_path: Path) -> None:
        """No lockfile entry → generator IS called and still is produced."""
        resolved = _make_resolved()
        captured: list[GenerationRequest] = []

        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            mock_gen.return_value.generate.side_effect = _fake_generate_factory(captured)
            result = render_shot_still(resolved, tmp_path, LockFile(), _config())
            mock_gen.return_value.generate.assert_called_once()

        assert result.status == "rendered"
        assert result.still_path is not None
        assert result.still_path.exists()

    def test_force_bypasses_cache(self, tmp_path: Path) -> None:
        """--force re-renders even when the shot is fresh."""
        resolved = _make_resolved()
        h = hash_resolved_shot(resolved, tmp_path)
        canon = still_path(resolved.shot_id, hash_short(h), tmp_path)
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_bytes(b"PNG")
        entry = ShotLockEntry(
            planned_hash=h,
            planned_seed=resolved.seed,
            status="stills-ready",
            still=ShotArtifact(path=canon.relative_to(tmp_path), hash=h),
        )
        lockfile = LockFile(shots={resolved.shot_id: entry})
        captured: list[GenerationRequest] = []

        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            mock_gen.return_value.generate.side_effect = _fake_generate_factory(captured)
            result = render_shot_still(resolved, tmp_path, lockfile, _config(), force=True)
            mock_gen.return_value.generate.assert_called_once()

        assert result.status == "rendered"

    def test_dry_run_skips_generator(self, tmp_path: Path) -> None:
        """--dry-run → status=='planned', generator NOT called."""
        resolved = _make_resolved()
        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            result = render_shot_still(resolved, tmp_path, LockFile(), _config(), dry_run=True)
            mock_gen.assert_not_called()
        assert result.status == "planned"
        assert result.cached is False

    def test_continuity_uses_prior_still(self, tmp_path: Path) -> None:
        """continuity_from with a rendered prior still → image_path is that still."""
        # Prior shot still on disk + lockfile entry.
        prior_still = tmp_path / "output" / "stills" / "s00_prior.png"
        prior_still.parent.mkdir(parents=True, exist_ok=True)
        prior_still.write_bytes(b"PNG")
        prior_entry = ShotLockEntry(
            planned_hash="sha256:prior",
            planned_seed=900,
            status="stills-ready",
            still=ShotArtifact(path=prior_still.relative_to(tmp_path), hash="sha256:prior"),
        )
        lockfile = LockFile(shots={"s00": prior_entry})

        resolved = _make_resolved(shot_id="s01", continuity_from="s00")
        captured: list[GenerationRequest] = []

        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            mock_gen.return_value.generate.side_effect = _fake_generate_factory(captured)
            result = render_shot_still(resolved, tmp_path, lockfile, _config())

        assert result.status == "rendered"
        assert len(captured) == 1
        assert captured[0].image_path == str(prior_still)
        assert captured[0].model == resolved.edit_model

    def test_continuity_missing_prior_errors(self, tmp_path: Path) -> None:
        """continuity_from with no prior still → error result, E_STILL_MISSING."""
        resolved = _make_resolved(shot_id="s01", continuity_from="s00")
        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            result = render_shot_still(resolved, tmp_path, LockFile(), _config())
            mock_gen.assert_not_called()
        assert result.status == "error"
        assert result.error is not None
        assert "E_STILL_MISSING" in result.error

    def test_generator_exception_returns_error(self, tmp_path: Path) -> None:
        """An exception inside generate() yields an error result, not a crash."""
        resolved = _make_resolved()
        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            mock_gen.return_value.generate.side_effect = RuntimeError("boom")
            result = render_shot_still(resolved, tmp_path, LockFile(), _config())
        assert result.status == "error"
        assert result.error is not None
        assert "boom" in result.error


# ---------------------------------------------------------------------------
# render_stills — batch behaviour + lockfile updates
# ---------------------------------------------------------------------------


def _make_manifest(tmp_path: Path) -> ProjectManifest:
    """Build a one-shot manifest (Strategy B, no refs) and a ref-less character."""
    return ProjectManifest(
        version=1,
        project=ProjectConfig(
            name="test-film",
            defaults=ProjectDefaults(
                model="zimage-turbo",
                edit_model="qwen-edit",
                width=512,
                height=512,
                seed_base=1000,
                seed_step=100,
                video=VideoDefaults(backend="mflux", frames=4, fps=8),
            ),
        ),
        characters=[Character(id="ada", name="Ada", description="a girl")],
        scenes=[Scene(id="town", setting="snowy square", lighting="dusk")],
        storyboard=[Shot(id="s01", scene="town", characters=["ada"], action="walks", frames=4)],
    )


class TestRenderStills:
    def test_dry_run_no_generator_and_one_result(self, tmp_path: Path) -> None:
        """render_stills --dry-run → one result per shot, generator NOT called."""
        manifest = _make_manifest(tmp_path)
        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            results = render_stills(manifest, tmp_path, ["s01"], _config(), dry_run=True)
            mock_gen.assert_not_called()
        assert len(results) == 1
        assert results[0].status == "planned"

    def test_render_updates_lockfile(self, tmp_path: Path) -> None:
        """A successful render writes a stills-ready entry to the lockfile."""
        from xgen.project.lockfile import load_lockfile

        manifest = _make_manifest(tmp_path)
        captured: list[GenerationRequest] = []
        with patch("xgen.generators.image.MFluxImageGenerator") as mock_gen:
            mock_gen.return_value.generate.side_effect = _fake_generate_factory(captured)
            results = render_stills(manifest, tmp_path, ["s01"], _config())

        assert results[0].status == "rendered"
        lockfile = load_lockfile(tmp_path)
        assert lockfile.shots["s01"].status == "stills-ready"
        assert lockfile.shots["s01"].still is not None
