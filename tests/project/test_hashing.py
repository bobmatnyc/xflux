"""Tests for xgen.project.hashing — content hash stability and staleness detection.

Why: Hashes are the core of idempotency: same inputs → same hash → skip render.
     Any non-determinism would cause spurious rebuilds; any miss would cause stale.
What: Tests hash stability (same inputs → same string), change detection (mutated
     field or updated ref → different hash), and short-hash helpers.
Test: See individual test docstrings.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

from xgen.project.hashing import hash_resolved_shot, hash_short, hashes_match
from xgen.project.resolve import ResolvedShot


def _make_resolved(
    shot_id: str = "s01",
    seed: int = 1000,
    width: int = 512,
    height: int = 512,
    model: str = "zimage-turbo",
    prompt: str = "a red fox in snow",
    ref_paths: list[Path] | None = None,
    ref_strength: float = 0.75,
    video_backend: str = "mflux",
    video_frames: int = 16,
    video_fps: int = 12,
    continuity_from: str | None = None,
    style_tokens: str = "",
) -> ResolvedShot:
    """Construct a ResolvedShot for hashing tests."""
    return ResolvedShot(
        shot_id=shot_id,
        shot_index=0,
        scene_id="town",
        character_ids=["ada"],
        model=model,
        edit_model="qwen-edit",
        width=width,
        height=height,
        seed=seed,
        video_backend=video_backend,
        video_frames=video_frames,
        video_fps=video_fps,
        prompt=prompt,
        ref_paths=ref_paths or [],
        ref_strength=ref_strength,
        continuity_from=continuity_from,
        style_tokens=style_tokens,
    )


class TestHashResolvedShot:
    def test_same_inputs_same_hash(self, tmp_path: Path) -> None:
        """Calling hash_resolved_shot twice with identical inputs returns the same hash."""
        r = _make_resolved()
        h1 = hash_resolved_shot(r, tmp_path)
        h2 = hash_resolved_shot(r, tmp_path)
        assert h1 == h2

    def test_hash_starts_with_sha256(self, tmp_path: Path) -> None:
        """Hash string always starts with 'sha256:'."""
        r = _make_resolved()
        h = hash_resolved_shot(r, tmp_path)
        assert h.startswith("sha256:")

    def test_different_seed_different_hash(self, tmp_path: Path) -> None:
        """Changing the seed produces a different hash."""
        r1 = _make_resolved(seed=1000)
        r2 = _make_resolved(seed=1001)
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_different_prompt_different_hash(self, tmp_path: Path) -> None:
        """Changing the prompt produces a different hash."""
        r1 = _make_resolved(prompt="fox in snow")
        r2 = _make_resolved(prompt="fox in rain")
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_different_model_different_hash(self, tmp_path: Path) -> None:
        """Changing the model produces a different hash."""
        r1 = _make_resolved(model="zimage-turbo")
        r2 = _make_resolved(model="dev")
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_different_dimensions_different_hash(self, tmp_path: Path) -> None:
        """Changing width/height produces a different hash."""
        r1 = _make_resolved(width=512, height=512)
        r2 = _make_resolved(width=512, height=768)
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_different_ref_strength_different_hash(self, tmp_path: Path) -> None:
        """Changing ref_strength produces a different hash."""
        r1 = _make_resolved(ref_strength=0.75)
        r2 = _make_resolved(ref_strength=0.5)
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_different_video_backend_different_hash(self, tmp_path: Path) -> None:
        """Changing video_backend produces a different hash."""
        r1 = _make_resolved(video_backend="mflux")
        r2 = _make_resolved(video_backend="wan")
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_continuity_from_affects_hash(self, tmp_path: Path) -> None:
        """Adding continuity_from changes the hash (chain dependency)."""
        r1 = _make_resolved(continuity_from=None)
        r2 = _make_resolved(continuity_from="s00")
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)

    def test_ref_file_mtime_affects_hash(self, tmp_path: Path) -> None:
        """Updating a ref file's mtime changes the hash (staleness detection)."""
        ref = tmp_path / "refs" / "ada.png"
        ref.parent.mkdir()
        ref.write_bytes(b"stub")

        r = _make_resolved(ref_paths=[Path("refs/ada.png")])
        h1 = hash_resolved_shot(r, tmp_path)

        # Touch the file to update mtime.
        import time

        time.sleep(0.01)
        ref.write_bytes(b"stub-updated")
        h2 = hash_resolved_shot(r, tmp_path)

        assert h1 != h2

    def test_missing_ref_file_stable(self, tmp_path: Path) -> None:
        """Missing ref file produces a stable hash (but different from present)."""
        r = _make_resolved(ref_paths=[Path("refs/ghost.png")])
        h1 = hash_resolved_shot(r, tmp_path)
        h2 = hash_resolved_shot(r, tmp_path)
        assert h1 == h2  # stable

    def test_missing_vs_present_ref_different_hash(self, tmp_path: Path) -> None:
        """Hash differs when the ref file is absent vs present."""
        ref = tmp_path / "refs" / "ada.png"
        ref.parent.mkdir()

        r = _make_resolved(ref_paths=[Path("refs/ada.png")])
        h_absent = hash_resolved_shot(r, tmp_path)

        ref.write_bytes(b"stub")
        h_present = hash_resolved_shot(r, tmp_path)

        assert h_absent != h_present

    def test_no_refs_stable_hash(self, tmp_path: Path) -> None:
        """Shot with no refs produces a stable hash."""
        r = _make_resolved(ref_paths=[])
        h1 = hash_resolved_shot(r, tmp_path)
        h2 = hash_resolved_shot(r, tmp_path)
        assert h1 == h2


class TestHashShort:
    def test_short_hash_length(self, tmp_path: Path) -> None:
        """hash_short returns exactly 8 characters."""
        r = _make_resolved()
        h = hash_resolved_shot(r, tmp_path)
        assert len(hash_short(h)) == 8

    def test_short_hash_is_prefix(self, tmp_path: Path) -> None:
        """hash_short is the first 8 hex chars after 'sha256:'."""
        r = _make_resolved()
        h = hash_resolved_shot(r, tmp_path)
        full_hex = h.removeprefix("sha256:")
        assert hash_short(h) == full_hex[:8]

    def test_short_hash_without_prefix(self) -> None:
        """hash_short works on a bare hex string (no 'sha256:' prefix)."""
        assert hash_short("abcdef1234567890") == "abcdef12"

    def test_short_hash_with_prefix(self) -> None:
        """hash_short strips 'sha256:' prefix before truncating."""
        assert hash_short("sha256:abcdef1234567890") == "abcdef12"


class TestP2ContentHashing:
    def test_ref_content_change_changes_hash(self, tmp_path: Path) -> None:
        """Changing a ref file's CONTENT changes the hash (content-based, P2)."""
        ref = tmp_path / "refs" / "ada.png"
        ref.parent.mkdir()
        ref.write_bytes(b"AAAA")
        r = _make_resolved(ref_paths=[Path("refs/ada.png")])
        h1 = hash_resolved_shot(r, tmp_path)

        ref.write_bytes(b"BBBB")
        h2 = hash_resolved_shot(r, tmp_path)
        assert h1 != h2

    def test_ref_same_content_same_hash_despite_mtime(self, tmp_path: Path) -> None:
        """Same bytes but a changed mtime → same hash (proves content-based, not mtime)."""
        ref = tmp_path / "refs" / "ada.png"
        ref.parent.mkdir()
        ref.write_bytes(b"SAME-CONTENT")
        r = _make_resolved(ref_paths=[Path("refs/ada.png")])
        h1 = hash_resolved_shot(r, tmp_path)

        # Bump mtime far into the future without touching the content.
        time.sleep(0.01)
        future = time.time() + 10_000
        os.utime(ref, (future, future))
        h2 = hash_resolved_shot(r, tmp_path)
        assert h1 == h2

    def test_variant_version_change_changes_hash(self, tmp_path: Path) -> None:
        """Bumping a character variant version invalidates the shot hash (P2)."""
        base = _make_resolved()
        r1 = replace(base, character_variant_versions={"ada": 1})
        r2 = replace(base, character_variant_versions={"ada": 2})
        assert hash_resolved_shot(r1, tmp_path) != hash_resolved_shot(r2, tmp_path)


class TestHashesMatch:
    def test_equal_hashes_match(self) -> None:
        """Identical hashes match."""
        assert hashes_match("sha256:abc123", "sha256:abc123")

    def test_different_hashes_no_match(self) -> None:
        """Different hashes do not match."""
        assert not hashes_match("sha256:abc123", "sha256:xyz789")

    def test_prefix_ignored_in_comparison(self) -> None:
        """'sha256:' prefix is stripped before comparison."""
        assert hashes_match("sha256:abc", "abc")
        assert hashes_match("abc", "sha256:abc")

    def test_case_insensitive(self) -> None:
        """Hash comparison is case-insensitive."""
        assert hashes_match("sha256:ABC", "sha256:abc")
