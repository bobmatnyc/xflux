"""Tests for hash_clip and hash_film in xgen.project.hashing (P3 clip caching).

Why: Clip caching relies on stable, discriminating hashes: same inputs → same hash
     → skip generation; any changed input → new hash → regenerate. These tests
     verify both properties without touching a GPU.
What: Exercises hash_clip (sensitivity to still_hash, tiling, no_compile,
     filtergraph, video params) and hash_film (sensitivity to clip order, fps).
Test: See individual test docstrings. All offline, no model imports.
"""

from __future__ import annotations

from xgen.project.hashing import hash_clip, hash_film, hash_short
from xgen.project.resolve import ResolvedShot


def _make_resolved(
    *,
    shot_id: str = "s01",
    video_backend: str = "wan",
    video_frames: int = 16,
    video_fps: int = 12,
    width: int = 832,
    height: int = 480,
) -> ResolvedShot:
    """Construct a minimal ResolvedShot for clip-hashing tests."""
    return ResolvedShot(
        shot_id=shot_id,
        shot_index=0,
        scene_id="town",
        character_ids=["ada"],
        model="zimage-turbo",
        edit_model="qwen-edit",
        width=width,
        height=height,
        seed=1000,
        video_backend=video_backend,
        video_frames=video_frames,
        video_fps=video_fps,
        prompt="a red fox in snow",
        ref_paths=[],
        ref_strength=0.75,
    )


# ---------------------------------------------------------------------------
# hash_clip — stability and sensitivity
# ---------------------------------------------------------------------------


class TestHashClip:
    def test_deterministic_same_inputs(self) -> None:
        """hash_clip with identical inputs produces the same hash both calls.

        Why: Non-determinism would cause spurious cache misses.
        """
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h1 = hash_clip(still, resolved, tiling=False, no_compile=False, filtergraph="")
        h2 = hash_clip(still, resolved, tiling=False, no_compile=False, filtergraph="")
        assert h1 == h2

    def test_starts_with_sha256_prefix(self) -> None:
        """hash_clip result is prefixed with 'sha256:'."""
        resolved = _make_resolved()
        h = hash_clip("sha256:" + "b" * 64, resolved)
        assert h.startswith("sha256:")

    def test_sensitive_to_still_hash(self) -> None:
        """Different still_hash → different clip hash."""
        resolved = _make_resolved()
        h1 = hash_clip("sha256:" + "a" * 64, resolved)
        h2 = hash_clip("sha256:" + "b" * 64, resolved)
        assert h1 != h2

    def test_sensitive_to_tiling_flag(self) -> None:
        """tiling=True → different hash from tiling=False."""
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h_no_tiling = hash_clip(still, resolved, tiling=False)
        h_tiling = hash_clip(still, resolved, tiling=True)
        assert h_no_tiling != h_tiling

    def test_sensitive_to_no_compile_flag(self) -> None:
        """no_compile=True → different hash from no_compile=False."""
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h_compile = hash_clip(still, resolved, no_compile=False)
        h_no_compile = hash_clip(still, resolved, no_compile=True)
        assert h_compile != h_no_compile

    def test_sensitive_to_filtergraph(self) -> None:
        """Different filtergraph strings → different hashes."""
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h_empty = hash_clip(still, resolved, filtergraph="")
        h_fg = hash_clip(still, resolved, filtergraph="zoompan=z='1.0+0.01*on'")
        assert h_empty != h_fg

    def test_sensitive_to_video_frames(self) -> None:
        """Changing video_frames → different hash."""
        still = "sha256:" + "a" * 64
        r16 = _make_resolved(video_frames=16)
        r8 = _make_resolved(video_frames=8)
        assert hash_clip(still, r16) != hash_clip(still, r8)

    def test_sensitive_to_video_fps(self) -> None:
        """Changing video_fps → different hash."""
        still = "sha256:" + "a" * 64
        r12 = _make_resolved(video_fps=12)
        r24 = _make_resolved(video_fps=24)
        assert hash_clip(still, r12) != hash_clip(still, r24)

    def test_sensitive_to_video_backend(self) -> None:
        """Different video_backend (mflux vs wan) → different hash."""
        still = "sha256:" + "a" * 64
        r_wan = _make_resolved(video_backend="wan")
        r_mflux = _make_resolved(video_backend="mflux")
        assert hash_clip(still, r_wan) != hash_clip(still, r_mflux)

    def test_end_still_hash_empty_matches_no_param(self) -> None:
        """end_still_hash='' yields the SAME hash as not passing the param (backward compat).

        Why: Existing none/kenburns/wan callers must keep producing identical clip
             hashes so the interpolate addition does not invalidate cached clips.
        """
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h1 = hash_clip(still, resolved)
        h2 = hash_clip(still, resolved, end_still_hash="")
        assert h1 == h2

    def test_sensitive_to_end_still_hash(self) -> None:
        """A non-empty end_still_hash changes the clip hash and discriminates values."""
        resolved = _make_resolved()
        still = "sha256:" + "a" * 64
        h_empty = hash_clip(still, resolved, end_still_hash="")
        h_a = hash_clip(still, resolved, end_still_hash="sha256:" + "e" * 64)
        h_b = hash_clip(still, resolved, end_still_hash="sha256:" + "f" * 64)
        assert h_a != h_empty
        assert h_a != h_b

    def test_hash_short_works_on_clip_hash(self) -> None:
        """hash_short extracts first 8 hex chars from a clip hash."""
        resolved = _make_resolved()
        h = hash_clip("sha256:" + "c" * 64, resolved)
        short = hash_short(h)
        assert len(short) == 8
        # short must be a prefix of the hex digest portion
        hex_part = h.removeprefix("sha256:")
        assert hex_part.startswith(short)


# ---------------------------------------------------------------------------
# hash_film — stability and sensitivity
# ---------------------------------------------------------------------------


class TestHashFilm:
    def test_deterministic_same_inputs(self) -> None:
        """hash_film with identical inputs produces the same hash both calls."""
        hashes = ["sha256:" + "a" * 64, "sha256:" + "b" * 64]
        assert hash_film(hashes, 24) == hash_film(hashes, 24)

    def test_starts_with_sha256_prefix(self) -> None:
        """hash_film result is prefixed with 'sha256:'."""
        h = hash_film(["sha256:" + "a" * 64], 12)
        assert h.startswith("sha256:")

    def test_sensitive_to_clip_order(self) -> None:
        """Reordering clip hashes → different film hash.

        Why: Storyboard order is load-bearing; swapping clips changes the film.
        """
        h_a = "sha256:" + "a" * 64
        h_b = "sha256:" + "b" * 64
        film_ab = hash_film([h_a, h_b], 24)
        film_ba = hash_film([h_b, h_a], 24)
        assert film_ab != film_ba

    def test_sensitive_to_adding_clip(self) -> None:
        """Adding a clip hash → different film hash."""
        h_a = "sha256:" + "a" * 64
        h_b = "sha256:" + "b" * 64
        film_one = hash_film([h_a], 24)
        film_two = hash_film([h_a, h_b], 24)
        assert film_one != film_two

    def test_sensitive_to_fps(self) -> None:
        """Different fps → different film hash."""
        hashes = ["sha256:" + "a" * 64]
        assert hash_film(hashes, 12) != hash_film(hashes, 24)

    def test_empty_clip_list(self) -> None:
        """hash_film with empty list produces a valid sha256 string (edge case)."""
        h = hash_film([], 24)
        assert h.startswith("sha256:")
        assert len(h) == len("sha256:") + 64
