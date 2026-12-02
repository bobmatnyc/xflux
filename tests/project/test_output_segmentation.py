"""Tests for xgen.project.output — path resolution and .gitignore management.

Why: Output segmentation (descriptors vs binaries) is a critical layout decision;
     incorrect path resolution would scatter renders in wrong directories or fail
     to gitignore large binaries.
What: Tests binary_dir_for(), descriptor_dir_for(), still_path(), clip_path(),
     descriptor_path(), film_path(), generate_gitignore_entries(),
     update_gitignore(), and the preview flag on path helpers.
Test: Call each function with None and explicit OutputConfig; assert returned paths.
     Call update_gitignore twice; assert idempotent.
"""

from __future__ import annotations

from pathlib import Path

from xgen.project.output import (
    _GITIGNORE_BINARY_MARKER,
    binary_dir_for,
    clip_path,
    descriptor_dir_for,
    descriptor_path,
    film_path,
    generate_gitignore_entries,
    still_path,
    update_gitignore,
)
from xgen.project.schema import OutputConfig

# ---------------------------------------------------------------------------
# binary_dir_for
# ---------------------------------------------------------------------------


class TestBinaryDirFor:
    """binary_dir_for resolves the binary output directory."""

    def test_default_is_project_root_output(self, tmp_path: Path) -> None:
        """With no OutputConfig, binary dir is project_root/output.

        Why: The default layout puts all binaries under output/ in the project root.
        What: binary_dir_for(root, None) == root/"output".
        Test: assert returned path == tmp_path / "output".
        """
        assert binary_dir_for(tmp_path, None) == tmp_path / "output"

    def test_explicit_binary_dir_used(self, tmp_path: Path) -> None:
        """An explicit binary_dir in OutputConfig overrides the default.

        Why: Users may want binaries on a separate drive for space reasons.
        What: OutputConfig(binary_dir=Path("/ssd1")) → binary_dir_for returns /ssd1.
        Test: assert returned path == Path("/ssd1").
        """
        cfg = OutputConfig(binary_dir=Path("/ssd1"))
        assert binary_dir_for(tmp_path, cfg) == Path("/ssd1")

    def test_empty_output_config_uses_default(self, tmp_path: Path) -> None:
        """OutputConfig with no binary_dir set still uses default.

        Why: OutputConfig() is valid; it should not override the default.
        What: OutputConfig() has binary_dir=None → default applies.
        Test: assert returned path == tmp_path / "output".
        """
        cfg = OutputConfig()
        assert binary_dir_for(tmp_path, cfg) == tmp_path / "output"


# ---------------------------------------------------------------------------
# descriptor_dir_for
# ---------------------------------------------------------------------------


class TestDescriptorDirFor:
    """descriptor_dir_for resolves the descriptor (JSON sidecar) directory."""

    def test_default_is_project_root(self, tmp_path: Path) -> None:
        """With no OutputConfig, descriptor dir is the project root.

        Why: Descriptor JSONs live alongside the manifest (version-controlled).
        What: descriptor_dir_for(root, None) == root.
        Test: assert returned path == tmp_path.
        """
        assert descriptor_dir_for(tmp_path, None) == tmp_path

    def test_explicit_descriptor_dir(self, tmp_path: Path) -> None:
        """An explicit descriptor_dir in OutputConfig is used.

        Why: Advanced setups may redirect descriptors.
        What: OutputConfig(descriptor_dir=Path("/desc")) → returns /desc.
        Test: assert returned path == Path("/desc").
        """
        cfg = OutputConfig(descriptor_dir=Path("/desc"))
        assert descriptor_dir_for(tmp_path, cfg) == Path("/desc")


# ---------------------------------------------------------------------------
# still_path
# ---------------------------------------------------------------------------


class TestStillPath:
    """still_path returns canonical PNG path for a shot."""

    def test_default_still_path(self, tmp_path: Path) -> None:
        """Default still path is binary_dir/stills/shot_hash.png.

        Why: Deterministic path allows status check without reading lockfile.
        What: still_path("s01", "ab12", root) == root/output/stills/s01_ab12.png.
        Test: assert returned path ends with "stills/s01_ab12.png".
        """
        p = still_path("s01", "ab12cd34", tmp_path)
        assert p == tmp_path / "output" / "stills" / "s01_ab12cd34.png"

    def test_preview_still_path(self, tmp_path: Path) -> None:
        """Preview still path uses 'previews' subdirectory.

        Why: Preview renders are separate from production renders.
        What: still_path(..., preview=True) → binary_dir/previews/...
        Test: assert returned path contains "previews".
        """
        p = still_path("s01", "ab12cd34", tmp_path, preview=True)
        assert p == tmp_path / "output" / "previews" / "s01_ab12cd34.png"

    def test_custom_binary_dir(self, tmp_path: Path) -> None:
        """Custom binary_dir in OutputConfig is respected.

        Why: Binaries may be on a different drive.
        What: OutputConfig(binary_dir=Path("/ssd")) → still goes to /ssd/stills/...
        Test: assert str(p).startswith("/ssd/stills/").
        """
        cfg = OutputConfig(binary_dir=Path("/ssd"))
        p = still_path("s01", "ab12", tmp_path, cfg)
        assert str(p) == "/ssd/stills/s01_ab12.png"


# ---------------------------------------------------------------------------
# clip_path
# ---------------------------------------------------------------------------


class TestClipPath:
    """clip_path returns canonical MP4 path for a shot clip."""

    def test_default_clip_path(self, tmp_path: Path) -> None:
        """Default clip path is binary_dir/clips/shot_hash.mp4.

        Why: Consistent clip naming alongside stills.
        What: clip_path("s01", "ab12", root) == root/output/clips/s01_ab12.mp4.
        Test: assert returned path ends with "clips/s01_ab12.mp4".
        """
        p = clip_path("s01", "ab12cd34", tmp_path)
        assert p == tmp_path / "output" / "clips" / "s01_ab12cd34.mp4"

    def test_preview_clip_path(self, tmp_path: Path) -> None:
        """Preview clip path uses 'preview_clips' subdirectory.

        Why: Separate from production clips so they don't collide.
        What: clip_path(..., preview=True) → binary_dir/preview_clips/...
        Test: assert "preview_clips" in str(p).
        """
        p = clip_path("s01", "ab12", tmp_path, preview=True)
        assert "preview_clips" in str(p)
        assert p.suffix == ".mp4"


# ---------------------------------------------------------------------------
# descriptor_path
# ---------------------------------------------------------------------------


class TestDescriptorPath:
    """descriptor_path returns canonical JSON sidecar path."""

    def test_default_descriptor_path(self, tmp_path: Path) -> None:
        """Descriptor path is descriptor_dir/descriptors/shot_id.json.

        Why: Descriptors live under descriptors/ near the manifest.
        What: descriptor_path("s01", root) == root/descriptors/s01.json.
        Test: assert returned path == tmp_path / "descriptors" / "s01.json".
        """
        p = descriptor_path("s01", tmp_path)
        assert p == tmp_path / "descriptors" / "s01.json"

    def test_custom_descriptor_dir(self, tmp_path: Path) -> None:
        """Custom descriptor_dir is respected.

        Why: Advanced setups may redirect descriptors.
        What: OutputConfig(descriptor_dir=/d) → /d/descriptors/s01.json.
        Test: assert str(p).startswith("/d/descriptors/").
        """
        cfg = OutputConfig(descriptor_dir=Path("/d"))
        p = descriptor_path("s01", tmp_path, cfg)
        assert str(p) == "/d/descriptors/s01.json"


# ---------------------------------------------------------------------------
# film_path
# ---------------------------------------------------------------------------


class TestFilmPath:
    """film_path returns the canonical assembled film path."""

    def test_default_film_path(self, tmp_path: Path) -> None:
        """Default film path is binary_dir/film/project_name.mp4.

        Why: Film is a binary artifact; it belongs under binary_dir.
        What: film_path("my-film", root) == root/output/film/my-film.mp4.
        Test: assert returned path == tmp_path / "output" / "film" / "my-film.mp4".
        """
        p = film_path("my-film", tmp_path)
        assert p == tmp_path / "output" / "film" / "my-film.mp4"


# ---------------------------------------------------------------------------
# generate_gitignore_entries
# ---------------------------------------------------------------------------


class TestGenerateGitignoreEntries:
    """generate_gitignore_entries produces correct gitignore block."""

    def test_contains_output_pattern(self, tmp_path: Path) -> None:
        """Default config produces 'output/' pattern.

        Why: The binary dir must be gitignored to prevent accidental commits.
        What: generate_gitignore_entries(root, None) contains "output/".
        Test: assert "output/" in entries.
        """
        entries = generate_gitignore_entries(tmp_path, None)
        assert "output/" in entries

    def test_contains_marker_line(self, tmp_path: Path) -> None:
        """The gitignore block starts with the xgen marker comment.

        Why: The marker allows idempotent updates — existing block is replaced.
        What: entries starts with _GITIGNORE_BINARY_MARKER.
        Test: assert marker in entries.
        """
        entries = generate_gitignore_entries(tmp_path, None)
        assert _GITIGNORE_BINARY_MARKER in entries

    def test_contains_candidates_pattern(self, tmp_path: Path) -> None:
        """candidates/ is included for transient character adjust files.

        Why: character adjust writes candidate stills to candidates/ which must
             not be committed.
        What: entries contains "candidates/".
        Test: assert "candidates/" in entries.
        """
        entries = generate_gitignore_entries(tmp_path, None)
        assert "candidates/" in entries

    def test_absolute_binary_dir_uses_absolute_pattern(self, tmp_path: Path) -> None:
        """When binary_dir is outside project_root, absolute pattern is used.

        Why: Relative path fails for external drives; absolute is still locally
             effective even if not portable.
        What: binary_dir=/ssd1 outside /tmp → pattern is "/ssd1/".
        Test: assert "/ssd1/" in entries.
        """
        cfg = OutputConfig(binary_dir=Path("/ssd1"))
        entries = generate_gitignore_entries(tmp_path, cfg)
        assert "/ssd1/" in entries


# ---------------------------------------------------------------------------
# update_gitignore — idempotency
# ---------------------------------------------------------------------------


class TestUpdateGitignore:
    """update_gitignore writes and idempotently updates .gitignore."""

    def test_creates_gitignore_when_absent(self, tmp_path: Path) -> None:
        """update_gitignore creates .gitignore if it doesn't exist.

        Why: New projects have no .gitignore; the function must create one.
        What: Call update_gitignore on empty tmp_path; assert .gitignore created.
        Test: (tmp_path / ".gitignore").exists() and "output/" in content.
        """
        update_gitignore(tmp_path)
        gitignore = tmp_path / ".gitignore"
        assert gitignore.exists()
        content = gitignore.read_text()
        assert "output/" in content

    def test_idempotent_on_empty_gitignore(self, tmp_path: Path) -> None:
        """Calling update_gitignore twice produces same content.

        Why: Agent workflows may call init multiple times; result must be stable.
        What: Call twice; assert .gitignore content is the same both times.
        Test: content after second call == content after first call.
        """
        update_gitignore(tmp_path)
        first = (tmp_path / ".gitignore").read_text()
        update_gitignore(tmp_path)
        second = (tmp_path / ".gitignore").read_text()
        assert first == second

    def test_appends_to_existing_gitignore(self, tmp_path: Path) -> None:
        """Pre-existing .gitignore content is preserved.

        Why: Users may have existing gitignore entries (e.g. .DS_Store).
        What: Write existing content first; call update_gitignore; assert both present.
        Test: ".DS_Store" and "output/" both in final content.
        """
        gi = tmp_path / ".gitignore"
        gi.write_text(".DS_Store\n__pycache__/\n")
        update_gitignore(tmp_path)
        content = gi.read_text()
        assert ".DS_Store" in content
        assert "output/" in content

    def test_replaces_existing_block_not_duplicates(self, tmp_path: Path) -> None:
        """Re-running update_gitignore replaces the existing block, not duplicates.

        Why: Duplicate gitignore entries are harmless but messy; idempotency means
             exactly one block.
        What: Call update_gitignore twice; count marker occurrences in final file.
        Test: content.count(_GITIGNORE_BINARY_MARKER) == 1.
        """
        update_gitignore(tmp_path)
        update_gitignore(tmp_path)
        content = (tmp_path / ".gitignore").read_text()
        assert content.count(_GITIGNORE_BINARY_MARKER) == 1

    def test_existing_gitignore_without_marker_gets_block_appended(self, tmp_path: Path) -> None:
        """Pre-existing .gitignore without our marker gets our block appended.

        Why: First-time call on an existing project appends without destroying.
        What: Write non-xgen gitignore; call update_gitignore; both sections present.
        Test: ".DS_Store" and _GITIGNORE_BINARY_MARKER both in result.
        """
        gi = tmp_path / ".gitignore"
        gi.write_text("# project ignores\n.DS_Store\n")
        update_gitignore(tmp_path)
        content = gi.read_text()
        assert ".DS_Store" in content
        assert _GITIGNORE_BINARY_MARKER in content


# ---------------------------------------------------------------------------
# Preview paths with explicit OutputConfig
# ---------------------------------------------------------------------------


class TestPreviewPaths:
    """Preview mode paths are separate from production paths."""

    def test_preview_and_production_paths_differ(self, tmp_path: Path) -> None:
        """still_path with preview=True and preview=False return different paths.

        Why: Preview renders must not overwrite production stills.
        What: Compare still_path(..., preview=False) vs still_path(..., preview=True).
        Test: assert p_prod != p_prev.
        """
        p_prod = still_path("s01", "ab12", tmp_path)
        p_prev = still_path("s01", "ab12", tmp_path, preview=True)
        assert p_prod != p_prev

    def test_preview_clip_and_production_clip_differ(self, tmp_path: Path) -> None:
        """clip_path with preview=True and preview=False return different paths.

        Why: Preview clips must not replace production clips.
        What: Compare clip_path(..., preview=False) vs clip_path(..., preview=True).
        Test: assert p_prod != p_prev.
        """
        p_prod = clip_path("s01", "ab12", tmp_path)
        p_prev = clip_path("s01", "ab12", tmp_path, preview=True)
        assert p_prod != p_prev
