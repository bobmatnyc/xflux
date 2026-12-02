"""Tests for xgen.project.lockfile — read/write and shot status classification.

Why: The lockfile is the machine-owned state record; correct round-trip and
     status classification are essential for idempotency.
What: Tests load/save round-trip, empty lockfile behaviour, status classification
     (planned/stale/stills-ready/video-ready), and update helpers.
Test: See individual test docstrings.
"""

from __future__ import annotations

import json
from pathlib import Path

from xgen.project.lockfile import (
    LOCKFILE_FILENAME,
    LockFile,
    ShotArtifact,
    ShotLockEntry,
    classify_shot,
    load_lockfile,
    record_render_failure,
    save_lockfile,
    update_lockfile_after_end_still,
    update_lockfile_after_still,
    update_lockfile_from_plan,
)


class TestLoadSaveLockfile:
    def test_load_missing_file_returns_empty(self, tmp_path: Path) -> None:
        """load_lockfile on a non-existent file returns an empty LockFile."""
        lf = load_lockfile(tmp_path)
        assert lf.shots == {}
        assert lf.version == 1

    def test_round_trip(self, tmp_path: Path) -> None:
        """save_lockfile → load_lockfile preserves all data."""
        lf = LockFile(
            shots={
                "s01": ShotLockEntry(
                    planned_hash="sha256:abc123",
                    planned_seed=1000,
                    status="planned",
                )
            }
        )
        save_lockfile(lf, tmp_path)
        restored = load_lockfile(tmp_path)
        assert "s01" in restored.shots
        assert restored.shots["s01"].planned_hash == "sha256:abc123"
        assert restored.shots["s01"].planned_seed == 1000

    def test_lockfile_filename(self, tmp_path: Path) -> None:
        """Lockfile is written to LOCKFILE_FILENAME."""
        save_lockfile(LockFile(), tmp_path)
        assert (tmp_path / LOCKFILE_FILENAME).exists()

    def test_lockfile_is_valid_json(self, tmp_path: Path) -> None:
        """Written lockfile is valid JSON."""
        lf = LockFile(shots={"s01": ShotLockEntry(planned_hash="sha256:abc", planned_seed=1)})
        save_lockfile(lf, tmp_path)
        text = (tmp_path / LOCKFILE_FILENAME).read_text()
        data = json.loads(text)
        assert "shots" in data
        assert "s01" in data["shots"]

    def test_multiple_shots_round_trip(self, tmp_path: Path) -> None:
        """Multiple shots survive save/load."""
        lf = LockFile(
            shots={
                "s01": ShotLockEntry(planned_hash="sha256:aaa", planned_seed=1000),
                "s02": ShotLockEntry(planned_hash="sha256:bbb", planned_seed=1100),
                "s03": ShotLockEntry(planned_hash="sha256:ccc", planned_seed=1200),
            }
        )
        save_lockfile(lf, tmp_path)
        restored = load_lockfile(tmp_path)
        assert set(restored.shots.keys()) == {"s01", "s02", "s03"}

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        """save_lockfile creates missing parent directories."""
        nested = tmp_path / "deep" / "nested"
        save_lockfile(LockFile(), nested)
        assert (nested / LOCKFILE_FILENAME).exists()


class TestClassifyShot:
    def test_no_entry_returns_planned(self, tmp_path: Path) -> None:
        """No lockfile entry → ("planned", ...)."""
        status, reason = classify_shot("sha256:abc", None, tmp_path)
        assert status == "planned"
        assert "no lockfile entry" in reason.lower()

    def test_hash_mismatch_returns_stale(self, tmp_path: Path) -> None:
        """Different hash in lockfile → ("stale", ...)."""
        entry = ShotLockEntry(planned_hash="sha256:old", planned_seed=1000)
        status, reason = classify_shot("sha256:new", entry, tmp_path)
        assert status == "stale"
        assert "hash changed" in reason.lower()

    def test_matching_hash_no_still_returns_planned(self, tmp_path: Path) -> None:
        """Hash matches but no still artifact → ("planned", ...)."""
        entry = ShotLockEntry(planned_hash="sha256:abc123", planned_seed=1000)
        status, reason = classify_shot("sha256:abc123", entry, tmp_path)
        assert status == "planned"
        assert "still" in reason.lower()

    def test_matching_hash_with_still_no_clip(self, tmp_path: Path) -> None:
        """Hash matches, still exists, clip absent → ("stills-ready", ...)."""
        # Create the still artifact.
        still_path = tmp_path / "output" / "stills" / "s01.png"
        still_path.parent.mkdir(parents=True)
        still_path.write_bytes(b"stub")

        entry = ShotLockEntry(
            planned_hash="sha256:abc123",
            planned_seed=1000,
            status="stills-ready",
            still=ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:abc123"),
        )
        status, reason = classify_shot("sha256:abc123", entry, tmp_path)
        assert status == "stills-ready"

    def test_matching_hash_with_both_artifacts(self, tmp_path: Path) -> None:
        """Hash matches, both still and clip exist → ("video-ready", ...)."""
        still_path = tmp_path / "output" / "stills" / "s01.png"
        still_path.parent.mkdir(parents=True)
        still_path.write_bytes(b"stub")

        clip_path = tmp_path / "output" / "clips" / "s01.mp4"
        clip_path.parent.mkdir(parents=True)
        clip_path.write_bytes(b"stub")

        entry = ShotLockEntry(
            planned_hash="sha256:abc123",
            planned_seed=1000,
            status="video-ready",
            still=ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:abc123"),
            clip=ShotArtifact(path=Path("output/clips/s01.mp4"), hash="sha256:def456"),
        )
        status, reason = classify_shot("sha256:abc123", entry, tmp_path)
        assert status == "video-ready"

    def test_still_entry_but_file_missing_is_planned(self, tmp_path: Path) -> None:
        """Still path in lockfile but file deleted → ("planned", ...)."""
        entry = ShotLockEntry(
            planned_hash="sha256:abc123",
            planned_seed=1000,
            status="stills-ready",
            still=ShotArtifact(path=Path("output/stills/missing.png"), hash="sha256:abc123"),
        )
        status, reason = classify_shot("sha256:abc123", entry, tmp_path)
        assert status == "planned"

    def test_empty_planned_hash_treated_as_mismatch(self, tmp_path: Path) -> None:
        """Entry with empty planned_hash and a current hash → stale."""
        entry = ShotLockEntry(planned_hash="", planned_seed=0)
        status, reason = classify_shot("sha256:abc123", entry, tmp_path)
        assert status == "stale"


class TestUpdateLockfileFromPlan:
    def test_adds_new_entry(self) -> None:
        """update_lockfile_from_plan adds a new entry to an empty lockfile."""
        lf = LockFile()
        updated = update_lockfile_from_plan(lf, "s01", "sha256:abc", 1000)
        assert "s01" in updated.shots
        assert updated.shots["s01"].planned_hash == "sha256:abc"
        assert updated.shots["s01"].planned_seed == 1000

    def test_updates_existing_entry_preserves_artifacts(self) -> None:
        """Updating an existing entry preserves its still/clip fields."""
        still = ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:old_still")
        existing_entry = ShotLockEntry(
            planned_hash="sha256:old",
            planned_seed=999,
            still=still,
        )
        lf = LockFile(shots={"s01": existing_entry})
        updated = update_lockfile_from_plan(lf, "s01", "sha256:new", 1001)
        assert updated.shots["s01"].planned_hash == "sha256:new"
        assert updated.shots["s01"].planned_seed == 1001
        # Artifacts preserved.
        assert updated.shots["s01"].still is not None
        assert updated.shots["s01"].still.hash == "sha256:old_still"

    def test_does_not_mutate_original(self) -> None:
        """update_lockfile_from_plan returns a new LockFile, never mutates input."""
        lf = LockFile()
        _ = update_lockfile_from_plan(lf, "s01", "sha256:abc", 1000)
        assert "s01" not in lf.shots  # original unchanged

    def test_multiple_updates(self) -> None:
        """Multiple update calls build up a lockfile with all entries."""
        lf = LockFile()
        lf = update_lockfile_from_plan(lf, "s01", "sha256:aaa", 1000)
        lf = update_lockfile_from_plan(lf, "s02", "sha256:bbb", 1100)
        lf = update_lockfile_from_plan(lf, "s03", "sha256:ccc", 1200)
        assert set(lf.shots.keys()) == {"s01", "s02", "s03"}
        assert lf.shots["s02"].planned_seed == 1100


class TestUpdateLockfileAfterStill:
    def test_flips_status_and_records_still(self) -> None:
        """update_lockfile_after_still sets status=stills-ready + records the artifact."""
        artifact = ShotArtifact(path=Path("output/stills/s01_ab12.png"), hash="sha256:abc")
        updated = update_lockfile_after_still(LockFile(), "s01", artifact)
        assert updated.shots["s01"].status == "stills-ready"
        assert updated.shots["s01"].still == artifact
        assert updated.shots["s01"].rendered_at is not None

    def test_preserves_planned_hash(self) -> None:
        """Existing planned_hash/seed are preserved when recording the still."""
        existing = ShotLockEntry(planned_hash="sha256:planned", planned_seed=1234)
        lf = LockFile(shots={"s01": existing})
        artifact = ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:abc")
        updated = update_lockfile_after_still(lf, "s01", artifact)
        assert updated.shots["s01"].planned_hash == "sha256:planned"
        assert updated.shots["s01"].planned_seed == 1234

    def test_does_not_mutate_original(self) -> None:
        """The input lockfile is never mutated."""
        lf = LockFile()
        artifact = ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:abc")
        _ = update_lockfile_after_still(lf, "s01", artifact)
        assert "s01" not in lf.shots


class TestRecordRenderFailure:
    def test_sets_error_status(self) -> None:
        """record_render_failure sets status=error and a rendered_at timestamp."""
        updated = record_render_failure(LockFile(), "s01")
        assert updated.shots["s01"].status == "error"
        assert updated.shots["s01"].rendered_at is not None

    def test_preserves_existing_artifacts(self) -> None:
        """Existing planned_hash and still are preserved across a failure record."""
        still = ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:old")
        existing = ShotLockEntry(planned_hash="sha256:planned", planned_seed=7, still=still)
        lf = LockFile(shots={"s01": existing})
        updated = record_render_failure(lf, "s01")
        assert updated.shots["s01"].status == "error"
        assert updated.shots["s01"].planned_hash == "sha256:planned"
        assert updated.shots["s01"].still is not None


class TestEndStill:
    def test_default_end_still_is_none(self) -> None:
        """A fresh ShotLockEntry has end_still == None (interpolate tier opt-in)."""
        assert ShotLockEntry().end_still is None

    def test_update_records_end_still(self) -> None:
        """update_lockfile_after_end_still sets end_still and preserves other fields."""
        still = ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:start")
        existing = ShotLockEntry(planned_hash="sha256:planned", planned_seed=7, still=still)
        lf = LockFile(shots={"s01": existing})
        end = ShotArtifact(path=Path("output/stills/s01_end.png"), hash="sha256:end", seed=8)
        updated = update_lockfile_after_end_still(lf, "s01", end)
        assert updated.shots["s01"].end_still == end
        # Other fields preserved.
        assert updated.shots["s01"].planned_hash == "sha256:planned"
        assert updated.shots["s01"].still == still

    def test_does_not_mutate_original(self) -> None:
        """The input lockfile is not mutated by update_lockfile_after_end_still."""
        lf = LockFile()
        end = ShotArtifact(path=Path("output/stills/s01_end.png"), hash="sha256:end")
        _ = update_lockfile_after_end_still(lf, "s01", end)
        assert "s01" not in lf.shots

    def test_round_trip_preserves_end_still(self, tmp_path: Path) -> None:
        """save_lockfile → load_lockfile preserves the end_still artifact."""
        end = ShotArtifact(path=Path("output/stills/s01_end.png"), hash="sha256:end", seed=8)
        lf = LockFile(shots={"s01": ShotLockEntry(planned_hash="sha256:a", end_still=end)})
        save_lockfile(lf, tmp_path)
        reloaded = load_lockfile(tmp_path)
        assert reloaded.shots["s01"].end_still is not None
        assert reloaded.shots["s01"].end_still.hash == "sha256:end"

    def test_legacy_entry_without_end_still_loads(self, tmp_path: Path) -> None:
        """An entry written before end_still existed loads fine (default None)."""
        raw = {
            "version": 1,
            "shots": {"s01": {"planned_hash": "sha256:a", "planned_seed": 1, "status": "planned"}},
        }
        (tmp_path / LOCKFILE_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
        reloaded = load_lockfile(tmp_path)
        assert reloaded.shots["s01"].end_still is None
