"""Lockfile read/write and shot status classification.

Why: The lockfile (xgen-project.lock.json) is the machine-owned record of
     what the pipeline has actually produced. Reading it is how status reports
     freshness, and writing it is how render records completion.
What: LockFile and ShotLockEntry are pydantic models for the JSON file.
     load_lockfile reads (or creates an empty) lockfile. save_lockfile writes.
     classify_shot compares current resolved hash to the lockfile entry and
     checks artifact existence to return one of the ShotStatus literals.
Test: load_lockfile on a missing file returns an empty LockFile.
     save_lockfile then load_lockfile round-trips correctly.
     classify_shot with no entry returns "planned".
     classify_shot with matching hash and no artifact returns "planned"
     (no artifacts in P1).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from xgen.project.hashing import hashes_match

#: Lockfile filename relative to the project root.
LOCKFILE_FILENAME: str = "xgen-project.lock.json"

#: Per-shot pipeline status values.
ShotStatus = Literal["planned", "stills-ready", "video-ready", "stale", "error"]


# ---------------------------------------------------------------------------
# Pydantic models for the lockfile
# ---------------------------------------------------------------------------


class ShotArtifact(BaseModel):
    """Path + hash for a generated artifact (still or clip).

    Why: Carries enough info for status to verify existence and staleness.
    What: path is relative to project root. hash is the full "sha256:..." string.
    Test: ShotArtifact(path=Path("output/stills/s01.png"), hash="sha256:ab12").
    """

    path: Path
    hash: str
    seed: int | None = None


class ShotLockEntry(BaseModel):
    """Lockfile record for one shot (planned intent + optional rendered artifacts).

    Why: Persists the resolved hash and seed so status can detect staleness
         without re-resolving the full manifest every time.
    What: planned_hash is the hash at plan/render time. still/clip are absent
         until artifacts are produced (P2/P3). rendered_at is set after render.
    Test: ShotLockEntry(planned_hash="sha256:...", planned_seed=1000);
         assert .status == "planned" and .still is None.
    """

    planned_hash: str = ""
    planned_seed: int = 0
    status: ShotStatus = "planned"
    still: ShotArtifact | None = None
    clip: ShotArtifact | None = None
    end_still: ShotArtifact | None = None
    rendered_at: str | None = None


class LockFile(BaseModel):
    """Root lockfile model (xgen-project.lock.json).

    Why: Single typed representation of the lockfile so loaders and writers
         share a contract.
    What: version matches the manifest schema version. shots maps shot id to
         ShotLockEntry. film holds the assembled film artifact when available.
    Test: LockFile(); assert .version == 1 and .shots == {}.
    """

    version: int = 1
    generated_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    shots: dict[str, ShotLockEntry] = Field(default_factory=dict)
    film: ShotArtifact | None = None


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------


def load_lockfile(project_root: Path) -> LockFile:
    """Load the lockfile from project_root, or return an empty LockFile.

    Why: An absent lockfile is valid (nothing has been planned/rendered yet);
         returning an empty object lets callers treat it uniformly.
    What: Reads LOCKFILE_FILENAME from project_root (if it exists), parses JSON,
         validates via LockFile.model_validate. Returns LockFile() on absence.
         Raises ValueError on corrupt JSON (not ProjectError — callers decide).
    Test: load_lockfile(tmp_path) with no file returns LockFile() with shots=={}.
         Write a valid lockfile; load_lockfile returns populated LockFile.
    """
    path = project_root / LOCKFILE_FILENAME
    if not path.exists():
        return LockFile()
    raw_text = path.read_text(encoding="utf-8")
    data: Any = json.loads(raw_text)
    return LockFile.model_validate(data)


def save_lockfile(lockfile: LockFile, project_root: Path) -> None:
    """Write the lockfile to project_root/xgen-project.lock.json.

    Why: Persists the pipeline state after plan or render so subsequent
         commands can observe it without re-computing everything.
    What: Serialises via model_dump(mode='json', exclude_none=True), then
         dumps as pretty-printed JSON (2-space indent). Creates parent dir.
    Test: save_lockfile(lf, tmp_path); assert LOCKFILE_FILENAME exists.
         load_lockfile round-trips correctly (no data loss).
    """
    lockfile = lockfile.model_copy(
        update={"generated_at": datetime.now(UTC).isoformat(timespec="seconds")}
    )
    path = project_root / LOCKFILE_FILENAME
    project_root.mkdir(parents=True, exist_ok=True)
    data = lockfile.model_dump(mode="json", exclude_none=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Status classification
# ---------------------------------------------------------------------------


def classify_shot(
    current_hash: str,
    entry: ShotLockEntry | None,
    project_root: Path,
) -> tuple[ShotStatus, str]:
    """Classify a shot's pipeline status from its current hash and lockfile entry.

    Why: Centralises the fresh/stale/planned decision so plan, status, and
         render all apply the same logic.
    What: Returns (status, reason) where reason is a human-readable explanation
         for agents to surface.
         - No entry → ("planned", "no lockfile entry; not yet planned or rendered")
         - Entry hash mismatch → ("stale", "input hash changed: <detail>")
         - Entry hash matches, still absent → ("planned", "inputs stable; stills not rendered")
         - Entry hash matches, still present, clip absent → ("stills-ready", ...)
         - Entry hash matches, both present → ("video-ready", ...)
    Test: classify_shot("sha256:abc", None, ...) → ("planned", ...).
         Give entry with different hash → ("stale", ...).
         Give entry with matching hash, no still file → ("planned", ...).
    """
    if entry is None:
        return "planned", "no lockfile entry; not yet planned or rendered"

    if not entry.planned_hash or not hashes_match(entry.planned_hash, current_hash):
        return (
            "stale",
            f"input hash changed (planned={entry.planned_hash[:16]}... "
            f"current={current_hash[:16]}...)",
        )

    # Hash matches — check artifact existence.
    still_exists = entry.still is not None and (project_root / entry.still.path).exists()
    clip_exists = entry.clip is not None and (project_root / entry.clip.path).exists()

    if not still_exists:
        return "planned", "inputs stable; stills not yet rendered"

    if not clip_exists:
        return "stills-ready", "still rendered; video clip not yet produced"

    return "video-ready", "still and clip both present and up-to-date"


def update_lockfile_from_plan(
    lockfile: LockFile,
    shot_id: str,
    planned_hash: str,
    planned_seed: int,
) -> LockFile:
    """Record a planned hash and seed for a shot in the lockfile.

    Why: The plan command writes intended state so status can immediately
         report the planned hash without requiring a render.
    What: Creates or updates the ShotLockEntry for shot_id with the given
         hash and seed, preserving any existing artifact entries (still/clip).
         Returns a new LockFile (does not mutate the input).
    Test: update_lockfile_from_plan(LockFile(), "s01", "sha256:abc", 1000);
         assert lockfile.shots["s01"].planned_hash == "sha256:abc".
    """
    existing = lockfile.shots.get(shot_id, ShotLockEntry())
    updated_entry = existing.model_copy(
        update={"planned_hash": planned_hash, "planned_seed": planned_seed}
    )
    new_shots = dict(lockfile.shots)
    new_shots[shot_id] = updated_entry
    return lockfile.model_copy(update={"shots": new_shots})


def update_lockfile_after_still(
    lockfile: LockFile,
    shot_id: str,
    still_artifact: ShotArtifact,
) -> LockFile:
    """Record a rendered still artifact in the lockfile and flip status to stills-ready.

    Why: The orchestrator calls this after each successful still generation so
         subsequent status checks immediately see the correct artifact and hash.
    What: Creates or updates the ShotLockEntry for shot_id with:
         - still = still_artifact
         - status = "stills-ready"
         - rendered_at = UTC now (ISO seconds)
         Preserves planned_hash, planned_seed, and any existing clip entry.
         Returns a new LockFile (does not mutate the input).
    Test: update_lockfile_after_still(LockFile(), "s01", artifact);
         assert lockfile.shots["s01"].status == "stills-ready".
         assert lockfile.shots["s01"].still == artifact.
         assert lockfile.shots["s01"].rendered_at is not None.
         Existing planned_hash is preserved after update.
    """
    existing = lockfile.shots.get(shot_id, ShotLockEntry())
    updated_entry = existing.model_copy(
        update={
            "still": still_artifact,
            "status": "stills-ready",
            "rendered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    new_shots = dict(lockfile.shots)
    new_shots[shot_id] = updated_entry
    return lockfile.model_copy(update={"shots": new_shots})


def update_lockfile_after_clip(
    lockfile: LockFile,
    shot_id: str,
    clip_artifact: ShotArtifact,
) -> LockFile:
    """Record a rendered clip artifact in the lockfile and advance status to video-ready.

    Why: The clip orchestrator calls this after each successful clip generation so
         subsequent status checks and assemble see the correct artifact immediately.
    What: Creates or updates the ShotLockEntry for shot_id with:
         - clip = clip_artifact
         - status = "video-ready"
         - rendered_at = UTC now (ISO seconds)
         Preserves planned_hash, planned_seed, and the existing still entry.
         Returns a new LockFile (does not mutate the input).
    Test: update_lockfile_after_clip(LockFile(), "s01", artifact);
         assert lockfile.shots["s01"].status == "video-ready".
         assert lockfile.shots["s01"].clip == artifact.
         Existing planned_hash and still are preserved after update.
    """
    existing = lockfile.shots.get(shot_id, ShotLockEntry())
    updated_entry = existing.model_copy(
        update={
            "clip": clip_artifact,
            "status": "video-ready",
            "rendered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    new_shots = dict(lockfile.shots)
    new_shots[shot_id] = updated_entry
    return lockfile.model_copy(update={"shots": new_shots})


def update_lockfile_after_end_still(
    lockfile: LockFile,
    shot_id: str,
    artifact: ShotArtifact,
) -> LockFile:
    """Record the rendered end-still artifact for an interpolate shot in the lockfile.

    Why: The interpolate motion tier renders a second ("end") still inline; persisting
         it means subsequent runs reuse it (cache hit) instead of re-generating, and the
         clip hash can fold its content hash in for staleness detection.
    What: Creates or updates the ShotLockEntry for shot_id with end_still = artifact.
         Preserves planned_hash, planned_seed, status, still, clip, and rendered_at.
         Returns a new LockFile (does not mutate the input).
    Test: update_lockfile_after_end_still(LockFile(), "s01", artifact);
         assert lockfile.shots["s01"].end_still == artifact.
         Existing still and clip entries are preserved after the update.
    """
    existing = lockfile.shots.get(shot_id, ShotLockEntry())
    updated_entry = existing.model_copy(update={"end_still": artifact})
    new_shots = dict(lockfile.shots)
    new_shots[shot_id] = updated_entry
    return lockfile.model_copy(update={"shots": new_shots})


def update_lockfile_after_film(
    lockfile: LockFile,
    film_artifact: ShotArtifact,
) -> LockFile:
    """Record the assembled film artifact in the lockfile.

    Why: Persists the film path and hash so subsequent assemble runs detect
         freshness and agents can locate the film file without scanning the
         filesystem.
    What: Sets lockfile.film = film_artifact. Returns a new LockFile
         (does not mutate the input). Does not change per-shot entries.
    Test: update_lockfile_after_film(LockFile(), artifact);
         assert lockfile.film == artifact.
         Existing shots are preserved after update.
    """
    return lockfile.model_copy(update={"film": film_artifact})


def record_render_failure(
    lockfile: LockFile,
    shot_id: str,
) -> LockFile:
    """Record a render failure in the lockfile for shot_id.

    Why: Tracking failures in the lockfile lets status report per-shot errors
         without re-attempting the full render pipeline.
    What: Creates or updates the ShotLockEntry with status="error" and
         rendered_at=UTC now. Preserves planned_hash, planned_seed, still, clip.
         Returns a new LockFile (does not mutate the input).
    Test: record_render_failure(LockFile(), "s01");
         assert lockfile.shots["s01"].status == "error".
         Existing planned_hash and still are preserved.
    """
    existing = lockfile.shots.get(shot_id, ShotLockEntry())
    updated_entry = existing.model_copy(
        update={
            "status": "error",
            "rendered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    new_shots = dict(lockfile.shots)
    new_shots[shot_id] = updated_entry
    return lockfile.model_copy(update={"shots": new_shots})
