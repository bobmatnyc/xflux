"""Content-hash functions for shot inputs — used by plan/status for staleness detection.

Why: Idempotency requires knowing whether a shot's inputs have changed since it
     was last rendered. A stable hash over all inputs means: same inputs → same
     hash → skip; changed ref or param → new hash → rebuild.
What: hash_resolved_shot computes a SHA-256 over the resolved params + ref file
     content-based SHA-256 (each ref's bytes are hashed). Returns "sha256:<hex>"
     for the full hash and provides a short 8-char prefix for filenames.
     Phase 1b: includes camera spec, motion method, character variants, and
     keyframes in the hash so any of these changes invalidates the shot.
Test: hash_resolved_shot twice with the same inputs → same string.
     Mutate a field (e.g. seed) → different hash.
     Change a ref file's mtime → different hash.
     hash_short is the first 8 chars of the hex digest.
     Change camera.size → different hash.
     Change motion_method → different hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from xgen.project.resolve import ResolvedShot


def _camera_to_canonical(resolved: ResolvedShot) -> str:
    """Serialise the camera spec to a deterministic canonical string.

    Why: CameraSpec is a pydantic model; we need a stable serialisation for
         hashing that doesn't depend on object identity or field ordering.
    What: Uses model_dump(mode='json', exclude_none=True) sorted by key to
         produce a deterministic JSON string. Returns "" if camera is None.
    Test: Two CameraSpec objects with same fields → same canonical string.
         camera=None → "".
    """
    if resolved.camera is None:
        return ""
    # model_dump produces a dict; json.dumps with sort_keys ensures stability.
    cam_dict: dict[str, Any] = resolved.camera.model_dump(mode="json", exclude_none=True)
    return json.dumps(cam_dict, sort_keys=True, ensure_ascii=True)


def _keyframes_to_canonical(resolved: ResolvedShot) -> str:
    """Serialise keyframes to a deterministic canonical string for hashing.

    Why: Keyframes (start/end pose/camera) affect the still render; must be
         part of the hash so keyframe changes invalidate the cached still.
    What: model_dump with sorted keys. Returns "" if keyframes is None.
    Test: Two Keyframes objects with same fields → same string.
         keyframes=None → "".
    """
    if resolved.keyframes is None:
        return ""
    kf_dict: dict[str, Any] = resolved.keyframes.model_dump(mode="json", exclude_none=True)
    return json.dumps(kf_dict, sort_keys=True, ensure_ascii=True)


def hash_resolved_shot(
    resolved: ResolvedShot,
    project_root: Path,
) -> str:
    """Compute a deterministic SHA-256 hash over a shot's resolved inputs.

    Why: Provides content-addressable identity for each shot so plan/status can
         report staleness without rendering.
    What: Hashes a canonical string representation of:
         - shot_id, model, edit_model, width, height, seed, ref_strength
         - video_backend, video_frames, video_fps
         - prompt (template-expanded)
         - continuity_from (if set)
         - style_tokens
         - character_variants mapping (sorted, stable)
         - camera spec (JSON-canonical, sorted keys)
         - motion_method
         - keyframes (JSON-canonical)
         - character_variant_versions mapping (sorted, stable; P2)
         - For each ref file: path + content SHA-256 of the file's bytes (if the
           file exists, otherwise a MISSING marker — absent file ≠ present file).
         The string is SHA-256'd and returned as "sha256:<lower-hex-digest>".
    Test: Call twice with same inputs → same output.
         Change resolved.seed → different hash.
         Change a ref file's content → different hash.
         Bump a variant version → different hash.
         Change camera.size → different hash.
         Change motion_method → different hash.
         Add character_variants → different hash.
    """
    h = hashlib.sha256()

    # Core generation params (deterministic field order).
    for value in (
        resolved.shot_id,
        resolved.model,
        resolved.edit_model,
        str(resolved.width),
        str(resolved.height),
        str(resolved.seed),
        f"{resolved.ref_strength:.6f}",
        resolved.video_backend,
        str(resolved.video_frames),
        str(resolved.video_fps),
        resolved.prompt,
        resolved.continuity_from or "",
        resolved.style_tokens,
    ):
        h.update(value.encode("utf-8"))
        h.update(b"\x00")  # null separator between fields

    # Phase 1b: character variants (sorted for stability).
    variants_str = json.dumps(
        sorted(resolved.character_variants.items()),
        sort_keys=True,
        ensure_ascii=True,
    )
    h.update(variants_str.encode("utf-8"))
    h.update(b"\x00")

    # Phase 1b: camera spec (canonical JSON).
    cam_str = _camera_to_canonical(resolved)
    h.update(cam_str.encode("utf-8"))
    h.update(b"\x00")

    # Phase 1b: motion method.
    h.update(str(resolved.motion_method).encode("utf-8"))
    h.update(b"\x00")

    # Phase 1b: keyframes.
    kf_str = _keyframes_to_canonical(resolved)
    h.update(kf_str.encode("utf-8"))
    h.update(b"\x00")

    # P2: fold each resolved variant's version into the hash so bumping a version
    # number (e.g. after character_adjust approves new refs) invalidates the shot.
    # Note: this change invalidates all P1 lockfile hashes — re-plan recomputes them.
    versions_str = json.dumps(
        sorted(resolved.character_variant_versions.items()),
        sort_keys=True,
        ensure_ascii=True,
    )
    h.update(versions_str.encode("utf-8"))
    h.update(b"\x00")

    # Ref file fingerprints (content-based SHA-256; detects edits and replacements).
    for ref_path in sorted(resolved.ref_paths, key=str):
        abs_ref = project_root / ref_path
        h.update(str(ref_path).encode("utf-8"))
        h.update(b"\x00")
        if abs_ref.exists():
            content_hash = hashlib.sha256(abs_ref.read_bytes()).hexdigest()
            h.update(content_hash.encode("utf-8"))
            h.update(b"\x00")
        else:
            # File absent: mark explicitly so absent ≠ present.
            h.update(b"MISSING\x00")

    return "sha256:" + h.hexdigest()


def hash_short(full_hash: str) -> str:
    """Return the 8-character short hash suitable for use in filenames.

    Why: Output filenames embed the short hash (e.g. s01_ab12cd34.png) for
         collision safety and self-documentation without excessively long names.
    What: Strips the "sha256:" prefix and returns the first 8 hex characters.
    Test: hash_short("sha256:abcdef1234567890...") == "abcdef12".
         hash_short("sha256:" + "a" * 64) == "aaaaaaaa".
    """
    # Strip the "sha256:" prefix if present.
    hex_part = full_hash.removeprefix("sha256:")
    return hex_part[:8]


def hash_clip(
    still_hash: str,
    resolved: ResolvedShot,
    *,
    tiling: bool = False,
    no_compile: bool = False,
    filtergraph: str = "",
    end_still_hash: str = "",
) -> str:
    """Compute a deterministic SHA-256 hash over all inputs for a shot's video clip.

    Why: Clip caching requires knowing whether any clip input has changed since
         the clip was last generated. A stable hash means: same inputs → same
         hash → skip; changed params → new hash → regenerate.
    What: Hashes, in order, still_hash + video_backend + video_frames + video_fps +
         tiling flag + no_compile flag + filtergraph string, then end_still_hash
         ONLY when it is non-empty. Returns "sha256:<hex>". Skipping the
         end_still_hash update when it is "" preserves backward compatibility:
         existing callers (none/kenburns/wan) get exactly the same hash as before.
         Does NOT include the still content directly — still_hash already captures
         all still inputs deterministically.
    Test: Call twice with same inputs → same string.
         Change tiling=True → different hash.
         Change filtergraph → different hash.
         Change still_hash → different hash.
         Change video_backend → different hash.
         end_still_hash="" → same hash as calling without the param.
         Different non-empty end_still_hash → different hash.
    """
    h = hashlib.sha256()
    for value in (
        still_hash,
        resolved.video_backend,
        str(resolved.video_frames),
        str(resolved.video_fps),
        str(tiling),
        str(no_compile),
        filtergraph,
    ):
        h.update(value.encode("utf-8"))
        h.update(b"\x00")
    # Interpolate tier: fold the end still's hash in AFTER filtergraph, but only
    # when present — keeps non-interpolate hashes byte-identical to the old scheme.
    if end_still_hash:
        h.update(end_still_hash.encode("utf-8"))
        h.update(b"\x00")
    return "sha256:" + h.hexdigest()


def hash_film(clip_hashes: list[str], fps: int) -> str:
    """Compute a deterministic SHA-256 hash over the ordered clip hashes + fps.

    Why: The assembled film depends on the exact set and order of clips and the
         output fps; changing any clip or reordering shots must invalidate the
         cached film.
    What: Hashes each clip hash in order (preserving storyboard sequence) plus
         the fps value. Returns "sha256:<hex>".
    Test: Call twice with same inputs → same string.
         Change clip_hashes order → different hash.
         Add a clip hash → different hash.
         Change fps → different hash.
    """
    h = hashlib.sha256()
    for ch in clip_hashes:
        h.update(ch.encode("utf-8"))
        h.update(b"\x00")
    h.update(str(fps).encode("utf-8"))
    h.update(b"\x00")
    return "sha256:" + h.hexdigest()


def hashes_match(a: str, b: str) -> bool:
    """Compare two hash strings for equality, ignoring prefix differences.

    Why: Defensive comparison so "sha256:abc..." == "abc..." is detected
         even if a caller strips the prefix inadvertently.
    What: Strips the "sha256:" prefix from both, then compares lowercase hex.
    Test: hashes_match("sha256:abc", "sha256:abc") → True.
         hashes_match("sha256:abc", "sha256:xyz") → False.
    """
    a_hex = a.removeprefix("sha256:").lower()
    b_hex = b.removeprefix("sha256:").lower()
    return a_hex == b_hex
