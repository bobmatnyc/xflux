"""/v1/settings and /v1/vault/* — performance settings plus vault unlock/lock.

Why: The desktop app's settings panel reads both persisted settings and live
     warm-model status; the vault routes open/close the private encrypted space.
What: Defines the settings router. Behaviour is byte-identical to the original
     inline routes in create_app (same paths, bodies, status codes, error shapes,
     and the _settings_response shape incl. vault_enabled/vault_unlocked/
     warm_active/resident_models/active_memory_gb).
Test: tests/test_settings_api.py, tests/test_serve_settings.py, tests/test_vault.py.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from xgen import vault
from xgen._mlx_shim import shim as _mlx_shim
from xgen.api.deps import (
    BoundedBodyRoute,
    get_config,
    get_job_manager,
    get_settings_store,
    get_warm_manager,
)
from xgen.api.jobs import JobManager
from xgen.api.schemas import (
    SettingsBody,
    SettingsResponse,
    VaultStatusResponse,
    VaultUnlockBody,
)
from xgen.config import AppConfig
from xgen.settings_store import SettingsStore
from xgen.warm_manager import WarmModelManager

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)

#: Bytes per GB, for active_memory_gb in GET/PUT /v1/settings.
_GB: int = 1024**3


def _validate_and_create_output_root(raw: str) -> str:
    """Expand, resolve, create, and writability-check a user-supplied output root.

    Why: PUT /v1/settings' output_root field is the "pick/create a folder"
         control from the Settings page — the single server-side path BOTH the
         browser text-input and the desktop native picker POST to. Creation +
         validation live here (not in Settings' model validator) so an
         un-creatable/unwritable path surfaces as a clean 422 that leaves the
         persisted settings untouched, exactly like every other invalid PUT
         value. This is a single-user localhost tool, so mkdir-from-a-request
         is intended, not a vulnerability.
    What: Expands `~`, resolves to an absolute path, mkdir(parents=True,
          exist_ok=True), then verifies the result is a directory and writable
          (os.access W_OK). Raises HTTPException(422) with a human-readable
          detail on any OSError (permission denied, a path component is a file,
          etc.) or when the resolved path is not a writable directory. Returns
          the normalised absolute path string on success.
    Test: A brand-new nested path is created and returned; a path whose parent
          is a regular file (un-creatable) raises 422; an existing file (not a
          dir) raises 422. See tests/test_settings_api.py.
    """
    resolved = Path(os.path.expanduser(raw)).resolve()
    try:
        resolved.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not create output directory {resolved}: {exc}",
        ) from exc
    if not resolved.is_dir():
        raise HTTPException(status_code=422, detail=f"Output path {resolved} is not a directory")
    if not os.access(resolved, os.W_OK):
        raise HTTPException(status_code=422, detail=f"Output directory {resolved} is not writable")
    return str(resolved)


def _settings_response(
    cfg: AppConfig, store: SettingsStore, wm: WarmModelManager
) -> SettingsResponse:
    """Build a SettingsResponse from the persisted settings + live warm status.

    Why: Shared by GET and PUT /v1/settings so both return the exact same
         shape from the exact same sources — the persisted Settings (store)
         and the live WarmModelManager status.
    What: active_memory_gb reads xgen._mlx_shim.get_active_memory() (0 /
         None when MLX is unavailable, matching --mem-report's own
         fallback) and converts bytes to GB. vault_enabled is the persisted
         bookkeeping flag; vault_unlocked is the LIVE process-memory state
         (xgen.vault.is_unlocked()), computed like warm_active and never
         persisted.
    Test: See GET /v1/settings.
    """
    settings = store.get()
    active_bytes = _mlx_shim.get_active_memory() or 0
    return SettingsResponse(
        keep_warm=settings.keep_warm,
        idle_ttl_seconds=settings.idle_ttl_seconds,
        debug_logs=settings.debug_logs,
        default_quality=settings.default_quality,
        ai_enhance_max_long_edge=settings.ai_enhance_max_long_edge,
        theme=settings.theme,
        output_root=settings.output_root,
        output_root_effective=str(cfg._resolve_output_base()),
        image_system_prompt=settings.image_system_prompt,
        image_negative_prompt=settings.image_negative_prompt,
        image_system_prompt_enabled=settings.image_system_prompt_enabled,
        vault_enabled=settings.vault_enabled,
        vault_unlocked=vault.is_unlocked(),
        warm_active=wm.warm_active,
        resident_models=wm.resident_models(),
        active_memory_gb=active_bytes / _GB,
    )


@router.get("/v1/settings", response_model=SettingsResponse)  # type: ignore[misc, unused-ignore]
def get_settings(
    store: SettingsStore = Depends(get_settings_store),
    wm: WarmModelManager = Depends(get_warm_manager),
    cfg: AppConfig = Depends(get_config),
) -> SettingsResponse:
    """Return the persisted performance settings plus live warm-model status.

    Why: The desktop app's settings panel needs both what is PERSISTED
         (keep_warm/idle_ttl_seconds/debug_logs) and what is happening
         RIGHT NOW (is a model actually warm, how much memory it is
         using) to render an accurate status display.
    What: Delegates to _settings_response. debug_logs is reserved for a
         later stage — stored and served now, not yet acted on.
    Test: GET /v1/settings -> 200 with the default settings
         (keep_warm=True, idle_ttl_seconds=300, debug_logs=False) and
         warm_active=False/resident_models=[] on a fresh server.
    """
    return _settings_response(cfg, store, wm)


@router.put("/v1/settings", response_model=SettingsResponse)  # type: ignore[misc, unused-ignore]
def put_settings(
    body: SettingsBody,
    store: SettingsStore = Depends(get_settings_store),
    wm: WarmModelManager = Depends(get_warm_manager),
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> SettingsResponse:
    """Validate and persist a partial settings update; return the new state.

    Why: A single PUT lets a caller change one or more settings at once.
         Turning keep_warm OFF must immediately release any warm hold —
         otherwise the user would see keep_warm=False in the UI while a
         model stays resident until the next idle timeout, silently
         contradicting the setting they just changed.
    What: Merges body's non-None fields onto the persisted settings via
         SettingsStore.update (re-validated against Settings' own bounds
         — a 422 on failure), then, when the update includes
         keep_warm=False, enqueues a CONTROL evict job on the SAME worker
         thread that owns the render lock (JobManager.submit_evict_now())
         rather than evicting directly from this request thread (see
         xgen.warm_manager's module docstring for why that would be
         unsafe). The response's warm_active/resident_models reflect the
         state at the moment of this call — the eviction it just enqueued
         may still be in flight.
    Test: PUT {"idle_ttl_seconds": 60} -> 200, persists, round-trips on a
         subsequent GET. PUT {"idle_ttl_seconds": 5} -> 422 (below
         MIN_IDLE_TTL_SECONDS), settings unchanged. PUT
         {"keep_warm": false} while warm -> 200, and the warm hold is
         released shortly after (see tests/test_warm_manager.py's
         JobManager-integration keep_warm=False coverage).
    """
    updates = body.model_dump(exclude_none=True)
    if "output_root" in updates:
        updates["output_root"] = _validate_and_create_output_root(updates["output_root"])
    try:
        store.update(updates)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updates.get("keep_warm") is False:
        mgr.submit_evict_now()
    # _settings_response reads store.get(), reflecting the just-persisted state.
    return _settings_response(cfg, store, wm)


@router.post("/v1/vault/unlock", response_model=VaultStatusResponse)  # type: ignore[misc, unused-ignore]
def post_vault_unlock(
    body: VaultUnlockBody, store: SettingsStore = Depends(get_settings_store)
) -> VaultStatusResponse:
    """Unlock the private vault with the session passphrase.

    Why: Opens the AES-256 encrypted sparsebundle so ALL subsequent writes
         (and the Lightbox browse root) redirect into it for this session
         (see xgen.vault + config._resolve_output_base). Runs on THIS request
         thread — not the JobManager worker — because it is a fast, non-MLX
         filesystem op (mirrors _validate_and_create_output_root), and the
         passphrase must not be handed to a background queue.
    What: Resolves the sparsebundle path (persisted vault_image_path or
         xgen.vault.default_image_path()) and default mountpoint, calls
         xgen.vault.unlock() with the passphrase over stdin. On success
         persists ONLY the non-secret bookkeeping (vault_enabled=True,
         vault_image_path=<path>) — never the passphrase — and returns
         {"unlocked": true}. A wrong password (VaultAuthError) -> 401; any
         other VaultError (missing hdiutil, timeout, non-zero exit) -> 422
         with the redacted reason.
    Test: correct password -> 200 {"unlocked": true}, vault_unlocked flips
         True, vault_enabled/vault_image_path persisted (NOT the password);
         wrong password -> 401, state unchanged (tests/test_settings_api.py).
    """
    persisted = store.get().vault_image_path
    image_path = Path(persisted) if persisted else vault.default_image_path()
    mountpoint = vault.default_mountpoint()
    try:
        vault.unlock(body.password, image_path=image_path, mountpoint=mountpoint)
    except vault.VaultAuthError as exc:
        raise HTTPException(status_code=401, detail="Incorrect password") from exc
    except vault.VaultError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Persist bookkeeping only — the passphrase is NEVER stored.
    store.update({"vault_enabled": True, "vault_image_path": str(image_path)})
    return VaultStatusResponse(unlocked=True)


@router.post("/v1/vault/lock", response_model=VaultStatusResponse)  # type: ignore[misc, unused-ignore]
def post_vault_lock(mgr: JobManager = Depends(get_job_manager)) -> VaultStatusResponse:
    """Lock the private vault: purge vault-tagged jobs, then detach.

    Why: Closes the private space. Jobs submitted while the vault was open
         may carry a vault prompt or an in-vault result path in memory; those
         are hard-deleted BEFORE detaching so GET /v1/jobs/{id} can never
         surface vault content after lock (wipe-on-lock). Runs on this
         request thread, like unlock.
    What: Calls JobManager.purge_vault_jobs() (deletes every job with
         vault_active=True), then xgen.vault.lock() (best-effort detach,
         never raises on an already-detached volume), and returns
         {"unlocked": false}. Leaves vault_enabled persisted (the user has
         used the vault before) — only the live state resets.
    Test: lock -> 200 {"unlocked": false}, vault_unlocked False,
         vault-tagged jobs gone, a normal job survives (tests/
         test_settings_api.py, tests/test_jobs.py).
    """
    mgr.purge_vault_jobs()
    vault.lock()
    return VaultStatusResponse(unlocked=False)
