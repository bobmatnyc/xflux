"""Password-gated private "vault" mode backed by a macOS encrypted disk image.

Why: A user reviewing/generating sensitive images wants a one-session private
     space whose contents live inside an AES-256 encrypted sparsebundle and
     are invisible on disk once the session ends. The passphrase is entered
     fresh each session and is NEVER persisted (no plaintext, no hash), never
     placed in argv, and never logged — it is fed to `hdiutil` only over
     stdin (`-stdinpass`, `subprocess.run(input=...)`). The unlocked/locked
     state is process-lifetime ONLY (a module-level flag): a restart always
     returns to locked, which is exactly the "auto-lock is restart-only"
     guarantee.
What: unlock(password, image_path, mountpoint) create-once + attaches the
     sparsebundle and records the mount root in module memory; lock() detaches
     it and clears the flag (best-effort, never raises on an already-detached
     volume); is_unlocked()/active_root() expose the runtime state. All hdiutil
     invocations go through _run(): list-args only (never shell=True), the
     passphrase over stdin, capture_output, a timeout, and returncode-based
     error mapping — a wrong password (hdiutil stderr "authentication error")
     raises VaultAuthError; any other non-zero, a missing hdiutil binary, or a
     timeout raises VaultError carrying a GENERIC redacted reason (raw stderr
     is never surfaced, as a hard rule). The module imports safely on any OS —
     it only touches hdiutil at unlock()/lock() time, failing with a clear
     "vault requires macOS/hdiutil" VaultError when the tool is absent.
Test: See tests/test_vault.py — every test monkeypatches
     xgen.vault.subprocess.run (the conftest Wan guard does NOT catch hdiutil)
     and asserts the password appears in the stdin `input=` bytes and NEVER in
     the argv list. Covers create-once, attach success, wrong password
     (VaultAuthError), missing hdiutil (VaultError), timeout, detach with a
     resource-busy retry, and the idempotent already-mounted path. One
     @pytest.mark.integration test does a real small create/attach/write/detach
     (skipped by default).
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

#: Volume label given to a freshly-created sparsebundle. Cosmetic (shown in
#: Finder if the -nobrowse flag is ever dropped); not security-relevant.
_VOLUME_NAME = "xflux-private"
#: Maximum logical size of the sparse image. Sparsebundles allocate lazily, so
#: this is a ceiling, not an up-front disk reservation.
_IMAGE_SIZE = "200g"

#: Per-command timeouts (seconds). attach/detach are fast; create formats a new
#: filesystem so it gets a larger budget.
_ATTACH_TIMEOUT = 120
_DETACH_TIMEOUT = 120
_CREATE_TIMEOUT = 300

# ---------------------------------------------------------------------------
# Module-level runtime state (process memory ONLY — never persisted).
# ---------------------------------------------------------------------------
#: The mount root of the currently-attached vault, or None when locked. This is
#: the single source of truth for is_unlocked(); a restart resets it to None.
_active_root: Path | None = None


class VaultError(Exception):
    """A vault operation failed for a non-authentication reason.

    Why: Callers (the /v1/vault/* routes) map this to a clean 4xx/5xx with a
         redacted reason instead of leaking hdiutil internals or crashing.
    What: Carries a short, generic message (an exit code or a
         "requires macOS/hdiutil" note) — never raw hdiutil stderr, which is
         treated as potentially input-echoing by a hard rule.
    Test: Raised for missing hdiutil, a timeout, or any non-auth non-zero exit.
    """


class VaultAuthError(VaultError):
    """The supplied passphrase was rejected by hdiutil (wrong password).

    Why: Distinct from VaultError so the API returns 401 (not 422/500) — a
         retryable "try again" signal rather than a hard failure.
    What: Raised when `hdiutil attach` exits non-zero with stderr containing
         "authentication error" (case-insensitive).
    Test: fake attach returning that stderr -> VaultAuthError.
    """


def is_unlocked() -> bool:
    """Return True when a vault is currently attached in this process.

    Why: config._resolve_output_base and the Lightbox browse root consult this
         to redirect reads/writes into the vault while it is open.
    What: Returns _active_root is not None. Pure, side-effect-free.
    Test: False at import; True after a (mocked) unlock(); False after lock().
    """
    return _active_root is not None


def active_root() -> Path | None:
    """Return the mount root of the open vault, or None when locked.

    Why: _resolve_output_base returns this path so all writes land inside the
         encrypted volume while unlocked.
    What: Returns the module-level _active_root.
    Test: None at import; equals the mountpoint after a (mocked) unlock().
    """
    return _active_root


def default_image_path() -> Path:
    """Return the default sparsebundle path, honouring XGEN_VAULT_IMAGE_PATH.

    Why: Mirrors xgen.paths' *_dir() helpers so the vault image lives under the
         standard Application Support tree unless explicitly overridden; the
         override is read at call time so tests can isolate it under a tmp dir.
    What: Returns Path(XGEN_VAULT_IMAGE_PATH) when that env var is set
         (non-empty), else _xflux_support_dir() / "vault" /
         "xflux-private.sparsebundle". Does not create anything.
    Test: With XGEN_VAULT_IMAGE_PATH set, returns that path; unset, returns the
         Application Support default.
    """
    override = os.environ.get("XGEN_VAULT_IMAGE_PATH", "")
    if override:
        return Path(override)
    from xgen.paths import _xflux_support_dir  # noqa: PLC0415 - avoid import cycle

    return _xflux_support_dir() / "vault" / "xflux-private.sparsebundle"


def default_mountpoint() -> Path:
    """Return the default mountpoint directory for the attached vault.

    Why: A stable, -nobrowse mountpoint under the vault directory keeps the
         attached volume off the Finder desktop and out of the way.
    What: Returns _xflux_support_dir() / "vault" / "mnt". Does not create it —
         unlock() mkdirs it just before attaching.
    Test: Equals _xflux_support_dir() / "vault" / "mnt".
    """
    from xgen.paths import _xflux_support_dir  # noqa: PLC0415 - avoid import cycle

    return _xflux_support_dir() / "vault" / "mnt"


def _run(
    args: list[str], *, password: str | None = None, timeout: int
) -> subprocess.CompletedProcess[bytes]:
    """Run an hdiutil command with the passphrase (if any) over stdin only.

    Why: The passphrase must NEVER appear in argv (visible to `ps`) or in logs;
         `-stdinpass` + subprocess input is the only safe channel. shell=True is
         never used (no shell metacharacter surface).
    What: Calls subprocess.run(args, input=password bytes or None,
         capture_output=True, timeout, check=False) and returns the
         CompletedProcess. Maps FileNotFoundError (no hdiutil) and
         TimeoutExpired to a clean VaultError so callers never see a raw crash.
         Logs only the leading command word and the returncode — never argv
         details that could include a path, and never the passphrase.
    Test: password lands in `input=`; argv never contains it; missing binary ->
         VaultError; timeout -> VaultError.
    """
    try:
        result = subprocess.run(  # noqa: S603 - list-args, no shell, trusted argv
            args,
            input=password.encode() if password is not None else None,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VaultError("vault requires macOS and the hdiutil tool, which was not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise VaultError(f"{args[0]} timed out after {timeout}s") from exc
    logger.debug("%s exited with returncode %s", args[0], result.returncode)
    return result


def _stderr_lower(result: subprocess.CompletedProcess[bytes]) -> str:
    """Return hdiutil's stderr lower-cased for substring matching only.

    Why: We branch on known-safe marker substrings ("authentication error",
         "resource busy") without ever surfacing the raw text to a caller.
    What: Decodes result.stderr (bytes) with errors="replace" and lower-cases
         it. Used solely for internal `in` checks, never returned to clients.
    Test: Implicitly exercised by the auth/busy branches.
    """
    return (result.stderr or b"").decode("utf-8", "replace").lower()


def unlock(password: str, *, image_path: Path, mountpoint: Path) -> Path:
    """Create-once (if needed) and attach the encrypted vault; return its root.

    Why: Opens the private space for this session. The image is created the
         first time only; thereafter the same passphrase attaches it. Idempotent
         when already mounted so a double-unlock is harmless.
    What: If mountpoint is already a mount, records and returns it. Otherwise:
         creates the sparsebundle via `hdiutil create -type SPARSEBUNDLE -fs
         APFS -volname xflux-private -size 200g -encryption AES-256 -stdinpass`
         when image_path is absent; then `hdiutil attach -stdinpass -nobrowse
         -mountpoint <mountpoint> <image_path>`. A non-zero attach whose stderr
         says "authentication error" raises VaultAuthError; any other non-zero
         (create or attach) raises VaultError with a generic exit-code reason.
         On success sets the module flag and returns the mount root.
    Test: create-once path, attach success, wrong password -> VaultAuthError,
         missing hdiutil -> VaultError, idempotent already-mounted; the
         passphrase is in stdin and never in argv (tests/test_vault.py).
    """
    global _active_root

    if os.path.ismount(mountpoint):
        _active_root = mountpoint
        return mountpoint

    if not image_path.exists():
        image_path.parent.mkdir(parents=True, exist_ok=True)
        created = _run(
            [
                "hdiutil",
                "create",
                "-type",
                "SPARSEBUNDLE",
                "-fs",
                "APFS",
                "-volname",
                _VOLUME_NAME,
                "-size",
                _IMAGE_SIZE,
                "-encryption",
                "AES-256",
                "-stdinpass",
                str(image_path),
            ],
            password=password,
            timeout=_CREATE_TIMEOUT,
        )
        if created.returncode != 0:
            raise VaultError(
                f"could not create the vault image (hdiutil exit {created.returncode})"
            )

    mountpoint.mkdir(parents=True, exist_ok=True)
    attached = _run(
        [
            "hdiutil",
            "attach",
            "-stdinpass",
            "-nobrowse",
            "-mountpoint",
            str(mountpoint),
            str(image_path),
        ],
        password=password,
        timeout=_ATTACH_TIMEOUT,
    )
    if attached.returncode != 0:
        if "authentication error" in _stderr_lower(attached):
            raise VaultAuthError("Incorrect password")
        raise VaultError(f"could not unlock the vault (hdiutil exit {attached.returncode})")

    _active_root = mountpoint
    return mountpoint


def _detach(mountpoint: Path) -> None:
    """Detach the vault mount, retrying once with -force on resource-busy.

    Why: A file left open under the mount makes a plain detach fail with
         "resource busy"; a single -force retry clears the common case without
         masking a genuinely stuck volume.
    What: Runs `hdiutil detach <mountpoint>`; on a non-zero exit whose stderr
         says "resource busy" retries `hdiutil detach -force <mountpoint>`.
         Raises VaultError if the final attempt still fails.
    Test: success on first try; busy -> one -force retry then success; the
         -force argv is used only on the retry (tests/test_vault.py).
    """
    result = _run(["hdiutil", "detach", str(mountpoint)], timeout=_DETACH_TIMEOUT)
    if result.returncode == 0:
        return
    if "resource busy" in _stderr_lower(result):
        forced = _run(["hdiutil", "detach", "-force", str(mountpoint)], timeout=_DETACH_TIMEOUT)
        if forced.returncode == 0:
            return
        raise VaultError(f"could not detach the vault (hdiutil exit {forced.returncode})")
    raise VaultError(f"could not detach the vault (hdiutil exit {result.returncode})")


def lock() -> None:
    """Detach the open vault and clear the runtime flag (best-effort).

    Why: Closes the private space for this session. Called by POST /v1/vault/lock
         and by the atexit hook so `xflux serve` (Ctrl-C/SIGTERM) and the desktop
         app (window close -> process exit) both leave nothing mounted. Must
         NEVER raise on an already-detached volume — locking twice, or after a
         volume vanished, is a no-op.
    What: Snapshots and clears _active_root first (so state is locked even if
         detach fails), then attempts _detach() with any VaultError suppressed.
         A None _active_root returns immediately.
    Test: lock() with no active vault is a no-op; after a mocked unlock() it
         calls hdiutil detach and clears is_unlocked(); a failing detach does
         not raise (tests/test_vault.py).
    """
    global _active_root

    mountpoint = _active_root
    _active_root = None
    if mountpoint is None:
        return
    with contextlib.suppress(VaultError):
        _detach(mountpoint)


__all__ = [
    "VaultAuthError",
    "VaultError",
    "active_root",
    "default_image_path",
    "default_mountpoint",
    "is_unlocked",
    "lock",
    "unlock",
]
