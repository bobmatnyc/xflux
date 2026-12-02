"""Pre-flight guard: verify the resolved output directory is usable before generating.

Why: The output directory often lives on an external volume
     (``/Volumes/<name>/…`` — see AppConfig.output_dir).  When that volume is
     unmounted, ``mkdir(parents=True)`` silently materialises the directory tree on
     the boot disk; the PNG is written there and then hidden the moment the real
     volume remounts, so an ~110 s generation appears to succeed yet leaves no file
     the caller can find (issue #111).  Validating the resolved output directory
     BEFORE any model runs converts that silent data-loss into an immediate,
     actionable error that names the path and the ``XGEN_OUTPUT_DIR`` override.

     Issue #111 asked for the second half too: making that error say something the
     reader can act on.  An unmounted volume actually surfaces from the kernel as
     ``[Errno 13] Permission denied: '/Volumes/Example'`` — /Volumes is owned by
     root, so creating the ABSENT mount point is what gets refused — and that
     message sends the reader to System Settings to fix a privacy permission that
     was never the problem.  Each failure here therefore names its cause, rules out
     the neighbouring cause it is most often confused with, and gives the remedy.

     Issue #118 corrects an error in that reasoning.  "The syscall says absent"
     does NOT imply "the volume is unmounted".  Measured on this machine, macOS
     Python 3.13: a process denied access to a mounted volume sees ``os.stat``
     raise EPERM, ``os.path.exists`` return **False**, and ``Path.exists`` **raise**
     — the mounted volume is indistinguishable from a missing one, and the guard
     confidently told the reader to go plug in a disk that was already plugged in.
     The system mount table is the authority that separates the two: it still
     lists the volume when the process cannot stat it (verified under
     ``sandbox-exec`` denial and against real TCC-protected paths).  So every
     "not mounted" claim here is now cross-checked against it, and a volume the
     mount table lists gets its own branch pointing at macOS privacy instead.

     Issue #116 keeps that branching and cuts the prose around it.  The messages
     had grown to eight or nine lines each, and everything past the first two was
     already written out at greater length in ``docs/troubleshooting.md``.  A
     reader who has just lost a render does not read paragraph four, so each
     message is now the one sentence that identifies the cause, the one action to
     take, the redirect alternative, and a pointer to that document.  #116 also
     adds the machine-readable half: every failure carries an ``OutputDirReason``,
     so ``GET /v1/output/status`` and the UI banner it feeds can branch on a code
     rather than grepping prose that is expected to keep changing.
What: ``ensure_output_dir_writable(output_dir)`` raises ``OutputDirError`` for these
      failures, in order: (a) the path descends into a ``/Volumes/<name>`` this
      process cannot stat, which the mount table says IS mounted — a privacy (TCC)
      denial; (b) the same, and the mount table agrees it is absent — genuinely
      unmounted; (c) the mount point is visible but cannot be entered, split by
      errno into a privacy denial and an ordinary access problem; (d) an ancestor
      that exists but is privacy-denied (the non-volume TCC case: Desktop,
      Documents, iCloud Drive); (e) the nearest existing ancestor is not a writable
      directory; (f) a real write probe there is refused — EPERM meaning a privacy
      denial, which ``os.access`` cannot see, anything else an ordinary filesystem
      refusal.  Each raise carries an ``OutputDirReason``.  It never creates
      directories — mkdir stays the caller's job and only runs AFTER this passes,
      so an unmounted mount point is never populated.  That also makes the guard
      safe to call purely to ASK, which is what the status endpoint does.
Test: tests/test_output_guard.py covers every branch, the message content that
      distinguishes them, the length fence, and the pipelines that must call this
      first.  tests/test_output_status_api.py covers the read-only probe.
"""

from __future__ import annotations

import errno
import os
import subprocess
import uuid
from enum import Enum, StrEnum
from pathlib import Path

#: macOS mounts external volumes under this root; an unmounted volume's mount
#: point directory is simply absent here.  Patched in tests to a tmp dir.
_VOLUMES_ROOT = Path("/Volumes")

#: The system mount table, read only when we are already about to fail.  A
#: subprocess in a hot path would be indefensible; on the failure path the cost is
#: irrelevant next to reporting the wrong cause.  Verified to still list a volume
#: that the calling process is denied access to — that is the whole point of it.
_MOUNT_BINARY = "/sbin/mount"

#: Seconds to wait for `_MOUNT_BINARY`.  A wedged network mount can hang `mount`;
#: giving up and falling back beats hanging the caller's error path.
_MOUNT_TIMEOUT_S = 5.0

#: Filename prefix of the throwaway file `_probe_write` creates.  Distinctive so
#: that a probe somehow left behind is traceable to this module, and so tests can
#: recognise the guard's own syscall.
_PROBE_PREFIX = ".xgen-write-probe-"

#: Appended to every failure message: the three ways to point output elsewhere.
_REDIRECT_REMEDY = (
    "Or send output elsewhere: set XGEN_OUTPUT_DIR, pass --output, or pick a folder "
    "on the Settings page."
)

#: Last line of every failure message.  Everything these messages used to spell
#: out — the errno-13 red herring, the missing-usage-description reason no privacy
#: prompt appears, the code-signature reset after `make app` — is written at
#: greater length there, and was only ever duplicated here (#116).
_TROUBLESHOOTING = "More detail: docs/troubleshooting.md#output-directory-issues"


class OutputDirReason(StrEnum):
    """Machine-readable cause of an output-directory failure.

    Why: The UI banner and ``GET /v1/output/status`` need to know WHICH failure
         this is — an absent disk and a privacy denial want different words and a
         different call to action.  Before #116 the only signal was the message
         text, so a client had to grep for "not mounted", which silently breaks
         the moment the prose is edited (as it just was).  A closed set of codes
         is the contract; the message is the human half.
    What: One member per raise site in ``ensure_output_dir_writable``.  StrEnum so
          it serialises to a plain JSON string without a custom encoder.
    Test: TestFailureReasonCodes maps every branch to its code;
          tests/test_output_status_api.py asserts the endpoint emits one of these.
    """

    UNMOUNTED = "unmounted"
    HIDDEN = "hidden"
    UNREACHABLE = "unreachable"
    PRIVACY = "privacy"
    NOT_WRITABLE = "not_writable"


class OutputDirError(RuntimeError):
    """Raised when the resolved output directory is unmounted or not writable.

    Why: A dedicated type lets the CLI catch this specific pre-flight failure and
         render a clean message + non-zero exit, while the API layer surfaces it as
         a runtime failure, without swallowing unrelated RuntimeErrors.
    What: Subclasses RuntimeError so existing broad handlers still treat it as a
          runtime failure.  The message always names the offending path and suggests
          setting XGEN_OUTPUT_DIR (or passing --output) to a writable location.
          ``reason`` carries the same failure as an OutputDirReason for callers
          that must branch rather than display (#116); it defaults to NOT_WRITABLE
          so the historical single-argument construction still works.
    Test: raise/except round-trip; isinstance(err, RuntimeError) is True;
          TestFailureReasonCodes for the per-branch codes.
    """

    def __init__(
        self, message: str, reason: OutputDirReason = OutputDirReason.NOT_WRITABLE
    ) -> None:
        super().__init__(message)
        self.reason = reason


class _Presence(Enum):
    """What one ``os.stat`` call could establish about a path.

    Why: ``Path.exists()`` collapses "nothing is there" and "I am not allowed to
         look" into one boolean — and on a denial it does not even do that
         consistently: measured on macOS/Python 3.13, ``os.path.exists`` returns
         False while ``Path.exists`` raises PermissionError.  Every wrong diagnosis
         in issue #118 came from reading that False as "unmounted".  Naming the
         third state forces each caller to decide what to do about it.
    What: PRESENT — stat succeeded.  ABSENT — stat failed with an errno that can
          only mean nothing is there.  DENIED — stat failed for any other reason,
          so the path may well exist and we simply cannot see it.
    Test: TestPresence.
    """

    PRESENT = "present"
    ABSENT = "absent"
    DENIED = "denied"


#: Errnos that genuinely mean "there is nothing at this path".  Everything else —
#: EPERM (sandbox/TCC), EACCES, EIO on a dying disk — is classified DENIED, because
#: the guard must never claim a volume is missing on ambiguous evidence.
_ABSENT_ERRNOS = frozenset(
    {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG, errno.EBADF}
)


def _presence(path: Path) -> tuple[_Presence, OSError | None]:
    """Classify ``path`` as PRESENT, ABSENT or DENIED, never raising.

    Why: The guard's whole job is reporting a cause, so it cannot itself die on
         the syscall it uses to look — and under a privacy denial ``Path.exists()``
         raises PermissionError, which would escape every caller of this module as
         an unhandled traceback rather than an OutputDirError (#118).
    What: One ``os.stat``.  Success is PRESENT; an errno in ``_ABSENT_ERRNOS`` is
          ABSENT; anything else is DENIED.  Returns the OSError alongside so the
          message can quote what the kernel actually said.
    Test: TestPresence — ENOENT maps to ABSENT, EPERM and EACCES map to DENIED.
    """
    try:
        os.stat(path)
    except OSError as exc:
        if exc.errno in _ABSENT_ERRNOS:
            return _Presence.ABSENT, exc
        return _Presence.DENIED, exc
    return _Presence.PRESENT, None


def _system_mount_points() -> frozenset[str] | None:
    """Return every mount point in the system mount table, or None if unreadable.

    Why: This is the one signal that survives a privacy denial.  A process denied
         a volume cannot stat it, cannot list it and cannot write to it — but
         ``/sbin/mount`` still reports it as mounted, verified here under
         ``sandbox-exec`` denial (#118).  Without this the guard cannot tell a
         volume it is forbidden to see from one that is not there.
    What: Runs ``/sbin/mount`` and parses ``<device> on <mount point> (<opts>)``,
          splitting on the FIRST " on " and stripping the LAST " (" so that a
          volume named e.g. "Foo on Bar" still parses.  Returns None — not an
          empty set — when the command is missing, fails or times out, so callers
          can tell "no volumes" from "could not ask".
    Test: TestSystemMountPoints parses a captured mount-table sample, including a
          volume name containing " on ", and maps every failure mode to None.
    """
    try:
        # Fixed absolute path, no shell, no caller-supplied argument.
        proc = subprocess.run(
            [_MOUNT_BINARY],
            capture_output=True,
            text=True,
            timeout=_MOUNT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return _parse_mount_output(proc.stdout)


def _parse_mount_output(stdout: str) -> frozenset[str]:
    """Extract the mount points from ``/sbin/mount`` output.

    Why: Split out from the subprocess call so the parsing can be tested against a
         captured real sample without running anything.
    What: For each ``<device> on <point> (<options>)`` line, takes everything after
          the first " on " and before the last " (".
    Test: TestSystemMountPoints::test_parses_real_mount_table_sample.
    """
    points: set[str] = set()
    for line in stdout.splitlines():
        head, sep, rest = line.partition(" on ")
        if not sep or not head:
            continue
        point = rest.rsplit(" (", 1)[0] if " (" in rest else rest
        point = point.strip()
        if point:
            points.add(point)
    return frozenset(points)


def _volume_is_mounted(mount_point: Path) -> bool:
    """Does the system say ``mount_point`` is a mounted volume right now?

    Why: The guard may only say "not mounted" when something other than its own
         (possibly denied) syscalls agrees (#118).
    What: Asks the mount table first.  If that cannot be read, falls back to the
          parent directory listing — also measured to still contain the volume's
          name while the volume itself is denied, because the denial applies to the
          child, not to ``/Volumes``.  Returns False only when both say no.
    Test: TestVolumeIsMounted — mount-table hit, listing fallback, and both absent.
    """
    points = _system_mount_points()
    if points is not None:
        return str(mount_point) in points
    try:
        return mount_point.name in os.listdir(mount_point.parent)
    except OSError:
        return False


def _nearest_existing_ancestor(path: Path) -> Path | None:
    """Return the closest existing directory at or above ``path``, or None.

    Why: The target output directory usually does not exist yet (it is created per
         run and nested per date); writability must be judged against the closest
         ancestor that DOES exist, since that is where mkdir will actually create
         its first new child.
    What: Checks ``path`` then each of ``path.parents`` in order, returning the
          first that exists.  Returns None only in the pathological case where not
          even the filesystem root exists (never happens in practice).
    Test: For ``tmp_path / "a" / "b"`` (absent) returns ``tmp_path``.  For an
          existing directory returns that directory itself.
    """
    for candidate in (path, *path.parents):
        # #118: _presence, not .exists() — the latter raises PermissionError on a
        # privacy-denied ancestor instead of returning a boolean.
        presence, _ = _presence(candidate)
        if presence is _Presence.PRESENT:
            return candidate
    return None


def _denied_ancestor(path: Path) -> tuple[Path, OSError] | None:
    """Return the OUTERMOST ancestor this process is forbidden to look at.

    Why: The volume branches only cover ``/Volumes``.  macOS applies the same
         privacy protection to ordinary home directories — Desktop, Documents,
         Downloads, iCloud Drive — and a denied one of those would otherwise be
         skipped by ``_nearest_existing_ancestor`` as if it did not exist, anchoring
         the write probe higher up and reporting the wrong path (#118).
    What: Walks ``path`` then its parents, remembering each DENIED candidate, and
          stops at the first PRESENT one.  Returns the LAST denial seen — the
          shallowest — because a denial covers a whole subtree and the protected
          root is what the reader actually grants access to: naming
          ``~/Documents`` is actionable, naming ``~/Documents/xflux/out/images``
          is not.  Returns None when nothing on the way up is denied.
    Test: TestDeniedAncestor::test_eperm_ancestor_is_reported_not_skipped and
          ::test_reports_the_outermost_denied_directory.
    """
    outermost: tuple[Path, OSError] | None = None
    for candidate in (path, *path.parents):
        presence, exc = _presence(candidate)
        if presence is _Presence.PRESENT:
            break
        if presence is _Presence.DENIED and exc is not None:
            outermost = (candidate, exc)
    return outermost


def _volume_mount_point(output_dir: Path) -> Path | None:
    """Return the ``/Volumes/<name>`` mount point ``output_dir`` sits under, or None.

    Why: Both volume-specific failures — absent mount point and mounted-but-
         unreachable — need the same first step, and they must be told apart rather
         than folded into the generic "not writable" case (issue #111).
    What: Returns ``/Volumes/<name>`` when ``output_dir`` is under ``/Volumes``,
          whether or not that directory exists.  Returns None otherwise.
    Test: ``/Volumes/Ghost/out`` → ``Path("/Volumes/Ghost")``; ``/tmp/out`` → None.
    """
    try:
        rel = output_dir.relative_to(_VOLUMES_ROOT)
    except ValueError:
        return None
    if not rel.parts:
        return None
    return _VOLUMES_ROOT / rel.parts[0]


def _unmounted_volume(output_dir: Path) -> Path | None:
    """Return the ``/Volumes/<name>`` mount point when it is absent (volume unmounted).

    Why: An external-volume output path (``…/Volumes/<name>/…``) is the common xgen
         default.  When that volume is unmounted the mount point directory is simply
         missing, and a naive mkdir would write to the boot disk instead — the exact
         silent-data-loss trap in issue #111.
    What: ``_volume_mount_point`` narrowed to the case where the mount point is
          neither visible to this process NOR listed in the system mount table.
          Both conditions are required (#118): a volume this process is merely
          forbidden to see is mounted, and must not be reported as missing.
    Test: ``/Volumes/Ghost/out`` with no such volume → ``Path("/Volumes/Ghost")``.
          ``/tmp/out`` → None.  TestUnmountedVolume::
          test_denied_but_mounted_volume_is_not_flagged_as_unmounted.
    """
    mount_point = _volume_mount_point(output_dir)
    if mount_point is None:
        return None
    presence, _ = _presence(mount_point)
    if presence is _Presence.PRESENT or _volume_is_mounted(mount_point):
        return None
    return mount_point


def _probe_write(anchor: Path) -> OSError | None:
    """Attempt one real file creation in ``anchor``; return the OSError, or None.

    Why: ``os.access`` answers from the POSIX permission bits and knows nothing
         about macOS privacy protection (TCC), which is enforced above them.  A
         TCC-denied external volume therefore passes every cheap check and fails
         only when generation finally writes — precisely the late failure this
         module exists to prevent.  An actual write is the only way to see it.
    What: Creates a uniquely named ``_PROBE_PREFIX`` file with O_EXCL, closes it,
          and unlinks it in a finally block so nothing is left behind on any path.
          Returns the OSError on refusal (the caller reads ``.errno`` to tell a
          privacy denial from a filesystem one) or None on success.  ``anchor`` is
          always an existing directory, so this never creates a mount point.
    Test: tests/test_output_guard.py::TestPrivacyDeniedProbe — EPERM and EACCES are
          injected at ``os.open``; the success path leaves the directory empty.
    """
    probe = anchor / f"{_PROBE_PREFIX}{uuid.uuid4().hex[:12]}"
    try:
        handle = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except OSError as exc:
        return exc
    try:
        os.close(handle)
    finally:
        try:
            os.unlink(probe)
        except OSError:
            # Losing the probe file is not worth failing a generation over; it is
            # zero bytes and uniquely named.
            pass
    return None


def _probe_read(anchor: Path) -> OSError | None:
    """Attempt one real directory listing of ``anchor``; return the OSError, or None.

    Why: ``os.access`` answers False for both a privacy denial and a plain mode
         problem, and the two have completely different fixes.  Only the errno from
         a real syscall separates them, and this module already commits to that
         reading elsewhere: EPERM is macOS refusing above the permission bits,
         EACCES is the permission bits themselves.  Measured against genuinely
         TCC-protected directories on macOS, the listing fails with EPERM (#118).
    What: One ``os.listdir``.  Returns the OSError on refusal, None on success.
          Reads nothing into memory beyond the entry names and creates nothing.
    Test: TestMountedButUnreachableVolume::test_eperm_listing_reports_privacy.
    """
    try:
        os.listdir(anchor)
    except OSError as exc:
        return exc
    return None


#: Shared action line for both privacy branches: which pane to open.  The two
#: follow-ups this used to carry — Full Disk Access when xflux is not listed, and
#: the fact that `make app` re-signs the bundle and resets the grant — are steps 2
#: and 4 of docs/troubleshooting.md's own list, which _TROUBLESHOOTING points at.
_PRIVACY_REMEDY = (
    "Grant xflux access in System Settings -> Privacy & Security -> Files and Folders "
    "(and Removable Volumes for an external disk)."
)


def _hidden_volume_message(abs_dir: Path, mount_point: Path, cause: OSError | None) -> str:
    """Message for a volume the system says is mounted but this process cannot see.

    Why: The whole of issue #118.  The guard used to read "my stat says absent" as
         "the volume is unmounted" and tell the reader to connect a disk that was
         already connected and writable from any other process.  When the mount
         table contradicts our own syscalls, the mount table is right and we are
         the ones being denied — and the remedy is a privacy grant, not a cable.
    What: One sentence carrying the whole diagnosis — the volume IS mounted, so
          this is macOS privacy (TCC) and not a missing disk — with what our own
          stat actually returned in parentheses as the evidence for it.  Then the
          Settings action.  Never contains the absent-volume wording.
    Test: TestPrivacyHiddenVolume — asserts "not mounted" never appears, that the
          observed errno is quoted, and that the message stays within the fence.
    """
    observed = (
        f"our stat: {cause.strerror!r} [Errno {cause.errno}]"
        if cause is not None and cause.strerror
        else "we cannot see it at all"
    )
    return (
        f"Volume {str(mount_point)!r} IS mounted but is invisible to xflux, so output "
        f"directory {str(abs_dir)!r} cannot be used — macOS privacy protection (TCC), "
        f"not a missing disk ({observed}).\n"
        f"{_PRIVACY_REMEDY} {_REDIRECT_REMEDY}\n"
        f"{_TROUBLESHOOTING}"
    )


def _unmounted_message(abs_dir: Path, mount_point: Path) -> str:
    """Message for a ``/Volumes/<name>`` mount point that is absent.

    Why: Since #118 this branch is reached only when the system mount table ALSO
         says the volume is absent, and the message says so — that clause is what
         makes the claim falsifiable, and its absence is what let the guard tell
         the maintainer to plug in a disk that was already plugged in.
    What: Names the volume, cites the mount table as the authority, states nothing
          was written, and gives the remedy.  The errno-13 explanation this used to
          carry (creating an absent mount point under root-owned /Volumes fails as
          "Permission denied") is now docs/troubleshooting.md's, where it was
          already written out — the reader never sees that errno here anyway,
          because the guard pre-empts the mkdir that would produce it.
    Test: TestUnmountedMessageCitesTheMountTable.
    """
    return (
        f"Volume {str(mount_point)!r} is not mounted, so output directory "
        f"{str(abs_dir)!r} cannot be used — the system mount table does not list it, "
        "so it is genuinely absent rather than hidden from xflux. Nothing was "
        "generated.\n"
        f"Connect or mount {mount_point.name!r}. {_REDIRECT_REMEDY}\n"
        f"{_TROUBLESHOOTING}"
    )


def _unreachable_volume_message(abs_dir: Path, mount_point: Path) -> str:
    """Message for a ``/Volumes/<name>`` that is mounted but cannot be entered.

    Why: This is a different fix from an absent volume — the disk is right there, so
         telling the reader to "mount the volume" wastes the trip (issue #111).
    What: Names the volume, states that it IS mounted, and points at access to the
          volume rather than at mounting it.  The list of causes (network share
          still coming up, wrong owner, read-only) is docs/troubleshooting.md's;
          none of them changes the action, which is to look at the volume itself.
    Test: TestMountedButUnreachableVolume — asserts the absent-volume wording
          ("not mounted") never appears here.
    """
    return (
        f"Volume {str(mount_point)!r} is mounted but cannot be opened by this user, so "
        f"output directory {str(abs_dir)!r} cannot be used — the disk is there; "
        "reaching it is the problem.\n"
        'Check it in Finder (Get Info -> Sharing & Permissions; untick "Ignore '
        f'ownership on this volume" if set). {_REDIRECT_REMEDY}\n'
        f"{_TROUBLESHOOTING}"
    )


def _privacy_denied_message(
    abs_dir: Path, anchor: Path, cause: OSError, operation: str = "write"
) -> str:
    """Message for an EPERM syscall — a macOS privacy (TCC) denial on a path.

    Why: TCC is the one refusal whose remedy is neither a chmod nor a different
         path, and it is invisible to ``os.access`` — so the message has to say
         which pane to open and rule out the chmod the reader would otherwise try.
    What: Names the path macOS refused and which operation it refused, calls it
          privacy protection rather than a permission problem, then gives the
          Settings action.  ``operation`` distinguishes the write probe from the
          ``stat`` that fails on a privacy-denied ancestor such as Documents (#118).
    Test: TestPrivacyDeniedProbe::test_eperm_reports_macos_privacy_remedy;
          TestDeniedAncestor::test_eperm_ancestor_is_reported_not_skipped.
    """
    return (
        f"macOS refused the {operation} at {str(anchor)!r} ({cause.strerror!r}), so "
        f"output directory {str(abs_dir)!r} cannot be used — privacy protection (TCC), "
        "not a filesystem permission, so chmod will not help.\n"
        f"{_PRIVACY_REMEDY} {_REDIRECT_REMEDY}\n"
        f"{_TROUBLESHOOTING}"
    )


def _not_writable_message(abs_dir: Path, checked: Path, cause: OSError | None) -> str:
    """Message for an ordinary filesystem refusal.

    Why: Kept distinct from the privacy message so a plain mode problem does not
         send the reader to System Settings (issue #111).
    What: Names the path actually checked and, when a probe supplied one, the
          underlying reason.
    Test: TestPrivacyDeniedProbe::test_eacces_reports_the_filesystem_remedy_not_the
          _privacy_one; TestEnsureOutputDirWritable::test_read_only_ancestor_raises.
    """
    reason = f": {cause.strerror}" if cause is not None and cause.strerror else ""
    return (
        f"Output directory {str(abs_dir)!r} is not writable (checked "
        f"{str(checked)!r}{reason}) — the path is reachable, its permissions deny the "
        "write.\n"
        f"Grant write access to that directory. {_REDIRECT_REMEDY}\n"
        f"{_TROUBLESHOOTING}"
    )


def ensure_output_dir_writable(output_dir: Path) -> None:
    """Validate that ``output_dir`` can be written to; raise OutputDirError if not.

    Why: Fails fast BEFORE expensive work runs — a ~110 s render, a paid API call —
         so a caller never mistakes a silent no-op for success, and reports each
         cause in terms the reader can act on (issue #111).
    What: Resolves ``output_dir`` to an absolute path (without following symlinks)
          and rejects it in this order: a ``/Volumes`` mount point this process
          cannot stat, routed by the SYSTEM MOUNT TABLE to either a privacy denial
          (mounted, invisible to us) or a genuine unmount (#118); a visible mount
          point that cannot be entered, split by errno into a privacy denial and an
          ordinary access problem; an ancestor that exists but is privacy-denied; a
          nearest existing ancestor that is not a writable directory; and a real
          write probe there that is refused (EPERM → privacy, otherwise filesystem).
          Performs NO mkdir — directory creation stays the caller's job and only
          happens after this passes, so an unmounted mount point is never populated.
    Test: tests/test_output_guard.py.
    """
    abs_dir = Path(os.path.abspath(output_dir))

    mount_point = _volume_mount_point(abs_dir)
    if mount_point is not None:
        presence, presence_error = _presence(mount_point)
        if presence is not _Presence.PRESENT:
            # #118: our own syscall answering "absent" proves nothing — a denied
            # process gets the same answer for a perfectly healthy mounted volume.
            # Only the mount table may authorise the "not mounted" claim.
            if _volume_is_mounted(mount_point):
                raise OutputDirError(
                    _hidden_volume_message(abs_dir, mount_point, presence_error),
                    OutputDirReason.HIDDEN,
                )
            raise OutputDirError(
                _unmounted_message(abs_dir, mount_point), OutputDirReason.UNMOUNTED
            )
        # Visible, but the volume root cannot be entered — a distinct failure with
        # a distinct fix (#111). R_OK|X_OK, not W_OK: a read-only volume is caught
        # further down by the ancestor/probe checks, which name the real reason.
        if not os.access(mount_point, os.R_OK | os.X_OK):
            # os.access cannot say WHY. #118: a real listing can — TCC refuses with
            # EPERM, the permission bits refuse with EACCES.
            read_error = _probe_read(mount_point)
            if read_error is not None and read_error.errno == errno.EPERM:
                raise OutputDirError(
                    _hidden_volume_message(abs_dir, mount_point, read_error),
                    OutputDirReason.HIDDEN,
                )
            raise OutputDirError(
                _unreachable_volume_message(abs_dir, mount_point), OutputDirReason.UNREACHABLE
            )

    # #118: a privacy-denied ancestor outside /Volumes (Desktop, Documents, iCloud
    # Drive) must be reported as itself, not skipped over as if it were absent.
    denied = _denied_ancestor(abs_dir)
    if denied is not None:
        denied_path, denied_error = denied
        if denied_error.errno == errno.EPERM:
            raise OutputDirError(
                _privacy_denied_message(abs_dir, denied_path, denied_error, "read"),
                OutputDirReason.PRIVACY,
            )
        raise OutputDirError(
            _not_writable_message(abs_dir, denied_path, denied_error),
            OutputDirReason.NOT_WRITABLE,
        )

    anchor = _nearest_existing_ancestor(abs_dir)
    if anchor is None or not anchor.is_dir() or not os.access(anchor, os.W_OK):
        checked = anchor if anchor is not None else abs_dir
        raise OutputDirError(
            _not_writable_message(abs_dir, checked, None), OutputDirReason.NOT_WRITABLE
        )

    # os.access has now said yes. On macOS that answer is incomplete: TCC denials
    # are enforced above the permission bits and only appear on a real write.
    probe_error = _probe_write(anchor)
    if probe_error is not None:
        if probe_error.errno == errno.EPERM:
            raise OutputDirError(
                _privacy_denied_message(abs_dir, anchor, probe_error), OutputDirReason.PRIVACY
            )
        raise OutputDirError(
            _not_writable_message(abs_dir, anchor, probe_error), OutputDirReason.NOT_WRITABLE
        )
