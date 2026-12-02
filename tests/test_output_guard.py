"""Unit tests for the output-directory pre-flight guard (issues #111, #118).

Why: Generation must fail fast with a clear, actionable error when the resolved
     output directory is unmounted, unreachable, or read-only, rather than
     silently no-op'ing onto a shadowed location and losing an ~110 s render —
     and the error has to name the RIGHT cause. #118 is what happens when it does
     not: the guard told the maintainer to mount a volume that was mounted,
     because a denied process and a missing disk look identical from the inside.
What: Exercises ensure_output_dir_writable and its helpers for every failure
      class — mounted-but-privacy-hidden volume, genuinely unmounted mount point,
      mounted-but-unreachable volume, privacy-denied ancestor, TCC-denied write,
      read-only ancestor — plus the normal writable dir, and asserts the pipelines
      that used to mkdir their output at the END of a run now call the guard
      BEFORE doing any work (#111).
Test: All offline; no network, no models. Runs on both macOS and Linux CI.

      SIMULATED vs OBSERVED: TCC cannot be granted or revoked from a test, so
      every denial here is injected at the syscall the guard uses. What is
      injected was measured on the maintainer's machine, not assumed — under
      `sandbox-exec` denial of a mounted /Volumes/Example (macOS, Python 3.13):
      os.stat raises EPERM, os.path.exists returns False, Path.exists RAISES,
      `"Example" in os.listdir("/Volumes")` stays True, and /sbin/mount keeps
      listing the volume. Against genuinely TCC-protected directories
      (~/Library/Cookies, com.apple.TCC) stat succeeds and listdir fails EPERM.
      Under test it is the guard's branching and messages that are exercised,
      never macOS itself.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

import pytest

from xgen import output_guard
from xgen.output_guard import (
    OutputDirError,
    _denied_ancestor,
    _nearest_existing_ancestor,
    _parse_mount_output,
    _Presence,
    _presence,
    _unmounted_volume,
    _volume_is_mounted,
    ensure_output_dir_writable,
)


def _deny_stat_for(monkeypatch: pytest.MonkeyPatch, denied: Path, err: int, message: str) -> None:
    """Make os.stat raise ``err`` for ``denied`` and everything under it.

    Why: The one thing a test genuinely cannot do is grant or revoke TCC. What it
         CAN do is reproduce exactly what a denied process observes, and that was
         measured rather than guessed: under `sandbox-exec` denial on macOS 15 /
         Python 3.13, os.stat on a mounted-but-denied volume raises EPERM, while
         /sbin/mount keeps listing it. This injects that observed syscall
         behaviour; the mount table stays truthful, as it does in reality.
    What: Patches os.stat to raise OSError(err) for the denied subtree and to
          delegate everything else to the real syscall.
    """
    real_stat = os.stat

    def fake_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        candidate = str(path)
        if candidate == str(denied) or candidate.startswith(f"{denied}{os.sep}"):
            raise OSError(err, message, candidate)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)


class TestNearestExistingAncestor:
    """_nearest_existing_ancestor walks up to the first existing directory."""

    def test_returns_dir_itself_when_it_exists(self, tmp_path: Path) -> None:
        """An existing directory is its own nearest existing ancestor."""
        assert _nearest_existing_ancestor(tmp_path) == tmp_path

    def test_returns_first_existing_parent_for_absent_path(self, tmp_path: Path) -> None:
        """A deep absent path resolves to its closest existing ancestor.

        Why: Dated output dirs do not exist yet; writability is judged against
             the closest existing ancestor (where mkdir first creates a child).
        """
        absent = tmp_path / "a" / "b" / "c"
        assert _nearest_existing_ancestor(absent) == tmp_path


class TestUnmountedVolume:
    """_unmounted_volume flags a /Volumes/<name> mount point that is absent."""

    def test_absent_volume_is_flagged(self) -> None:
        """A path under a non-existent /Volumes/<name> returns the mount point."""
        ghost = Path("/Volumes/xgen-nonexistent-volume-xyz/output/images")
        assert _unmounted_volume(ghost) == Path("/Volumes/xgen-nonexistent-volume-xyz")

    def test_non_volumes_path_returns_none(self, tmp_path: Path) -> None:
        """A path not under /Volumes is never treated as an unmounted volume."""
        assert _unmounted_volume(tmp_path / "out") is None


class TestEnsureOutputDirWritable:
    """ensure_output_dir_writable is the public pre-flight entry point."""

    def test_writable_tmp_dir_passes(self, tmp_path: Path) -> None:
        """A writable, existing directory raises nothing."""
        ensure_output_dir_writable(tmp_path)

    def test_not_yet_created_dated_subdir_passes(self, tmp_path: Path) -> None:
        """A not-yet-created nested dir under a writable ancestor passes.

        Why: This is the normal case — get_output_dir() nests by date and the
             dir is created per run; the guard must not reject it.
        """
        ensure_output_dir_writable(tmp_path / "2026-07-20" / "images")

    def test_unmounted_volume_raises_with_actionable_message(self) -> None:
        """An unmounted /Volumes path fails fast naming the volume and override."""
        ghost = Path("/Volumes/xgen-nonexistent-volume-xyz/output/images")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(ghost)
        msg = str(exc_info.value)
        assert "not mounted" in msg
        assert "xgen-nonexistent-volume-xyz" in msg
        assert "XGEN_OUTPUT_DIR" in msg

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses filesystem permission bits, so W_OK is always granted",
    )
    def test_read_only_ancestor_raises(self, tmp_path: Path) -> None:
        """A target whose nearest existing ancestor is not writable fails fast."""
        readonly = tmp_path / "readonly"
        readonly.mkdir()
        readonly.chmod(0o500)  # r-x — not writable
        try:
            with pytest.raises(OutputDirError) as exc_info:
                ensure_output_dir_writable(readonly / "images")
            msg = str(exc_info.value)
            assert "not writable" in msg
            assert "XGEN_OUTPUT_DIR" in msg
        finally:
            # Restore write permission so pytest can clean up the tmp tree.
            readonly.chmod(0o700)

    def test_output_dir_error_is_runtime_error(self) -> None:
        """OutputDirError subclasses RuntimeError so broad handlers still catch it."""
        assert issubclass(OutputDirError, RuntimeError)


class TestUnmountedMessageCitesTheMountTable:
    """The unmounted-volume message keeps its evidence and drops its essay (#116).

    Why: This message used to carry a four-line explanation of why the kernel
         reports an absent mount point as "[Errno 13] Permission denied" — because
         /Volumes is root-owned, so creating the mount point is what gets refused.
         That paragraph was defending against an errno the reader no longer sees:
         the guard pre-empts the mkdir that would produce it, and the explanation
         is written out at greater length in docs/troubleshooting.md. What must
         NOT be dropped is the mount-table citation, because that is the claim's
         evidence, and asserting "not mounted" without it is the #118 defect.
    """

    def test_message_cites_the_mount_table_as_its_authority(self) -> None:
        """CONTROL: the claim still says what it checked, so the reader can too.

        Passes before and after the shortening, and that is the point — this is
        the #118 accuracy the cut was not allowed to take with it.
        """
        ghost = Path("/Volumes/xgen-nonexistent-volume-xyz/output/images")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(ghost)
        msg = str(exc_info.value)
        assert "mount table" in msg
        assert "not mounted" in msg

    def test_message_points_at_the_document_that_holds_the_detail(self) -> None:
        """The prose that was cut is reachable, not simply gone.

        Why: Shortening a diagnostic is only safe if the long form still exists
             somewhere the reader can get to. Every message now ends with that
             pointer; without it this change would be deletion, not relocation.
        """
        ghost = Path("/Volumes/xgen-nonexistent-volume-xyz/output/images")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(ghost)
        assert "docs/troubleshooting.md" in str(exc_info.value)

    def test_the_errno_13_essay_is_gone(self) -> None:
        """The paragraph that moved to docs/troubleshooting.md is not still here.

        Why: The failure mode of "move it to the docs" is that it gets copied
             instead, and the message keeps its length while the duplication
             quietly rots. This pins the cut.
        """
        ghost = Path("/Volumes/xgen-nonexistent-volume-xyz/output/images")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(ghost)
        msg = str(exc_info.value)
        assert "Errno 13" not in msg
        assert "owned by root" not in msg


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses filesystem permission bits, so an unreachable dir stays readable",
)
class TestMountedButUnreachableVolume:
    """A volume that IS mounted but cannot be entered is its own failure class (#111).

    Why: The first cut of the guard only knew "mount point absent". A mounted volume whose
         root cannot be read (wrong owner, a still-mounting network share) fell
         through to the generic "not writable" text, which tells the reader to
         change XGEN_OUTPUT_DIR when the actual fix is to fix access to a volume
         that is right there. The two must not share a message.
    """

    def test_raises_distinct_message_naming_the_volume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mounted-but-unreachable volume reports "mounted", never "not mounted"."""
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        volume = volumes / "Locked"
        volume.mkdir()
        volume.chmod(0o000)
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        try:
            with pytest.raises(OutputDirError) as exc_info:
                ensure_output_dir_writable(volume / "output" / "images")
            msg = str(exc_info.value)
            assert "Locked" in msg
            # The whole point of the new branch: a mounted volume must never be
            # reported with the absent-volume wording ("mount the volume").
            assert "not mounted" not in msg
            assert "is mounted" in msg
        finally:
            volume.chmod(0o700)


class TestPrivacyDeniedProbe:
    """EPERM on a real write probe is reported as a macOS privacy denial (#111).

    Why: os.access() reports POSIX permission bits and knows nothing about macOS
         TCC, so a privacy-denied external volume passed the first cut of the guard
         and then failed mid-generation. Only an actual write attempt sees the denial, and
         only EPERM (not EACCES) distinguishes it from an ordinary mode problem.
         TCC cannot be granted or revoked from a test, so the denial is injected
         at the syscall the guard uses; what is under test is the guard's
         branch and the message, not macOS.
    """

    def _deny_probe_with(self, monkeypatch: pytest.MonkeyPatch, err: int, message: str) -> None:
        """Make os.open raise `err` for the guard's probe file only."""
        real_open = os.open

        def fake_open(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
            if output_guard._PROBE_PREFIX in str(path):
                raise OSError(err, message, str(path))
            return real_open(path, flags, mode, **kwargs)

        monkeypatch.setattr(os, "open", fake_open)

    def test_eperm_reports_macos_privacy_remedy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An EPERM probe names the one pane to open, and rules out chmod.

        The follow-ups this used to spell out — Full Disk Access when xflux is
        not listed, and the fact that `make app` re-signs the bundle and resets
        the grant — are steps 2 and 4 of docs/troubleshooting.md's own list,
        which the message's last line points at (#116).
        """
        self._deny_probe_with(monkeypatch, errno.EPERM, "Operation not permitted")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(tmp_path / "images")
        msg = str(exc_info.value)
        assert "Privacy & Security" in msg
        assert "Files and Folders" in msg
        assert "Removable Volumes" in msg
        # The reader's most likely wrong move, ruled out in the same sentence.
        assert "chmod" in msg
        assert "XGEN_OUTPUT_DIR" in msg
        assert "docs/troubleshooting.md" in msg

    def test_eacces_reports_the_filesystem_remedy_not_the_privacy_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An EACCES probe is an ordinary permission failure, not a TCC denial.

        Why: Sending someone to System Settings for a chmod problem wastes the
             same trip this change exists to prevent, in the other direction.
        """
        self._deny_probe_with(monkeypatch, errno.EACCES, "Permission denied")
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(tmp_path / "images")
        msg = str(exc_info.value)
        assert "not writable" in msg
        assert "Privacy & Security" not in msg

    def test_probe_leaves_no_file_behind(self, tmp_path: Path) -> None:
        """CONTROL: a successful guard run removes its probe file.

        Passes before and after the change (before it, no probe is written at
        all). It exists to catch a probe that starts littering the user's output
        tree, which no other test would notice.
        """
        # Own subdirectory: conftest's _isolate_xflux_support_dir already puts
        # an xflux-support/ tree directly in tmp_path.
        root = tmp_path / "output-root"
        root.mkdir()
        ensure_output_dir_writable(root / "images")
        assert list(root.iterdir()) == []


#: Captured verbatim from `/sbin/mount` on the maintainer's machine, plus a
#: synthetic volume whose name contains " on " to pin the parser.
_MOUNT_SAMPLE = """\
/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)
devfs on /dev (devfs, local, nobrowse)
/dev/disk11s1 on /Volumes/Example (apfs, local, nodev, nosuid, journaled, noowners)
/dev/disk9s1 on /Volumes/ExampleModels (apfs, local, nodev, nosuid, journaled, noowners)
map auto_home on /System/Volumes/Data/home (autofs, automounted, nobrowse)
/dev/disk7s1 on /Volumes/Live on Stage (hfs, local, nodev)
"""


class TestPresence:
    """_presence separates "nothing is there" from "I am not allowed to look" (#118).

    Why: This is the distinction whose absence produced the wrong diagnosis. A
         boolean cannot carry it, and Path.exists() does not even try: measured on
         macOS/Python 3.13, a denied path makes os.path.exists return False while
         Path.exists raises PermissionError. Either way the caller concluded
         "unmounted" about a mounted volume.
    """

    def test_existing_path_is_present(self, tmp_path: Path) -> None:
        """CONTROL: an ordinary readable directory classifies as PRESENT."""
        assert _presence(tmp_path)[0] is _Presence.PRESENT

    def test_missing_path_is_absent(self, tmp_path: Path) -> None:
        """CONTROL: ENOENT is the one answer that really does mean nothing is there."""
        assert _presence(tmp_path / "nope")[0] is _Presence.ABSENT

    def test_eperm_is_denied_not_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An EPERM stat means denied, never absent.

        Simulated: the EPERM is injected at os.stat. Observed on the real machine
        under `sandbox-exec` denial of a mounted volume, which is what this
        reproduces.
        """
        target = tmp_path / "denied"
        target.mkdir()
        _deny_stat_for(monkeypatch, target, errno.EPERM, "Operation not permitted")
        presence, exc = _presence(target)
        assert presence is _Presence.DENIED
        assert exc is not None and exc.errno == errno.EPERM

    def test_eacces_is_denied_not_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """EACCES is equally inconclusive about existence, so it is DENIED too."""
        target = tmp_path / "denied"
        target.mkdir()
        _deny_stat_for(monkeypatch, target, errno.EACCES, "Permission denied")
        assert _presence(target)[0] is _Presence.DENIED

    def test_presence_never_raises_where_path_exists_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_presence returns where Path.exists() propagates the PermissionError.

        Why: Path.exists() only swallows ENOENT/ENOTDIR/EBADF/ELOOP; EPERM escapes.
             Every caller in this module used to go through it, so a privacy denial
             surfaced as an unhandled traceback rather than an OutputDirError.
        """
        target = tmp_path / "denied"
        target.mkdir()
        _deny_stat_for(monkeypatch, target, errno.EPERM, "Operation not permitted")
        with pytest.raises(PermissionError):
            target.exists()
        assert _presence(target)[0] is _Presence.DENIED


class TestSystemMountPoints:
    """The mount table is the signal that survives a denial (#118)."""

    def test_parses_real_mount_table_sample(self) -> None:
        """Mount points are extracted, including a volume name containing " on "."""
        points = _parse_mount_output(_MOUNT_SAMPLE)
        assert "/Volumes/Example" in points
        assert "/Volumes/ExampleModels" in points
        assert "/" in points
        assert "/System/Volumes/Data/home" in points
        # Splitting on the LAST " on " would yield "/Volumes/Live"; on the first,
        # with the trailing options stripped, it is the real name.
        assert "/Volumes/Live on Stage" in points

    def test_ignores_lines_without_a_mount_point(self) -> None:
        """Blank and malformed lines contribute nothing rather than a junk entry."""
        assert _parse_mount_output("\n\ngarbage\n") == frozenset()


class TestVolumeIsMounted:
    """_volume_is_mounted asks the system, never this process's own syscalls (#118)."""

    def test_mount_table_hit_reports_mounted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A volume in the mount table is mounted, whatever stat says about it."""
        monkeypatch.setattr(
            output_guard, "_system_mount_points", lambda: frozenset({"/Volumes/Example"})
        )
        assert _volume_is_mounted(Path("/Volumes/Example")) is True

    def test_falls_back_to_parent_listing_when_mount_table_unreadable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no mount table, the parent listing still names a denied volume.

        Observed: under `sandbox-exec` denial of /Volumes/Example, `"Example" in
        os.listdir("/Volumes")` stayed True — the denial applies to the child, not
        to /Volumes. That makes the listing a usable second opinion.
        """
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        (volumes / "Denied").mkdir()
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: None)
        assert _volume_is_mounted(volumes / "Denied") is True
        assert _volume_is_mounted(volumes / "Ghost") is False

    def test_absent_from_both_reports_not_mounted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only when nothing knows the volume does it count as unmounted."""
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        assert _volume_is_mounted(Path("/Volumes/xgen-nonexistent-volume-xyz")) is False


class TestPrivacyHiddenVolume:
    """A mounted volume this process cannot see is NOT "not mounted" (#118).

    Why: The bug this class exists to prevent. /Volumes/Example is mounted and
         writable on the maintainer's machine, yet the app could not stat it, and
         the guard told them to "connect or mount 'Example'" — advice for a disk
         already connected. Because a denied stat and an absent path look
         identical from inside the process, the mount table has to arbitrate.
    """

    def _denied_mounted_volume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: int, message: str
    ) -> Path:
        """Set up a volume the mount table lists but this process cannot stat."""
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        volume = volumes / "Example"
        volume.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset({str(volume)}))
        _deny_stat_for(monkeypatch, volume, err, message)
        return volume

    def test_does_not_claim_the_volume_is_unmounted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The message must never tell the reader to mount a mounted volume."""
        volume = self._denied_mounted_volume(
            tmp_path, monkeypatch, errno.EPERM, "Operation not permitted"
        )
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volume / "output" / "images")
        msg = str(exc_info.value)
        assert "not mounted" not in msg
        assert "Connect or mount" not in msg
        assert "IS mounted" in msg

    def test_names_macos_privacy_and_the_real_remedy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The message points at TCC, the Settings pane, and the deeper document.

        The missing-prompt explanation (an ad-hoc-signed bundle that declares no
        usage description is never offered the grant) and the Full Disk Access
        fallback are points 2-3 of docs/troubleshooting.md's list; since #116 the
        message links there instead of restating them.
        """
        volume = self._denied_mounted_volume(
            tmp_path, monkeypatch, errno.EPERM, "Operation not permitted"
        )
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volume / "output" / "images")
        msg = str(exc_info.value)
        assert "TCC" in msg
        assert "Privacy & Security" in msg
        assert "Files and Folders" in msg
        assert "Removable Volumes" in msg
        assert "XGEN_OUTPUT_DIR" in msg
        assert "docs/troubleshooting.md" in msg

    def test_quotes_what_the_syscall_actually_said(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The observed errno is reported rather than reinterpreted."""
        volume = self._denied_mounted_volume(
            tmp_path, monkeypatch, errno.EPERM, "Operation not permitted"
        )
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volume / "output" / "images")
        msg = str(exc_info.value)
        assert "Operation not permitted" in msg
        assert f"[Errno {errno.EPERM}]" in msg

    def test_enoent_plus_mounted_still_reports_privacy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even a flat ENOENT loses to the mount table.

        Why: Some denials hide a path outright rather than refusing it. If the
             system says the volume is mounted, "it vanished for me" is a denial
             however the kernel spells it.
        """
        volume = self._denied_mounted_volume(
            tmp_path, monkeypatch, errno.ENOENT, "No such file or directory"
        )
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volume / "output" / "images")
        assert "not mounted" not in str(exc_info.value)

    def test_guard_raises_output_dir_error_not_permission_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A denied volume yields OutputDirError, not an unhandled PermissionError.

        Why: The guard reached the mount point through Path.exists(), which
             propagates EPERM. Callers catch OutputDirError; a PermissionError
             escaping the pre-flight check defeats the whole point of having one.
        """
        volume = self._denied_mounted_volume(
            tmp_path, monkeypatch, errno.EPERM, "Operation not permitted"
        )
        with pytest.raises(OutputDirError):
            ensure_output_dir_writable(volume / "output" / "images")


class TestUnmountedBranchRequiresMountTableAgreement:
    """ "Not mounted" is now claimed only when the mount table agrees (#118)."""

    def test_absent_from_mount_table_still_reports_unmounted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The genuinely-absent case survives — it is still a real failure."""
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volumes / "Ghost" / "output")
        msg = str(exc_info.value)
        assert "not mounted" in msg
        assert "Ghost" in msg

    def test_message_records_that_the_mount_table_was_consulted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The claim cites its evidence, so the next reader can check it.

        Why: The previous message asserted "not mounted" on nothing but a failed
             stat, and was believed. Naming the mount table as the source is what
             makes the claim falsifiable.
        """
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volumes / "Ghost" / "output")
        assert "mount table" in str(exc_info.value)

    def test_unmounted_volume_helper_respects_the_mount_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_unmounted_volume no longer flags a volume the system says is mounted."""
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(
            output_guard,
            "_system_mount_points",
            lambda: frozenset({str(volumes / "Example")}),
        )
        assert _unmounted_volume(volumes / "Example" / "output") is None


class TestDeniedAncestor:
    """A privacy-denied ancestor outside /Volumes is reported, not skipped (#118).

    Why: macOS protects Desktop, Documents, Downloads and iCloud Drive the same
         way it protects removable volumes. _nearest_existing_ancestor treated a
         denied directory as absent and walked past it, so the guard probed some
         readable grandparent, passed, and left the real denial to blow up later.
    """

    def test_eperm_ancestor_is_reported_not_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A denied Documents-like directory names itself and the privacy remedy."""
        documents = tmp_path / "Documents"
        documents.mkdir()
        _deny_stat_for(monkeypatch, documents, errno.EPERM, "Operation not permitted")
        found = _denied_ancestor(documents / "xflux" / "out")
        assert found is not None
        assert found[0] == documents
        assert found[1].errno == errno.EPERM

        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(documents / "xflux" / "out")
        msg = str(exc_info.value)
        assert str(documents) in msg
        assert "Privacy & Security" in msg
        # It must not be mistaken for the volume cases.
        assert "not mounted" not in msg

    def test_reports_the_outermost_denied_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The protected root is named, not the deepest unreachable child.

        Why: A denial covers the whole subtree, so every level under it is denied
             too. "Grant access to ~/Documents" is a thing the reader can do;
             "grant access to ~/Documents/xflux/out/2026-08-05/images" is not.
        """
        documents = tmp_path / "Documents"
        documents.mkdir()
        _deny_stat_for(monkeypatch, documents, errno.EPERM, "Operation not permitted")
        found = _denied_ancestor(documents / "xflux" / "out" / "images")
        assert found is not None
        assert found[0] == documents

    def test_readable_ancestor_yields_no_finding(self, tmp_path: Path) -> None:
        """CONTROL: an ordinary tree reports no denied ancestor."""
        assert _denied_ancestor(tmp_path / "a" / "b") is None


class TestMountedVolumeUnreachableSplitsByErrno:
    """os.access saying "no" is not a diagnosis; the errno is (#118).

    Why: The mounted-but-unreachable branch blamed Finder ownership and network
         shares for every os.access failure. A TCC denial lands in exactly that
         branch and has none of those causes, so the reader was sent to untick a
         checkbox that would not have helped.
    """

    def test_eperm_listing_reports_privacy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A volume that stats fine but refuses listing with EPERM is a TCC denial.

        Simulated at os.access and os.listdir. Observed on this machine against
        genuinely TCC-protected directories (~/Library/Cookies, com.apple.TCC),
        where stat succeeds and listdir fails with EPERM.
        """
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        volume = volumes / "Example"
        volume.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(os, "access", lambda *a, **k: False)

        real_listdir = os.listdir

        def fake_listdir(path: Any = ".") -> Any:
            if str(path) == str(volume):
                raise OSError(errno.EPERM, "Operation not permitted", str(path))
            return real_listdir(path)

        monkeypatch.setattr(os, "listdir", fake_listdir)

        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(volume / "output" / "images")
        msg = str(exc_info.value)
        assert "Privacy & Security" in msg
        assert "not mounted" not in msg
        # The Finder-ownership advice belongs to the OTHER branch.
        assert "Ignore ownership" not in msg


#: Maximum lines in any failure message. Before #116 these ran to eight and nine
#: lines; a reader who has just lost a render does not reach paragraph four, and
#: everything past the action was already in docs/troubleshooting.md.
_MAX_MESSAGE_LINES = 4

#: Maximum characters of PROSE in any failure message — the tmp_path prefix is
#: normalised away first, because pytest's is ~130 characters long and appears
#: twice in every message, which would make this fence a measurement of the test
#: fixture. Before #116 the longest message was ~1,100 characters of prose. Both
#: fences are arbitrary in their exact value and not arbitrary in their existence:
#: without one, "shorten these" is undone one helpful sentence at a time.
_MAX_MESSAGE_CHARS = 560


def _raise_for(fn: Any, *args: Any) -> OutputDirError:
    """Call a guard entry point expected to fail and return the error."""
    with pytest.raises(OutputDirError) as exc_info:
        fn(*args)
    return exc_info.value


class TestFailureReasonCodes:
    """Every failure carries a machine-readable reason, not just prose (#116).

    Why: The UI banner and GET /v1/output/status have to tell an absent disk from
         a privacy denial to choose their wording and their call to action. The
         only signal used to be the message text, so a client had to grep for
         "not mounted" — which breaks the moment the prose is edited, as it just
         was. These assertions pin each branch to its code.
    """

    def test_unmounted_volume_reports_unmounted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An absent volume the mount table also disowns is UNMOUNTED."""
        from xgen.output_guard import OutputDirReason

        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        err = _raise_for(ensure_output_dir_writable, volumes / "Ghost" / "output")
        assert err.reason is OutputDirReason.UNMOUNTED

    def test_privacy_hidden_volume_reports_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mounted volume this process cannot stat is HIDDEN, never UNMOUNTED.

        Why: This is the #118 distinction expressed as data. A client that showed
             "connect the disk" for this code would repeat the original bug.
        """
        from xgen.output_guard import OutputDirReason

        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        volume = volumes / "Example"
        volume.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset({str(volume)}))
        _deny_stat_for(monkeypatch, volume, errno.EPERM, "Operation not permitted")
        err = _raise_for(ensure_output_dir_writable, volume / "output" / "images")
        assert err.reason is OutputDirReason.HIDDEN

    def test_privacy_denied_ancestor_reports_privacy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A TCC-denied directory outside /Volumes is PRIVACY."""
        from xgen.output_guard import OutputDirReason

        documents = tmp_path / "Documents"
        documents.mkdir()
        _deny_stat_for(monkeypatch, documents, errno.EPERM, "Operation not permitted")
        err = _raise_for(ensure_output_dir_writable, documents / "xflux" / "out")
        assert err.reason is OutputDirReason.PRIVACY

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses filesystem permission bits, so W_OK is always granted",
    )
    def test_read_only_ancestor_reports_not_writable(self, tmp_path: Path) -> None:
        """An ordinary mode refusal is NOT_WRITABLE."""
        from xgen.output_guard import OutputDirReason

        readonly = tmp_path / "readonly"
        readonly.mkdir()
        readonly.chmod(0o500)
        try:
            err = _raise_for(ensure_output_dir_writable, readonly / "images")
            assert err.reason is OutputDirReason.NOT_WRITABLE
        finally:
            readonly.chmod(0o700)

    def test_reason_serialises_as_a_plain_string(self) -> None:
        """The code crosses the API boundary without a custom encoder.

        Why: OutputStatusResponse.reason is a `str` field. A plain Enum would
             serialise as its repr or need an encoder; StrEnum just works.
        """
        from xgen.output_guard import OutputDirReason

        assert str(OutputDirReason.UNMOUNTED) == "unmounted"
        assert f"{OutputDirReason.HIDDEN}" == "hidden"


class TestMessagesStayShort:
    """Every failure message leads with the cause and the action, then stops (#116).

    Why: The maintainer's instruction for this area was "just alert if not
         available". Four branches of multi-paragraph prose is the opposite, and
         the extra paragraphs were duplicating docs/troubleshooting.md rather than
         adding anything. Accuracy — which branch fired, and on what evidence —
         is asserted by the classes above and is untouched; this fences the
         LENGTH, which nothing else would notice growing back.
    """

    def _messages(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
        """Produce one message per failure branch, with tmp_path normalised to /t.

        The real guard is driven through each branch — these are its own messages,
        not reconstructions — but pytest's tmp_path is a ~130-character string
        that every message interpolates twice, so it is replaced with a short
        stand-in before the length fence sees it. Only the path text changes; the
        prose being measured is exactly what a user reads.
        """
        out: dict[str, str] = {}

        volumes = tmp_path / "V"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)

        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        out["unmounted"] = str(_raise_for(ensure_output_dir_writable, volumes / "G" / "o"))

        mounted = volumes / "M"
        mounted.mkdir()
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset({str(mounted)}))
        _deny_stat_for(monkeypatch, mounted, errno.EPERM, "Operation not permitted")
        out["hidden"] = str(_raise_for(ensure_output_dir_writable, mounted / "o"))
        monkeypatch.undo()

        documents = tmp_path / "D"
        documents.mkdir()
        _deny_stat_for(monkeypatch, documents, errno.EPERM, "Operation not permitted")
        out["privacy"] = str(_raise_for(ensure_output_dir_writable, documents / "o"))
        monkeypatch.undo()

        plain = tmp_path / "P"
        plain.mkdir()

        def _refuse(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
            raise OSError(errno.EACCES, "Permission denied", str(path))

        monkeypatch.setattr(os, "open", _refuse)
        out["not_writable"] = str(_raise_for(ensure_output_dir_writable, plain / "o"))
        monkeypatch.undo()

        return {name: msg.replace(str(tmp_path), "/t") for name, msg in out.items()}

    def test_no_message_exceeds_the_line_fence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each message fits in a handful of lines, not a wall of text."""
        for name, msg in self._messages(tmp_path, monkeypatch).items():
            lines = msg.splitlines()
            assert len(lines) <= _MAX_MESSAGE_LINES, f"{name}: {len(lines)} lines\n{msg}"

    def test_no_message_exceeds_the_length_fence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Short lines are not a licence for many of them."""
        for name, msg in self._messages(tmp_path, monkeypatch).items():
            assert len(msg) <= _MAX_MESSAGE_CHARS, f"{name}: {len(msg)} chars\n{msg}"

    def test_the_first_line_carries_the_diagnosis(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cause is in line one, so a one-line UI banner is not a lie.

        Why: The Lightbox banner renders only the first line (the rest goes in the
             element's title). If the branch-distinguishing phrase migrated to
             line two, the banner would show four different failures as the same
             sentence — which is the diagnostic regression this whole area exists
             to prevent, reintroduced through the UI.
        """
        expected = {
            "unmounted": "is not mounted",
            "hidden": "invisible to xflux",
            "privacy": "TCC",
            "not_writable": "is not writable",
        }
        messages = self._messages(tmp_path, monkeypatch)
        for name, phrase in expected.items():
            first = messages[name].splitlines()[0]
            assert phrase in first, f"{name}: {first!r} does not carry {phrase!r}"

    def test_every_message_ends_with_the_documentation_pointer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What was cut is one hop away from every branch, not just some."""
        for name, msg in self._messages(tmp_path, monkeypatch).items():
            assert msg.splitlines()[-1].endswith("output-directory-issues"), name


#: An output dir on a volume that is guaranteed not to be mounted.
_GHOST_OUTPUT = Path("/Volumes/xgen-nonexistent-volume-xyz/output")


class TestPipelineWiring:
    """Every pipeline that writes to the output dir calls the guard first (#111).

    Why: The first cut of the guard was wired into image dispatch and video only.
         develop, infographic, video-extend and cloud-video each resolved and
         mkdir'd the output directory as their LAST step, so an unmounted volume
         surfaced as a bare "[Errno 13] Permission denied: '/Volumes/Example'" only
         after the whole run — the exact report that prompted this, reproduced
         against the live app via POST /v1/develop.
    """

    def test_run_develop_raises_before_reading_the_photo(self, tmp_path: Path) -> None:
        """develop fails on the output dir before it opens the source file.

        The source path does not exist, so reaching the decoder at all would
        raise FileNotFoundError instead. OutputDirError proves the guard runs
        first — before decode, before the render lock, before any model.
        """
        from xgen.config import AppConfig
        from xgen.develop.pipeline import DevelopSpec, run_develop

        config = AppConfig(
            _env_file=None,
            develop_scratch_dir=tmp_path / "scratch",
            render_lock_path=tmp_path / "render.lock",
        )
        spec = DevelopSpec(source=tmp_path / "absent.png", output_dir=_GHOST_OUTPUT)
        with pytest.raises(OutputDirError):
            run_develop(spec, config)

    def test_run_infographic_raises_before_the_network_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """infographic fails on the output dir before spending an API call.

        generate_content is the OpenRouter round-trip. Replacing it with a
        detonator proves the guard precedes it: reaching the network would fail
        the test with AssertionError, not OutputDirError.
        """
        from xgen.config import AppConfig
        from xgen.infographic import pipeline as infographic_pipeline
        from xgen.infographic.pipeline import InfographicSpec, run_infographic

        def _detonate(*args: Any, **kwargs: Any) -> str:
            raise AssertionError("generate_content ran before the output-dir guard")

        monkeypatch.setattr(infographic_pipeline, "generate_content", _detonate)
        spec = InfographicSpec(prompt="guard probe", output_dir=_GHOST_OUTPUT)
        with pytest.raises(OutputDirError):
            run_infographic(spec, AppConfig(_env_file=None))
