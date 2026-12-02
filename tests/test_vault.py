"""Tests for the private-vault module (xgen.vault) and JobManager isolation.

Why: The vault gates access to an AES-256 encrypted sparsebundle via hdiutil.
     The security-critical invariants are: the passphrase travels ONLY over
     stdin (never argv, never logs, never persisted), a wrong password is
     distinguishable (VaultAuthError -> 401), and a missing hdiutil / timeout
     degrades to a clean VaultError rather than a crash.
What: Every unit test monkeypatches xgen.vault.subprocess.run with a fake that
     records the argv + stdin bytes and returns a canned CompletedProcess — the
     conftest Wan guard does NOT intercept hdiutil, so each test installs its
     own mock. Assertions verify the passphrase appears in `input=` and NEVER
     in the argv list. One @pytest.mark.integration test does a REAL small
     create/attach/write/detach in a tmp dir (skipped by default via addopts).
Test: pytest tests/test_vault.py — all unit tests run offline; the integration
     test runs only under `-m integration` on a real macOS host.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import xgen.vault as vault

_TEST_PW = "test-pw"


@dataclass
class _RecordedRun:
    """One captured subprocess.run invocation (argv + the stdin bytes)."""

    args: list[str]
    input: bytes | None


@dataclass
class _FakeRunner:
    """A configurable stand-in for subprocess.run that records every call.

    Why: Lets each test assert the exact argv and stdin used, and script the
         returncode/stderr per hdiutil verb, without a real hdiutil.
    What: __call__ matches xgen.vault._run's keyword usage (input=,
         capture_output=, timeout=, check=). `results` maps the hdiutil verb
         (args[1], e.g. "create"/"attach"/"detach") to a
         (returncode, stderr_bytes) tuple; a `-force` detach retry is keyed
         "detach-force". Missing keys default to success (0, b"").
    Test: Used throughout this module via monkeypatch.setattr.
    """

    results: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    calls: list[_RecordedRun] = field(default_factory=list)

    def __call__(
        self,
        args: list[str],
        *,
        input: bytes | None = None,  # noqa: A002 - matches subprocess.run's kwarg name
        capture_output: bool = False,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(_RecordedRun(args=list(args), input=input))
        verb = args[1] if len(args) > 1 else ""
        if verb == "detach" and "-force" in args:
            verb = "detach-force"
        returncode, stderr = self.results.get(verb, (0, b""))
        return subprocess.CompletedProcess(args, returncode, stdout=b"", stderr=stderr)


def _assert_pw_only_in_stdin(runner: _FakeRunner) -> None:
    """Assert the passphrase is in every stdin payload and never in any argv."""
    for call in runner.calls:
        assert call.input == _TEST_PW.encode()
        for token in call.args:
            assert _TEST_PW not in token


# ---------------------------------------------------------------------------
# unlock() — create-once, attach, auth, missing-tool, timeout, idempotent
# ---------------------------------------------------------------------------


def test_unlock_create_once_then_attach(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Why: First-ever unlock must create the sparsebundle then attach it.
    What: image_path absent + mountpoint not mounted -> two hdiutil calls
         (create, then attach), both fed the passphrase over stdin.
    Test: create + attach called in order; passphrase in stdin, never in argv;
         is_unlocked() flips True; active_root() == mountpoint.
    """
    runner = _FakeRunner()
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "vault" / "xflux-private.sparsebundle"
    mountpoint = tmp_path / "vault" / "mnt"

    root = vault.unlock(_TEST_PW, image_path=image_path, mountpoint=mountpoint)

    assert root == mountpoint
    assert vault.is_unlocked() is True
    assert vault.active_root() == mountpoint
    verbs = [c.args[1] for c in runner.calls]
    assert verbs == ["create", "attach"]
    # create uses the AES-256 encrypted-sparsebundle recipe.
    assert "-encryption" in runner.calls[0].args
    assert "AES-256" in runner.calls[0].args
    assert "SPARSEBUNDLE" in runner.calls[0].args
    # attach mounts -nobrowse at the given mountpoint.
    assert "-nobrowse" in runner.calls[1].args
    assert str(mountpoint) in runner.calls[1].args
    _assert_pw_only_in_stdin(runner)


def test_unlock_attach_only_when_image_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: An existing vault must NOT be recreated — only attached.
    What: image_path present -> a single attach call, no create.
    Test: exactly one call, verb "attach".
    """
    runner = _FakeRunner()
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "existing.sparsebundle"
    image_path.mkdir()  # a sparsebundle is a directory; presence is what matters
    mountpoint = tmp_path / "mnt"

    vault.unlock(_TEST_PW, image_path=image_path, mountpoint=mountpoint)

    assert [c.args[1] for c in runner.calls] == ["attach"]
    _assert_pw_only_in_stdin(runner)


def test_unlock_wrong_password_raises_auth_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: A wrong passphrase must be a distinct, retryable signal (401 at API).
    What: attach exits non-zero with stderr containing "Authentication error"
         (case-insensitive) -> VaultAuthError; state stays locked.
    Test: raises VaultAuthError; is_unlocked() stays False.
    """
    runner = _FakeRunner(results={"attach": (1, b"hdiutil: attach: Authentication error\n")})
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()
    mountpoint = tmp_path / "mnt"

    with pytest.raises(vault.VaultAuthError):
        vault.unlock(_TEST_PW, image_path=image_path, mountpoint=mountpoint)
    assert vault.is_unlocked() is False
    _assert_pw_only_in_stdin(runner)


def test_unlock_other_error_raises_generic_vault_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: A non-auth failure must surface a REDACTED reason (never raw stderr).
    What: attach exits non-zero with an unrelated stderr -> VaultError whose
         message carries only the exit code, not the stderr text.
    Test: raises VaultError; the raw stderr string is NOT in the message.
    """
    runner = _FakeRunner(results={"attach": (7, b"super secret internal detail")})
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()

    with pytest.raises(vault.VaultError) as excinfo:
        vault.unlock(_TEST_PW, image_path=image_path, mountpoint=tmp_path / "mnt")
    assert not isinstance(excinfo.value, vault.VaultAuthError)
    assert "super secret internal detail" not in str(excinfo.value)


def test_unlock_missing_hdiutil_raises_vault_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: On a host without hdiutil the module must fail cleanly, not crash.
    What: subprocess.run raising FileNotFoundError -> VaultError mentioning the
         macOS/hdiutil requirement.
    Test: raises VaultError; message names hdiutil.
    """

    def _raise(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError("no such file: hdiutil")

    monkeypatch.setattr(vault.subprocess, "run", _raise)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()

    with pytest.raises(vault.VaultError) as excinfo:
        vault.unlock(_TEST_PW, image_path=image_path, mountpoint=tmp_path / "mnt")
    assert "hdiutil" in str(excinfo.value)
    assert vault.is_unlocked() is False


def test_unlock_timeout_raises_vault_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Why: A hung hdiutil must not hang the request thread indefinitely.
    What: subprocess.run raising TimeoutExpired -> VaultError.
    Test: raises VaultError.
    """

    def _raise(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired("hdiutil", 1)

    monkeypatch.setattr(vault.subprocess, "run", _raise)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()

    with pytest.raises(vault.VaultError):
        vault.unlock(_TEST_PW, image_path=image_path, mountpoint=tmp_path / "mnt")


def test_unlock_idempotent_when_already_mounted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: A second unlock (already-mounted) must be a harmless no-op.
    What: os.path.ismount(mountpoint) True -> unlock records the root and
         returns WITHOUT any hdiutil call.
    Test: subprocess.run never called; is_unlocked() True.
    """
    runner = _FakeRunner()
    monkeypatch.setattr(vault.subprocess, "run", runner)
    monkeypatch.setattr(vault.os.path, "ismount", lambda _p: True)

    mountpoint = tmp_path / "mnt"
    root = vault.unlock(_TEST_PW, image_path=tmp_path / "v.sparsebundle", mountpoint=mountpoint)

    assert root == mountpoint
    assert vault.is_unlocked() is True
    assert runner.calls == []


# ---------------------------------------------------------------------------
# lock() — detach, resource-busy retry, no-op when locked
# ---------------------------------------------------------------------------


def test_lock_detaches_and_clears_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Why: Locking must detach the volume and return to the locked state.
    What: After a mocked unlock, lock() issues one hdiutil detach and clears
         is_unlocked().
    Test: one detach call; is_unlocked() False afterwards.
    """
    runner = _FakeRunner()
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()
    mountpoint = tmp_path / "mnt"
    vault.unlock(_TEST_PW, image_path=image_path, mountpoint=mountpoint)
    runner.calls.clear()

    vault.lock()

    assert [c.args[1] for c in runner.calls] == ["detach"]
    assert vault.is_unlocked() is False


def test_lock_retries_with_force_on_resource_busy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: A busy volume (an open file under the mount) needs one -force retry.
    What: First detach exits non-zero with "Resource busy"; the retry adds
         -force and succeeds.
    Test: two detach calls; the second carries -force; is_unlocked() False.
    """
    runner = _FakeRunner(
        results={
            "detach": (16, b"hdiutil: detach failed - Resource busy"),
            "detach-force": (0, b""),
        }
    )
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()
    mountpoint = tmp_path / "mnt"
    vault.unlock(_TEST_PW, image_path=image_path, mountpoint=mountpoint)
    runner.calls.clear()

    vault.lock()

    assert len(runner.calls) == 2
    assert "-force" not in runner.calls[0].args
    assert "-force" in runner.calls[1].args
    assert vault.is_unlocked() is False


def test_lock_is_noop_when_already_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why: Locking with nothing mounted must never raise or shell out.
    What: lock() with _active_root None returns immediately, no subprocess call.
    Test: subprocess.run never called; no exception.
    """
    runner = _FakeRunner()
    monkeypatch.setattr(vault.subprocess, "run", runner)

    assert vault.is_unlocked() is False
    vault.lock()  # must not raise
    assert runner.calls == []


def test_lock_never_raises_on_failed_detach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: An already-detached / stuck volume must not make lock() raise.
    What: detach exits non-zero with a non-busy error; lock() swallows it and
         still clears the state.
    Test: no exception; is_unlocked() False.
    """
    runner = _FakeRunner(results={"detach": (1, b"hdiutil: detach failed - no such volume")})
    monkeypatch.setattr(vault.subprocess, "run", runner)

    image_path = tmp_path / "v.sparsebundle"
    image_path.mkdir()
    vault.unlock(_TEST_PW, image_path=image_path, mountpoint=tmp_path / "mnt")

    vault.lock()  # must not raise despite the failed detach
    assert vault.is_unlocked() is False


# ---------------------------------------------------------------------------
# default paths + safe import
# ---------------------------------------------------------------------------


def test_default_image_path_honours_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why: XGEN_VAULT_IMAGE_PATH must relocate the sparsebundle for tests/users.
    What: With the env set, default_image_path() returns it verbatim.
    Test: equals the override; unset -> under Application Support.
    """
    monkeypatch.setenv("XGEN_VAULT_IMAGE_PATH", "/tmp/custom.sparsebundle")
    assert vault.default_image_path() == Path("/tmp/custom.sparsebundle")
    monkeypatch.delenv("XGEN_VAULT_IMAGE_PATH")
    assert vault.default_image_path().name == "xflux-private.sparsebundle"


# ---------------------------------------------------------------------------
# JobManager isolation (wipe-on-lock)
# ---------------------------------------------------------------------------


def test_job_vault_active_reflects_lock_state_and_purge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Why: A job submitted while the vault is open must be wiped on lock so its
         prompt/result path can never leak afterwards; a normal job must survive.
    What: Inject one vault-tagged Job and one normal Job directly into a
         JobManager (bypassing the worker/queue for determinism), then
         purge_vault_jobs() and assert only the vault job is gone. Also verifies
         Job.vault_active's default_factory reads xgen.vault.is_unlocked() at
         construction time.
    Test: normal Job -> vault_active False; Job built while unlocked ->
         vault_active True; purge removes only the vault job and returns 1.
    """
    from datetime import UTC, datetime

    from xgen.api.jobs import Job, JobKind, JobManager, JobStatus
    from xgen.config import AppConfig

    # Vault locked -> a freshly-built Job is not vault-tagged.
    normal_job = Job(
        id="normal",
        status=JobStatus.SUCCEEDED,
        kind=JobKind.GENERATE,
        prompt="ordinary",
        model="dev",
        created_at=datetime.now(UTC),
    )
    assert normal_job.vault_active is False

    # Vault unlocked -> a freshly-built Job IS vault-tagged (default_factory).
    monkeypatch.setattr(vault, "_active_root", tmp_path / "mnt")
    assert vault.is_unlocked() is True
    vault_job = Job(
        id="vaulted",
        status=JobStatus.SUCCEEDED,
        kind=JobKind.GENERATE,
        prompt="secret prompt",
        model="dev",
        created_at=datetime.now(UTC),
    )
    assert vault_job.vault_active is True

    cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
    mgr = JobManager(config=cfg, max_history=100)
    with mgr._lock:  # inject directly; the worker never dequeues un-enqueued ids
        mgr._jobs[normal_job.id] = normal_job
        mgr._jobs[vault_job.id] = vault_job

    removed = mgr.purge_vault_jobs()

    assert removed == 1
    assert mgr.get("vaulted") is None
    assert mgr.get("normal") is not None


# ---------------------------------------------------------------------------
# Integration: real hdiutil round-trip (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_real_sparsebundle_roundtrip(tmp_path: Path) -> None:
    """Why: End-to-end proof that the real hdiutil recipe creates, attaches,
         accepts a write, and detaches — the one path the mocks cannot cover.
    What: With a throwaway passphrase, unlock() a fresh small image in tmp_path,
         write a file inside the mount, then lock() and confirm it detaches.
    Test: RUN ONLY under `-m integration` on a real macOS host with hdiutil.
    """
    image_path = tmp_path / "it.sparsebundle"
    mountpoint = tmp_path / "it-mnt"

    root = vault.unlock("integration-pw", image_path=image_path, mountpoint=mountpoint)
    try:
        assert vault.is_unlocked() is True
        marker = root / "hello.txt"
        marker.write_text("inside the vault", encoding="utf-8")
        assert marker.read_text(encoding="utf-8") == "inside the vault"
    finally:
        vault.lock()
    assert vault.is_unlocked() is False
