"""Tests for `xgen serve`'s default MLX-cache-cap / eviction behaviour.

Why: `xgen serve` builds a fresh generator per job and gets no cross-request
     benefit from a warm MLX cache today. `serve` defaults to `low_ram=True`
     (opt-out via `--no-low-ram`), propagated via XGEN_LOW_RAM the same way
     the existing `--lightbox` toggle propagates via XGEN_API_SERVE_LIGHTBOX
     — an env var that the factory-reimported `create_app()`'s `AppConfig()`
     picks up. NOTE: this flag only caps the MLX buffer cache during
     generation and evicts the per-job generator's own (already throwaway)
     cache afterward — it is NOT what keeps a server process from holding a
     model resident between jobs. That guarantee is unconditional and comes
     from the render lock's clear-on-release (see render_lock.py), which
     fires every job regardless of this flag. `serve` does not offer, and
     `--no-low-ram` does not produce, a "warm" mode that retains model
     weights between requests.
What: Uses Typer's CliRunner with `uvicorn.run` monkeypatched to a no-op
     recorder so no real server ever starts. Asserts --help documents the
     flag, and that invoking `serve` (default and --no-low-ram) sets
     os.environ["XGEN_LOW_RAM"] correctly before uvicorn.run is called.
Test: All tests are offline — no real server boot, no model loads, no MLX.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from typer.testing import CliRunner

from xgen.cli import app


@pytest.fixture
def runner() -> CliRunner:
    """Provide a Typer CliRunner for each test."""
    return CliRunner()


def _patch_uvicorn_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace uvicorn.run with a recorder that never boots a real server.

    Why: `serve()` lazily imports uvicorn and calls uvicorn.run(...) as its
         last step; tests must observe that call without actually binding a
         socket or blocking forever.
    What: Monkeypatches uvicorn.run to append its kwargs to a list and
          return immediately. Returns that list for assertions.
    Test: Used by all tests in this module; the returned list has exactly
          one entry after a successful `serve` invocation.
    """
    import uvicorn

    calls: list[dict[str, Any]] = []

    def _fake_run(app_ref: object, **kwargs: object) -> None:
        calls.append({"app": app_ref, **kwargs})

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    return calls


class TestServeHelpDocumentsLowRam:
    """`xgen serve --help` documents the new --low-ram/--no-low-ram flag."""

    def test_low_ram_flag_in_help(self, runner: CliRunner) -> None:
        """Why: Users/agents must discover the eviction opt-out via --help.
        What: Invokes 'serve --help'; asserts exit 0 and the flag names appear.
        Test: exit_code == 0; '--low-ram' and '--no-low-ram' both in output.
        """
        result = runner.invoke(app, ["serve", "--help"])
        assert result.exit_code == 0, result.output
        assert "--low-ram" in result.output
        assert "--no-low-ram" in result.output

    def test_existing_lightbox_flag_still_present(self, runner: CliRunner) -> None:
        """Why: Regression guard — the new flag must not have displaced --lightbox.
        What: Invokes 'serve --help'; asserts --lightbox is still documented.
        Test: '--lightbox' in output.
        """
        result = runner.invoke(app, ["serve", "--help"])
        assert result.exit_code == 0, result.output
        assert "--lightbox" in result.output


class TestServeDefaultsToLowRamOn:
    """Invoking `serve` with no flags sets XGEN_LOW_RAM=1 before uvicorn.run."""

    def test_default_sets_env_var_to_one(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The conservative cache cap / per-job eviction must be ON by
             default — the whole point of Part 2. This does not, by itself,
             guarantee no resident model between jobs; that guarantee comes
             unconditionally from render_lock's clear-on-release.
        What: Invokes 'serve' (uvicorn.run mocked); asserts
             os.environ["XGEN_LOW_RAM"] == "1" and uvicorn.run was called once.
        Test: exit_code == 0; env var == "1"; exactly one recorded run() call.
        """
        # setenv (not delenv) so pytest registers an undo callback that
        # restores the ORIGINAL environment at teardown even though serve()
        # mutates os.environ directly (not through monkeypatch) below —
        # delenv(raising=False) on an absent key records no undo at all.
        # The value must be a parseable boolean distinct from the expected
        # result: serve() now resolves AppConfig() at invocation time (for the
        # host/port defaults), which validates every XGEN_* var — an
        # unparseable placeholder would raise before serve overwrites it.
        monkeypatch.setenv("XGEN_LOW_RAM", "0")
        calls = _patch_uvicorn_run(monkeypatch)

        result = runner.invoke(app, ["serve"])

        assert result.exit_code == 0, result.output
        assert os.environ.get("XGEN_LOW_RAM") == "1"
        assert len(calls) == 1

    def test_default_config_has_low_ram_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Why: The env var must actually reach AppConfig() as used by create_app().
        What: Mirrors what create_app() does after `serve` sets the env var:
             constructs AppConfig() fresh and reads .low_ram.
        Test: cfg.low_ram is True.
        """
        from xgen.config import AppConfig

        monkeypatch.setenv("XGEN_LOW_RAM", "1")
        cfg = AppConfig(_env_file=None)
        assert cfg.low_ram is True


class TestServeNoLowRamOptOut:
    """--no-low-ram skips the proactive MLX cache cap (it does not make serve warm)."""

    def test_no_low_ram_sets_env_var_to_zero(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Users must be able to opt out of the conservative cache cap.
             This does NOT produce a warm/resident server — render_lock still
             clears the cache unconditionally on every job's lock release.
        What: Invokes 'serve --no-low-ram' (uvicorn.run mocked); asserts
             os.environ["XGEN_LOW_RAM"] == "0".
        Test: exit_code == 0; env var == "0".
        """
        # setenv (not delenv) so pytest registers an undo callback that
        # restores the ORIGINAL environment at teardown even though serve()
        # mutates os.environ directly (not through monkeypatch) below —
        # delenv(raising=False) on an absent key records no undo at all.
        # Must be a parseable boolean (serve() now resolves AppConfig() at
        # invocation, validating every XGEN_* var) distinct from the "0" result.
        monkeypatch.setenv("XGEN_LOW_RAM", "1")
        _patch_uvicorn_run(monkeypatch)

        result = runner.invoke(app, ["serve", "--no-low-ram"])

        assert result.exit_code == 0, result.output
        assert os.environ.get("XGEN_LOW_RAM") == "0"

    def test_no_low_ram_config_has_low_ram_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Why: The "0" env value must parse to a falsy AppConfig.low_ram.
        What: Mirrors create_app()'s AppConfig() construction after the CLI
             sets XGEN_LOW_RAM=0.
        Test: cfg.low_ram is False.
        """
        from xgen.config import AppConfig

        monkeypatch.setenv("XGEN_LOW_RAM", "0")
        cfg = AppConfig(_env_file=None)
        assert cfg.low_ram is False


class TestServeCliOneShotUnaffected:
    """The CLI one-shot `image` command's low_ram default is untouched."""

    def test_serve_does_not_mutate_shared_module_config(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Part 2 must ONLY change `serve`'s effective default (via an env
             var consumed by the *separate* AppConfig() the uvicorn factory
             builds) — it must not mutate the shared `xgen.cli._config` object
             that other commands (`image`, `video`, `batch`) read their
             `--low-ram` default from. If it did, running `serve` once would
             silently flip the default for every subsequent CLI one-shot
             command in the same process.
        What: Records xgen.cli._config.low_ram before invoking `serve` with
             default flags (uvicorn.run mocked); asserts it is unchanged after.
        Test: _config.low_ram identical before and after `serve` runs.
        """
        import xgen.cli as cli_module

        before = cli_module._config.low_ram
        # setenv (not delenv) so pytest registers an undo callback that
        # restores the ORIGINAL environment at teardown even though serve()
        # mutates os.environ directly (not through monkeypatch) below —
        # delenv(raising=False) on an absent key records no undo at all.
        # Must be a parseable boolean: serve() now resolves AppConfig() at
        # invocation (for host/port), which validates every XGEN_* var.
        monkeypatch.setenv("XGEN_LOW_RAM", "0")
        _patch_uvicorn_run(monkeypatch)

        result = runner.invoke(app, ["serve"])

        assert result.exit_code == 0, result.output
        assert cli_module._config.low_ram == before

    def test_image_help_still_documents_low_ram_flag(self, runner: CliRunner) -> None:
        """Why: Regression guard that the shared --low-ram/--no-low-ram option
             on the `image` command still exists and is independent of `serve`.
        What: Invokes 'image --help'; asserts the flag is documented.
        Test: exit_code == 0; '--low-ram' in output.
        """
        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, result.output
        assert "--low-ram" in result.output
