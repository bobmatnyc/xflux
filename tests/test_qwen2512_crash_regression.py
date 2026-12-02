"""Regression tests: qwen-2512 (and any failing generation) must never crash the app.

Why: Generating with the `qwen-2512` model was observed to take down the WHOLE
     desktop app — not just fail the one job. Root cause: the model can trigger a
     NATIVE MLX crash (SIGSEGV in libmlx during eval) that aborts the process, and
     the desktop app runs the API server, the generation worker, AND the GUI in a
     SINGLE process, so that native abort killed everything. A native abort cannot
     be caught as a failed job the way an ordinary Python exception can.

     Two independent guarantees are exercised here:
       1. Pre-flight gate (xgen.model_registry.ensure_model_enabled, wired into
          xgen.dispatch._dispatch_image): an opt-in-only model like qwen-2512 is
          refused BEFORE any native weight load, as a clean, catchable
          UnverifiedModelError — so it surfaces as a FAILED job and the app stays
          alive, instead of reaching the native code path that crashes it.
       2. Worker robustness (xgen.api.jobs.Worker): ANY generation exception
          becomes a FAILED job with a clear message; the worker thread survives
          and keeps serving subsequent jobs — it never dies or crashes the process.

What: Runs jobs through a REAL JobManager (the production worker/queue wiring).
     The gated-model test uses the REAL seams end-to-end (no mflux, no network:
     the gate fires before any mflux import). The generic-exception test
     monkeypatches xgen.api.jobs._generate_image_seam to raise, mirroring every
     other JobManager test in the suite. Every wait uses JobManager.wait_for_job's
     bounded timeout so a regression FAILS FAST instead of hanging.
Test: See individual test docstrings.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import xgen.dispatch as dispatch
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.model_registry import UnverifiedModelError
from xgen.models import GenerationRequest, ImageResult

_WAIT_TIMEOUT_S = 5.0

#: A minimal valid 1x1 PNG so a successful job's result_path.exists() would hold.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_fake_generate_seam(out_dir: Path):
    """Return a fake _generate_image_seam that writes a tiny PNG without touching mflux."""

    def _fake(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"{req.seed or 0}.png"
        png.write_bytes(_TINY_PNG)
        return ImageResult(
            path=png,
            prompt=req.prompt,
            seed=req.seed or 0,
            model=req.model,
            steps=req.steps or 4,
            guidance=req.guidance or 0.0,
            width=req.width or 512,
            height=req.height or 512,
        )

    return _fake


class TestGatedModelFailsGracefully:
    """qwen-2512 becomes a FAILED job (not a crash) unless explicitly opted in."""

    def test_qwen_2512_becomes_failed_job_not_crash(self, tmp_path: Path) -> None:
        """A qwen-2512 generate job fails cleanly end-to-end; the worker stays alive.

        This drives the REAL seam chain (worker -> dispatcher -> _generate_image_seam
        -> local provider -> generate_image -> _dispatch_image), where the opt-in
        gate raises BEFORE any mflux/native code runs — no download, no network.
        """
        config = AppConfig(output_dir=tmp_path, enable_unverified_models=False)
        manager = JobManager(config=config, max_history=10)

        job_id = manager.submit(GenerateRequest(prompt="a red fox in snow", model="qwen-2512"))
        job = manager.wait_for_job(job_id, timeout=_WAIT_TIMEOUT_S)

        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.error is not None
        assert "qwen-2512" in job.error
        assert "XGEN_ENABLE_UNVERIFIED_MODELS" in job.error
        # The whole point: the worker (hence the app) is still alive afterward.
        assert manager.is_worker_alive() is True

    def test_worker_survives_and_serves_next_job_after_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After a gated failure, a subsequent ordinary job still succeeds.

        Proves the gate does not wedge or kill the single worker thread.
        """
        config = AppConfig(output_dir=tmp_path, enable_unverified_models=False)
        manager = JobManager(config=config, max_history=10)

        gated = manager.submit(GenerateRequest(prompt="a red fox", model="qwen-2512"))
        assert manager.wait_for_job(gated, timeout=_WAIT_TIMEOUT_S).status == JobStatus.FAILED

        # A normal model still works (seam faked so no mflux is needed).
        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam", _make_fake_generate_seam(tmp_path / "out")
        )
        ok = manager.submit(GenerateRequest(prompt="a blue fox", model="dev"))
        done = manager.wait_for_job(ok, timeout=_WAIT_TIMEOUT_S)
        assert done is not None
        assert done.status == JobStatus.SUCCEEDED


class TestWorkerRobustToAnyGenerationException:
    """ANY generation exception becomes a FAILED job; the worker never dies."""

    def test_generation_exception_is_failed_job_then_recovers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A raising seam -> FAILED job with the message; worker survives; next job OK."""
        manager = JobManager(config=AppConfig(output_dir=tmp_path), max_history=10)

        def _boom(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
            raise RuntimeError("simulated native-ish generation failure")

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _boom)
        failed = manager.submit(GenerateRequest(prompt="anything here", model="dev"))
        job = manager.wait_for_job(failed, timeout=_WAIT_TIMEOUT_S)
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.error == "simulated native-ish generation failure"
        assert manager.is_worker_alive() is True

        # Worker recovers: a good seam on the very next job succeeds.
        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam", _make_fake_generate_seam(tmp_path / "out")
        )
        ok = manager.submit(GenerateRequest(prompt="a green fox", model="dev"))
        done = manager.wait_for_job(ok, timeout=_WAIT_TIMEOUT_S)
        assert done is not None
        assert done.status == JobStatus.SUCCEEDED


class TestDispatchGateIsPreFlight:
    """The gate raises BEFORE the render lock is taken or a generator is built."""

    def test_gate_fires_before_lock_and_generator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """qwen-2512 without opt-in raises before render_lock / _select_generator run."""

        def _fail_lock(*_a: object, **_k: object) -> object:
            raise AssertionError("render_lock must not be acquired for a gated model")

        def _fail_select(*_a: object, **_k: object) -> object:
            raise AssertionError("_select_generator must not run for a gated model")

        monkeypatch.setattr(dispatch, "render_lock", _fail_lock)
        monkeypatch.setattr(dispatch, "_select_generator", _fail_select)

        req = GenerationRequest(prompt="a red fox", model="qwen-2512", output_dir=tmp_path)
        config = AppConfig(output_dir=tmp_path, enable_unverified_models=False)
        with pytest.raises(UnverifiedModelError):
            dispatch._dispatch_image(req, "plain", config)

    def test_optin_lets_dispatch_proceed_to_generator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With opt-in enabled, dispatch proceeds past the gate to the generator."""
        import contextlib

        reached: dict[str, bool] = {"selected": False}

        class _FakeGen:
            def generate(self, _req: GenerationRequest, progress_cb: object = None) -> str:
                return "ok"

        @contextlib.contextmanager
        def _noop_lock(*_a: object, **_k: object):
            yield

        def _select(*_a: object, **_k: object) -> _FakeGen:
            reached["selected"] = True
            return _FakeGen()

        monkeypatch.setattr(dispatch, "render_lock", _noop_lock)
        monkeypatch.setattr(dispatch, "_select_generator", _select)

        req = GenerationRequest(prompt="a red fox", model="qwen-2512", output_dir=tmp_path)
        config = AppConfig(output_dir=tmp_path, enable_unverified_models=True)
        result = dispatch._dispatch_image(req, "plain", config)
        assert reached["selected"] is True
        assert result == "ok"
