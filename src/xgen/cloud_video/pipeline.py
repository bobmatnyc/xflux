"""Cloud text-to-video pipeline orchestrator: one prompt → one cloud MP4.

Why: Generating a cloud video means (1) submitting the prompt to a cloud
     provider's async endpoint, (2) polling until the job is terminal, then
     (3) downloading the finished MP4 and writing a sidecar. Fixing that order
     behind a single typed entry point (run_cloud_video) keeps the CLI/API/job
     layer thin and lets the whole flow be unit-tested offline by monkeypatching
     the provider-resolution seam — no network, no real key. Mirrors
     xgen.video_extend.pipeline's shape (typed spec → typed result, one seam),
     but delegates to the VideoProvider async abstraction (submit/poll/download)
     rather than a single hard-wired local backend.
What: CloudVideoSpec is the fully-typed, validated configuration.
     run_cloud_video() resolves the provider (lazy import of the video registry
     via a monkeypatchable seam), submits the job, polls to a terminal state with
     a backoff loop + overall stall timeout, raises on FAILED, downloads the MP4
     under spec.output_dir (or config.get_output_dir("videos")), writes a JSON
     sidecar, and returns a CloudVideoResult. Every heavy dependency (httpx via
     the providers) lives behind the provider seam so importing this module is
     cheap and offline-safe.
Test: See tests/test_cloud_video_pipeline.py — the _resolve_video_provider seam
     is monkeypatched to a fake VideoProvider whose submit/poll/download write a
     tiny MP4, asserting orchestration order, the FAILED-raises path, the
     stall-timeout path, and that a JSON sidecar is written.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from xgen.config import AppConfig
from xgen.generators.image import _build_output_stem, _default_now_tag
from xgen.output_guard import ensure_output_dir_writable

if TYPE_CHECKING:
    from xgen.providers.video_base import VideoProvider

# NOTE: xgen.providers.* is imported ONLY lazily inside functions (never at
# module top level). Importing the providers package pulls in xgen.api (via
# providers.base -> api.schemas), and xgen.api.jobs imports CloudVideoSpec from
# THIS module — a top-level providers import would create a submit-time import
# cycle. Mirrors video_extend.pipeline, which likewise imports no providers at
# module scope.

#: Seconds between status polls (a cloud video job runs for tens of seconds to a
#: few minutes; providers give no numeric percent, so a fixed ~6s poll keeps the
#: loop responsive without hammering the API).
_POLL_INTERVAL_SECONDS: float = 6.0

#: Overall stall timeout (seconds). A job that never reaches a terminal state
#: within this window raises rather than polling forever — 20 minutes comfortably
#: covers a long HD clip while still bounding a hung job.
_STALL_TIMEOUT_SECONDS: float = 20 * 60.0

#: A coarse, TIME-BASED progress callback: providers expose no numeric percent,
#: so run_cloud_video estimates a fraction (0.0-1.0) from elapsed vs. an expected
#: duration and calls this each poll. Optional — the job seam passes None.
CloudVideoProgressCallback = Callable[[float], None]

#: Expected wall-clock duration (seconds) used only to shape the coarse progress
#: estimate's approach curve; the real job may finish sooner or later.
_EXPECTED_DURATION_SECONDS: float = 90.0


class CloudVideoSpec(BaseModel):
    """Fully-typed, validated configuration for one run_cloud_video() call.

    Why: A single Pydantic model lets the CLI/API job layer and tests share
         identical validation semantics without re-implementing field logic at
         each call site (mirrors VideoExtendSpec's role). It is ALSO the request
         object handed to VideoProvider.submit — the providers read prompt/model/
         dimensions/duration/seed straight off it.
    What: prompt is the text description. provider selects the cloud backend
         ("together" or "atlascloud"). model is the provider-facing model slug
         (see GET /v1/video/models). width/height/duration_s/seed are optional
         generation overrides (None = provider default). output_dir defaults to
         config.get_output_dir("videos") when None. source_image, when set, turns
         this into an IMAGE-TO-VIDEO request: the still frame is handed to the
         provider (base64-inlined by the adapter — no public hosting) and the
         clip is generated continuing from it. It is None for the plain t2v path;
         a provider that does not advertise supports_i2v rejects a spec that
         carries it (run_cloud_video guards this).
    Test: A spec with prompt/provider/model is valid. duration_s=8.0 and seed=7
         round-trip onto the built spec. A source_image on an i2v-capable
         provider round-trips; on a t2v-only provider it raises. See
         tests/test_cloud_video_pipeline.py.
    """

    prompt: str
    provider: Literal["together", "atlascloud"]
    model: str
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    seed: int | None = None
    source_image: Path | None = None
    output_dir: Path | None = None


class CloudVideoResult(BaseModel):
    """Outcome of a successful run_cloud_video() invocation.

    Why: Typed result lets callers (API job worker, tests) inspect what happened
         without re-parsing the JSON sidecar (mirrors VideoExtendResult's role).
    What: path is the downloaded MP4. prompt/provider/model echo the request.
         external_id is the provider's own job id (for provenance / support).
         generated_at is the UTC completion time.
    Test: Assert path exists; assert provider/model/external_id match the spec
         and the provider handle.
    """

    path: Path
    prompt: str
    provider: str
    model: str
    external_id: str
    generated_at: datetime


def _resolve_video_provider(name: str) -> VideoProvider:
    """Resolve a provider name to a VideoProvider instance — the test seam.

    Why: Isolating provider resolution here lets tests replace the whole provider
         (submit/poll/download) with a fake by monkeypatching THIS function,
         without touching the registry or httpx — mirrors video_extend's seam
         pattern. The registry (and, transitively, the httpx-importing providers)
         is imported lazily so importing this module stays cheap and offline-safe.
    What: Delegates to xgen.providers.video_registry.resolve_video_provider.
    Test: Monkeypatch xgen.cloud_video.pipeline._resolve_video_provider in
         tests/test_cloud_video_pipeline.py.
    """
    from xgen.providers.video_registry import (  # noqa: PLC0415 — lazy; keeps httpx out
        resolve_video_provider,
    )

    return resolve_video_provider(name)


def _poll_until_terminal(
    provider: VideoProvider,
    handle: object,
    config: AppConfig,
    progress_cb: CloudVideoProgressCallback | None,
) -> object:
    """Poll `handle` until the job is terminal; return the final VideoPollResult.

    Why: A cloud video job is asynchronous with no numeric progress, so this
         drives the submit→poll loop: sleep/backoff between polls, a coarse
         time-based progress estimate each tick, and an overall stall timeout so a
         hung job cannot poll forever.
    What: Calls provider.poll(handle, config) in a loop. Returns immediately when
         the status is SUCCEEDED or FAILED. On a non-terminal status, emits a
         coarse elapsed-based fraction via progress_cb (if given), enforces
         _STALL_TIMEOUT_SECONDS, and sleeps _POLL_INTERVAL_SECONDS before the next
         poll. A fake provider that returns a terminal status on the first poll
         never sleeps, keeping the offline tests fast.
    Test: A fake provider whose poll returns SUCCEEDED first-try returns without
         sleeping; a never-terminal fake plus a monkeypatched clock raises the
         stall RuntimeError. See tests/test_cloud_video_pipeline.py.
    """
    from xgen.providers.video_base import (  # noqa: PLC0415 — lazy; avoids the import cycle
        VideoJobStatus,
        VideoPollResult,
    )

    start = time.monotonic()
    while True:
        result = provider.poll(handle, config)  # type: ignore[arg-type]
        assert isinstance(result, VideoPollResult)  # narrows the seam's return type
        if result.status in (VideoJobStatus.SUCCEEDED, VideoJobStatus.FAILED):
            return result

        elapsed = time.monotonic() - start
        if progress_cb is not None:
            # Coarse asymptotic estimate toward 0.95 — never claims 100% before
            # the download actually lands (the caller reports completion).
            fraction = min(0.95, elapsed / (elapsed + _EXPECTED_DURATION_SECONDS))
            progress_cb(fraction)
        if elapsed > _STALL_TIMEOUT_SECONDS:
            raise RuntimeError(
                "Cloud video job did not complete within "
                f"{int(_STALL_TIMEOUT_SECONDS // 60)} minutes; it may have stalled. "
                "Try again or check the provider's status page."
            )
        time.sleep(_POLL_INTERVAL_SECONDS)


def run_cloud_video(
    spec: CloudVideoSpec,
    config: AppConfig,
    progress_cb: CloudVideoProgressCallback | None = None,
) -> CloudVideoResult:
    """Generate one cloud text-to-video clip end-to-end and return its result.

    Why: One typed entry point so the CLI and the API job worker only build a
         CloudVideoSpec and read a CloudVideoResult — the fixed pipeline order
         (resolve → submit → poll → download → sidecar) lives here alone.
    What: (1) Resolves the provider via the _resolve_video_provider seam (and,
          when spec.source_image is set, requires the provider to advertise
          supports_i2v — else it raises a clear RuntimeError before any network
          call). (2) Submits the job (provider.submit). (3) Polls to a terminal state
          (_poll_until_terminal), raising RuntimeError on FAILED. (4) Downloads
          the MP4 to spec.output_dir (or config.get_output_dir("videos")) under a
          standard filesystem-safe stem. (5) Writes a JSON sidecar next to it.
          Returns a CloudVideoResult. progress_cb, when supplied, receives coarse
          time-based fractions during polling (the API job seam passes None).
    Test: See tests/test_cloud_video_pipeline.py — the provider seam is
          monkeypatched; asserts the MP4 + sidecar exist and the result echoes
          the spec/handle, and that a FAILED poll raises.
    """
    from xgen.providers.video_base import (  # noqa: PLC0415 — lazy; avoids the import cycle
        VideoJobStatus,
        VideoPollResult,
    )

    # #111: validate the output directory before submitting (and paying for) a
    # cloud job. This used to be checked only after the download completed.
    output_dir = spec.output_dir if spec.output_dir is not None else config.get_output_dir("videos")
    ensure_output_dir_writable(output_dir)

    provider = _resolve_video_provider(spec.provider)
    if spec.source_image is not None and not provider.supports_i2v:
        raise RuntimeError(
            f"Cloud provider {spec.provider!r} does not support image-to-video "
            "(video-extend). Use a provider with i2v support (e.g. 'atlascloud')."
        )
    handle = provider.submit(spec, config)

    poll_result = _poll_until_terminal(provider, handle, config, progress_cb)
    assert isinstance(poll_result, VideoPollResult)
    if poll_result.status == VideoJobStatus.FAILED:
        raise RuntimeError(
            f"Cloud video generation failed ({spec.provider}/{spec.model}): "
            f"{poll_result.error or 'unknown error'}"
        )

    # output_dir was resolved and validated at the top of this function (#111).
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_for_stem = spec.seed if spec.seed is not None else 0
    stem = _build_output_stem(spec.prompt, spec.model, seed_for_stem, _default_now_tag)
    out_path = output_dir / f"{stem}.mp4"

    provider.download(poll_result, out_path, config)

    result = CloudVideoResult(
        path=out_path,
        prompt=spec.prompt,
        provider=spec.provider,
        model=spec.model,
        external_id=handle.external_id,
        generated_at=datetime.now(UTC),
    )
    sidecar: dict[str, object] = {
        "prompt": spec.prompt,
        "provider": spec.provider,
        "model": spec.model,
        "external_id": handle.external_id,
        "width": spec.width,
        "height": spec.height,
        "duration_s": spec.duration_s,
        "seed": spec.seed,
        "output": str(out_path),
        "generated_at": result.generated_at.isoformat(),
    }
    out_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
    return result
