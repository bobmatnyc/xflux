"""VideoProvider — the uniform interface every cloud text-to-video backend implements.

Why: The cloud-video seam must drive a job through whichever cloud provider a
     request names (AtlasCloud or Together) without knowing the provider's
     internals. Unlike the image ImageProvider (providers/base.py), a cloud
     VIDEO render is ASYNCHRONOUS on the provider side: you POST a request, get
     back a request id, poll a status endpoint until the job is terminal, then
     fetch the finished MP4 from a returned URL. That three-step lifecycle
     (submit → poll → download) does not fit ImageProvider's single generate()
     call, so this is a PARALLEL ABC — deliberately NOT reusing ImageProvider —
     with the three methods the async lifecycle needs. The pipeline
     (xgen.cloud_video.pipeline.run_cloud_video), the job queue, and the
     result-download endpoints stay provider-agnostic because every provider
     returns the same handle/poll/result shapes.
What: VideoProviderModelSpec is the frozen per-model advertisement (parallel to
     ProviderModelSpec). VideoJobHandle is the opaque submit result the poll/
     download calls carry. VideoJobStatus normalises each provider's own status
     vocabulary to four states. VideoPollResult is one poll's outcome.
     VideoProvider(ABC) declares the class attributes (name, supports_i2v,
     CATALOGUE) and the three abstract methods (submit, poll, download).
     Text-to-video is the default path (supports_i2v defaults False). A provider
     that advertises supports_i2v=True ALSO honours an optional source frame:
     CloudVideoSpec.source_image, when set, makes submit() an image-to-video call
     (the adapter inlines the frame — see AtlasCloudVideoProvider). No method
     signature changes for i2v — the source frame rides on the spec that submit()
     already receives, so poll()/download() are unchanged across both modes.
Test: A dummy VideoProvider subclass with name/CATALOGUE set and the three
     methods implemented satisfies the ABC; instantiating VideoProvider directly
     raises TypeError. VideoProvider.CATALOGUE defaults to an empty tuple and
     supports_i2v defaults False. See tests/test_video_providers.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Literal

if TYPE_CHECKING:
    from pathlib import Path

    from xgen.cloud_video.pipeline import CloudVideoSpec
    from xgen.config import AppConfig


@dataclass(frozen=True)
class VideoProviderModelSpec:
    """One text-to-video model a cloud provider advertises via GET /v1/video/models.

    Why: Each cloud video provider owns the single source of truth for the model
         names it serves — mirrors ProviderModelSpec's role for image models so
         the catalogue endpoint never re-types (and risks drifting from) the
         provider's own model list.
    What: name is the provider-facing model slug (e.g.
         "alibaba/wan-2.7/text-to-video"). kind is "t2v" for every MVP model
         ("i2v" is reserved for phase 2 and unused today). default_duration_s is
         the provider's default clip length in seconds, or None when the provider
         has no fixed default. moderated flags a model whose PROVIDER enforces a
         non-bypassable content policy; it defaults False and is kept purely for
         symmetry with ProviderModelSpec — no MVP model sets it, and the UI
         surfaces it as an informational badge only.
    Test: An AtlasCloudVideoProvider.CATALOGUE entry round-trips into a
         VideoModelInfo without loss. See tests/test_video_providers.py.
    """

    name: str
    kind: Literal["t2v", "i2v"]
    default_duration_s: float | None
    moderated: bool = False


@dataclass(frozen=True)
class VideoJobHandle:
    """Opaque handle to one submitted cloud-video job, carried across poll/download.

    Why: submit() returns everything poll()/download() need to identify the job
         without the pipeline having to know each provider's id/URL conventions.
    What: provider is the registry key ("atlascloud"/"together"). external_id is
         the provider's own request/job id. model is the model slug the job ran
         (echoed into the result sidecar).
    Test: submit() returns a VideoJobHandle whose external_id matches the id the
         provider's submit response carried.
    """

    provider: str
    external_id: str
    model: str


class VideoJobStatus(StrEnum):
    """Normalised lifecycle states for a cloud-video job (across all providers).

    Why: AtlasCloud speaks created/processing/completed/failed; Together speaks
         its own vocabulary. Normalising to four states lets the pipeline's
         poll loop branch on a stable enum rather than each provider's raw
         strings.
    What: QUEUED (accepted, not started), PROCESSING (running), SUCCEEDED
         (terminal, a video URL is available), FAILED (terminal, an error is
         available). QUEUED and PROCESSING are non-terminal; the pipeline keeps
         polling until SUCCEEDED or FAILED.
    Test: assert VideoJobStatus.SUCCEEDED == "succeeded".
    """

    QUEUED = "queued"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class VideoPollResult:
    """The outcome of one poll() call.

    Why: A single typed carrier lets the pipeline decide (keep polling / download
         / raise) from one value without provider-specific branching.
    What: status is the normalised VideoJobStatus. video_url is the fetchable MP4
         URL, non-None only when status is SUCCEEDED. error is the provider's
         failure message, non-None only when status is FAILED.
    Test: A completed poll returns status=SUCCEEDED with a non-None video_url; a
         failed poll returns status=FAILED with a non-None error.
    """

    status: VideoJobStatus
    video_url: str | None = None
    error: str | None = None


class VideoProvider(ABC):
    """Abstract async cloud text-to-video backend (submit → poll → download).

    Why: One interface for every cloud video provider means the pipeline resolves
         a provider and drives the three-step lifecycle without branching on
         backend type.
    What: Subclasses declare `name` (the registry key), `supports_i2v` (False
         for the whole MVP — image-to-video is phase 2), and `CATALOGUE` (the
         provider's advertised t2v model list), and implement submit()/poll()/
         download(). Every method takes the AppConfig (for the provider API key
         and any config knobs). None of them ever logs the API key.
    Test: See module docstring + tests/test_video_providers.py.
    """

    #: Registry key / human-facing provider name (e.g. "atlascloud", "together").
    name: str = "base"
    #: Whether this provider honours an image-to-video source frame
    #: (CloudVideoSpec.source_image). When True, submit() adds the frame to the
    #: request (see AtlasCloudVideoProvider); when False, a spec carrying a
    #: source_image is rejected by run_cloud_video's i2v guard.
    supports_i2v: bool = False
    #: Models this provider advertises via GET /v1/video/models.
    CATALOGUE: ClassVar[tuple[VideoProviderModelSpec, ...]] = ()

    @abstractmethod
    def submit(self, req: CloudVideoSpec, config: AppConfig) -> VideoJobHandle:
        """Submit `req` to the provider and return a handle to the async job.

        Why: The provider render is asynchronous — this kicks it off and returns
             the id the subsequent poll()/download() calls need.
        What: Reads the t2v knobs off `req` (prompt/model/width/height/
             duration_s/seed), POSTs the provider's async generation request with
             Bearer auth, and returns a VideoJobHandle carrying the provider's
             request id. Raises an actionable RuntimeError on a missing key, a
             non-2xx response, or a moderation rejection (never leaking the key).
        Test: Provider-specific — see tests/test_video_providers.py.
        """
        raise NotImplementedError

    @abstractmethod
    def poll(self, handle: VideoJobHandle, config: AppConfig) -> VideoPollResult:
        """Poll the job named by `handle` once and return its normalised state.

        Why: The pipeline calls this on a loop until the result is terminal.
        What: GETs the provider's status endpoint for handle.external_id, maps the
             provider's raw status to a VideoJobStatus, and returns a
             VideoPollResult (with video_url on SUCCEEDED, error on FAILED).
             Raises RuntimeError on a non-2xx status response.
        Test: Provider-specific — see tests/test_video_providers.py.
        """
        raise NotImplementedError

    @abstractmethod
    def download(self, poll_result: VideoPollResult, dest: Path, config: AppConfig) -> None:
        """Download the finished MP4 named by `poll_result.video_url` into `dest`.

        Why: The final artefact is a URL the provider hosts; the pipeline needs
             it on local disk under the output dir.
        What: GETs poll_result.video_url (following redirects) and writes the
             bytes to `dest`. Raises RuntimeError when video_url is None (the
             caller must only call this on a SUCCEEDED poll) or on a non-2xx
             download response.
        Test: Provider-specific — see tests/test_video_providers.py.
        """
        raise NotImplementedError
