"""TogetherVideoProvider — Together AI async text-to-video adapter (MVP: t2v only).

Why: Adds a second cloud text-to-video backend behind the VideoProvider async
     interface (submit → poll → download), alongside the confirmed AtlasCloud
     path. Runs ONLY when a request selects provider="together".
What: PARTIALLY LIVE-VERIFIED 2026-07-15. What IS confirmed against the live API
     with the maintainer's real key:
       - The async submit endpoint is POST
         https://api.together.xyz/v1/videos/generations (a GET 405s it —
         POST-only; a bad body 400s with a real Together validation error, so the
         route exists and is reached).
       - The request body shape is {model, payload:{…}} — sending the prompt at
         the top level 400s ("validation failed for field 'payload'"); nesting it
         under `payload` passes body validation and reaches model resolution.
       - The Wan 2.7 t2v model id `Wan-AI/wan2.7-t2v` IS present in Together's
         authenticated GET /v1/models catalogue (type "video").
     What could NOT be verified end-to-end: every video model id (including
     `Wan-AI/wan2.7-t2v` and several others) returns HTTP 400 `model_not_found`
     on this account — Together video generation is NOT ENTITLED on the
     maintainer's account (the SAME key generates images fine, so this is an
     account/entitlement gap, not a code defect). Because no job could be
     submitted, the SUCCESS RESPONSE SHAPE, the POLL ENDPOINT, and the STATUS
     VOCABULARY below are IMPLEMENTED TO BEST DOCUMENTED UNDERSTANDING and are
     UNVERIFIED:
       - submit() posts {model, payload:{prompt, width?, height?, seed?,
         duration?}} and reads the async job id from the response's `id`
         (fallbacks: data.id, request_id).
       - poll() GETs https://api.together.xyz/v1/jobs/{id} — chosen because the
         /v1/jobs resource returns a structured Together error ("Jobs resource
         not found") for an unknown id, whereas the /v1/videos/* subpaths return
         a generic Next.js 404 page, indicating jobs is the real async-status
         resource. The status field is normalised defensively (queued/pending →
         QUEUED; running/processing/in_progress/started → PROCESSING;
         completed/succeeded/success/finished → SUCCEEDED; error/failed/canceled
         → FAILED). The output MP4 URL is extracted from several likely locations
         (see _extract_output_url).
       - download() GETs the output URL (following redirects) into dest.
     AtlasCloud is the CONFIRMED text-to-video path; treat Together as best-effort
     until an account with video entitlement can validate the response shapes.
     The API key is NEVER logged.

     i2v: supports_i2v is False — Together video generation is not entitled on the
     maintainer's account, so image-to-video could not be verified. The code is
     structured so enabling it later is a small, local change: flip supports_i2v
     to True and, in submit(), branch on req.source_image exactly as
     AtlasCloudVideoProvider does (inline the frame under the body's image field
     and select Together's i2v model id). Until then, run_cloud_video's i2v guard
     rejects a source_image routed here with a clear error before any network
     call, and the video-extend cloud backend routes to AtlasCloud.
Test: With httpx.post/httpx.get monkeypatched, submit() reads the job id,
     poll() maps a fake Together status envelope to a VideoPollResult, and
     download() writes the fetched bytes — never touching the network. A missing
     key raises with "TOGETHER_API_KEY". See tests/test_video_providers.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from xgen.providers.video_base import (
    VideoJobHandle,
    VideoJobStatus,
    VideoPollResult,
    VideoProvider,
    VideoProviderModelSpec,
)

if TYPE_CHECKING:
    from pathlib import Path

    from xgen.cloud_video.pipeline import CloudVideoSpec
    from xgen.config import AppConfig

#: Confirmed async submit endpoint (POST-only; {model, payload} body shape).
_SUBMIT_ENDPOINT = "https://api.together.xyz/v1/videos/generations"
#: Inferred poll endpoint template (see module docstring — UNVERIFIED).
_POLL_ENDPOINT = "https://api.together.xyz/v1/jobs/{id}"

#: Per-model default clip duration in seconds. Together's pricing page quotes
#: "per 5 seconds of video", so 5s is the natural default advertised via
#: GET /v1/video/models.
_MODEL_DEFAULT_DURATION_S: dict[str, float] = {
    "Wan-AI/wan2.7-t2v": 5.0,
}

#: HTTP timeouts (seconds).
_REQUEST_TIMEOUT_SECONDS: float = 60.0
_DOWNLOAD_TIMEOUT_SECONDS: float = 300.0

#: Raw provider status strings that map to each normalised state (inferred).
_QUEUED_STATES: frozenset[str] = frozenset({"queued", "pending", "created", "accepted"})
_PROCESSING_STATES: frozenset[str] = frozenset(
    {"running", "processing", "in_progress", "started", "generating"}
)
_SUCCEEDED_STATES: frozenset[str] = frozenset({"completed", "succeeded", "success", "finished"})
_FAILED_STATES: frozenset[str] = frozenset({"error", "failed", "canceled", "cancelled"})


class TogetherVideoProvider(VideoProvider):
    """Together AI async text-to-video provider (Wan 2.7; submit → poll → download)."""

    name = "together"
    supports_i2v = False
    #: Single source of truth for GET /v1/video/models.
    CATALOGUE: ClassVar[tuple[VideoProviderModelSpec, ...]] = tuple(
        VideoProviderModelSpec(name=model_name, kind="t2v", default_duration_s=duration)
        for model_name, duration in _MODEL_DEFAULT_DURATION_S.items()
    )

    def submit(self, req: CloudVideoSpec, config: AppConfig) -> VideoJobHandle:
        """Submit a t2v job and return its handle (see module docstring)."""
        import httpx  # noqa: PLC0415 — lazy; keeps httpx out of import-light paths

        key = config.together_api_key
        if not key:
            raise RuntimeError(
                "Together provider is not configured: set TOGETHER_API_KEY in "
                ".env.local (a git-ignored file at the project root) to use cloud "
                "video generation."
            )

        payload: dict[str, Any] = {"prompt": req.prompt}
        if req.width is not None:
            payload["width"] = req.width
        if req.height is not None:
            payload["height"] = req.height
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.duration_s is not None:
            payload["duration"] = int(round(req.duration_s))

        body: dict[str, Any] = {"model": req.model, "payload": payload}

        try:
            resp = httpx.post(
                _SUBMIT_ENDPOINT,
                headers=_auth_headers(key),
                json=body,
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:  # network/timeout — never leak the key
            raise RuntimeError(f"Together video submit failed: {exc}") from exc

        if resp.status_code not in (200, 201, 202):
            detail = resp.text[:500] if hasattr(resp, "text") else ""
            lowered = detail.lower()
            if "safety" in lowered or "nsfw" in lowered or "content policy" in lowered:
                raise RuntimeError(
                    "Together flagged this prompt as filtered content "
                    f"(HTTP {resp.status_code}); adjust the prompt and retry. Detail: {detail}"
                )
            raise RuntimeError(
                f"Together video submit failed (HTTP {resp.status_code}): {detail or '(no body)'}"
            )

        data = resp.json()
        request_id = _extract_job_id(data)
        if not request_id:
            keys = sorted(data.keys()) if isinstance(data, dict) else type(data).__name__
            raise RuntimeError(f"Together video submit returned no job id (response keys: {keys}).")
        return VideoJobHandle(provider=self.name, external_id=request_id, model=req.model)

    def poll(self, handle: VideoJobHandle, config: AppConfig) -> VideoPollResult:
        """Poll one job and return its normalised state (see module docstring)."""
        import httpx  # noqa: PLC0415

        key = config.together_api_key
        if not key:
            raise RuntimeError(
                "Together provider is not configured: set TOGETHER_API_KEY in .env.local."
            )
        url = _POLL_ENDPOINT.format(id=handle.external_id)
        try:
            resp = httpx.get(url, headers=_auth_headers(key), timeout=_REQUEST_TIMEOUT_SECONDS)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Together video poll failed: {exc}") from exc
        if resp.status_code != 200:
            detail = resp.text[:500] if hasattr(resp, "text") else ""
            raise RuntimeError(
                f"Together video poll failed (HTTP {resp.status_code}): {detail or '(no body)'}"
            )

        data = resp.json()
        # The status may live at the top level or under a `data`/`job` wrapper.
        record = data.get("data") if isinstance(data.get("data"), dict) else data
        status = str(record.get("status", "")).lower()

        if status in _SUCCEEDED_STATES:
            video_url = _extract_output_url(record) or _extract_output_url(data)
            if not video_url:
                return VideoPollResult(
                    status=VideoJobStatus.FAILED,
                    error="Together reported completion but returned no video URL.",
                )
            return VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url=video_url)
        if status in _FAILED_STATES:
            return VideoPollResult(
                status=VideoJobStatus.FAILED,
                error=str(record.get("error") or "Together video generation failed."),
            )
        if status in _QUEUED_STATES:
            return VideoPollResult(status=VideoJobStatus.QUEUED)
        # running/processing or any unrecognised non-terminal status — keep polling.
        return VideoPollResult(status=VideoJobStatus.PROCESSING)

    def download(self, poll_result: VideoPollResult, dest: Path, config: AppConfig) -> None:
        """Fetch the finished MP4 into `dest` (see module docstring)."""
        import httpx  # noqa: PLC0415

        if poll_result.video_url is None:
            raise RuntimeError("Together download called without a completed video URL.")
        try:
            resp = httpx.get(
                poll_result.video_url, timeout=_DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Together video download failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"Together video download failed (HTTP {resp.status_code}) from its result URL."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)


def _auth_headers(key: str) -> dict[str, str]:
    """Bearer auth + JSON headers for a Together call (key never logged)."""
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _extract_job_id(data: Any) -> str | None:
    """Return the async job id from a Together submit response (inferred shape).

    Why: The exact success field could not be verified live (no video
         entitlement). This reads the most likely id locations defensively.
    What: Tries data.id, data.request_id, then data.data.id. Returns the first
         non-empty string, else None.
    Test: {"id": "abc"} -> "abc"; {"data": {"id": "x"}} -> "x"; {} -> None.
    """
    if not isinstance(data, dict):
        return None
    for key in ("id", "request_id", "job_id"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    inner = data.get("data")
    if isinstance(inner, dict):
        return _extract_job_id(inner)
    return None


def _extract_output_url(record: Any) -> str | None:
    """Return the MP4 URL from a completed Together job record (inferred shape).

    Why: The success payload shape is unverified; the output URL could sit under
         several documented conventions. This probes the likely ones.
    What: Checks, in order: record.output (str, or {url}, or [str], or [{url}]),
         record.url, record.video_url, record.output_url. Returns the first
         usable string, else None.
    Test: {"output": "http://x.mp4"} -> that; {"output": {"url": "u"}} -> "u";
         {"output": [{"url": "u"}]} -> "u"; {"video_url": "v"} -> "v"; {} -> None.
    """
    if not isinstance(record, dict):
        return None

    def _from_value(value: Any) -> str | None:
        if isinstance(value, str) and value:
            return value
        if isinstance(value, dict):
            url = value.get("url")
            return url if isinstance(url, str) and url else None
        if isinstance(value, list) and value:
            return _from_value(value[0])
        return None

    for key in ("output", "url", "video_url", "output_url", "result"):
        url = _from_value(record.get(key))
        if url:
            return url
    return None
