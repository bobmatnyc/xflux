"""AtlasCloudVideoProvider — AtlasCloud async text-to-video adapter (MVP: t2v only).

Why: Adds cloud text-to-video behind the VideoProvider async interface
     (submit → poll → download). AtlasCloud hosts Wan 2.7 t2v on an ASYNCHRONOUS
     REST endpoint (no sync mode for video), so the pipeline offloads a clip and
     fetches it once ready without any change to the job queue or the
     result-download endpoints. This is a network exception in an otherwise
     fully-local tool — it runs ONLY when a request selects provider="atlascloud".
What: The full contract below was LIVE-VERIFIED end-to-end on 2026-07-15 (real
     key, benign prompt, 720P/16:9/2s) — submit → poll → download produced a
     real 2.4 MB playable MP4:
       - submit(): POST https://api.atlascloud.ai/api/v1/model/generateImage
         (yes — the same path the image adapter uses; the `model` field
         discriminates image vs video) with Bearer auth and body:
           {model, prompt, resolution, ratio, duration, seed, prompt_extend}
         AtlasCloud video takes NO width/height — it uses a `resolution` enum
         (720P/1080P/1080P-SR/1440P-SR) plus a `ratio` enum (16:9/9:16/1:1/4:3/
         3:4), so this adapter maps the requested width/height to the nearest
         ratio + a resolution picked from the requested long edge (see
         _resolve_dimensions). duration is an INTEGER of seconds (2–15); seed
         defaults to -1 (AtlasCloud's random sentinel). NO enable_sync_mode —
         video is always async. The 200 response is the standard envelope
         {code, message, data:{id, status:"processing", urls:{get}, ...}}; the
         request id is data.id.
       - poll(): GET https://api.atlascloud.ai/api/v1/model/prediction/{id} —
         the same PredictionResponse envelope, now with data.status in
         {created, processing, completed, failed, unknown} and, on completion,
         data.outputs (a list of MP4 URLs). Status maps: created→QUEUED,
         processing/unknown→PROCESSING, completed→SUCCEEDED (video_url =
         data.outputs[0]), failed→FAILED (error = data.error). A truthy
         has_nsfw_contents surfaces as a FAILED moderation result.
       - download(): GET the outputs[0] URL (following redirects — the URL is an
         aliyuncs OSS object) and write the MP4 bytes to dest.
     Errors are actionable: a missing key names ATLASCLOUD_API_KEY / .env.local;
     any non-2xx surfaces its status + body; the API key is NEVER logged.

     Model catalogue: the Wan 2.7 t2v models were confirmed present in
     AtlasCloud's authenticated GET /api/v1/models catalogue (type "Video",
     categories ["TEXT-TO-VIDEO"]). `alibaba/wan-2.7/text-to-video` is the
     smoke-tested flagship; `alibaba/wan-2.7-pro/text-to-video` shares the same
     provider/family/shape (not individually smoke-tested). Neither is a
     openai/google-vendored model, so neither is moderated.

     i2v: supports_i2v is True. When a CloudVideoSpec carries a source_image (the
     video-extend last frame), submit() adds it INLINE as a base64 data-URI under
     the `image` body field (field name LIVE-verified against a real i2v probe —
     NO public hosting is involved) and swaps the model slug to its
     image-to-video sibling (`.../text-to-video` -> `.../image-to-video`, via
     _to_i2v_model). poll() and download() are byte-for-byte identical to the t2v
     path — the same data.id -> prediction poll -> data.outputs[0] envelope — so
     they are reused unchanged. The i2v models are NOT advertised in CATALOGUE
     (which drives the t2v /video page dropdown); they are reached only through
     the video-extend pipeline's cloud backend.
Test: With httpx.post/httpx.get monkeypatched, submit() decodes data.id into a
     VideoJobHandle, poll() maps the provider status to a VideoPollResult, and
     download() writes the fetched bytes — never touching the network. A missing
     key raises with "ATLASCLOUD_API_KEY". A non-200 raises with the status. A
     has_nsfw_contents poll yields a FAILED result. A spec with a source_image
     produces body["image"] (a data:image/png;base64 URI) and an image-to-video
     model. See tests/test_video_providers.py.
"""

from __future__ import annotations

import base64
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

#: Async AtlasCloud generation endpoint (shared with images; `model` discriminates).
_SUBMIT_ENDPOINT = "https://api.atlascloud.ai/api/v1/model/generateImage"
#: Poll endpoint template — the request id fills {id}.
_POLL_ENDPOINT = "https://api.atlascloud.ai/api/v1/model/prediction/{id}"

#: Per-model default clip duration in seconds (AtlasCloud's own schema default).
_MODEL_DEFAULT_DURATION_S: dict[str, float] = {
    "alibaba/wan-2.7/text-to-video": 5.0,
    "alibaba/wan-2.7-pro/text-to-video": 5.0,
}

#: HTTP timeouts (seconds). Submit/poll are quick JSON calls; the download of a
#: multi-MB MP4 gets a longer budget.
_REQUEST_TIMEOUT_SECONDS: float = 60.0
_DOWNLOAD_TIMEOUT_SECONDS: float = 300.0

#: Duration bounds AtlasCloud accepts (schema: minimum 2, maximum 15 seconds).
_MIN_DURATION_S: int = 2
_MAX_DURATION_S: int = 15
_DEFAULT_DURATION_S: int = 5

#: AtlasCloud random-seed sentinel (its schema default).
_RANDOM_SEED_SENTINEL: int = -1

#: Supported (ratio-name, width/height ratio) presets for aspect mapping.
_RATIO_PRESETS: tuple[tuple[str, float], ...] = (
    ("16:9", 16 / 9),
    ("9:16", 9 / 16),
    ("1:1", 1.0),
    ("4:3", 4 / 3),
    ("3:4", 3 / 4),
)

#: Long-edge threshold (px) at/above which the higher-quality 1080P preset is
#: requested; below it the faster/cheaper 720P preset is used.
_HD_LONG_EDGE_THRESHOLD: int = 1080


def _nearest_ratio(width: int, height: int) -> str:
    """Return the ratio preset name whose aspect is closest to width:height."""
    ratio = (width / height) if height else 1.0
    return min(_RATIO_PRESETS, key=lambda pair: abs(pair[1] - ratio))[0]


def _resolve_dimensions(width: int | None, height: int | None) -> tuple[str, str]:
    """Map an optional requested width/height to an AtlasCloud (resolution, ratio).

    Why: AtlasCloud video takes named presets, not arbitrary pixel dimensions
         (like Ideogram's image_size enum on the image side). This approximates
         the request onto the closest supported preset pair.
    What: Returns ("720P"|"1080P", "16:9"|…). When both dims are given, the ratio
         is the nearest aspect preset and the resolution is 1080P iff the long
         edge is >= _HD_LONG_EDGE_THRESHOLD, else 720P. When dims are absent,
         defaults to ("720P", "16:9") — a fast, cheap, landscape default.
    Test: (1280, 720) -> ("720P", "16:9"); (1920, 1080) -> ("1080P", "16:9");
         (720, 1280) -> ("720P", "9:16"); (None, None) -> ("720P", "16:9").
    """
    if width is None or height is None:
        return ("720P", "16:9")
    ratio = _nearest_ratio(width, height)
    resolution = "1080P" if max(width, height) >= _HD_LONG_EDGE_THRESHOLD else "720P"
    return (resolution, ratio)


def _resolve_duration(duration_s: float | None) -> int:
    """Clamp a requested duration (seconds) to AtlasCloud's 2–15 integer range."""
    if duration_s is None:
        return _DEFAULT_DURATION_S
    return max(_MIN_DURATION_S, min(_MAX_DURATION_S, int(round(duration_s))))


def _to_i2v_model(model: str) -> str:
    """Map a t2v model slug to its image-to-video sibling.

    Why: The same Wan 2.7 family serves both modes at slugs that differ only in
         the mode segment; deriving the i2v slug keeps the two in lockstep and is
         a no-op when an i2v slug is already supplied.
    What: Replaces the 'text-to-video' segment with 'image-to-video'. Returns the
         input unchanged when that segment is absent (already i2v).
    Test: 'alibaba/wan-2.7/text-to-video' -> '.../image-to-video'; the i2v slug
         round-trips unchanged. See tests/test_video_providers.py.
    """
    return model.replace("text-to-video", "image-to-video")


def _encode_frame_data_uri(path: Path) -> str:
    """Read a still frame and return it as a base64 'data:image/png;base64,...' URI.

    Why: AtlasCloud i2v takes the source frame INLINE (no public URL / hosting).
         The video-extend last frame is written as a PNG, so image/png is exact.
    What: base64-encodes the file bytes and prefixes the PNG data-URI scheme.
    Test: A tiny PNG round-trips to a 'data:image/png;base64,' prefixed string.
    """
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class AtlasCloudVideoProvider(VideoProvider):
    """AtlasCloud async text-to-video provider (Wan 2.7; submit → poll → download)."""

    name = "atlascloud"
    supports_i2v = True
    #: Single source of truth for GET /v1/video/models — built from
    #: _MODEL_DEFAULT_DURATION_S so the two can never drift.
    CATALOGUE: ClassVar[tuple[VideoProviderModelSpec, ...]] = tuple(
        VideoProviderModelSpec(name=model_name, kind="t2v", default_duration_s=duration)
        for model_name, duration in _MODEL_DEFAULT_DURATION_S.items()
    )

    def submit(self, req: CloudVideoSpec, config: AppConfig) -> VideoJobHandle:
        """Submit a t2v (or i2v, when req.source_image is set) job; return its handle.

        See the module docstring for the request contract and the i2v inline-frame
        handling.
        """
        import httpx  # noqa: PLC0415 — lazy; keeps httpx out of import-light paths

        key = config.atlascloud_api_key
        if not key:
            raise RuntimeError(
                "AtlasCloud provider is not configured: set ATLASCLOUD_API_KEY in "
                ".env.local (a git-ignored file at the project root) to use cloud "
                "video generation."
            )

        resolution, ratio = _resolve_dimensions(req.width, req.height)
        duration = _resolve_duration(req.duration_s)
        seed = req.seed if req.seed is not None else _RANDOM_SEED_SENTINEL

        # image-to-video: a source frame inlines as a base64 data-URI and the
        # model slug becomes its i2v sibling; the rest of the body is identical.
        used_model = _to_i2v_model(req.model) if req.source_image is not None else req.model
        body: dict[str, Any] = {
            "model": used_model,
            "prompt": req.prompt,
            "resolution": resolution,
            "ratio": ratio,
            "duration": duration,
            "seed": seed,
            "prompt_extend": True,
        }
        if req.source_image is not None:
            body["image"] = _encode_frame_data_uri(req.source_image)
        headers = _auth_headers(key)

        try:
            resp = httpx.post(
                _SUBMIT_ENDPOINT, headers=headers, json=body, timeout=_REQUEST_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as exc:  # network/timeout — never leak the key
            raise RuntimeError(f"AtlasCloud video submit failed: {exc}") from exc

        data = _decode_envelope(resp, action="submit")
        request_id = data.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise RuntimeError(
                f"AtlasCloud video submit returned no request id (data keys: {sorted(data.keys())})."
            )
        return VideoJobHandle(provider=self.name, external_id=request_id, model=used_model)

    def poll(self, handle: VideoJobHandle, config: AppConfig) -> VideoPollResult:
        """Poll one job and return its normalised state (see module docstring)."""
        import httpx  # noqa: PLC0415

        key = config.atlascloud_api_key
        if not key:
            raise RuntimeError(
                "AtlasCloud provider is not configured: set ATLASCLOUD_API_KEY in .env.local."
            )
        url = _POLL_ENDPOINT.format(id=handle.external_id)
        try:
            resp = httpx.get(url, headers=_auth_headers(key), timeout=_REQUEST_TIMEOUT_SECONDS)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"AtlasCloud video poll failed: {exc}") from exc

        data = _decode_envelope(resp, action="poll")

        nsfw = data.get("has_nsfw_contents")
        nsfw_flagged = bool(any(nsfw)) if isinstance(nsfw, list) else bool(nsfw)
        if nsfw_flagged:
            return VideoPollResult(
                status=VideoJobStatus.FAILED,
                error="AtlasCloud flagged this prompt/result as filtered content "
                "(has_nsfw_contents); adjust the prompt and retry.",
            )

        status = str(data.get("status", "")).lower()
        if status == "completed":
            outputs = data.get("outputs")
            if not isinstance(outputs, list) or not outputs or not isinstance(outputs[0], str):
                return VideoPollResult(
                    status=VideoJobStatus.FAILED,
                    error="AtlasCloud reported completion but returned no video URL.",
                )
            return VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url=outputs[0])
        if status == "failed":
            return VideoPollResult(
                status=VideoJobStatus.FAILED,
                error=str(data.get("error") or "AtlasCloud video generation failed."),
            )
        if status == "created":
            return VideoPollResult(status=VideoJobStatus.QUEUED)
        # processing, unknown, or anything else non-terminal — keep polling.
        return VideoPollResult(status=VideoJobStatus.PROCESSING)

    def download(self, poll_result: VideoPollResult, dest: Path, config: AppConfig) -> None:
        """Fetch the finished MP4 into `dest` (see module docstring)."""
        import httpx  # noqa: PLC0415

        if poll_result.video_url is None:
            raise RuntimeError("AtlasCloud download called without a completed video URL.")
        try:
            resp = httpx.get(
                poll_result.video_url, timeout=_DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"AtlasCloud video download failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"AtlasCloud video download failed (HTTP {resp.status_code}) from its result URL."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)


def _auth_headers(key: str) -> dict[str, str]:
    """Bearer auth + JSON headers for an AtlasCloud call (key never logged)."""
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _decode_envelope(resp: Any, *, action: str) -> dict[str, Any]:
    """Return the `data` object from an AtlasCloud PredictionResponse envelope.

    Why: Both submit and poll return the same {code, message, data:{…}} shape;
         concentrating status/error handling here keeps submit()/poll() readable
         and mirrors the image adapter's _decode_atlascloud_response.
    What: On a non-2xx status, raises RuntimeError with the status + body text
         (which never contains the API key). On a 200, returns the `data` dict;
         raises when `data` is missing/not an object.
    Test: A 200 envelope -> its data dict. A 401 -> RuntimeError mentioning 401.
    """
    status = resp.status_code
    if status != 200:
        detail = resp.text[:500] if hasattr(resp, "text") else ""
        raise RuntimeError(
            f"AtlasCloud video {action} failed (HTTP {status}): {detail or '(no body)'}"
        )
    envelope = resp.json()
    data = envelope.get("data") if isinstance(envelope, dict) else None
    if not isinstance(data, dict):
        keys = sorted(envelope.keys()) if isinstance(envelope, dict) else type(envelope).__name__
        raise RuntimeError(
            f"AtlasCloud video {action} returned a response without a `data` object (got: {keys})."
        )
    return data
