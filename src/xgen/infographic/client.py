"""Minimal OpenRouter chat-completions client for infographic content.

Why: The infographic feature drafts its content with an LLM, and video-extend
     captions a video's last frame with a VISION LLM. OpenRouter exposes a
     single OpenAI-compatible POST endpoint, so a tiny purpose-built client
     (rather than a heavyweight SDK) is enough — it keeps the dependency surface
     minimal and every error typed and actionable. This is the ONE place in xgen
     that reaches the network; all rendering stays local.
What: OpenRouterError is the typed base; MissingApiKeyError (unconfigured key,
     with a fix-it message) and OpenRouterHTTPError (transport/HTTP/timeout, with
     detail) are its two concrete forms. chat_completion() POSTs a single
     system+user text message pair and returns the assistant's text.
     describe_image() POSTs a single user message carrying a text instruction
     AND a base64 data-URL image content block (the OpenAI-compatible
     `image_url` part) to a VISION model, returning the model's description of
     the image. Both funnel through _chat_request(), which owns the shared
     key-check / header / POST / error-normalisation / content-extraction path.
     httpx is already in the dependency tree, so it is used (imported lazily
     inside the call). The API key is read from AppConfig and NEVER logged or
     included in any error message.
Test: chat_completion with config.openrouter_api_key=None raises
     MissingApiKeyError whose message names OPENROUTER_API_KEY and .env.local.
     A monkeypatched httpx.Client returning a canned JSON body yields the
     assistant text. A non-2xx response raises OpenRouterHTTPError carrying the
     status code. The key never appears in any exception string. describe_image
     posts a messages payload whose user content is a list containing an
     {"type":"image_url", ...} part carrying a "data:image/png;base64," URL,
     and returns the stripped assistant text.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TYPE_CHECKING

from xgen.config import AppConfig

if TYPE_CHECKING:
    pass

#: OpenRouter chat-completions endpoint (OpenAI-compatible).
OPENROUTER_URL: str = "https://openrouter.ai/api/v1/chat/completions"

#: Default vision-capable model for describe_image(). MUST be a vision model —
#: describe_image sends an image content block, so falling back to a text-only
#: default (e.g. config.infographic_model, which a user may have set to a
#: text-only slug) would fail at the provider. Overridable per-call via the
#: `model` argument (video-extend threads config.video_extend_vision_model in).
DEFAULT_VISION_MODEL: str = "anthropic/claude-sonnet-4.5"

#: Maps an image file suffix to the MIME type used in the data-URL prefix.
#: Only the raster formats the last-frame extractor can produce (PNG) plus the
#: common still formats a caller might pass directly. Unknown suffixes fall
#: back to image/png (the extractor's own output format).
_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

#: Default per-request timeout in seconds. Content drafts are short but the
#: model may think for a while; 120s is generous without hanging forever.
_REQUEST_TIMEOUT_SECONDS: float = 120.0

#: Sent as HTTP-Referer / X-Title so OpenRouter can attribute the traffic.
#: Neither header carries any secret.
_REFERER: str = "https://github.com/bobmatnyc/xflux"
_TITLE: str = "xgen infographic"


class OpenRouterError(Exception):
    """Base class for all OpenRouter client failures.

    Why: Callers (pipeline, CLI, MCP, API) catch this one type to surface a
         clean message instead of a raw traceback, the same way xgen's other
         domain errors work.
    What: Concrete subclasses are MissingApiKeyError and OpenRouterHTTPError.
    Test: isinstance(MissingApiKeyError(...), OpenRouterError) is True.
    """


class MissingApiKeyError(OpenRouterError):
    """Raised when no OpenRouter API key is configured.

    Why: The infographic feature cannot draft content without a key; failing
         fast with an actionable message (rather than a 401 from the server) is
         friendlier and never leaks a partial/empty key.
    What: Carries a fixed message naming the env var and .env.local file.
    Test: str(MissingApiKeyError()) contains "OPENROUTER_API_KEY" and ".env.local".
    """

    def __init__(self) -> None:
        super().__init__(
            "OpenRouter API key is not configured. Infographic content generation "
            "needs a key: set OPENROUTER_API_KEY in .env.local at the project root "
            "(or export OPENROUTER_API_KEY / XGEN_OPENROUTER_API_KEY). Content is "
            "drafted via OpenRouter; all rendering stays local."
        )


class OpenRouterHTTPError(OpenRouterError):
    """Raised for transport, timeout, or non-2xx HTTP responses from OpenRouter.

    Why: Network errors must be surfaced with detail, never swallowed — a failed
         draft should tell the user what went wrong (status code, message).
    What: status_code is the HTTP status when a response was received, else None
         (transport/timeout error). detail is a human-readable description. The
         API key is never included in either.
    Test: OpenRouterHTTPError(status_code=429, detail="rate limited").status_code
         == 429; the message contains "429".
    """

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        prefix = f"HTTP {status_code}: " if status_code is not None else ""
        super().__init__(f"OpenRouter request failed: {prefix}{detail}")


def _chat_request(
    messages: list[dict[str, object]],
    config: AppConfig,
    *,
    model: str,
    temperature: float,
) -> str:
    """POST a pre-built messages payload to OpenRouter and return the assistant text.

    Why: chat_completion() (system+user text) and describe_image() (a vision
         message carrying an image content block) differ ONLY in the shape of
         the `messages` list and which model they default to — everything else
         (key check, header construction, timeout, non-2xx/transport error
         normalisation, content extraction, empty-completion guard) is
         identical. Funnelling both through this one helper keeps that shared
         behaviour in a single place and means a vision request leaks the key
         no more than a text request does.
    What: Raises MissingApiKeyError when config.openrouter_api_key is falsy.
          Otherwise POSTs {"model", "messages", "temperature"} to OPENROUTER_URL
          with the Authorization: Bearer <key> header (httpx, imported lazily).
          On a non-2xx status or any httpx transport/timeout error, raises
          OpenRouterHTTPError with detail (never the key). Returns the stripped
          text of choices[0].message.content; an unexpected/empty body raises
          OpenRouterHTTPError so callers never silently get "".
    Test: Exercised via chat_completion and describe_image (see
          test_infographic_client.py and test_video_extend_client.py).
    """
    import httpx  # noqa: PLC0415 — lazy; keeps import-time cost and deps minimal

    key = config.openrouter_api_key
    if not key:
        raise MissingApiKeyError()

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": _REFERER,
        "X-Title": _TITLE,
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }

    try:
        with httpx.Client(timeout=_REQUEST_TIMEOUT_SECONDS) as http:
            response = http.post(OPENROUTER_URL, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        # Transport/timeout error — no response received. Never include headers.
        raise OpenRouterHTTPError(str(exc)) from exc

    if response.status_code >= 400:
        detail = _extract_error_detail(response)
        raise OpenRouterHTTPError(detail, status_code=response.status_code)

    try:
        body = response.json()
        content = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise OpenRouterHTTPError(
            f"unexpected response shape from OpenRouter: {exc}",
            status_code=response.status_code,
        ) from exc

    text = str(content).strip()
    if not text:
        raise OpenRouterHTTPError(
            "OpenRouter returned an empty completion", status_code=response.status_code
        )
    return text


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    config: AppConfig,
    *,
    model: str | None = None,
    temperature: float = 0.4,
) -> str:
    """Call OpenRouter chat-completions and return the assistant's text content.

    Why: One typed entry point for the text network call keeps the API-key
         handling and error normalisation in a single place that
         generate.py/tests can drive or mock.
    What: Builds a two-message conversation (system + user) and delegates to
          _chat_request. model defaults to config.infographic_model. Returns
          the stripped assistant text; see _chat_request for the error
          contract.
    Test: config with no key -> MissingApiKeyError. Monkeypatched httpx.Client
          returning {"choices":[{"message":{"content":" hi "}}]} -> "hi".
          A 500 response -> OpenRouterHTTPError(status_code=500). An empty
          choices list -> OpenRouterHTTPError.
    """
    resolved_model = model or config.infographic_model
    messages: list[dict[str, object]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _chat_request(messages, config, model=resolved_model, temperature=temperature)


def describe_image(
    image_path: Path,
    instruction: str,
    config: AppConfig,
    *,
    model: str | None = None,
    temperature: float = 0.4,
) -> str:
    """Caption `image_path` with a vision model and return the description text.

    Why: video-extend continues a clip from its last frame; to prompt the I2V
         model it needs a text description of that frame. This is the one seam
         that turns an on-disk image into a caption via OpenRouter, reusing the
         exact same transport/error path as chat_completion (a vision request
         must not handle the key any less carefully than a text request).
    What: Reads image_path, base64-encodes it, and builds a single user
          message whose content is a two-part list: a {"type":"text"} block
          carrying `instruction` and a {"type":"image_url"} block carrying a
          "data:<mime>;base64,<data>" URL (the OpenAI-compatible vision shape
          OpenRouter accepts). model defaults to DEFAULT_VISION_MODEL — a
          vision-capable slug, NEVER config.infographic_model, which may be a
          text-only model. Delegates the POST to _chat_request and returns the
          stripped description. Raises MissingApiKeyError with no key, or
          OpenRouterHTTPError on any transport/HTTP failure; an OSError from
          reading the file propagates unchanged.
    Test: A monkeypatched httpx.Client capturing the payload asserts the user
          message content is a list with an image_url part carrying a
          "data:image/png;base64," prefix and the text instruction, and that
          the model defaults to DEFAULT_VISION_MODEL; the returned text is the
          stripped assistant content (see test_video_extend_client.py).
    """
    resolved_model = model or DEFAULT_VISION_MODEL
    raw = image_path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    mime = _IMAGE_MIME_TYPES.get(image_path.suffix.lower(), "image/png")
    data_url = f"data:{mime};base64,{encoded}"
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    return _chat_request(messages, config, model=resolved_model, temperature=temperature)


def _extract_error_detail(response: object) -> str:
    """Best-effort extraction of a human-readable error message from a response.

    Why: OpenRouter returns error detail in a JSON {"error": {"message": ...}}
         envelope; surfacing that message (rather than a bare status code) makes
         a failed draft debuggable. Must never raise — it runs on an error path.
    What: Tries response.json()["error"]["message"], falling back to the raw
          response text (truncated), falling back to a generic string. Accepts a
          duck-typed object (httpx.Response) so tests can pass a stub.
    Test: A response whose .json() returns {"error":{"message":"nope"}} yields
          "nope". A response whose .json() raises falls back to .text.
    """
    try:
        body = response.json()  # type: ignore[attr-defined]
        message = body.get("error", {}).get("message")
        if isinstance(message, str) and message:
            return message
    except Exception:  # noqa: BLE001 — error path must never raise
        pass
    try:
        text = str(response.text)  # type: ignore[attr-defined]
        return text[:500] if text else "no response body"
    except Exception:  # noqa: BLE001
        return "no response body"
