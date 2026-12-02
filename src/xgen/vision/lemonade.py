"""Lemonade vision backend: tag and caption a photo with a LOCAL vision model.

Why: Photo tagging should not upload photos to a hosted service. Lemonade
     serves local GGUF vision models (e.g. Qwen3-VL-4B) behind an
     OpenAI-compatible /chat/completions endpoint, so one small httpx call is
     enough — no SDK, no API key. Photos go to the configured base URL, and
     check_base_url() refuses any host that is not loopback, private-network,
     link-local, localhost or mDNS (.local) unless the caller opts in with
     lemonade_allow_remote (#2). Kept separate from the ImageProvider seam
     (that seam generates images; this one reads them).
What: classify_image() first checks the base URL host (LemonadeHostError on a
      refused host or malformed URL, before any file read or request), then
      downscales the photo IN MEMORY (the original file is
      only read, never written), sends it as an image_url data URL with a
      prompt that demands strict JSON {"tags": [...], "caption": "..."}, and
      returns normalised tags, the caption and the model name. A reply that is
      not valid JSON, has an empty caption, or leaves no tag after
      normalisation and label filtering gets ONE retry with a stricter
      instruction; a second bad reply raises LemonadeResponseError. No default
      tags are ever invented and no empty result is ever returned.
      All failures are typed LemonadeError subclasses.
Test: tests/test_vision_lemonade.py — payload shape (model, data URL, downscaled
      size, timeout), recorded-response parsing, code-fence tolerance,
      retry-then-error, empty-result rejection, label restriction, original
      file untouched, host allow-list and fail-closed URL checks.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit

from xgen.config import AppConfig

#: JPEG quality of the in-memory copy sent to the model.
_JPEG_QUALITY: int = 85

#: Upper bound on the reply length; the JSON object is short.
_MAX_TOKENS: int = 512

_BASE_INSTRUCTION = (
    "You are a photo tagging assistant. Look at the photo and reply with ONLY a "
    'JSON object of the form {"tags": ["tag", ...], "caption": "one sentence"}. '
    "tags: short lowercase nouns or noun phrases for the subject, setting, "
    "landmarks, objects, weather, time of day and photographic style. "
    "caption: one plain factual sentence describing the photo."
)

_STRICT_INSTRUCTION = (
    "Your previous reply was not valid JSON, or it had no usable tag or an empty "
    "caption. Reply again with ONLY one JSON object, "
    'exactly {"tags": [<strings>], "caption": <string>}, with at least one tag and '
    "a non-empty caption. No prose, no markdown, "
    "no code fences, no keys other than tags and caption."
)

_SPACE_RE = re.compile(r"\s+")

#: IP networks accepted without lemonade_allow_remote (#2): loopback, private
#: (RFC 1918, IPv6 ULA) and link-local.
_LOCAL_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


class ClassifyResult(TypedDict):
    """Return shape of classify_image()."""

    tags: list[str]
    caption: str
    model: str


class LemonadeError(Exception):
    """Base class for every Lemonade vision failure; callers catch this one type."""


class LemonadeHostError(LemonadeError):
    """The base URL is malformed, or names a non-local host without the opt-in.

    Why: Photos must not leave the local network by accident (#2); a typo or a
         stray env var pointing at a public host fails before any upload.
    What: host is the parsed host name, or None when the URL has no usable host.
    Test: test_check_base_url_refuses, test_check_base_url_malformed,
          test_classify_refused_host_makes_no_request.
    """

    def __init__(self, detail: str, host: str | None = None) -> None:
        self.host = host
        super().__init__(detail)


class LemonadeImageError(LemonadeError):
    """The image could not be read or decoded (missing file, unknown format, too large)."""


class LemonadeHTTPError(LemonadeError):
    """Transport failure, timeout, non-2xx status, or a body that is not a chat completion.

    Why: A failed request must carry its cause (status, server message) so a
         batch log says why an image has no tags.
    What: status_code is the HTTP status when a response arrived, else None.
    Test: test_http_error_carries_status, test_transport_error_is_typed.
    """

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        prefix = f"HTTP {status_code}: " if status_code is not None else ""
        super().__init__(f"Lemonade request failed: {prefix}{detail}")


class LemonadeResponseError(LemonadeError):
    """The model's reply was not a usable tag result, after one stricter retry.

    Why: Fail-open defaults (empty or generic tags) would silently corrupt a
         photo library's metadata; the caller must see the failure instead.
    What: Raised for invalid JSON, an empty caption, or no tag left after
          normalisation and label filtering. reply holds the last raw reply,
          truncated to 500 characters.
    Test: test_invalid_json_retries_once_then_raises,
          test_empty_result_retries_once_then_raises.
    """

    def __init__(self, detail: str, reply: str) -> None:
        self.reply = reply[:500]
        super().__init__(f"Lemonade reply is not a usable tag result: {detail}")


def is_local_host(host: str) -> bool:
    """Return True when `host` is accepted without lemonade_allow_remote.

    Why: One rule decides which hosts may receive photos by default (#2).
    What: Accepts `localhost`, names ending `.localhost` or `.local` (mDNS),
          and IP literals inside _LOCAL_NETWORKS (an IPv4-mapped IPv6 literal
          is judged by its IPv4 address). Does NOT resolve DNS: any other
          hostname returns False even if it would resolve to a private IP.
          Case-insensitive; one trailing dot is ignored.
    Test: test_check_base_url_allows, test_check_base_url_refuses.
    """
    name = host.lower().removesuffix(".")
    if name == "localhost" or name.endswith((".localhost", ".local")):
        return True
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr in net for net in _LOCAL_NETWORKS)


def check_base_url(base_url: str, *, allow_remote: bool) -> str:
    """Return the host of `base_url`; raise LemonadeHostError if it may not be used.

    Why: Fail closed before a photo is read or sent (#2). A URL that cannot be
         parsed is refused, never treated as local.
    What: Refuses any character below 0x21 or equal to 0x7f (urlsplit drops
          tab/CR/LF silently while httpx rejects them), then requires an http
          or https scheme, a non-empty host and a valid port. Then, unless
          `allow_remote`, requires is_local_host(host). Validates `base_url`
          exactly as given: _chat sends this same string, unnormalised.
    Test: test_check_base_url_allows, test_check_base_url_refuses,
          test_check_base_url_malformed, test_check_base_url_allow_remote,
          test_check_base_url_control_chars.
    """
    # #2: no whitespace or control character may differ between check and send.
    bad = next((c for c in base_url if ord(c) < 0x21 or ord(c) == 0x7F), None)
    if bad is not None:
        raise LemonadeHostError(
            f"Lemonade base URL {base_url!r} is malformed: "
            f"contains whitespace or control character {bad!r}"
        )
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        _ = parts.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError as exc:
        raise LemonadeHostError(f"Lemonade base URL {base_url!r} is malformed: {exc}") from exc
    if parts.scheme not in ("http", "https"):
        raise LemonadeHostError(
            f"Lemonade base URL {base_url!r} is malformed: scheme must be http or https"
        )
    if not host:
        raise LemonadeHostError(f"Lemonade base URL {base_url!r} is malformed: no host")
    if not allow_remote and not is_local_host(host):
        raise LemonadeHostError(
            f"Lemonade host {host!r} is not loopback, private-network, link-local, "
            "localhost or .local; refusing to send photos there. Pass --allow-remote "
            "or set XGEN_LEMONADE_ALLOW_REMOTE=1 to allow it.",
            host,
        )
    return host


def encode_image(path: Path, max_edge: int) -> tuple[str, tuple[int, int]]:
    """Return a JPEG data URL of `path` downscaled to `max_edge`, and its pixel size.

    Why: A full-resolution photo is slow to send and to encode on the model side;
         the vision model needs ~1 MP at most. Working in memory guarantees the
         original file is never written.
    What: Opens the file read-only with Pillow, applies the EXIF orientation,
          converts to RGB, shrinks so the long edge is at most `max_edge` (never
          enlarges), and JPEG-encodes into a buffer. Raises LemonadeImageError
          for a missing, unreadable or undecodable file.
    Test: test_payload_shape_and_downscale, test_unreadable_image_is_typed_error.
    """
    from PIL import Image, ImageOps  # noqa: PLC0415 — lazy; keeps CLI --help fast

    if max_edge < 1:
        raise ValueError(f"max_edge must be positive, got {max_edge}")
    try:
        with Image.open(path) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, Image.DecompressionBombError, ValueError) as exc:
        raise LemonadeImageError(f"cannot read image {path}: {exc}") from exc

    img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", img.size


def normalise_label(text: str) -> str:
    """Lowercase, trim and collapse inner whitespace of one tag or label."""
    return _SPACE_RE.sub(" ", text.strip().lower())


def normalise_tags(raw: Iterable[str], labels: Sequence[str] | None, max_tags: int) -> list[str]:
    """Return tags lowercased, trimmed, deduplicated (first wins), filtered, capped.

    Why: Model output varies in case, spacing and repetition; a tag store needs
         one canonical spelling per tag.
    What: Drops empty tags. When `labels` is given, keeps only tags that equal a
          normalised label. Keeps at most `max_tags`, in the model's order.
    Test: test_normalise_tags (parametrised), test_label_restriction.
    """
    allowed = {normalise_label(label) for label in labels} if labels is not None else None
    seen: list[str] = []
    for item in raw:
        tag = normalise_label(item)
        if not tag or tag in seen:
            continue
        if allowed is not None and tag not in allowed:
            continue
        seen.append(tag)
        if len(seen) == max_tags:
            break
    return seen


def parse_reply(text: str) -> tuple[list[str], str]:
    """Parse a model reply into (raw tags, caption); raise ValueError if it is not valid.

    Why: Small local models often wrap JSON in a markdown fence or add a
         sentence around it; that is recoverable. A missing or mistyped field
         is not.
    What: Decodes the span from the first "{" to the last "}", which drops a
          surrounding code fence or sentence. Requires "tags" to be a list of
          strings with at least one non-blank entry and "caption" to be a
          non-blank string.
    Test: test_parse_reply_tolerates_fences, test_parse_reply_rejects (parametrised).
    """
    body = text.strip()
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    data = json.loads(body[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    tags = data.get("tags")
    caption = data.get("caption")
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError('"tags" must be a list of strings')
    if not isinstance(caption, str):
        raise ValueError('"caption" must be a string')
    # Fail closed: an empty result would be cached as "tagged" downstream.
    if not any(normalise_label(t) for t in tags):
        raise ValueError('"tags" holds no non-empty tag')
    if not caption.strip():
        raise ValueError('"caption" is empty')
    return [str(t) for t in tags], caption.strip()


def _parse_result(reply: str, labels: Sequence[str] | None, max_tags: int) -> tuple[list[str], str]:
    """Parse `reply` and return (normalised tags, caption); ValueError if no tag survives.

    Why: With a label list, a reply whose tags all fall outside it would yield
         an empty result that looks like a real one.
    What: parse_reply(), then normalise_tags(); raises ValueError naming the
          rejected tags when label filtering leaves none.
    Test: test_empty_result_retries_once_then_raises.
    """
    raw_tags, caption = parse_reply(reply)
    tags = normalise_tags(raw_tags, labels, max_tags)
    if not tags:
        rejected = normalise_tags(raw_tags, None, max_tags)
        raise ValueError(f"every tag is outside the label list: {', '.join(rejected)}")
    return tags, caption


def _build_messages(
    data_url: str, labels: Sequence[str] | None, *, strict: bool
) -> list[dict[str, object]]:
    """Build the single user message: instruction text plus the image_url part."""
    instruction = _BASE_INSTRUCTION
    if labels is not None:
        joined = ", ".join(normalise_label(label) for label in labels)
        instruction += f" Choose tags ONLY from this list: {joined}."
    if strict:
        instruction += " " + _STRICT_INSTRUCTION
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]


def _chat(messages: list[dict[str, object]], config: AppConfig) -> str:
    """POST one chat completion to Lemonade and return the assistant text.

    Why: One place owns the URL, timeout, and error normalisation.
    What: POSTs {model, messages, temperature 0, max_tokens, stream false} to
          <lemonade_base_url>/chat/completions with timeout lemonade_timeout_s.
          Never uses environment or system proxy settings (trust_env=False),
          so a photo for a local host cannot leave through a proxy (#2).
          Raises LemonadeHTTPError on transport/timeout errors, non-2xx status,
          or a body without choices[0].message.content.
    Test: test_payload_shape_and_downscale, test_http_error_carries_status,
          test_proxy_env_is_ignored.
    """
    import httpx  # noqa: PLC0415 — lazy, same as xgen.infographic.client

    url = config.lemonade_base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, object] = {
        "model": config.lemonade_model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": _MAX_TOKENS,
        "stream": False,
    }
    try:
        # #2: trust_env=False ignores HTTP(S)_PROXY/ALL_PROXY and the OS proxy.
        with httpx.Client(timeout=config.lemonade_timeout_s, trust_env=False) as http:
            response = http.post(url, headers={"Content-Type": "application/json"}, json=payload)
    except httpx.HTTPError as exc:
        raise LemonadeHTTPError(f"{type(exc).__name__}: {exc}") from exc

    if response.status_code >= 400:
        raise LemonadeHTTPError(response.text[:500] or "no body", response.status_code)
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LemonadeHTTPError(
            f"unexpected response shape: {exc!r}", response.status_code
        ) from exc
    if not isinstance(content, str):
        raise LemonadeHTTPError("message content is not a string", response.status_code)
    return content


def classify_image(
    path: Path | str,
    *,
    labels: Sequence[str] | None = None,
    config: AppConfig | None = None,
) -> ClassifyResult:
    """Tag and caption one photo with the configured Lemonade vision model.

    Why: The single entry point photo scripts and `xflux tag` call; it keeps the
         no-upload, fail-closed contract in one place.
    What: Encodes a downscaled copy (config.lemonade_max_edge), asks for strict
          JSON, retries ONCE with a stricter instruction if the reply does not
          parse or yields no tag or no caption, and returns
          {"tags", "caption", "model"} with tags normalised and, when `labels` is
          given, restricted to it. tags and caption are never empty. Sends one
          request at a time.
          Checks the base URL host first (check_base_url).
          Raises LemonadeHostError, LemonadeImageError, LemonadeHTTPError or
          LemonadeResponseError; ValueError for an empty `labels` list.
    Test: tests/test_vision_lemonade.py.
    """
    cfg = config if config is not None else AppConfig()
    # #2: refuse a non-local host before any file read or HTTP request.
    check_base_url(cfg.lemonade_base_url, allow_remote=cfg.lemonade_allow_remote)
    if labels is not None and not any(normalise_label(label) for label in labels):
        raise ValueError("labels was given but contains no non-empty label")

    data_url, _size = encode_image(Path(path), cfg.lemonade_max_edge)

    reply = _chat(_build_messages(data_url, labels, strict=False), cfg)
    try:
        tags, caption = _parse_result(reply, labels, cfg.lemonade_max_tags)
    except ValueError:
        reply = _chat(_build_messages(data_url, labels, strict=True), cfg)
        try:
            tags, caption = _parse_result(reply, labels, cfg.lemonade_max_tags)
        except ValueError as exc:
            raise LemonadeResponseError(str(exc), reply) from exc

    return {
        "tags": tags,
        "caption": caption,
        "model": cfg.lemonade_model,
    }
