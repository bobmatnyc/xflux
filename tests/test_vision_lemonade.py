"""Unit tests for xgen.vision.lemonade (local Lemonade vision backend).

All OFFLINE: httpx.Client is replaced by a fake that replays the synthetic
recorded response in tests/fixtures/lemonade_chat_completion.json. The test
image is a synthetic solid-colour picture generated in tmp_path.
"""

from __future__ import annotations

import base64
import copy
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.vision.lemonade import (
    LemonadeError,
    LemonadeHTTPError,
    LemonadeImageError,
    LemonadeResponseError,
    classify_image,
    normalise_tags,
    parse_reply,
)

FIXTURE = Path(__file__).parent / "fixtures" / "lemonade_chat_completion.json"


def recorded_body() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def body_with_content(content: str) -> dict[str, Any]:
    body = copy.deepcopy(recorded_body())
    body["choices"][0]["message"]["content"] = content
    return body


class FakeResponse:
    """Minimal httpx.Response stand-in."""

    def __init__(self, status_code: int, payload: dict[str, Any] | None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload)

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeClient:
    """httpx.Client stand-in: records constructor kwargs and every POST, replays responses."""

    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self._responses: Iterator[FakeResponse | Exception] = iter(responses)
        self.init_kwargs: list[dict[str, Any]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> FakeClient:
        self.init_kwargs.append(kwargs)
        return self

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> FakeResponse:
        self.posts.append((url, json))
        nxt = next(self._responses)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def patch_httpx(
    monkeypatch: pytest.MonkeyPatch, responses: list[FakeResponse | Exception]
) -> FakeClient:
    import httpx

    fake = FakeClient(responses)
    monkeypatch.setattr(httpx, "Client", fake)
    return fake


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(_env_file=None).model_copy(
        update={
            "lemonade_base_url": "http://localhost:13305/api/v1/",
            "lemonade_model": "Qwen3-VL-4B-Instruct-GGUF",
            "lemonade_timeout_s": 42.0,
            "lemonade_max_edge": 256,
            "lemonade_max_tags": 12,
        }
    )


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.png"
    Image.new("RGB", (800, 400), (200, 20, 20)).save(path)
    return path


def sent_image_size(payload: dict[str, Any]) -> tuple[int, int]:
    url = payload["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def test_payload_shape_and_downscale(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    """One POST to <base>/chat/completions with model, text + data-URL image, timeout."""
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])
    before = image.read_bytes()

    classify_image(image, config=config)

    assert len(fake.posts) == 1
    url, payload = fake.posts[0]
    assert url == "http://localhost:13305/api/v1/chat/completions"
    assert payload["model"] == "Qwen3-VL-4B-Instruct-GGUF"
    assert payload["stream"] is False
    content = payload["messages"][0]["content"]
    assert content[0]["type"] == "text" and '"tags"' in content[0]["text"]
    assert content[1]["type"] == "image_url"
    assert sent_image_size(payload) == (256, 128)
    assert fake.init_kwargs == [{"timeout": 42.0, "trust_env": False}]
    assert image.read_bytes() == before, "original file must not change"


def test_recorded_response_is_parsed_and_normalised(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    result = classify_image(image, config=config)

    assert result == {
        "tags": ["red", "square", "solid color", "test pattern"],
        "caption": "A plain red rectangle on a flat background.",
        "model": "Qwen3-VL-4B-Instruct-GGUF",
    }


def test_small_image_is_not_enlarged(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, tmp_path: Path
) -> None:
    small = tmp_path / "small.png"
    Image.new("RGB", (100, 50), (0, 0, 255)).save(small)
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    classify_image(small, config=config)

    assert sent_image_size(fake.posts[0][1]) == (100, 50)


def test_code_fenced_reply_is_accepted(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    fenced = '```json\n{"tags": ["Sky"], "caption": "Blue sky."}\n```'
    fake = patch_httpx(monkeypatch, [FakeResponse(200, body_with_content(fenced))])

    result = classify_image(image, config=config)

    assert result["tags"] == ["sky"] and result["caption"] == "Blue sky."
    assert len(fake.posts) == 1


def test_invalid_json_retries_once_with_stricter_prompt(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    fake = patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, body_with_content("It is a red picture.")),
            FakeResponse(200, recorded_body()),
        ],
    )

    result = classify_image(image, config=config)

    assert result["tags"][0] == "red"
    assert len(fake.posts) == 2
    second_text = fake.posts[1][1]["messages"][0]["content"][0]["text"]
    assert "previous reply was not valid JSON" in second_text


def test_invalid_json_retries_once_then_raises(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    fake = patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, body_with_content("not json")),
            FakeResponse(200, body_with_content('{"tags": "red"}')),
        ],
    )

    with pytest.raises(LemonadeResponseError) as info:
        classify_image(image, config=config)

    assert len(fake.posts) == 2
    assert info.value.reply == '{"tags": "red"}'


# Fail-closed arms: each reply parses as JSON but carries no usable result.
EMPTY_RESULT_CASES = [
    pytest.param(
        '{"tags": ["red"], "caption": ""}', None, '"caption" is empty', id="empty-caption"
    ),
    pytest.param(
        '{"tags": [], "caption": "A red square."}', None, "no non-empty tag", id="no-tags"
    ),
    pytest.param(
        '{"tags": ["beaches", "mountains"], "caption": "A coast."}',
        ["beach", "mountain"],
        "outside the label list: beaches, mountains",
        id="all-tags-off-label-list",
    ),
]


@pytest.mark.parametrize(("content", "labels", "detail"), EMPTY_RESULT_CASES)
def test_empty_result_retries_once_then_raises(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
    image: Path,
    content: str,
    labels: list[str] | None,
    detail: str,
) -> None:
    """An empty caption, no tag, or no tag left by --labels is an error, never a result."""
    fake = patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, body_with_content(content)),
            FakeResponse(200, body_with_content(content)),
        ],
    )

    with pytest.raises(LemonadeResponseError) as info:
        classify_image(image, labels=labels, config=config)

    assert len(fake.posts) == 2, "empty result must get exactly one stricter retry"
    second_text = fake.posts[1][1]["messages"][0]["content"][0]["text"]
    assert "at least one tag" in second_text
    assert detail in str(info.value)


def test_empty_result_then_good_reply_succeeds(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    fake = patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, body_with_content('{"tags": [], "caption": ""}')),
            FakeResponse(200, recorded_body()),
        ],
    )

    result = classify_image(image, config=config)

    assert result["tags"][0] == "red"
    assert len(fake.posts) == 2


def test_label_restriction(monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path) -> None:
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    result = classify_image(image, labels=["Square", "test pattern", "landscape"], config=config)

    assert result["tags"] == ["square", "test pattern"]
    prompt = fake.posts[0][1]["messages"][0]["content"][0]["text"]
    assert "square, test pattern, landscape" in prompt


def test_empty_labels_rejected(config: AppConfig, image: Path) -> None:
    with pytest.raises(ValueError):
        classify_image(image, labels=["  "], config=config)


def test_http_error_carries_status(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    patch_httpx(monkeypatch, [FakeResponse(503, None, text="model loading")])

    with pytest.raises(LemonadeHTTPError) as info:
        classify_image(image, config=config)

    assert info.value.status_code == 503
    assert "model loading" in str(info.value)


def test_transport_error_is_typed(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path
) -> None:
    import httpx

    patch_httpx(monkeypatch, [httpx.ReadTimeout("timed out")])

    with pytest.raises(LemonadeHTTPError) as info:
        classify_image(image, config=config)

    assert info.value.status_code is None
    assert "ReadTimeout" in str(info.value)


def test_unreadable_image_is_typed_error(config: AppConfig, tmp_path: Path) -> None:
    bad = tmp_path / "not-an-image.jpg"
    bad.write_bytes(b"plain text")

    with pytest.raises(LemonadeImageError):
        classify_image(bad, config=config)
    with pytest.raises(LemonadeImageError):
        classify_image(tmp_path / "missing.jpg", config=config)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"tags": ["a"], "caption": "c"}', (["a"], "c")),
        ('```\n{"tags": ["a"], "caption": "c"}\n```', (["a"], "c")),
        ('Sure! {"tags": ["a"], "caption": " c "} Hope this helps.', (["a"], "c")),
    ],
)
def test_parse_reply_tolerates_fences(text: str, expected: tuple[list[str], str]) -> None:
    assert parse_reply(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no braces",
        "[1, 2]",
        '{"tags": ["a"]}',
        '{"tags": [1], "caption": "c"}',
        "{bad json}",
        '{"tags": [], "caption": "c"}',
        '{"tags": [" ", ""], "caption": "c"}',
        '{"tags": ["a"], "caption": "  "}',
    ],
)
def test_parse_reply_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_reply(text)


def test_normalise_tags_dedupes_and_caps() -> None:
    raw = [" Beach ", "beach", "", "Sunset  Sky", "a", "b", "c"]
    assert normalise_tags(raw, None, 3) == ["beach", "sunset sky", "a"]


def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XGEN_LEMONADE_BASE_URL", "http://127.0.0.1:9999/api/v1")
    monkeypatch.setenv("XGEN_LEMONADE_MODEL", "other-model")
    monkeypatch.setenv("XGEN_LEMONADE_TIMEOUT_S", "7.5")
    cfg = AppConfig(_env_file=None)
    assert cfg.lemonade_base_url == "http://127.0.0.1:9999/api/v1"
    assert cfg.lemonade_model == "other-model"
    assert cfg.lemonade_timeout_s == 7.5


def test_config_defaults() -> None:
    cfg = AppConfig(_env_file=None)
    assert cfg.lemonade_base_url == "http://localhost:13305/api/v1"
    assert cfg.lemonade_model == "Qwen3-VL-4B-Instruct-GGUF"
    assert 0 < cfg.lemonade_timeout_s < float("inf")
    assert cfg.lemonade_max_edge == 1024


@pytest.mark.parametrize(
    "base_url", ["http://203.0.113.5:13305/api/v1", "https://vision.example.com/v1", "nohost"]
)
def test_classify_refused_host_makes_no_request(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path, base_url: str
) -> None:
    """#2: a non-local or malformed base URL fails before the image is read or sent."""
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    def no_read(*_args: object, **_kwargs: object) -> None:
        pytest.fail("image was read before the host check")

    monkeypatch.setattr("xgen.vision.lemonade.encode_image", no_read)
    cfg = config.model_copy(update={"lemonade_base_url": base_url})

    with pytest.raises(LemonadeError, match="allow-remote|malformed"):
        classify_image(image, config=cfg)
    assert fake.posts == [] and fake.init_kwargs == []


def test_classify_allow_remote_via_env(monkeypatch: pytest.MonkeyPatch, image: Path) -> None:
    """XGEN_LEMONADE_ALLOW_REMOTE=1 lets classify_image send to a public host."""
    monkeypatch.setenv("XGEN_LEMONADE_BASE_URL", "http://203.0.113.5:13305/api/v1")
    monkeypatch.setenv("XGEN_LEMONADE_ALLOW_REMOTE", "1")
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    classify_image(image, config=AppConfig(_env_file=None))

    assert [url for url, _ in fake.posts] == ["http://203.0.113.5:13305/api/v1/chat/completions"]


@pytest.mark.parametrize("allow_remote", [False, True])
def test_proxy_env_is_ignored(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, image: Path, allow_remote: bool
) -> None:
    """#2: proxy variables never route a Lemonade request; the client ignores the env."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://203.0.113.9:3128")
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])
    cfg = config.model_copy(update={"lemonade_allow_remote": allow_remote})

    classify_image(image, config=cfg)

    assert len(fake.posts) == 1
    assert [kw.get("trust_env") for kw in fake.init_kwargs] == [False]
    assert all("proxy" not in kw and "mounts" not in kw for kw in fake.init_kwargs)
