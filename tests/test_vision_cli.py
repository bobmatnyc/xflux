"""Unit tests for `xflux tag` (xgen.vision.cli).

All OFFLINE: httpx.Client is replaced by the replaying fake from
test_vision_lemonade, which serves the synthetic recorded response.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from tests.test_vision_lemonade import (
    EMPTY_RESULT_CASES,
    FakeResponse,
    body_with_content,
    patch_httpx,
    recorded_body,
)
from xgen.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Point .env/.env.local lookup at an empty dir so no ambient config leaks in.
    monkeypatch.setenv("XGEN_HOME", str(tmp_path / "home"))


def make_image(path: Path) -> Path:
    Image.new("RGB", (640, 480), (30, 160, 30)).save(path)
    return path


def lines(output: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def test_help_offline() -> None:
    result = runner.invoke(app, ["tag", "--help"])
    assert result.exit_code == 0
    for flag in ("--base-url", "--model", "--labels-file", "--max-edge", "--allow-remote"):
        assert flag in result.stdout


def test_jsonl_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    a = make_image(tmp_path / "a.png")
    b = make_image(tmp_path / "b.png")
    fake = patch_httpx(
        monkeypatch, [FakeResponse(200, recorded_body()), FakeResponse(200, recorded_body())]
    )

    result = runner.invoke(
        app,
        [
            "tag",
            str(a),
            str(b),
            "--base-url",
            "http://localhost:9000/api/v1",
            "--model",
            "test-model",
            "--max-edge",
            "320",
        ],
    )

    assert result.exit_code == 0, result.output
    rows = lines(result.stdout)
    assert [row["path"] for row in rows] == [str(a), str(b)]
    assert rows[0] == {
        "path": str(a),
        "tags": ["red", "square", "solid color", "test pattern"],
        "caption": "A plain red rectangle on a flat background.",
        "model": "test-model",
        "error": None,
    }
    assert [url for url, _ in fake.posts] == ["http://localhost:9000/api/v1/chat/completions"] * 2
    assert fake.posts[0][1]["model"] == "test-model"


def test_error_line_and_exit_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    good = make_image(tmp_path / "good.png")
    missing = tmp_path / "missing.jpg"
    patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, recorded_body()),
            FakeResponse(200, body_with_content("nope")),
            FakeResponse(200, body_with_content("still nope")),
        ],
    )
    bad_reply = make_image(tmp_path / "bad.png")

    result = runner.invoke(app, ["tag", str(good), str(missing), str(bad_reply)])

    assert result.exit_code == 1
    rows = lines(result.stdout)
    assert len(rows) == 3
    assert rows[0]["error"] is None
    assert rows[1]["tags"] == [] and rows[1]["caption"] is None
    assert "cannot read image" in str(rows[1]["error"])
    assert "not a usable tag result" in str(rows[2]["error"])


@pytest.mark.parametrize(("content", "labels", "detail"), EMPTY_RESULT_CASES)
def test_empty_result_is_error_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content: str,
    labels: list[str] | None,
    detail: str,
) -> None:
    """An empty model result prints an error line and exits 1, so no cache marks it tagged."""
    img = make_image(tmp_path / "a.png")
    args = ["tag", str(img)]
    if labels is not None:
        labels_path = tmp_path / "labels.txt"
        labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
        args += ["--labels-file", str(labels_path)]
    patch_httpx(
        monkeypatch,
        [
            FakeResponse(200, body_with_content(content)),
            FakeResponse(200, body_with_content(content)),
        ],
    )

    result = runner.invoke(app, args)

    assert result.exit_code == 1, result.output
    (row,) = lines(result.stdout)
    assert row["tags"] == [] and row["caption"] is None
    assert detail in str(row["error"])


def test_labels_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    img = make_image(tmp_path / "a.png")
    labels = tmp_path / "labels.txt"
    labels.write_text("# allowed\nSquare\n\nlandscape\n", encoding="utf-8")
    patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    result = runner.invoke(app, ["tag", str(img), "--labels-file", str(labels)])

    assert result.exit_code == 0, result.output
    assert lines(result.stdout)[0]["tags"] == ["square"]


def test_empty_labels_file_is_usage_error(tmp_path: Path) -> None:
    img = make_image(tmp_path / "a.png")
    labels = tmp_path / "labels.txt"
    labels.write_text("# nothing\n", encoding="utf-8")

    result = runner.invoke(app, ["tag", str(img), "--labels-file", str(labels)])

    assert result.exit_code == 2


@pytest.mark.parametrize(
    "base_url", ["http://8.8.8.8/api/v1", "https://vision.example.com/v1", "http:///api/v1"]
)
def test_refused_host_is_usage_error_without_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_url: str
) -> None:
    """#2: a non-local or malformed --base-url exits 2 and sends nothing."""
    a = make_image(tmp_path / "a.png")
    b = make_image(tmp_path / "b.png")
    fake = patch_httpx(
        monkeypatch, [FakeResponse(200, recorded_body()), FakeResponse(200, recorded_body())]
    )

    result = runner.invoke(app, ["tag", str(a), str(b), "--base-url", base_url])

    assert result.exit_code == 2, result.output
    assert fake.posts == [] and fake.init_kwargs == []
    assert lines(result.stdout) == []
    assert "allow-remote" in result.output or "malformed" in result.output


def test_refused_host_from_env_is_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    img = make_image(tmp_path / "a.png")
    monkeypatch.setenv("XGEN_LEMONADE_BASE_URL", "http://203.0.113.5:13305/api/v1")
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])

    result = runner.invoke(app, ["tag", str(img)])

    assert result.exit_code == 2, result.output
    assert fake.posts == []


@pytest.mark.parametrize("via", ["flag", "env"])
def test_allow_remote_opt_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, via: str) -> None:
    img = make_image(tmp_path / "a.png")
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])
    args = ["tag", str(img), "--base-url", "https://vision.example.com/v1"]
    if via == "flag":
        args.append("--allow-remote")
    else:
        monkeypatch.setenv("XGEN_LEMONADE_ALLOW_REMOTE", "1")

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert [url for url, _ in fake.posts] == ["https://vision.example.com/v1/chat/completions"]


@pytest.mark.parametrize(
    "base_url",
    [
        "http://evil.com\t@localhost:1/api/v1",
        "http://localhost:9000/api/v1\n",
        "http://local\rhost:9000/api/v1",
        "http://localhost:9000/api /v1",
        "http://localhost:9000/api/v1\x7f",
    ],
)
@pytest.mark.parametrize("allow_remote", [False, True])
def test_control_char_base_url_is_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_url: str, allow_remote: bool
) -> None:
    """#2: whitespace or a control character in --base-url exits 2 and sends nothing."""
    img = make_image(tmp_path / "a.png")
    fake = patch_httpx(monkeypatch, [FakeResponse(200, recorded_body())])
    args = ["tag", str(img), "--base-url", base_url]
    if allow_remote:
        args.append("--allow-remote")

    result = runner.invoke(app, args)

    assert result.exit_code == 2, result.output
    assert fake.posts == [] and fake.init_kwargs == []
    assert "malformed" in result.output
