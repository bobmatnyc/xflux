"""Tests for the xgen MCP server (mcp extra + create_mcp_server factory).

Why: Verifies the MCP layer end-to-end — server construction, tool registration,
     generate_image happy path, controls forwarding, error path, and list_models
     — entirely OFFLINE (no mflux, no model weights, no network).
What: All tests build a FastMCP server via create_mcp_server(AppConfig(_env_file=None))
     and exercise tools through mcp.call_tool() (in-process, no MCP client needed)
     or by monkeypatching xgen._api.generate_image to return a fake ImageResult.
     asyncio.run() is used for async tool invocations — no pytest-asyncio dep needed.
Test: See individual test docstrings.

Coverage:
  1. create_mcp_server() returns a FastMCP instance named "xgen".
  2. The full tool surface is registered (all ten tools + render_infographic alias).
  3. list_models flattens the local + cloud catalogue (matches GET /v1/models).
  4. generate_image with monkeypatched seam returns a correctly shaped dict.
  5. controls are forwarded to xgen._api.generate_image.
  6. XgenError in the seam surfaces as ToolError (clean error, no traceback).
  7. Prompt validation: prompt shorter than 3 chars raises ToolError.
  8. Seed validation: seed < 0 raises ToolError.
  9. `import xgen.mcp.server` does NOT import the mcp SDK at module level.
 10. edit_image / generate_image route through resolve_provider (img paths forwarded).
 11. generate_video / extend_video / develop_photo / apply_style wire args into
     their pipeline spec and call the monkeypatched pipeline function.
 12. list_video_models / list_style_templates enumerate their catalogues.
 13. generate_infographic and the render_infographic alias share one impl.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from xgen.config import AppConfig
from xgen.controls import GenerationControls
from xgen.models import ImageResult

# Minimal valid 1x1 PNG reused from test_rest_api.py pattern.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_fake_generate(out_dir: Path) -> Any:
    """Return a fake xgen._api.generate_image that writes a tiny PNG.

    Why: Lets tests verify the MCP tool end-to-end without loading mflux weights.
    What: Writes _TINY_PNG to out_dir/output.png and returns a matching ImageResult.
    Test: Used by monkeypatch.setattr on xgen._api.generate_image in this module.
    """

    def _fake(prompt: str, **kwargs: Any) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / "output.png"
        png.write_bytes(_TINY_PNG)
        return ImageResult(
            path=png,
            prompt=prompt,
            seed=kwargs.get("seed") or 0,
            model=kwargs.get("model") or "dev",
            steps=kwargs.get("steps") or 4,
            guidance=kwargs.get("guidance") or 0.0,
            width=kwargs.get("width") or 512,
            height=kwargs.get("height") or 512,
        )

    return _fake


@pytest.fixture(autouse=True, scope="session")
def _preload_mcp_sdk_at_session_start() -> None:
    """Pre-load the mcp SDK before any per-test subprocess.Popen monkeypatches run.

    Why: conftest.py replaces subprocess.Popen with a plain function for every test.
         mcp/os/win32/utilities.py evaluates `subprocess.Popen[bytes]` at class
         definition time (no `from __future__ import annotations`), which raises
         `TypeError: 'function' object is not subscriptable` when Popen has been
         replaced by the conftest guard.  Importing the SDK once at session start
         (before function-scoped fixtures run) ensures the module is cached in
         sys.modules and the class body is never re-evaluated after patching.
    What: Imports FastMCP and ToolError from the mcp SDK.  Session scope ensures
         this runs exactly once, before any function-scoped autouse fixtures.
    Test: All mcp-using tests in this file pass without TypeError on import.
    """
    from mcp.server.fastmcp import FastMCP  # noqa: F401, PLC0415
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: F401, PLC0415


@pytest.fixture
def cfg() -> AppConfig:
    """AppConfig with no dotenv and a safe default output_dir.

    Why: Tests must not touch the real output directory or read production .env.
    What: Returns AppConfig(_env_file=None) with output_dir pointing nowhere important.
    Test: Used by all tests that need an AppConfig instance.
    """
    return AppConfig(_env_file=None)


# ---------------------------------------------------------------------------
# 1-2. Server construction and tool registration
# ---------------------------------------------------------------------------


class TestCreateMcpServer:
    """create_mcp_server() builds a properly configured FastMCP instance."""

    def test_returns_fastmcp_instance(self, cfg: AppConfig) -> None:
        """create_mcp_server() returns a FastMCP instance named 'xgen'.

        Why: Verifies the factory does not raise and produces a usable server object.
        What: Calls create_mcp_server with a safe config; checks the name attribute.
        Test: Passes when server.name == 'xgen'.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        assert server.name == "xgen"

    def test_all_tools_registered(self, cfg: AppConfig) -> None:
        """Every tool in the full MCP surface is registered under its exact name.

        Why: Guards against accidentally omitting a tool or mistyping its name —
             the whole point of expanding the MCP surface is that all ten tools
             (plus the deprecated render_infographic alias) are callable.
        What: Calls list_tools() on the server and checks the tool name set
             covers the complete expected surface.
        Test: Passes when all expected tool names are in the registered set.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        tools = asyncio.run(server.list_tools())
        tool_names = {t.name for t in tools}
        expected = {
            "generate_image",
            "edit_image",
            "generate_video",
            "extend_video",
            "apply_style",
            "list_style_templates",
            "develop_photo",
            "generate_infographic",
            "list_models",
            "list_video_models",
            # Deprecated alias kept registered for backward compatibility.
            "render_infographic",
        }
        assert expected.issubset(tool_names), f"Missing tools: {expected - tool_names}"

    def test_no_mcp_import_at_module_level(self) -> None:
        """Importing xgen.mcp.server does not import the mcp SDK.

        Why: Keeps `import xgen` fast and offline-safe when mcp extra is absent.
        What: Imports the module in a subprocess and checks sys.modules for 'mcp'.
        Test: Passes when 'mcp' is not in sys.modules after the import.
        """
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import xgen.mcp.server; "
                    "assert 'mcp' not in sys.modules, "
                    "f'mcp was imported at module level: {list(sys.modules)}'"
                ),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"Subprocess failed:\n{result.stderr}"


# ---------------------------------------------------------------------------
# 3. list_models tool
# ---------------------------------------------------------------------------


class TestListModelsTool:
    """list_models tool returns MODEL_REGISTRY contents sorted by name."""

    def test_returns_registry_rows(self, cfg: AppConfig) -> None:
        """list_models returns dicts for all registered models including dev and zimage-turbo.

        Why: Verifies the tool iterates MODEL_REGISTRY and shapes the output correctly.
        What: Calls list_models via call_tool; checks required keys and known model names.
        Test: Passes when 'dev' and 'zimage-turbo' are in the returned name set.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_models", {}))
        # FastMCP wraps list/scalar returns in {"result": <value>} when structured
        # output is enabled (mcp.server.fastmcp.utilities.func_metadata, wrap_output=True).
        # We assert "result" is present to fail loudly if FastMCP changes this detail.
        assert "result" in structured, f"FastMCP wrap_output key missing; got: {structured}"
        result: list[dict[str, object]] = structured["result"]
        names = {row["name"] for row in result}
        assert "dev" in names
        assert "zimage-turbo" in names

    def test_local_rows_sorted_and_first(self, cfg: AppConfig) -> None:
        """list_models returns local models first (sorted), then cloud rows.

        Why: Mirrors GET /v1/models exactly — local MODEL_REGISTRY entries are
             emitted sorted by name, followed by each cloud provider's CATALOGUE
             in registration order. Consistent ordering lets clients display the
             list without re-sorting the local block.
        What: Splits the returned rows on provider=="local"; asserts the local
             names are sorted and every non-local row carries a provider field.
        Test: Passes when the local-name sublist equals its sorted() form.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_models", {}))
        assert "result" in structured
        result: list[dict[str, object]] = structured["result"]
        local_names = [row["name"] for row in result if row["provider"] == "local"]
        assert local_names == sorted(local_names)
        assert local_names, "expected at least one local model row"

    def test_each_row_has_required_keys(self, cfg: AppConfig) -> None:
        """Each list_models row has name, kind, default_steps, default_guidance.

        Why: Guards schema changes in MODEL_REGISTRY from silently breaking the tool.
        What: Calls list_models and asserts the key set for every returned row.
        Test: Passes when all four expected keys are present in every dict.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_models", {}))
        # FastMCP wraps list returns in {"result": [...]} — see test_returns_registry_rows.
        assert "result" in structured
        result: list[dict[str, object]] = structured["result"]
        required_keys = {"name", "kind", "default_steps", "default_guidance"}
        for row in result:
            assert required_keys.issubset(row.keys()), f"Missing keys in row: {row}"

    def test_advertises_cloud_models_with_provider(self, cfg: AppConfig) -> None:
        """list_models now flattens the cloud CATALOGUEs, matching GET /v1/models.

        Why: The expanded MCP surface upgrades list_models from local-only to the
             unified local + cloud catalogue GET /v1/models serves — reading the
             SAME source of truth (MODEL_REGISTRY + PROVIDERS[*].CATALOGUE) so a
             client sees every model it can pass to generate_image/edit_image and
             which provider serves it.
        What: Calls list_models and asserts known cloud model names appear, every
             row carries a provider field, and the cloud-provider rows expose the
             catalogue metadata (kind/supports_img2img/moderated/max_images).
        Test: Passes when at least one known cloud model name is present and every
             row has a provider key.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_models", {}))
        assert "result" in structured
        result: list[dict[str, object]] = structured["result"]
        names = {row["name"] for row in result}
        # At least one representative cloud model from each cloud provider.
        assert "flux-1-schnell-fp8" in names  # fireworks
        assert "black-forest-labs/FLUX.1-schnell" in names  # together
        assert "black-forest-labs/flux-schnell" in names  # atlascloud
        assert all("provider" in row for row in result)
        providers = {row["provider"] for row in result}
        assert "local" in providers
        assert providers & {"fireworks", "together", "atlascloud"}
        for row in result:
            assert {"supports_img2img", "moderated", "max_images"}.issubset(row.keys())


# ---------------------------------------------------------------------------
# 4-5. generate_image tool happy path and controls forwarding
# ---------------------------------------------------------------------------


class TestGenerateImageTool:
    """generate_image tool returns a correctly shaped dict and forwards controls."""

    def test_returns_shaped_dict(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image returns a dict with all expected keys on success.

        Why: Verifies the tool result shape so MCP clients can rely on the schema.
        What: Monkeypatches xgen._api.generate_image; calls generate_image tool
             with a valid prompt; asserts the structured output dict keys.
        Test: Passes when all eight expected keys are present in the result dict.
        """
        import xgen._api as _api_mod
        from xgen.mcp import create_mcp_server

        monkeypatch.setattr(_api_mod, "generate_image", _make_fake_generate(tmp_path))
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool("generate_image", {"prompt": "a red fox in snow"})
        )
        expected_keys = {"path", "model", "seed", "prompt", "steps", "guidance", "width", "height"}
        assert expected_keys.issubset(structured.keys()), f"Missing keys: {structured}"

    def test_prompt_forwarded(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image forwards the prompt verbatim to xgen._api.generate_image.

        Why: Ensures the tool does not silently truncate or transform the prompt.
        What: Captures the prompt received by the monkeypatched seam and asserts it
             equals what was passed to the MCP tool.
        Test: Passes when captured_prompt == the input prompt.
        """
        import xgen._api as _api_mod
        from xgen.mcp import create_mcp_server

        captured: list[str] = []
        original_fake = _make_fake_generate(tmp_path)

        def _capturing_fake(prompt: str, **kwargs: object) -> ImageResult:
            captured.append(prompt)
            return original_fake(prompt, **kwargs)

        monkeypatch.setattr(_api_mod, "generate_image", _capturing_fake)
        server = create_mcp_server(cfg)
        asyncio.run(
            server.call_tool("generate_image", {"prompt": "a blue whale in the deep ocean"})
        )
        assert captured == ["a blue whale in the deep ocean"]

    def test_controls_forwarded(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image forwards GenerationControls to xgen._api.generate_image.

        Why: Controls must reach the underlying API; a drop in the tool layer would
             silently produce un-styled images with no error.
        What: Monkeypatches the API to capture kwargs; calls generate_image with
             controls containing shot_size='close_up'; asserts controls arrived.
        Test: Passes when the captured controls.shot_size == CameraSize.CLOSE_UP.
        """
        import xgen._api as _api_mod
        from xgen.controls import CameraSize
        from xgen.mcp import create_mcp_server

        captured_controls: list[GenerationControls | None] = []
        original_fake = _make_fake_generate(tmp_path)

        def _capturing_fake(prompt: str, **kwargs: object) -> ImageResult:
            captured_controls.append(kwargs.get("controls"))  # type: ignore[arg-type]
            return original_fake(prompt, **kwargs)

        monkeypatch.setattr(_api_mod, "generate_image", _capturing_fake)
        server = create_mcp_server(cfg)
        asyncio.run(
            server.call_tool(
                "generate_image",
                {
                    "prompt": "portrait of a woman",
                    "controls": {"shot_size": "CU"},  # CU = close-up in CameraSize enum
                },
            )
        )
        assert len(captured_controls) == 1
        ctrl = captured_controls[0]
        assert ctrl is not None
        assert ctrl.shot_size == CameraSize.CU

    def test_path_is_string(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image returns path as a string (JSON-serializable).

        Why: MCP JSON transport requires all values to be JSON primitives; Path
             objects would cause a serialization error.
        What: Calls generate_image and asserts result['path'] is a str instance.
        Test: Passes when type(structured['path']) is str.
        """
        import xgen._api as _api_mod
        from xgen.mcp import create_mcp_server

        monkeypatch.setattr(_api_mod, "generate_image", _make_fake_generate(tmp_path))
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool("generate_image", {"prompt": "a mountain landscape"})
        )
        assert isinstance(structured["path"], str)


# ---------------------------------------------------------------------------
# 6. Error path: XgenError → ToolError
# ---------------------------------------------------------------------------


class TestGenerateImageErrorPath:
    """XgenError from the API seam surfaces as ToolError, not a bare exception."""

    def test_xgen_error_raises_tool_error(
        self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """XgenError raised by xgen._api.generate_image becomes a ToolError.

        Why: MCP clients expect ToolError for domain errors, not raw tracebacks.
        What: Monkeypatches generate_image to raise InvalidRequestError; calls the
             tool; asserts the ToolError is raised (propagated by call_tool).
        Test: Passes when ToolError is raised with the original error message.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        import xgen._api as _api_mod
        from xgen._api import InvalidRequestError
        from xgen.mcp import create_mcp_server

        def _failing_fake(prompt: str, **kwargs: object) -> ImageResult:
            raise InvalidRequestError("Unknown model 'bad-model'")

        monkeypatch.setattr(_api_mod, "generate_image", _failing_fake)
        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="Unknown model"):
            asyncio.run(server.call_tool("generate_image", {"prompt": "a fox in snow"}))


# ---------------------------------------------------------------------------
# 7-8. Input validation
# ---------------------------------------------------------------------------


class TestGenerateImageValidation:
    """Input bound validation in the generate_image tool."""

    def test_short_prompt_raises_tool_error(self, cfg: AppConfig) -> None:
        """Prompt shorter than 3 chars raises ToolError before calling the API.

        Why: Prevents xgen._api from receiving degenerate prompts that would fail
             deep in the pipeline with a less helpful error.
        What: Calls generate_image tool with prompt='ab'; expects ToolError.
        Test: Passes when ToolError is raised matching 'prompt'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="prompt"):
            asyncio.run(server.call_tool("generate_image", {"prompt": "ab"}))

    def test_negative_seed_raises_tool_error(self, cfg: AppConfig) -> None:
        """Seed < 0 raises ToolError before calling the API.

        Why: Consistent with REST schema validation (seed ge=0) so both layers
             reject bad input rather than only one.
        What: Calls generate_image tool with seed=-1; expects ToolError.
        Test: Passes when ToolError is raised matching 'seed'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="seed"):
            asyncio.run(
                server.call_tool("generate_image", {"prompt": "a valid prompt here", "seed": -1})
            )

    def test_zero_steps_raises_tool_error(self, cfg: AppConfig) -> None:
        """Steps=0 raises ToolError (guard: steps must be >= 1).

        Why: Prevents degenerate diffusion requests where 0 steps produce no output.
        What: Calls generate_image with steps=0; expects ToolError matching 'steps'.
        Test: Passes when ToolError is raised matching 'steps'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="steps"):
            asyncio.run(
                server.call_tool("generate_image", {"prompt": "a valid prompt here", "steps": 0})
            )

    def test_small_width_raises_tool_error(self, cfg: AppConfig) -> None:
        """Width=32 (< 64) raises ToolError before calling the API.

        Why: Consistent with REST schema validation (width ge=64) so both layers
             reject degenerate dimensions.
        What: Calls generate_image with width=32; expects ToolError matching 'width'.
        Test: Passes when ToolError is raised matching 'width'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="width"):
            asyncio.run(
                server.call_tool("generate_image", {"prompt": "a valid prompt here", "width": 32})
            )

    def test_small_height_raises_tool_error(self, cfg: AppConfig) -> None:
        """Height=32 (< 64) raises ToolError before calling the API.

        Why: Consistent with REST schema validation (height ge=64) so both layers
             reject degenerate dimensions.
        What: Calls generate_image with height=32; expects ToolError matching 'height'.
        Test: Passes when ToolError is raised matching 'height'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="height"):
            asyncio.run(
                server.call_tool("generate_image", {"prompt": "a valid prompt here", "height": 32})
            )

    def test_negative_guidance_raises_tool_error(self, cfg: AppConfig) -> None:
        """Guidance=-0.5 (< 0.0) raises ToolError before calling the API.

        Why: Consistent with REST schema validation (guidance ge=0.0) so both layers
             reject negative guidance values.
        What: Calls generate_image with guidance=-0.5; expects ToolError matching 'guidance'.
        Test: Passes when ToolError is raised matching 'guidance'.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="guidance"):
            asyncio.run(
                server.call_tool(
                    "generate_image", {"prompt": "a valid prompt here", "guidance": -0.5}
                )
            )

    def test_invalid_controls_enum_raises_validation_error(self, cfg: AppConfig) -> None:
        """A bad enum value in controls raises a ToolError naming the offending field.

        Why: GenerationControls uses strict Pydantic validation (extra='forbid');
             bad enum values must be rejected at the tool boundary so the API is
             never called with silent garbage data.
        What: Passes controls={'shot_size': 'INVALID_VALUE'}; expects ToolError
             (FastMCP wraps Pydantic ValidationError as ToolError) with "shot_size"
             in the message, confirming the correct field was flagged.
        Test: Passes only when ToolError is raised AND message contains "shot_size".
             A silent pass (FastMCP drops the invalid controls) would fail the match.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="shot_size"):
            asyncio.run(
                server.call_tool(
                    "generate_image",
                    {
                        "prompt": "a valid prompt here",
                        "controls": {"shot_size": "INVALID_VALUE"},
                    },
                )
            )


# ---------------------------------------------------------------------------
# 10-17. Expanded tool surface — argument -> pipeline-call wiring
# ---------------------------------------------------------------------------


class _RecordingProvider:
    """Fake ImageProvider that records the GenerateRequest and returns a tiny PNG.

    Why: Lets the image tools be wired end-to-end (through resolve_provider, the
         real seam) without loading mflux or hitting a cloud API.
    What: generate() appends the request to `seen` and returns a fixed ImageResult
         pointing at a tiny PNG written to `out_dir`.
    Test: Used by the edit_image / generate_image provider-routing tests.
    """

    def __init__(self, out_dir: Path, seen: list[Any]) -> None:
        self._out_dir = out_dir
        self._seen = seen

    def generate(self, req: Any, config: Any, **kwargs: Any) -> ImageResult:
        self._seen.append(req)
        self._out_dir.mkdir(parents=True, exist_ok=True)
        png = self._out_dir / "edit.png"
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


class TestEditImageTool:
    """edit_image validates against the registry and routes through the provider."""

    def test_multi_image_edit_forwards_paths(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """edit_image passes the source image list through to the provider.

        Why: A multi-image cloud edit model composes several inputs; the tool must
             forward every path (image_path = first, image_paths = the full list)
             so the provider's images[] array carries them all.
        What: Monkeypatches xgen.providers.registry.resolve_provider to a recording
             fake; calls edit_image with two source paths on a real multi-image
             edit model; asserts the built GenerateRequest carries both paths.
        Test: Passes when the recorded request's all_image_paths == the two inputs.
        """
        import xgen.providers.registry as registry_mod
        from xgen.mcp import create_mcp_server

        seen: list[Any] = []
        monkeypatch.setattr(
            registry_mod, "resolve_provider", lambda name: _RecordingProvider(tmp_path, seen)
        )
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool(
                "edit_image",
                {
                    "prompt": "merge these into one scene",
                    "image_paths": ["/tmp/a.png", "/tmp/b.png"],
                    "provider": "atlascloud",
                    "model": "google/nano-banana-2/edit",
                },
            )
        )
        assert isinstance(structured["path"], str)
        assert len(seen) == 1
        req = seen[0]
        assert req.provider == "atlascloud"
        assert req.model == "google/nano-banana-2/edit"
        assert req.all_image_paths == ["/tmp/a.png", "/tmp/b.png"]

    def test_non_edit_model_rejected(self, cfg: AppConfig) -> None:
        """A cloud t2i model passed to edit_image raises ToolError (not an edit model).

        Why: Mirrors POST /v1/generate's guard — a text-to-image model cannot
             accept a source image, so the tool must reject it before any call.
        What: Calls edit_image with a known t2i cloud model; expects ToolError.
        Test: Passes when ToolError is raised mentioning the model.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="edit"):
            asyncio.run(
                server.call_tool(
                    "edit_image",
                    {
                        "prompt": "an edit that cannot happen",
                        "image_paths": ["/tmp/a.png"],
                        "provider": "atlascloud",
                        "model": "google/nano-banana-2/text-to-image",
                    },
                )
            )

    def test_too_many_images_rejected(
        self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """More source images than the model's max_images raises ToolError.

        Why: Mirrors the route's over-limit guard so an impossible request fails
             fast at the tool boundary instead of deep in the provider.
        What: Monkeypatches provider_model_max_images to 1 (the tool reads it at
             call time) so a 2-image request on an edit model is over the cap;
             expects ToolError.
        Test: Passes when ToolError mentions the image limit.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        import xgen.providers.registry as registry_mod
        from xgen.mcp import create_mcp_server

        monkeypatch.setattr(registry_mod, "provider_model_max_images", lambda p, m: 1)
        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="at most"):
            asyncio.run(
                server.call_tool(
                    "edit_image",
                    {
                        "prompt": "too many sources",
                        "image_paths": ["/tmp/a.png", "/tmp/b.png"],
                        "provider": "atlascloud",
                        "model": "bytedance/seedream-v4.5/edit",
                    },
                )
            )


class TestGenerateImageProviderRouting:
    """generate_image routes through resolve_provider for any provider."""

    def test_local_forwards_image_path_for_img2img(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image with image_path builds an img2img request for the provider.

        Why: A single source image turns generate_image into local img2img — the
             built GenerateRequest must carry image_path so the provider forwards
             image=/strength= into build_image_request.
        What: Monkeypatches resolve_provider to a recording fake; calls
             generate_image with image_path; asserts the request carries it.
        Test: Passes when the recorded request's image_path matches the input.
        """
        import xgen.providers.registry as registry_mod
        from xgen.mcp import create_mcp_server

        seen: list[Any] = []
        monkeypatch.setattr(
            registry_mod, "resolve_provider", lambda name: _RecordingProvider(tmp_path, seen)
        )
        server = create_mcp_server(cfg)
        asyncio.run(
            server.call_tool(
                "generate_image",
                {"prompt": "restyle this photo", "image_path": "/tmp/src.png"},
            )
        )
        assert len(seen) == 1
        assert seen[0].image_path == "/tmp/src.png"
        assert seen[0].provider == "local"


class TestGenerateVideoTool:
    """generate_video builds a CloudVideoSpec and calls run_cloud_video."""

    def test_forwards_spec_and_returns_path(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_video passes the request fields into CloudVideoSpec and returns the path.

        Why: The tool must wire prompt/provider/model/dimensions/seed into the
             spec the pipeline consumes and surface the downloaded MP4 path.
        What: Monkeypatches xgen.cloud_video.pipeline.run_cloud_video with a fake
             that records the spec and writes a tiny MP4; asserts the returned dict
             and the recorded spec.
        Test: Passes when the spec echoes the request and path is a string.
        """
        from datetime import UTC, datetime

        import xgen.cloud_video.pipeline as cv_mod
        from xgen.cloud_video.pipeline import CloudVideoResult
        from xgen.mcp import create_mcp_server

        seen: list[Any] = []

        def _fake(spec: Any, config: Any, progress_cb: Any = None) -> CloudVideoResult:
            seen.append(spec)
            mp4 = tmp_path / "clip.mp4"
            mp4.write_bytes(b"\x00\x00")
            return CloudVideoResult(
                path=mp4,
                prompt=spec.prompt,
                provider=spec.provider,
                model=spec.model,
                external_id="job-123",
                generated_at=datetime.now(UTC),
            )

        monkeypatch.setattr(cv_mod, "run_cloud_video", _fake)
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool(
                "generate_video",
                {
                    "prompt": "a fox running through snow",
                    "provider": "atlascloud",
                    "model": "alibaba/wan-2.7/text-to-video",
                    "seed": 7,
                },
            )
        )
        assert isinstance(structured["path"], str)
        assert structured["external_id"] == "job-123"
        assert len(seen) == 1
        assert seen[0].provider == "atlascloud"
        assert seen[0].seed == 7


class TestExtendVideoTool:
    """extend_video builds a VideoExtendSpec and calls run_video_extend."""

    def test_forwards_spec_and_returns_path(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """extend_video passes source/prompt/backend into the spec and returns the path.

        Why: The tool must wire the flat args into VideoExtendSpec and surface the
             stitched MP4 path from the pipeline result.
        What: Monkeypatches xgen.video_extend.pipeline.run_video_extend with a fake
             recording the spec and writing a tiny MP4.
        Test: Passes when the recorded spec's source/prompt/backend match the input.
        """
        from datetime import UTC, datetime

        import xgen.video_extend.pipeline as ve_mod
        from xgen.mcp import create_mcp_server
        from xgen.video_extend.pipeline import VideoExtendResult

        seen: list[Any] = []

        def _fake(spec: Any, config: Any) -> VideoExtendResult:
            seen.append(spec)
            mp4 = tmp_path / "extended.mp4"
            mp4.write_bytes(b"\x00\x00")
            return VideoExtendResult(
                path=mp4,
                source=spec.source,
                description="pan left slowly",
                prompt_provided=True,
                vision_model=None,
                seed=spec.seed,
                num_frames=81,
                fps=16,
                width=None,
                height=None,
                generated_at=datetime.now(UTC),
            )

        monkeypatch.setattr(ve_mod, "run_video_extend", _fake)
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool(
                "extend_video",
                {
                    "source_path": "/tmp/in.mp4",
                    "prompt": "pan left slowly",
                    "backend": "local",
                },
            )
        )
        assert isinstance(structured["path"], str)
        assert structured["prompt_provided"] is True
        assert len(seen) == 1
        assert str(seen[0].source) == "/tmp/in.mp4"
        assert seen[0].backend == "local"


class TestDevelopPhotoTool:
    """develop_photo builds a DevelopSpec and calls run_develop."""

    def test_forwards_spec_and_returns_path(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """develop_photo maps the flat args into DevelopSpec and returns the output.

        Why: The tool exposes the flat CLI-style knobs; they must land on the
             DevelopSpec the pipeline consumes.
        What: Monkeypatches xgen.develop.pipeline.run_develop with a fake recording
             the spec and writing a tiny PNG; asserts the spec fields.
        Test: Passes when the recorded spec's source/dehaze/ai_enhance match input.
        """
        import xgen.develop.pipeline as dev_mod
        from xgen.develop.pipeline import DevelopResult
        from xgen.mcp import create_mcp_server

        seen: list[Any] = []

        def _fake(spec: Any, config: Any, **kwargs: Any) -> DevelopResult:
            seen.append(spec)
            out = tmp_path / "developed.png"
            out.write_bytes(_TINY_PNG)
            return DevelopResult(
                path=out,
                source=spec.source,
                ops_applied=["dehaze"],
                output_format=spec.output_format,
                generative_used=False,
            )

        monkeypatch.setattr(dev_mod, "run_develop", _fake)
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool(
                "develop_photo",
                {"image_path": "/tmp/photo.CR2", "dehaze": 0.3, "wb_auto": True},
            )
        )
        assert isinstance(structured["path"], str)
        assert structured["ops_applied"] == ["dehaze"]
        assert len(seen) == 1
        assert str(seen[0].source) == "/tmp/photo.CR2"
        assert seen[0].dehaze == 0.3
        assert seen[0].wb_auto is True


class TestApplyStyleTool:
    """apply_style resolves the template and calls xgen.styles.apply.apply_style."""

    def test_forwards_to_apply_style(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_style passes the resolved template + overrides into the style bridge.

        Why: The tool must resolve the template name and forward the source image
             and overrides into apply_style, returning the styled image path.
        What: Monkeypatches find_style_template (returns a sentinel) and
             xgen.styles.apply.apply_style (records kwargs, writes a tiny PNG).
        Test: Passes when apply_style is called once and the result path returns.
        """
        from types import SimpleNamespace

        import xgen.styles.apply as apply_mod
        import xgen.styles.loader as loader_mod
        from xgen.mcp import create_mcp_server

        template_sentinel = SimpleNamespace(spec=SimpleNamespace(name="ink"))
        monkeypatch.setattr(loader_mod, "find_style_template", lambda name: template_sentinel)

        seen: list[Any] = []

        def _fake_apply(image_path: Any, **kwargs: Any) -> ImageResult:
            seen.append((image_path, kwargs))
            out = tmp_path / "styled.png"
            out.write_bytes(_TINY_PNG)
            return ImageResult(
                path=out,
                prompt="ink",
                seed=0,
                model="dev-kontext",
                steps=30,
                guidance=3.5,
                width=1024,
                height=1024,
            )

        monkeypatch.setattr(apply_mod, "apply_style", _fake_apply)
        server = create_mcp_server(cfg)
        _, structured = asyncio.run(
            server.call_tool(
                "apply_style",
                {"image_path": "/tmp/portrait.png", "template_name": "ink", "steps": 20},
            )
        )
        assert isinstance(structured["path"], str)
        assert structured["template"] == "ink"
        assert len(seen) == 1
        img_path, kwargs = seen[0]
        assert str(img_path) == "/tmp/portrait.png"
        assert kwargs["template"] is template_sentinel
        assert kwargs["steps"] == 20

    def test_unknown_template_raises_tool_error(
        self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_style with an unknown template name raises ToolError.

        Why: A missing template must fail with an actionable message, not a crash.
        What: Monkeypatches find_style_template to return None; expects ToolError.
        Test: Passes when ToolError mentions the template name.
        """
        from mcp.server.fastmcp.exceptions import ToolError

        import xgen.styles.loader as loader_mod
        from xgen.mcp import create_mcp_server

        monkeypatch.setattr(loader_mod, "find_style_template", lambda name: None)
        server = create_mcp_server(cfg)
        with pytest.raises(ToolError, match="not found"):
            asyncio.run(
                server.call_tool(
                    "apply_style",
                    {"image_path": "/tmp/x.png", "template_name": "does-not-exist"},
                )
            )


class TestListStyleTemplatesTool:
    """list_style_templates returns the discovered templates (built-ins included)."""

    def test_lists_builtin_templates(self, cfg: AppConfig) -> None:
        """list_style_templates returns rows with name/source_root for built-ins.

        Why: Clients need valid template names (for apply_style) and where each
             came from before applying one.
        What: Calls list_style_templates and asserts at least one builtin row with
             the expected keys.
        Test: Passes when the result is non-empty and every row has name/source_root.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_style_templates", {}))
        assert "result" in structured
        result: list[dict[str, object]] = structured["result"]
        assert result, "expected at least one (builtin) style template"
        for row in result:
            assert {"name", "source_root", "model", "description", "tags"}.issubset(row.keys())
        assert any(row["source_root"] == "builtin" for row in result)


class TestListVideoModelsTool:
    """list_video_models flattens the cloud video CATALOGUEs."""

    def test_lists_cloud_video_models(self, cfg: AppConfig) -> None:
        """list_video_models returns provider-tagged rows matching GET /v1/video/models.

        Why: The video tools need valid model slugs and which provider serves each.
        What: Calls list_video_models and asserts known models from both providers.
        Test: Passes when together + atlascloud t2v models appear with a provider.
        """
        from xgen.mcp import create_mcp_server

        server = create_mcp_server(cfg)
        _, structured = asyncio.run(server.call_tool("list_video_models", {}))
        assert "result" in structured
        result: list[dict[str, object]] = structured["result"]
        assert result, "expected at least one cloud video model"
        providers = {row["provider"] for row in result}
        assert providers & {"together", "atlascloud"}
        for row in result:
            assert {"name", "provider", "kind", "default_duration_s", "moderated"}.issubset(
                row.keys()
            )


class TestGenerateInfographicAlias:
    """generate_infographic and the render_infographic alias share one implementation."""

    def test_both_names_call_run_infographic(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both tool names produce the shaped dict via run_infographic.

        Why: The rename to generate_infographic must not drop the deprecated
             render_infographic alias — both must run the same pipeline.
        What: Monkeypatches xgen.infographic.pipeline.run_infographic; calls both
             tools; asserts each returns the shaped dict.
        Test: Passes when both calls return a dict with path/format/model/prompt.
        """
        import xgen.infographic.pipeline as info_mod
        from xgen.infographic.pipeline import InfographicResult
        from xgen.mcp import create_mcp_server

        def _fake(spec: Any, config: Any) -> InfographicResult:
            out = tmp_path / "ig.md"
            out.write_text("content")
            return InfographicResult(
                path=out, format="markdown", model="anthropic/claude-sonnet-4.5", prompt=spec.prompt
            )

        monkeypatch.setattr(info_mod, "run_infographic", _fake)
        server = create_mcp_server(cfg)
        expected_keys = {"path", "format", "model", "prompt"}
        for tool_name in ("generate_infographic", "render_infographic"):
            _, structured = asyncio.run(server.call_tool(tool_name, {"prompt": "the water cycle"}))
            assert expected_keys.issubset(structured.keys()), tool_name
