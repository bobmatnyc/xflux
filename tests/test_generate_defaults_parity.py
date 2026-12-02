"""Characterization: POST /v1/generate default-resolution == build_image_request.

Why: Issue #104 (D5) flagged a risk that the API generate path and the CLI
     resolve "model X's effective defaults" (steps, guidance, quantize, width,
     height, seed handling, prompt/mode selection) through two potentially
     divergent code paths — a second source of truth that could drift.
     This test pins the actual behaviour: for EVERY entry in MODEL_REGISTRY it
     drives the real API local-provider path (GenerateRequest -> MlxProvider ->
     generate_image -> build_image_request) and compares the resulting
     GenerationRequest + GenerationMode, field for field, against calling the
     shared builder (build_image_request) directly for the same logical inputs.
What: Two assertions per (model, scenario):
       1. Parity — the API path's captured GenerationRequest/mode is byte-for-byte
          identical to build_image_request's output (the single source of truth).
       2. Per-model defaults — the API path honours the registry defaults
          (spec.default_steps / default_guidance / default_quantize) and the
          config dimension defaults when the caller omits them, and explicit
          values win when supplied.
     Models the JSON API cannot express (Fill needs a mask, ControlNet needs a
     control image — neither is a GenerateRequest field) are characterized on
     the REJECTION path: both entry points must reject identically (the API
     surfaces InvalidRequestError carrying the same message the builder's
     ImageRequestError carries, with Rich markup stripped).
Test: This module IS the test. Run: pytest tests/test_generate_defaults_parity.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from xgen._api import InvalidRequestError, generate_image
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.model_registry import MODEL_REGISTRY, ModelSpec
from xgen.models import GenerationRequest, ImageResult
from xgen.providers.mlx import MlxProvider
from xgen.request_builder import ImageRequestError, build_image_request

# A concrete on-disk source image is never opened here (dispatch is stubbed), but
# build_image_request runs preprocess_input_image on the path — a .png is returned
# unchanged (no rawpy, no I/O), so any harmless non-RAW string works.
_DUMMY_IMAGE = "src.png"


def _strip_markup(message: str) -> str:
    """Remove Rich markup (e.g. '[red]…[/red]') so builder/API messages compare."""
    return re.sub(r"\[/?[^\]]+\]", "", message).strip()


def _api_local_kwargs(req: GenerateRequest, config: AppConfig) -> dict[str, Any]:
    """Rebuild the exact generate_image() kwargs MlxProvider.generate() forwards.

    Mirrors xgen.providers.mlx.MlxProvider.generate verbatim so this test drives
    the same translation the server uses. Kept in one place so a drift in the
    adapter surfaces here.
    """
    kwargs: dict[str, Any] = {
        "model": req.model,
        "seed": req.seed,
        "steps": req.steps,
        "width": req.width,
        "height": req.height,
        "guidance": req.guidance,
        "controls": req.controls,
        "config": config,
    }
    if req.image_path is not None:
        kwargs["image"] = req.image_path
        kwargs["strength"] = req.image_strength
    return kwargs


def _capture_api_request(
    req: GenerateRequest, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> tuple[GenerationRequest, str]:
    """Drive the real API local path and capture what reaches _dispatch_image.

    Uses the genuine MlxProvider adapter -> generate_image -> build_image_request
    chain, stubbing only the terminal _dispatch_image (which would load mflux) to
    capture the fully-resolved (GenerationRequest, GenerationMode) the worker
    would render.
    """
    captured: dict[str, Any] = {}

    def _fake_dispatch(
        request: GenerationRequest, mode: str, cfg: AppConfig, **_: Any
    ) -> ImageResult:
        captured["req"] = request
        captured["mode"] = mode
        return ImageResult(
            path=Path("stub.png"),
            prompt=request.prompt,
            seed=request.seed if request.seed is not None else 0,
            model=request.model,
            steps=request.steps,
            guidance=request.guidance,
            width=request.width,
            height=request.height,
        )

    monkeypatch.setattr("xgen._api._dispatch_image", _fake_dispatch)

    # The real provider the server resolves for provider="local".
    MlxProvider().generate(req, config)
    return captured["req"], captured["mode"]


def _builder_request(
    *,
    prompt: str,
    model: str,
    config: AppConfig,
    steps: int | None,
    guidance: float | None,
    seed: int | None,
    input_image: str | None,
    strength: float | None,
) -> tuple[GenerationRequest, str]:
    """Call the shared builder directly, mirroring generate_image()'s translation.

    This is the CLI's default-resolution path (xgen image -> build_image_request).
    Dimension defaults and explicit_* flags are computed exactly as generate_image
    computes them so the comparison isolates default resolution, not flag wiring.
    """
    resolved_width = config.default_width
    resolved_height = config.default_height
    return build_image_request(
        prompt=prompt,
        model=model,
        input_image=input_image,
        strength=strength,
        steps=steps,
        guidance=guidance,
        width=resolved_width,
        height=resolved_height,
        quantize=None,
        seed=seed,
        output_dir=config.get_output_dir("images"),
        raw_prompt=False,
        style_ref=None,
        redux_strength=None,
        control_image=None,
        controlnet_strength=None,
        mask=None,
        theme_name=None,
        preset_name=None,
        config=config,
        explicit_model=model is not None,
        explicit_steps=steps is not None,
        explicit_guidance=guidance is not None,
        explicit_theme=False,
        explicit_width=False,
        explicit_height=False,
        on_warning=None,
        controls=None,
    )


# ---------------------------------------------------------------------------
# Model categorisation (derived from the registry so new models auto-classify)
# ---------------------------------------------------------------------------


def _reachable_via_json_api(spec: ModelSpec) -> bool:
    """True when a plain/ img2img GenerateRequest can satisfy the model's guards.

    Fill models need a mask and ControlNet models need a control image; neither
    is a GenerateRequest field, so those are unreachable (rejection-path only).
    """
    return not spec.supports_fill and not spec.supports_controlnet


_PURE_T2I = sorted(
    name
    for name, spec in MODEL_REGISTRY.items()
    if spec.kind == "t2i" and _reachable_via_json_api(spec)
)
_EDIT_IMAGE = sorted(
    name
    for name, spec in MODEL_REGISTRY.items()
    if spec.kind == "edit" and _reachable_via_json_api(spec)
)
_UNREACHABLE = sorted(
    name for name, spec in MODEL_REGISTRY.items() if not _reachable_via_json_api(spec)
)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """AppConfig with an isolated output_dir (no real writes) and stock defaults."""
    return AppConfig(output_dir=tmp_path)


def _expected_guidance(spec: ModelSpec, explicit: float | None, config: AppConfig) -> float:
    """Reproduce _resolve_params' guidance resolution for the assertion oracle."""
    if explicit is not None:
        return explicit
    if spec.default_guidance is not None:
        return spec.default_guidance
    return config.default_guidance


# Scenario overrides applied on top of the base request.
_T2I_SCENARIOS: dict[str, dict[str, Any]] = {
    "default": {},
    "explicit_steps": {"steps": 7},
    "explicit_guidance": {"guidance": 6.5},
    "seed_set": {"seed": 123},
    "img2img": {"image_path": _DUMMY_IMAGE, "image_strength": 0.6},
}
_EDIT_SCENARIOS: dict[str, dict[str, Any]] = {
    "default": {},
    "explicit_steps": {"steps": 9},
    "seed_set": {"seed": 55},
}


@pytest.mark.parametrize("model", _PURE_T2I)
@pytest.mark.parametrize("scenario", sorted(_T2I_SCENARIOS))
def test_t2i_api_matches_builder(
    model: str, scenario: str, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API local path == build_image_request for every reachable t2i model."""
    overrides = _T2I_SCENARIOS[scenario]
    req = GenerateRequest(prompt="a red fox in snow", model=model, provider="local", **overrides)

    api_req, api_mode = _capture_api_request(req, config, monkeypatch)
    builder_req, builder_mode = _builder_request(
        prompt="a red fox in snow",
        model=model,
        config=config,
        steps=req.steps,
        guidance=req.guidance,
        seed=req.seed,
        input_image=req.image_path,
        strength=req.image_strength,
    )

    assert api_mode == builder_mode
    assert api_req.model_dump() == builder_req.model_dump()


@pytest.mark.parametrize("model", _EDIT_IMAGE)
@pytest.mark.parametrize("scenario", sorted(_EDIT_SCENARIOS))
def test_edit_api_matches_builder(
    model: str, scenario: str, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API local path == build_image_request for reachable edit models (need image)."""
    overrides = _EDIT_SCENARIOS[scenario]
    req = GenerateRequest(
        prompt="make the sky orange",
        model=model,
        provider="local",
        image_path=_DUMMY_IMAGE,
        **overrides,
    )

    api_req, api_mode = _capture_api_request(req, config, monkeypatch)
    builder_req, builder_mode = _builder_request(
        prompt="make the sky orange",
        model=model,
        config=config,
        steps=req.steps,
        guidance=req.guidance,
        seed=req.seed,
        input_image=req.image_path,
        strength=req.image_strength,
    )

    assert api_mode == builder_mode
    assert api_req.model_dump() == builder_req.model_dump()


@pytest.mark.parametrize("model", _PURE_T2I)
def test_t2i_defaults_match_registry(
    model: str, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API honours per-model registry defaults when the caller omits knobs."""
    spec = MODEL_REGISTRY[model]
    req = GenerateRequest(prompt="a red fox in snow", model=model, provider="local")

    api_req, _ = _capture_api_request(req, config, monkeypatch)

    assert api_req.model == model
    assert api_req.steps == spec.default_steps
    assert api_req.guidance == _expected_guidance(spec, None, config)
    assert api_req.quantize == spec.default_quantize
    assert api_req.width == config.default_width
    assert api_req.height == config.default_height
    assert api_req.seed is None


@pytest.mark.parametrize("model", _PURE_T2I)
def test_t2i_explicit_values_win(
    model: str, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit steps/guidance/seed override the registry defaults on the API path."""
    req = GenerateRequest(
        prompt="a red fox in snow",
        model=model,
        provider="local",
        steps=11,
        guidance=5.25,
        seed=999,
    )

    api_req, _ = _capture_api_request(req, config, monkeypatch)

    assert api_req.steps == 11
    assert api_req.guidance == 5.25
    assert api_req.seed == 999


@pytest.mark.parametrize("model", _UNREACHABLE)
def test_unreachable_models_reject_identically(
    model: str, config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fill/ControlNet models the JSON API cannot express reject the SAME way.

    The builder raises ImageRequestError (Rich markup); the API wraps it as
    InvalidRequestError with the markup stripped. Same underlying validation,
    same message content — no divergent acceptance.
    """
    spec = MODEL_REGISTRY[model]
    # Fill/Kontext/edit models additionally require a source image; supply one so
    # the FIRST guard hit is the missing mask / control image, not missing image.
    image = _DUMMY_IMAGE if spec.kind == "edit" else None
    req = GenerateRequest(
        prompt="a red fox in snow",
        model=model,
        provider="local",
        **({"image_path": image} if image is not None else {}),
    )

    with pytest.raises(InvalidRequestError) as api_exc:
        _capture_api_request(req, config, monkeypatch)

    with pytest.raises(ImageRequestError) as builder_exc:
        _builder_request(
            prompt="a red fox in snow",
            model=model,
            config=config,
            steps=None,
            guidance=None,
            seed=None,
            input_image=image,
            strength=None,
        )

    assert str(api_exc.value) == _strip_markup(builder_exc.value.rich_message)


def test_generate_image_uses_build_image_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard: the API local path resolves through build_image_request, not a fork.

    If a future refactor made generate_image resolve defaults itself (a second
    source of truth), build_image_request would stop being called and this fails.
    """
    calls: dict[str, Any] = {}
    real_builder = build_image_request

    def _spy(*args: Any, **kwargs: Any) -> tuple[GenerationRequest, str]:
        calls["hit"] = True
        return real_builder(*args, **kwargs)

    monkeypatch.setattr("xgen._api.build_image_request", _spy)
    monkeypatch.setattr(
        "xgen._api._dispatch_image",
        lambda request, mode, cfg, **_: ImageResult(
            path=Path("stub.png"),
            prompt=request.prompt,
            seed=0,
            model=request.model,
            steps=request.steps,
            guidance=request.guidance,
            width=request.width,
            height=request.height,
        ),
    )

    generate_image("a red fox in snow", model="dev", config=AppConfig())
    assert calls.get("hit") is True
