"""Infographic pipeline: InfographicSpec → content → rendered file(s).

Why: One typed entry point (run_infographic) that the CLI, REST API, and MCP
     tool all call, so the prompt→LLM→render→save flow lives in exactly one
     place. Mirrors the shape of xgen.develop.pipeline (typed Spec in, typed
     Result out, JSON sidecar recording provenance).
What: InfographicSpec (prompt/format/width/height/model) is the validated
     request; InfographicResult (path/format/model/prompt) is the outcome.
     run_infographic() drafts content via xgen.infographic.generate, renders it
     locally (markdown stays Markdown text on disk; mermaid stays Mermaid source;
     svg is the SVG document; png is the SVG rasterised via resvg-py), writes the
     output under config.get_output_dir("infographic") with a
     {slug}_{format}_{timestamp} stem, and writes a JSON sidecar next to it
     recording prompt/model/format (mirrors the develop pipeline's sidecar).
Test: run_infographic with generate_content monkeypatched (no network) writes a
     .md/.mmd/.svg/.png output plus a .json sidecar and returns an
     InfographicResult whose path exists and whose model reflects the override
     or config default. See tests/test_infographic_pipeline.py.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from slugify import slugify

from xgen.config import AppConfig
from xgen.infographic.generate import InfographicFormat, generate_content
from xgen.infographic.render import rasterize_svg
from xgen.output_guard import ensure_output_dir_writable

#: Output file extension per format. png is written as a raster; the other three
#: keep their source form on disk (Markdown text, Mermaid source, SVG document).
_FORMAT_SUFFIX: dict[str, str] = {
    "markdown": ".md",
    "mermaid": ".mmd",
    "svg": ".svg",
    "png": ".png",
}

#: Default raster width (px) for the "png" format when the caller gives none.
#: Matches the 1200-wide viewBox the SVG system prompt asks the model to use.
_DEFAULT_PNG_WIDTH: int = 1200


class InfographicSpec(BaseModel):
    """Validated request for one infographic generation.

    Why: A typed spec (rather than loose kwargs) gives every surface — CLI, REST,
         MCP — identical validation semantics, and lets run_infographic take one
         argument.
    What: prompt is the topic (min 3 chars). format is one of
          markdown/mermaid/svg/png. width/height are optional raster dimensions,
          only meaningful for "png" (ignored otherwise). model optionally
          overrides config.infographic_model for this run. output_dir optionally
          overrides the dated output directory (used by tests; the API never
          exposes it). A model_validator rejects width/height on a non-png
          format so a caller cannot silently pass ignored dimensions.
    Test: InfographicSpec(prompt="ai timeline", format="png", width=1600)
          validates. prompt="ab" raises. format="gif" raises. width=100 on
          format="markdown" raises (dimensions only valid for png).
    """

    prompt: str = Field(..., min_length=3, description="Infographic topic/prompt")
    format: InfographicFormat = "markdown"
    width: int | None = Field(default=None, ge=64, le=8192)
    height: int | None = Field(default=None, ge=64, le=8192)
    model: str | None = Field(default=None, description="OpenRouter model slug override")
    output_dir: Path | None = None

    @model_validator(mode="after")
    def _validate_dimensions(self) -> InfographicSpec:
        """Reject width/height unless the format is png (they are ignored otherwise).

        Why: Silently ignoring a width the caller set on a markdown request hides
             a mistake; a loud error is safer.
        What: When format != "png" and either width or height is set, raises
              ValueError.
        Test: See InfographicSpec's Test note.
        """
        if self.format != "png" and (self.width is not None or self.height is not None):
            raise ValueError("width/height are only valid for format='png'")
        return self


class InfographicResult(BaseModel):
    """Outcome of a successful run_infographic() call.

    Why: Typed result lets callers (CLI --json, API, MCP) report what was
         produced without re-reading the sidecar.
    What: path is the written output file. format is the container produced.
          model is the OpenRouter slug actually used (override or config
          default). prompt echoes the request.
    Test: Assert path exists; assert format matches the requested format; assert
          model is non-empty.
    """

    path: Path
    format: InfographicFormat
    model: str
    prompt: str


def _build_stem(prompt: str, fmt: str, now: datetime) -> str:
    """Build a filesystem-safe {slug}_{format}_{timestamp} output stem.

    Why: Encoding prompt, format, and a timestamp prevents successive runs from
         overwriting each other — mirrors xgen.generators.image._build_output_stem.
    What: prompt_slug = slugify(prompt)[:48] (or "infographic" if empty),
          plus the format and a compact YYYYmmddTHHMMSS timestamp.
    Test: _build_stem("AI in 2026", "png", datetime(2026,7,10,14,23,35)) ==
          "ai-in-2026_png_20260710T142335".
    """
    prompt_slug = slugify(prompt)[:48] or "infographic"
    now_tag = now.strftime("%Y%m%dT%H%M%S")
    return f"{prompt_slug}_{fmt}_{now_tag}"


def run_infographic(spec: InfographicSpec, config: AppConfig) -> InfographicResult:
    """Generate, render, and save an infographic; return a typed result.

    Why: The single orchestrator behind every surface. Keeps content generation
         (network) and rendering (local) sequenced in one auditable place.
    What: Resolves the model (spec.model or config.infographic_model), drafts
          content via generate_content (raises OpenRouterError/
          ContentGenerationError on failure — propagated to the caller), then:
            - markdown → writes the Markdown text to a .md file.
            - mermaid  → writes the Mermaid source to a .mmd file.
            - svg      → writes the SVG document to a .svg file.
            - png      → rasterises the SVG via resvg_py (rasterize_svg) at
              spec.width (default 1200) / spec.height and writes PNG bytes.
          The output directory is spec.output_dir or
          config.get_output_dir("infographic"); it is created if missing. A JSON
          sidecar sharing the output stem records prompt/model/format/source.
    Test: With generate_content monkeypatched to return canned content,
          run_infographic writes the expected file + .json sidecar and returns
          an InfographicResult whose path exists. For format="png" the SVG is
          rasterised (guarded when resvg-py is unavailable).
    """
    model = spec.model or config.infographic_model

    # #111: validate the output directory BEFORE the OpenRouter round-trip. This
    # check used to sit after it, so an unmounted output volume threw away a paid
    # API call and reported it as a bare OSError.
    output_dir = (
        spec.output_dir if spec.output_dir is not None else config.get_output_dir("infographic")
    )
    ensure_output_dir_writable(output_dir)

    # svg-source is needed for both svg and png; generate once.
    content = generate_content(spec.prompt, spec.format, config, model=model)

    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    stem = _build_stem(spec.prompt, spec.format, now)
    suffix = _FORMAT_SUFFIX[spec.format]
    out_path = output_dir / f"{stem}{suffix}"

    if spec.format == "png":
        width = spec.width if spec.width is not None else _DEFAULT_PNG_WIDTH
        png_bytes = rasterize_svg(content, width=width, height=spec.height)
        out_path.write_bytes(png_bytes)
    else:
        out_path.write_text(content, encoding="utf-8")

    sidecar: dict[str, object] = {
        "prompt": spec.prompt,
        "format": spec.format,
        "model": model,
        "source": "openrouter",
        "generated_at": now.isoformat(),
    }
    out_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    return InfographicResult(
        path=out_path,
        format=spec.format,
        model=model,
        prompt=spec.prompt,
    )
