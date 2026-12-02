"""Infographic generation: prompt in, infographic out (markdown/mermaid/svg/png).

Why: Turns a short text prompt into a shareable infographic. Content is drafted
     by an LLM via the OpenRouter API (an optional network provider, used
     only when OPENROUTER_API_KEY is set) — while ALL
     rendering (markdown→HTML sanitisation, SVG→PNG rasterisation) stays local.
What: The package is split into four single-responsibility modules:
       - client.py   — minimal OpenRouter chat-completions client.
       - generate.py — prompt → target-specific content (markdown/mermaid/svg).
       - render.py   — local rendering (markdown→sanitised HTML, svg→png).
       - pipeline.py — InfographicSpec/InfographicResult + run_infographic().
     Nothing here imports mflux/MLX; only pipeline/generate touch the network,
     and only render's rasteriser (resvg-py) is imported lazily.
Test: See tests/test_infographic_*.py — all offline, no key required for the
     validation/render/fence-stripping paths; the client is monkeypatched.
"""

from __future__ import annotations

from xgen.infographic.pipeline import (
    InfographicResult,
    InfographicSpec,
    run_infographic,
)

__all__ = ["InfographicResult", "InfographicSpec", "run_infographic"]
