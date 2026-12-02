"""Prompt → infographic content, per target kind (markdown/mermaid/svg).

Why: Each output format needs a different instruction to the LLM and a different
     post-processing/validation step. Isolating that here keeps client.py a dumb
     transport and pipeline.py a dumb orchestrator.
What: InfographicFormat is the four-value Literal. generate_content() dispatches
     on it: markdown/mermaid/svg build a format-specific system prompt, call
     client.chat_completion, then clean the result (strip code fences; for
     svg/png validate it parses as XML with an <svg> root and defensively strip
     any <script> elements). "png" reuses the svg path (a PNG is a rasterised
     SVG — see pipeline.py). ContentGenerationError wraps invalid model output
     (e.g. a "mermaid" reply that is empty, or an "svg" reply that is not XML).
Test: strip_code_fences removes ```lang fences and bare ``` fences. validate_svg
     accepts a real <svg>…</svg>, rejects non-XML and a root that is not svg,
     and strips <script> elements. generate_content is exercised with a
     monkeypatched chat_completion so no network is touched.
"""

from __future__ import annotations

import re
from typing import Literal
from xml.etree import ElementTree as ET

from xgen.config import AppConfig
from xgen.infographic.client import chat_completion

#: The four supported infographic output formats. "png" is an "svg" that is
#: additionally rasterised locally (see pipeline.py); the LLM produces SVG for
#: both.
InfographicFormat = Literal["markdown", "mermaid", "svg", "png"]

#: Compiled matcher for a leading/trailing Markdown code fence (```lang … ```).
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?|\n?```\s*$")

#: SVG namespace, used to recognise a namespaced root tag ("{ns}svg").
_SVG_NS = "http://www.w3.org/2000/svg"


class ContentGenerationError(Exception):
    """Raised when the LLM's reply is unusable for the requested format.

    Why: A model can return prose instead of a diagram, or malformed SVG; the
         caller needs a typed, clean failure rather than a rasteriser blowing up
         downstream or an empty file being written.
    What: Carries a human-readable message describing what was wrong.
    Test: str(ContentGenerationError("bad svg")) == "bad svg".
    """


def strip_code_fences(text: str) -> str:
    """Remove a single wrapping Markdown code fence, if present.

    Why: LLMs habitually wrap diagram/SVG source in ```lang … ``` fences even
         when told not to; a fence in mermaid/svg source breaks the renderer.
    What: Strips ONE leading ```lang (optionally with a language tag) and ONE
          trailing ``` from the (whitespace-trimmed) text, then trims again.
          Text without fences is returned unchanged (aside from trimming).
    Test: strip_code_fences("```mermaid\\ngraph TD\\nA-->B\\n```") ==
          "graph TD\\nA-->B". strip_code_fences("plain") == "plain".
          strip_code_fences("```\\nx\\n```") == "x".
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped, count=1)
        # Remove the trailing fence too (the regex above matches leading OR
        # trailing per call; run once more for the closing fence).
        stripped = re.sub(r"\n?```\s*$", "", stripped, count=1)
    return stripped.strip()


def validate_svg(svg_text: str) -> str:
    """Validate `svg_text` parses as XML with an <svg> root; strip <script> tags.

    Why: The SVG is written to disk and (for png) rasterised locally. A reply
         that is not valid XML, or whose root is not <svg>, must be rejected
         with a clear error rather than producing a broken file. Any <script>
         element is stripped defensively — a rasteriser ignores scripts, but a
         downstream browser rendering the raw SVG must never execute them.
    What: Parses with xml.etree; raises ContentGenerationError on a parse error
          or a non-svg root tag (namespaced "{ns}svg" or bare "svg" both
          accepted). Removes every <script> element (namespaced or not) from the
          tree, then re-serialises. Returns the cleaned SVG document string.
    Test: validate_svg("<svg xmlns='…'><rect/></svg>") returns a string
          containing "<svg". validate_svg("not xml") raises. validate_svg(
          "<html></html>") raises (root not svg). A doc with <script>alert(1)
          </script> returns a string with no "<script".
    """
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ContentGenerationError(f"model did not return valid SVG XML: {exc}") from exc

    tag = root.tag
    local = tag.split("}", 1)[-1] if "}" in tag else tag
    if local != "svg":
        raise ContentGenerationError(f"expected an <svg> root element, got <{local}>")

    _strip_scripts(root)

    # Register the SVG namespace as the DEFAULT (empty prefix) so ET serialises
    # <svg>/<rect> rather than <ns0:svg>/<ns0:rect>. A namespaced SVG parsed by
    # ET.fromstring carries a "{ns}tag" name; without this, tostring would emit
    # ugly ns0: prefixes. For a non-namespaced input we still declare xmlns so
    # the output is a standalone, renderable SVG document.
    if "}" in tag:
        ET.register_namespace("", _SVG_NS)
    elif root.get("xmlns") is None:
        root.set("xmlns", _SVG_NS)
    return ET.tostring(root, encoding="unicode")


def _strip_scripts(element: ET.Element) -> None:
    """Recursively remove every <script> child from an ElementTree element.

    Why: ElementTree has no querySelectorAll; a manual recursive pass is the
         portable way to delete elements by tag regardless of namespace.
    What: For each direct child, if its local tag is "script" remove it;
          otherwise recurse into it. Mutates `element` in place.
    Test: An element with a nested <script> has zero script descendants after
          this runs (asserted via validate_svg's Test note).
    """
    for child in list(element):
        child_local = child.tag.split("}", 1)[-1] if "}" in child.tag else child.tag
        if child_local == "script":
            element.remove(child)
        else:
            _strip_scripts(child)


# ---------------------------------------------------------------------------
# System prompts (one per target kind)
# ---------------------------------------------------------------------------

_MARKDOWN_SYSTEM = (
    "You are an infographic author. Given a topic, produce a well-structured, "
    "self-contained Markdown infographic. Use a clear H1 title, a short intro "
    "line, then organise the content with H2/H3 headings, bullet lists, and at "
    "least one Markdown table where it adds clarity. Bold the key figures. Use "
    "emoji sparingly (at most one per heading) for visual anchoring. Keep it "
    "accurate and concise. Return ONLY the Markdown — no preamble, no code "
    "fences, no commentary."
)

_MERMAID_SYSTEM = (
    "You are a diagram author. Given a topic, produce ONE valid Mermaid diagram "
    "that visualises it (choose the most fitting type: flowchart, graph, "
    "sequenceDiagram, mindmap, timeline, or pie). Return ONLY the raw Mermaid "
    "source — no Markdown, no ``` code fences, no prose, no explanation. The "
    "first line must be the diagram-type declaration (e.g. 'flowchart TD')."
)

_SVG_SYSTEM = (
    "You are an infographic designer. Given a topic, produce ONE complete, "
    "standalone SVG document that renders an attractive infographic. "
    "Requirements: root <svg> with xmlns='http://www.w3.org/2000/svg' and a "
    "viewBox of '0 0 1200 H' (choose a height H that fits the content, "
    "typically 675-1600). Use embedded <text> for all copy (do NOT rely on "
    "external fonts — use generic families like sans-serif). Use <rect>, "
    "<circle>, <line>, <path>, and <text> with inline fill/stroke. Absolutely "
    "no external references (no <image href> to URLs, no <link>, no @import), "
    "no <script>, and no foreignObject. Return ONLY the SVG document starting "
    "with '<svg' — no Markdown, no code fences, no commentary."
)


def _system_prompt_for(fmt: InfographicFormat) -> str:
    """Return the system prompt for a target format ("png" reuses "svg").

    Why: One lookup keeps generate_content readable and the prompt text testable.
    What: Maps markdown/mermaid → their prompts; svg AND png → _SVG_SYSTEM.
    Test: _system_prompt_for("png") is _SVG_SYSTEM; _system_prompt_for(
          "markdown") is _MARKDOWN_SYSTEM.
    """
    if fmt == "markdown":
        return _MARKDOWN_SYSTEM
    if fmt == "mermaid":
        return _MERMAID_SYSTEM
    return _SVG_SYSTEM  # svg and png


def generate_content(
    prompt: str,
    fmt: InfographicFormat,
    config: AppConfig,
    *,
    model: str | None = None,
) -> str:
    """Generate cleaned infographic content for `prompt` in the target `fmt`.

    Why: The single entry point pipeline.py/MCP/CLI call — it owns the
         prompt→text→clean/validate flow so callers never repeat fence-stripping
         or SVG validation.
    What: Builds the format-specific system prompt, calls
          client.chat_completion(system, prompt, config, model=model), then:
            - markdown: returns the fence-stripped text as-is.
            - mermaid: returns the fence-stripped source; raises
              ContentGenerationError if it is empty.
            - svg/png: fence-strips, then validate_svg() (XML + <svg> root +
              script stripping); returns the cleaned SVG.
          Propagates OpenRouterError from the client unchanged.
    Test: With chat_completion monkeypatched to return a fenced mermaid block,
          generate_content(..., "mermaid", ...) returns the unfenced source.
          A monkeypatched svg reply with a <script> returns script-free SVG.
          An empty mermaid reply raises ContentGenerationError.
    """
    system = _system_prompt_for(fmt)
    raw = chat_completion(system, prompt, config, model=model)
    cleaned = strip_code_fences(raw)

    if fmt == "markdown":
        if not cleaned:
            raise ContentGenerationError("model returned empty Markdown")
        return cleaned
    if fmt == "mermaid":
        if not cleaned:
            raise ContentGenerationError("model returned empty Mermaid source")
        return cleaned
    # svg / png
    return validate_svg(cleaned)
