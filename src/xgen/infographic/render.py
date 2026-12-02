"""Local rendering for infographics: Markdown → sanitised HTML, SVG → PNG.

Why: Content generation goes to the network (OpenRouter); rendering must stay
     100% local. This module owns both local renderers. render_markdown() is the
     ONE implementation of Markdown→sanitised-HTML in the codebase — the Lightbox
     README renderer imports it from here (see xgen.lightbox.app) rather than
     keeping its own copy.
What: README_ALLOWED_TAGS / README_ALLOWED_ATTRIBUTES are the nh3 allowlists.
     render_markdown(text) renders Markdown to HTML and sanitises it with nh3
     (falls back to an escaped <pre> when markdown/nh3 are absent — the `api`
     extra). rasterize_svg(svg, width, height) turns an SVG document into PNG
     bytes via resvg-py (imported LAZILY so `--help` and unit tests never load
     the native rasteriser at import time). RasterizeError wraps rasteriser
     failures (missing dep or a malformed SVG that slipped past validation).
Test: render_markdown strips onerror/javascript:/<script> (mirrors the old
     lightbox tests). rasterize_svg on a tiny inline <svg> returns bytes with a
     PNG signature (skipped/guarded when resvg-py is unavailable).
"""

from __future__ import annotations

# Allowed HTML tags/attributes for nh3.clean() when rendering Markdown.
# nh3 (Rust ammonia bindings) strips all event-handler attributes (onerror,
# onload, ontoggle, …) and javascript: URLs by default — this allowlist controls
# which structural elements survive sanitisation.
README_ALLOWED_TAGS: set[str] = {
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "br",
    "hr",
    "strong",
    "b",
    "em",
    "i",
    "ul",
    "ol",
    "li",
    "code",
    "pre",
    "blockquote",
    "a",
    "img",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
}
README_ALLOWED_ATTRIBUTES: dict[str, set[str]] = {
    "a": {"href", "title"},
    "img": {"src", "alt", "title", "width", "height"},
    "th": {"scope"},
    "td": {"colspan", "rowspan"},
}


class RasterizeError(Exception):
    """Raised when SVG → PNG rasterisation fails.

    Why: The caller (pipeline) needs a typed failure — a missing resvg-py wheel
         or a malformed SVG must surface as a clean error, not a raw ImportError
         or panic from the native library.
    What: Carries a human-readable message.
    Test: str(RasterizeError("boom")) == "boom".
    """


def render_markdown(text: str) -> str:
    """Render Markdown source to sanitised HTML.

    Why: The single Markdown→HTML implementation, shared by the infographic
         renderer and the Lightbox README renderer. Sanitisation prevents
         untrusted Markdown from injecting executable JavaScript into the browser.
    What: Imports 'markdown' and 'nh3' lazily (api extra); renders with the
         'extra' extension for tables/fenced-code/etc.; passes the result through
         nh3.clean() with README_ALLOWED_TAGS/README_ALLOWED_ATTRIBUTES. nh3
         strips all event-handler attributes and javascript: URLs by design.
         Falls back to an HTML-escaped <pre> when either package is absent.
    Test: '<img src=x onerror=alert(1)>' → onerror absent in output.
         '<a href="javascript:alert(1)">' → javascript: stripped.
         '<script>alert(1)' (unclosed) → no <script in output.
         Text when markdown/nh3 not installed → <pre> with escaped content.
    """
    try:
        import markdown as _md  # type: ignore[import-untyped, unused-ignore]  # noqa: PLC0415
        import nh3  # type: ignore[import-untyped, unused-ignore]  # noqa: PLC0415

        raw_html: str = _md.markdown(text, extensions=["extra"])
        return nh3.clean(  # type: ignore[no-any-return, unused-ignore]
            raw_html,
            tags=README_ALLOWED_TAGS,
            attributes=README_ALLOWED_ATTRIBUTES,
        )
    except ImportError:
        # markdown or nh3 package not installed — return escaped plain text.
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f"<pre>{escaped}</pre>"


def rasterize_svg(svg_text: str, width: int | None = None, height: int | None = None) -> bytes:
    """Rasterise an SVG document to PNG bytes using resvg-py (lazy import).

    Why: The "png" infographic format is an SVG rendered locally to a raster.
         resvg-py ships a self-contained macOS arm64 wheel (pure Rust resvg — no
         system cairo), so rasterisation stays fully local with no native system
         dependency. Importing it lazily keeps CLI `--help` and offline unit
         tests free of the native library at module-import time.
    What: Imports resvg_py inside the call. Passes an optional target width/height
          (resvg scales the SVG to fit). Returns PNG bytes. Raises RasterizeError
          on a missing dependency (ImportError) or any rasteriser failure.
    Test: rasterize_svg("<svg xmlns='…' width='20' height='20'><rect …/></svg>")
          returns bytes starting with the PNG signature (b"\\x89PNG"). Guarded
          in tests when resvg-py is not importable.
    """
    try:
        import resvg_py  # type: ignore[import-untyped, unused-ignore]  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - resvg-py is a hard dep here
        raise RasterizeError(
            "SVG rasterisation requires the 'resvg-py' package, which is not "
            "installed. Reinstall xgen (make install) to pull it in."
        ) from exc

    try:
        # width/height default to None (resvg then uses the SVG's own viewBox);
        # passing them explicitly is equivalent to omitting them.
        raw = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height)
    except Exception as exc:  # noqa: BLE001 — normalise any native failure
        raise RasterizeError(f"SVG rasterisation failed: {exc}") from exc

    return bytes(raw)
