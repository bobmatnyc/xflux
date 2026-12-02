"""Lightbox web service package — exports create_lightbox_app().

Why: Wraps the FastAPI lightbox application factory so external callers can
     import create_lightbox_app() without knowing the internal module layout.
What: Re-exports create_lightbox_app() from app.py; raises ImportError with a
     friendly "uv sync --extra api" message when fastapi is not installed.
Test: import xgen.lightbox without fastapi raises ImportError with 'uv sync' in msg.
     With fastapi installed, create_lightbox_app(root) returns a FastAPI instance.
"""

from __future__ import annotations

try:
    from xgen.lightbox.app import create_lightbox_app as create_lightbox_app  # noqa: PLC0414
except ImportError as _exc:
    _msg = (
        "xgen Lightbox dependencies are not installed.\n"
        "Install them with:  uv sync --extra api\n"
        "or:                 pip install 'xgen[api]'"
    )
    raise ImportError(_msg) from _exc

__all__ = ["create_lightbox_app"]
