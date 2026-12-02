"""Native macOS desktop app for xgen (xflux app / xgen app).

Why: Packages the pywebview launcher as a dedicated sub-namespace, mirroring
     the xgen.api / xgen.develop layout, so the optional `desktop` extra
     (pywebview + fastapi/uvicorn) stays isolated from the core package.
What: Currently empty of re-exports — xgen.desktop.launcher is imported
      directly (``from xgen.desktop.launcher import main``) so pywebview and
      uvicorn stay lazy and are never imported as a side effect of importing
      this package (mirrors xgen.develop's lazy-submodule convention).
Test: import xgen.desktop — assert no exception and no webview/uvicorn import
      is triggered as a side effect.
"""

from __future__ import annotations
