"""RAW develop-and-retouch subsystem.

Why: Packages RAW decode and image-adjustment primitives as a dedicated
     sub-namespace, mirroring the xgen.generators / xgen.project layout so the
     develop pipeline can grow (crop, white balance, dehaze, sharpen, and
     eventually a CLI sub-app) without touching unrelated modules.
What: Currently empty of re-exports — submodules (raw, ops) are imported
      directly (``from xgen.develop.raw import decode_raw``) so heavy/optional
      dependencies (rawpy) stay lazy and are never imported as a side effect of
      importing this package.
Test: import xgen.develop — assert no exception and no rawpy/numpy import is
      triggered as a side effect (verified by test_smoke.py-style CLI startup
      checks).
"""

from __future__ import annotations
