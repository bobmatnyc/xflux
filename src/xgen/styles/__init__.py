"""Style template package: reusable image-to-image stylization bundles.

Why: Groups schema, loader, and the apply() bridge for the "Apply Style"
     feature under one namespace, mirroring xgen.presets.
What: Empty on purpose — see schema.py, loader.py, apply.py, cli.py.
Test: `import xgen.styles` succeeds without any MLX/mflux import.
"""

from __future__ import annotations
