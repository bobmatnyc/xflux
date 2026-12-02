"""Video-extend subsystem: continue a video with one AI-generated I2V clip.

Why: Packages the video-extension pipeline as a dedicated sub-namespace,
     mirroring the xgen.develop / xgen.infographic layout so it can grow
     without touching unrelated modules and so its heavy dependencies (Wan via
     mlx-video subprocess, OpenRouter vision via httpx) stay lazy — imported
     only inside the pipeline's seam functions, never as a side effect of
     importing this package.
What: Currently empty of re-exports — submodules (pipeline, cli) are imported
      directly (``from xgen.video_extend.pipeline import run_video_extend``)
      so ``import xgen.video_extend`` triggers no ffmpeg/mflux/httpx/model work.
Test: import xgen.video_extend — asserts no exception and no heavy import is
      triggered as a side effect (verified by CLI --help startup checks).
"""

from __future__ import annotations
