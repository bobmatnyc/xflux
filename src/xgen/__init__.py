"""xgen — local image & video generation on Apple Silicon via MFLUX/MLX.

Quickstart
----------
    import xgen

    # Text-to-image (default model: "dev")
    result = xgen.generate_image("a red fox in snow at golden hour")
    print(result.path)

    # With explicit model and seed
    result = xgen.generate_image("a red fox", model="zimage-turbo", seed=42)

    # Redux style conditioning (requires dev model)
    result = xgen.generate_image(
        "a fox in the style of the reference",
        model="dev",
        style_ref=["my_style_ref.png"],
        redux_strength=0.8,
    )

    # Memory-constrained generation
    from xgen.config import AppConfig
    cfg = AppConfig(max_rss_gb=40, low_ram=True)
    result = xgen.generate_image("a fox", config=cfg)

    # Video (mflux keyframe backend)
    video = xgen.generate_video("a fox running through snow")
    print(video.path)

    # Project pipeline render (dry-run)
    results = xgen.render_project("xgen-project.yaml", dry_run=True)
    for r in results:
        print(r.shot_id, r.status)

See docs/python-api.md for full reference.
"""

__version__ = "0.2.0"

from xgen._api import (
    InvalidRequestError,
    RenderProjectError,
    VideoError,
    XgenError,
    generate_image,
    generate_video,
    render_project,
)
from xgen.config import AppConfig
from xgen.models import ImageResult, VideoResult

__all__ = [
    # Version
    "__version__",
    # High-level API functions
    "generate_image",
    "generate_video",
    "render_project",
    # Public exception types
    "XgenError",
    "InvalidRequestError",
    "VideoError",
    "RenderProjectError",
    # Key result and config types
    "AppConfig",
    "ImageResult",
    "VideoResult",
]
