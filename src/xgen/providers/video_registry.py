"""Cloud-video provider registry — maps a provider name to its VideoProvider class.

Why: The cloud-video pipeline resolves which backend runs from a single dict.
     Adding a provider is exactly one class plus one entry here — nothing else in
     the job queue, routes, or pipeline changes. Mirrors providers/registry.py
     for the image providers.
What: VIDEO_PROVIDERS maps the provider key ("together"/"atlascloud") to the
     concrete VideoProvider subclass. resolve_video_provider(name) instantiates
     and returns the matching provider, raising a clear ValueError listing the
     known names for an unknown key. Providers are cheap to construct (no state
     at construction), so a fresh instance per call is fine.
Test: resolve_video_provider("atlascloud") is an AtlasCloudVideoProvider;
     resolve_video_provider("together") is a TogetherVideoProvider;
     resolve_video_provider("bogus") raises ValueError listing the valid names.
     VIDEO_PROVIDERS keys == {"together", "atlascloud"}.
"""

from __future__ import annotations

from xgen.providers.atlascloud_video import AtlasCloudVideoProvider
from xgen.providers.together_video import TogetherVideoProvider
from xgen.providers.video_base import VideoProvider

#: The complete cloud-video provider catalogue. One entry per backend.
VIDEO_PROVIDERS: dict[str, type[VideoProvider]] = {
    "together": TogetherVideoProvider,
    "atlascloud": AtlasCloudVideoProvider,
}


def resolve_video_provider(name: str) -> VideoProvider:
    """Return a fresh VideoProvider instance for `name`.

    Why: One resolution point keeps the pipeline free of any provider-specific
         branching — it hands over a name and gets back something whose submit/
         poll/download it can call.
    What: Looks `name` up in VIDEO_PROVIDERS and instantiates it. Raises
         ValueError (not KeyError) with the valid names for an unknown key so the
         caller can surface an actionable message.
    Test: See module docstring.
    """
    provider_cls = VIDEO_PROVIDERS.get(name)
    if provider_cls is None:
        valid = ", ".join(sorted(VIDEO_PROVIDERS))
        raise ValueError(f"Unknown video provider {name!r}. Valid providers: {valid}.")
    return provider_cls()
