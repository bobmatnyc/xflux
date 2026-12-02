"""Image-generation provider adapters (local MLX + cloud Fireworks.ai / Together AI).

Why: A small adapter layer lets the generate seam dispatch a single
     GenerateRequest to different backends (on-device MLX, or a cloud REST
     provider) behind one uniform interface. Adding a provider is one class
     plus one registry entry — no changes to the job queue, routes, or the
     existing local dispatch chain.
What: Public surface is the ImageProvider ABC (base), the concrete adapters
      (MlxProvider, FireworksProvider, TogetherProvider), and the registry
      resolver (resolve_provider / PROVIDERS). Import the resolver lazily from
      the generate seam to keep mflux/httpx out of import-light call paths.
Test: See tests/test_providers.py and tests/test_generate_api.py.
"""

from __future__ import annotations

from xgen.providers.base import ImageProvider
from xgen.providers.registry import PROVIDERS, resolve_provider

__all__ = ["PROVIDERS", "ImageProvider", "resolve_provider"]
