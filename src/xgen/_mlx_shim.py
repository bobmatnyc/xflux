"""Compatibility shim for MLX memory-management functions.

Why: MLX memory APIs exist in mlx.core on the installed version but may move or
     be absent on older builds or non-Metal platforms. This shim resolves each
     function lazily and substitutes a no-op when the symbol is missing so all
     callers can invoke the API unconditionally.
What: _resolve(name) looks up the function in mlx.core at call time, returning
      _noop if import fails or the attribute is absent. MlxShim exposes each
      function as a property so mocking in tests is straightforward.
Test: Patch sys.modules to remove "mlx.core"; call shim.set_memory_limit(1024);
      assert no exception is raised and the call returns None.
      With a real mlx.core mock, assert shim.set_memory_limit is the real function.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _noop(*args: Any, **kwargs: Any) -> Any:
    """Placeholder for absent MLX functions — accepts anything, returns None.

    Why: Lets callers invoke memory-management functions unconditionally; missing
         symbols silently do nothing instead of raising AttributeError.
    What: Accepts any positional/keyword arguments and returns None.
    Test: Call _noop(42, foo="bar"); assert return value is None.
    """
    return None


def _resolve(name: str) -> Callable[..., Any]:
    """Return the named function from mlx.core, or _noop if absent/unavailable.

    Why: Single resolution point keeps ImportError and AttributeError handling
         in one place — callers never need try/except for MLX availability.
    What: Imports mlx.core, calls getattr(mx, name, _noop). Falls back to _noop
          on ImportError (MLX not installed) or AttributeError (old version).
    Test: Remove "mlx.core" from sys.modules; call _resolve("set_memory_limit");
          assert result is _noop. With mlx present, assert result is callable.
    """
    try:
        import mlx.core as mx  # noqa: PLC0415

        fn: Callable[..., Any] = getattr(mx, name, _noop)
        return fn
    except ImportError:
        return _noop


class MlxShim:
    """Lazy-resolved shim exposing MLX memory functions as properties.

    Why: Property-based resolution means each call goes through _resolve(),
         which enables tests to patch sys.modules["mlx.core"] at any point
         without needing to reconstruct the shim object.
    What: Each property calls _resolve(name) and returns the result; callers
          treat the shim like a namespace of ready-to-call functions.
    Test: Construct MlxShim(); remove mlx.core from sys.modules; assert
          shim.set_memory_limit(0) raises no exception.
    """

    @property
    def set_memory_limit(self) -> Callable[..., Any]:
        """Why: Hard cap on total process memory; enforced before each MLX alloc."""
        return _resolve("set_memory_limit")

    @property
    def set_cache_limit(self) -> Callable[..., Any]:
        """Why: Controls how aggressively MLX holds on to freed buffers."""
        return _resolve("set_cache_limit")

    @property
    def set_wired_limit(self) -> Callable[..., Any]:
        """Why: Limits wired (pinned) GPU memory, reducing memory pressure."""
        return _resolve("set_wired_limit")

    @property
    def clear_cache(self) -> Callable[..., Any]:
        """Why: Evicts all cached MLX buffers, freeing GPU memory immediately."""
        return _resolve("clear_cache")

    @property
    def get_active_memory(self) -> Callable[..., Any]:
        """Why: Reports bytes actively used by live MLX arrays (profiling)."""
        return _resolve("get_active_memory")

    @property
    def get_peak_memory(self) -> Callable[..., Any]:
        """Why: Reports the high-water mark of active memory since last reset."""
        return _resolve("get_peak_memory")

    @property
    def get_cache_memory(self) -> Callable[..., Any]:
        """Why: Reports bytes held in the MLX buffer cache (not active arrays)."""
        return _resolve("get_cache_memory")

    @property
    def reset_peak_memory(self) -> Callable[..., Any]:
        """Why: Resets the peak-memory counter for per-generation measurement."""
        return _resolve("reset_peak_memory")


#: Module-level singleton shared by all importers.
shim: MlxShim = MlxShim()
