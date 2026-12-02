"""Every xgen.providers.* module must import cleanly in a FRESH interpreter.

Why: The provider layer sits BELOW the API layer, but `xgen.providers.base` used
     to import `xgen.api.schemas` for one type. Importing any `xgen.api.*` module
     runs `xgen/api/__init__.py`, which eagerly builds the FastAPI app, whose
     routers import `xgen.providers.registry` — so a cold `import
     xgen.providers.fireworks` closed a cycle and died with "cannot import name
     'ImageProvider' from partially initialized module 'xgen.providers.base'".
     Every one of the 11 modules under `src/xgen/providers/` was unimportable on
     its own, yet the whole suite passed: once ANY test imports the API first,
     `sys.modules` is already populated and the cycle never forms. An in-process
     import assertion is therefore worthless here — only a fresh interpreter
     reproduces the real entry order (a CLI/MCP/worker process reaching the
     provider layer first).
What: Discovers every module under `src/xgen/providers/` from the filesystem (so
     a newly added provider is covered without editing this file) and runs
     `python -c "import <module>"` in a subprocess per module, asserting exit 0.
Test: This module IS the test — `test_provider_module_cold_imports`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
_PROVIDERS = _SRC / "xgen" / "providers"


def _provider_modules() -> list[str]:
    """Return the dotted name of every module under src/xgen/providers/.

    Why: Enumerating from disk means a provider added later is cold-import
         tested automatically, rather than silently uncovered.
    What: Walks `*.py` under the providers package (skipping `__pycache__`),
         mapping `__init__.py` to the package name itself.
    Test: Covered by test_provider_module_list_is_not_empty.
    """
    names: list[str] = []
    for path in sorted(_PROVIDERS.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = list(path.relative_to(_SRC).parts)
        if parts[-1] == "__init__.py":
            parts = parts[:-1]
        else:
            parts[-1] = parts[-1].removesuffix(".py")
        names.append(".".join(parts))
    return names


def test_provider_module_list_is_not_empty() -> None:
    """Guard the discovery helper — an empty list would make the sweep vacuous."""
    mods = _provider_modules()
    assert "xgen.providers" in mods
    assert "xgen.providers.base" in mods
    assert len(mods) >= 5


@pytest.mark.parametrize("module", _provider_modules())
def test_provider_module_cold_imports(module: str) -> None:
    """`import <module>` must succeed in a fresh interpreter with nothing preloaded.

    Why: See the module docstring — an in-process import proves nothing once a
         sibling test has already populated sys.modules.
    What: Spawns `sys.executable -c "import <module>"` and asserts exit 0,
         surfacing the child's stderr verbatim on failure.
    Test: Fails with the partially-initialized-module ImportError if any provider
         module regains a runtime import edge into `xgen.api`.
    """
    proc = subprocess.run(  # noqa: S603 — fixed argv, no shell, no user input
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"cold `import {module}` failed (exit {proc.returncode}):\n{proc.stderr}"
    )
