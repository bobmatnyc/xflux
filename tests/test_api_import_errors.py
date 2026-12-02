"""`import xgen.api` must not disguise an INTERNAL failure as a missing dependency.

Why: xgen/api/__init__.py wrapped its import in a blanket `except ImportError`
     and re-raised "xgen REST API dependencies are not installed. Install them
     with: uv sync --extra api". That message is false whenever the real failure
     is internal, and it cost real time once already: it disguised the
     xgen.providers -> xgen.api circular import fixed in 29183c9 as a
     missing-dependency problem. The reader reinstalls a package that was already
     installed and learns nothing.
What: Re-imports xgen.api with a meta-path finder that makes `xgen.api.app` fail
     in a controlled way, and asserts which message comes back out.
Test: See individual test docstrings.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from typing import Any

import pytest


class _RaisingFinder(MetaPathFinder):
    """A meta-path finder that raises a chosen ImportError for one module name."""

    def __init__(self, target: str, exc: ImportError) -> None:
        self._target = target
        self._exc = exc

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> ModuleSpec | None:
        """Raise the configured error for the target module; defer for everything else."""
        if fullname == self._target:
            raise self._exc
        return None


@contextmanager
def _xgen_api_import_failing_with(exc: ImportError) -> Iterator[None]:
    """Re-import xgen.api with xgen.api.app failing as `exc`, then restore sys.modules.

    Why: The behaviour under test lives in a module-level try/except, so it can
         only be exercised by actually importing the module. Every xgen.api*
         entry is snapshotted and restored so no later test sees a duplicated
         module object (dependency callables are compared by identity).
    What: Removes xgen.api* from sys.modules, installs a _RaisingFinder for
         xgen.api.app, yields, then removes whatever the import left behind and
         puts the originals back.
    """
    saved = {k: v for k, v in sys.modules.items() if k == "xgen.api" or k.startswith("xgen.api.")}
    for key in saved:
        del sys.modules[key]
    finder = _RaisingFinder("xgen.api.app", exc)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for key in [k for k in sys.modules if k == "xgen.api" or k.startswith("xgen.api.")]:
            del sys.modules[key]
        sys.modules.update(saved)


def test_internal_import_error_keeps_its_real_message() -> None:
    """An ImportError raised INSIDE xgen must propagate unchanged, not become install advice.

    Why: This is the regression. A circular import between xgen.providers and
         xgen.api raises `cannot import name ... from partially initialized
         module 'xgen.api.schemas'`; the blanket handler replaced that with "uv
         sync --extra api", which names the wrong cause and hides the only clue
         (the module and the words "circular import").
    What: Makes xgen.api.app fail with the exact shape CPython produces for a
         circular `from x import y` — an ImportError whose `name` is the MODULE
         (verified: `name` is the module, not the attribute).
    Test: Assert the surfaced message still names the circular import and does
         NOT carry the install advice. Against HEAD it carries the advice and
         nothing else.
    """
    internal = ImportError(
        "cannot import name 'GenerateRequest' from partially initialized module "
        "'xgen.api.schemas' (most likely due to a circular import)",
        name="xgen.api.schemas",
    )
    with _xgen_api_import_failing_with(internal), pytest.raises(ImportError) as excinfo:
        importlib.import_module("xgen.api")

    message = str(excinfo.value)
    assert "circular import" in message, message
    assert "xgen.api.schemas" in message, message
    assert "uv sync" not in message, message


def test_internal_import_error_preserves_the_original_traceback() -> None:
    """The propagated error must be the ORIGINAL exception object, traceback intact.

    Why: Re-raising a NEW ImportError (even chained via `from`) puts the
         framework's frame on top and pushes the real one into a "direct cause"
         section. Keeping the original object is what makes the first line of the
         traceback point at the module that actually failed.
    What: Asserts the raised object is the very exception the import raised, and
         that it carries no __cause__ of its own.
    Test: Identity check. Against HEAD the raised object is a different
         ImportError whose __cause__ is this one.
    """
    internal = ImportError("boom inside xgen", name="xgen.api.routers.generate")
    with _xgen_api_import_failing_with(internal), pytest.raises(ImportError) as excinfo:
        importlib.import_module("xgen.api")

    assert excinfo.value is internal
    assert excinfo.value.__cause__ is None


def test_import_error_without_a_module_name_propagates() -> None:
    """An ImportError naming no module is treated as internal, not as a missing dep.

    Why: A hand-raised `raise ImportError("...")` inside our own code carries no
         `name`. There is nothing to substantiate an "install it" claim with, so
         the honest answer is the original error — the install advice must never
         be the fallback for "we could not tell".
    What: Makes xgen.api.app fail with a nameless ImportError.
    Test: Assert the original message survives. Against HEAD it is replaced.
    """
    nameless = ImportError("mflux weights directory is not readable")
    with _xgen_api_import_failing_with(nameless), pytest.raises(ImportError) as excinfo:
        importlib.import_module("xgen.api")

    assert "mflux weights directory" in str(excinfo.value)
    assert "uv sync" not in str(excinfo.value)


def test_absent_third_party_dependency_still_gets_the_install_message() -> None:
    """CONTROL (not a regression guard) — passes against HEAD too.

    Why: This is the half that must NOT move. Narrowing the handler is only
         correct if the friendly install advice still appears for the case it was
         written for — someone who ran `uv sync` without `--extra api`. It cannot
         evidence the fix (HEAD answers this way for everything), so it is
         labelled a control: it is what fails if the narrowing goes too far and
         the helpful message disappears entirely.
    What: Makes xgen.api.app fail with a ModuleNotFoundError naming a top-level
         module that genuinely is not installed in this environment.
    Test: Assert the install advice is surfaced and the real error is kept as the
         chained cause.
    """
    absent = "fastapi_definitely_not_installed_xyz"
    assert importlib.util.find_spec(absent) is None
    missing = ModuleNotFoundError(f"No module named '{absent}'", name=absent)
    with _xgen_api_import_failing_with(missing), pytest.raises(ImportError) as excinfo:
        importlib.import_module("xgen.api")

    assert "uv sync --extra api" in str(excinfo.value)
    assert excinfo.value.__cause__ is missing


def test_installed_third_party_failing_internally_propagates() -> None:
    """A dependency that IS installed but fails to import is not "not installed".

    Why: `from fastapi import SomethingRemoved` on a version-skewed install
         raises ImportError naming fastapi — which IS installed. Answering
         "install it with uv sync" there is the same class of false diagnosis as
         the internal case, just one package over.
    What: Makes xgen.api.app fail with an ImportError naming fastapi, which is
         installed in this environment.
    Test: Assert the real message survives. Against HEAD it is replaced by the
         install advice.
    """
    assert importlib.util.find_spec("fastapi") is not None
    skew = ImportError("cannot import name 'Removed' from 'fastapi'", name="fastapi")
    with _xgen_api_import_failing_with(skew), pytest.raises(ImportError) as excinfo:
        importlib.import_module("xgen.api")

    assert "cannot import name 'Removed'" in str(excinfo.value)
    assert "uv sync" not in str(excinfo.value)
