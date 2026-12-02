"""REST API package for xgen — exports create_app().

Why: Wraps the FastAPI application factory so external callers can import
     create_app() without knowing the internal module layout.
What: Re-exports create_app() from app.py; replaces the ImportError with a
     friendly "uv sync --extra api" message ONLY when a third-party dependency
     is genuinely absent, and re-raises everything else untouched.
Test: tests/test_api_import_errors.py — an internal (xgen.*) ImportError keeps
     its real message and traceback; an absent third-party module still gets the
     install advice.
"""

from __future__ import annotations

import importlib.util

_MISSING_DEPENDENCY_MSG = (
    "xgen REST API dependencies are not installed.\n"
    "Install them with:  uv sync --extra api\n"
    "or:                 pip install 'xgen[api]'"
)


def _absent_third_party(exc: ImportError) -> bool:
    """Report whether `exc` really is "a third-party dependency is not installed".

    Why: This module used to answer EVERY ImportError with the install advice,
         which made that advice false whenever the failure was internal. It
         disguised the xgen.providers -> xgen.api circular import fixed in
         29183c9 as a missing-dependency problem and sent the reader off to
         reinstall a package that was already there. The install message is only
         honest when the named module is genuinely not installed, so that is
         exactly what this checks — and nothing weaker: it never matches on the
         message text, which is what made the original mistake so durable.
    What: Reads exc.name, which CPython sets to the MODULE that could not be
         imported — including for a nested/chained failure several frames down,
         and including a `from x import y` circular failure, where name is the
         module `x` (not the attribute `y`). Returns True only when that module's
         ROOT package is not `xgen` AND importlib cannot find that root package
         in the environment. Everything else is False:

         - name is None (a hand-raised ImportError) — nothing to blame,
         - the root is `xgen` — an internal module failed (circular import,
           a typo'd submodule, a raise inside our own code),
         - the root IS installed — the package is present and something inside
           it (or inside us) failed; "not installed" would be a lie.
    Test: tests/test_api_import_errors.py covers all four branches.
    """
    name = exc.name
    if not name:
        return False
    root = name.split(".")[0]
    if root == "xgen":
        return False
    try:
        return importlib.util.find_spec(root) is None
    except (ImportError, ValueError):
        # find_spec itself failing means we cannot substantiate the claim.
        return False


try:
    from xgen.api.app import create_app as create_app  # noqa: PLC0414
except ImportError as _exc:
    if not _absent_third_party(_exc):
        raise
    raise ImportError(_MISSING_DEPENDENCY_MSG) from _exc

__all__ = ["create_app"]
