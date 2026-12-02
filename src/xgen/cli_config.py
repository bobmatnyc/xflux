"""Invocation-time AppConfig resolution for the Typer CLIs.

Why: Typer bakes each command's parameter defaults at module-IMPORT time
     (``Annotated[...] = _config.<field>``), so ``XGEN_*`` env vars set AFTER
     the CLI module is imported never affected the CLI defaults — the classic
     module-global-config DI gap. Resolving a FRESH ``AppConfig`` inside the
     command body (reading the current environment) and substituting it wherever
     the user did not pass the flag makes post-import env overrides apply, while
     the ``--help``-displayed defaults still come from the import-time module
     ``_config`` (so help text and offline ``--help`` speed are unchanged).
What: ``resolve_config()`` returns a fresh ``AppConfig()`` (re-reads env/.env at
     call time). ``use_config_default(ctx, name, value, config_value)`` returns
     ``config_value`` when the user did NOT pass ``--name`` (Click's
     ``ParameterSource`` is ``DEFAULT``, i.e. the baked default was used),
     otherwise the user-supplied ``value``. This mirrors the explicit-flag
     detection cli.image() already performs via ``ctx.get_parameter_source``.
Test: See tests/test_cli_config_lazy.py — with no env, resolved defaults equal
     the baked defaults (LOCK); with an ``XGEN_*`` var set after import,
     ``resolve_config()`` reflects it and ``use_config_default`` substitutes it
     only when the flag was omitted.
"""

from __future__ import annotations

import click
import typer

from xgen.config import AppConfig


def resolve_config() -> AppConfig:
    """Return a fresh AppConfig read from the current environment.

    Why: Instantiating AppConfig at command-invocation time (not module import)
         is what lets ``XGEN_*`` env vars set after import affect CLI defaults.
    What: Constructs a new ``AppConfig()`` — pydantic-settings re-reads the
         environment and .env/.env.local on every instantiation. No MLX/mflux
         side effects (see xgen.config), so this stays offline-safe.
    Test: Set ``XGEN_DEFAULT_MODEL=schnell`` after import; assert
         ``resolve_config().default_model == "schnell"``.
    """
    return AppConfig()


def use_config_default[T](ctx: typer.Context, name: str, value: T, config_value: T) -> T:
    """Return the freshly-resolved config value when the flag was not passed.

    Why: A command's baked parameter default is captured at import time and no
         longer reflects env vars set afterwards. When the user did not pass the
         flag, the effective default should come from the invocation-time config
         instead of that stale baked value; when the user DID pass it, their
         value always wins.
    What: Returns ``config_value`` when ``ctx.get_parameter_source(name)`` is
         ``ParameterSource.DEFAULT`` (Typer used the baked default), otherwise
         the user-supplied ``value``. With the environment unchanged from import,
         ``config_value`` equals the baked default, so behavior is identical.
    Test: With source == DEFAULT and config_value != value, returns config_value.
         With source == COMMANDLINE, returns value unchanged.
    """
    if ctx.get_parameter_source(name) == click.core.ParameterSource.DEFAULT:
        return config_value
    return value
