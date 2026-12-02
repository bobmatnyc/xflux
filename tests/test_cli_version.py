"""``xgen --version`` prints the installed package version and exits 0 (#5)."""

from __future__ import annotations

from importlib.metadata import version

from typer.testing import CliRunner

from xgen.cli import app


def test_version_flag_prints_package_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == version("xgen")
