"""Personas sub-package: Claude agent definitions and skills for xflux personas.

Why: Ships persona content (agent .md files, skill files) as Python package data
     so `xflux personas install` can locate and copy them in both editable-install
     and pip-wheel contexts via Path(__file__).parent — no importlib.resources
     dance needed, no cwd-relative path assumptions.
What: Contains agents/ (3 agent .md files), skills/ (skill trees, added in PR 3),
     and cli.py (the `xflux personas` Typer sub-app with install + list).
Test: Import xgen.personas; assert Path(__file__).parent / "agents" is a directory.
     Run `xflux personas list`; assert the three persona names appear in output.
"""
