"""`xflux tag` must start and run without psutil.

Why: The tag path only talks HTTP to a Lemonade server. It used to import
     psutil through xgen.config -> xgen.memory_guard and through
     xgen.cli -> xgen.generators.video, so a minimal Linux venv without psutil
     could not run it.
What: In a fresh interpreter, blocks ``import psutil`` (sys.modules entry set
      to None), replaces httpx.Client with a fake that replays the recorded
      Lemonade response, runs ``xgen tag`` through xgen.cli, and checks the JSON
      line plus that neither psutil nor xgen.memory_guard was imported.
Test: test_tag_runs_without_psutil.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "lemonade_chat_completion.json"

_SCRIPT = r"""
import json
import sys

sys.modules["psutil"] = None  # any `import psutil` now raises ImportError

import httpx
from PIL import Image
from typer.testing import CliRunner

body = json.loads(open(sys.argv[1], encoding="utf-8").read())


class FakeResponse:
    status_code = 200
    text = json.dumps(body)

    def json(self):
        return body


class FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, headers=None, json=None):
        return FakeResponse()


httpx.Client = FakeClient

from xgen.cli import app

image = sys.argv[2]
Image.new("RGB", (64, 48), (200, 20, 20)).save(image)
result = CliRunner().invoke(
    app, ["tag", image, "--base-url", "http://localhost:9000/api/v1", "--model", "m"]
)
print(json.dumps({
    "exit_code": result.exit_code,
    "output": result.output,
    "exception": repr(result.exception) if result.exception else None,
    "psutil_loaded": sys.modules.get("psutil") is not None,
    "memory_guard_loaded": "xgen.memory_guard" in sys.modules,
}))
"""


def test_tag_runs_without_psutil(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(FIXTURE), str(tmp_path / "a.png")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "XGEN_HOME": str(tmp_path / "home")},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["exit_code"] == 0, report
    row = json.loads(report["output"].strip().splitlines()[-1])
    assert row["error"] is None
    assert row["tags"]
    assert report["psutil_loaded"] is False
    assert report["memory_guard_loaded"] is False
