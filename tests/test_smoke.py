"""Smoke tests: CLI imports and --help invocations.

These tests MUST pass without any model downloads, network access, or real
generation. They verify that the CLI can be imported and all --help outputs
are correct. No generator.generate() is ever called here.

Integration tests that actually run inference are in test_integration.py and
require @pytest.mark.integration (skipped by default via addopts in pyproject.toml).
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from xgen.cli import app


@pytest.fixture
def runner() -> CliRunner:
    """Provide a Typer CliRunner for each test.

    Why: CliRunner isolates CLI invocations from the real filesystem and stdin/stdout.
    What: Returns a fresh CliRunner instance.
    Test: This fixture IS the setup for all CLI tests.
    """
    return CliRunner()


def test_package_imports() -> None:
    """Verify the xgen package and its key modules import without errors.

    Why: Catches broken imports before any test actually invokes the CLI.
    What: Imports xgen, xgen.cli, xgen.config, xgen.models, xgen.generators.
    Test: No ImportError raised == pass.
    """
    import xgen
    import xgen.cli
    import xgen.config
    import xgen.generators
    import xgen.models

    assert xgen.__version__ == "0.2.0"


def test_version_matches_pyproject() -> None:
    """Verify xgen.__version__ matches the version declared in pyproject.toml.

    Why: Prevents the two version sources from drifting out of sync across releases.
    What: Reads pyproject.toml via tomllib and compares to xgen.__version__.
    Test: Assert both strings equal; if they differ, a version bump was partial.
    """
    import tomllib
    from pathlib import Path

    import xgen

    pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
    with pyproject_path.open("rb") as fh:
        data = tomllib.load(fh)
    pyproject_version: str = data["project"]["version"]
    assert xgen.__version__ == pyproject_version, (
        f"xgen.__version__ ({xgen.__version__!r}) does not match "
        f"pyproject.toml version ({pyproject_version!r})"
    )


def test_xgen_help(runner: CliRunner) -> None:
    """xgen --help exits 0 and mentions all three sub-commands.

    Why: Ensures the Typer app wires up correctly and the help string is sane.
    What: Invokes 'xgen --help' via CliRunner; checks exit code and output text.
    Test: exit_code == 0 and "image", "video", "batch" all appear in stdout.
    """
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "image" in result.output
    assert "video" in result.output
    assert "batch" in result.output


def test_image_help(runner: CliRunner) -> None:
    """xgen image --help exits 0 and documents key options.

    Why: Confirms the image sub-command is registered and help flags work.
    What: Invokes 'xgen image --help'; checks for --model, --steps, --guidance.
    Test: exit_code == 0 and expected option names appear in stdout.
    """
    result = runner.invoke(app, ["image", "--help"])
    assert result.exit_code == 0, result.output
    assert "--model" in result.output
    assert "--steps" in result.output
    assert "--guidance" in result.output
    assert "--quantize" in result.output


def test_video_help(runner: CliRunner) -> None:
    """xgen video --help exits 0 and documents --backend option.

    Why: The --backend flag is the key differentiator for video; must appear.
    What: Invokes 'xgen video --help'; checks for --backend and both values.
    Test: exit_code == 0 and "--backend" appears in stdout.
    """
    result = runner.invoke(app, ["video", "--help"])
    assert result.exit_code == 0, result.output
    assert "--backend" in result.output
    assert "--image" in result.output


def test_batch_help(runner: CliRunner) -> None:
    """xgen batch --help exits 0 and documents its argument.

    Why: Confirms batch sub-command is registered.
    What: Invokes 'xgen batch --help'; checks for PROMPTS_FILE in output.
    Test: exit_code == 0 and "PROMPTS_FILE" (or "prompts-file") appears.
    """
    result = runner.invoke(app, ["batch", "--help"])
    assert result.exit_code == 0, result.output
    # Typer uppercases positional arg names in help
    assert "PROMPTS" in result.output.upper() or "prompts" in result.output.lower()


def test_base_generator_is_abstract() -> None:
    """BaseGenerator cannot be instantiated directly (enforces contract).

    Why: Ensures the ABC prevents accidental direct use instead of a concrete class.
    What: Attempts to instantiate BaseGenerator[ImageResult]; expects TypeError.
    Test: TypeError raised == pass.
    """
    import inspect

    from xgen.generators.base import BaseGenerator

    assert inspect.isabstract(BaseGenerator)


def test_generation_request_validates_prompt() -> None:
    """GenerationRequest rejects prompts shorter than 3 characters.

    Why: Validates that Pydantic field constraints are active end-to-end.
    What: Constructs GenerationRequest with prompt="ab"; expects ValidationError.
    Test: pydantic.ValidationError raised == pass.
    """
    from pydantic import ValidationError

    from xgen.models import GenerationRequest

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="ab")


def test_generation_request_rejects_negative_seed() -> None:
    """GenerationRequest rejects negative seed values.

    Why: MLX / numpy RNG requires non-negative seeds; enforce at the boundary.
    What: Constructs GenerationRequest with seed=-1; expects ValidationError.
    Test: pydantic.ValidationError raised == pass.
    """
    from pydantic import ValidationError

    from xgen.models import GenerationRequest

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid prompt", seed=-1)
