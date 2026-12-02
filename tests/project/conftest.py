"""Shared fixtures for xgen.project tests.

Why: Provides a canonical minimal manifest and project directory fixture so
     each test doesn't have to repeat boilerplate manifest construction.
What: minimal_manifest() returns a valid ProjectManifest with one character,
     one scene, and one shot. project_dir() scaffolds it to disk.
Test: All fixtures are used directly by test functions (not independently tested).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xgen.project.schema import (
    Character,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    VideoDefaults,
)


@pytest.fixture()
def minimal_manifest() -> ProjectManifest:
    """Return a valid ProjectManifest with one character, one scene, one shot.

    Why: Most tests need a valid manifest to test incremental changes.
    What: Constructs a fully in-memory manifest without any disk I/O.
    Test: Used by other tests as a starting point.
    """
    return ProjectManifest(
        version=1,
        project=ProjectConfig(
            name="test-film",
            description="A test project",
            defaults=ProjectDefaults(
                model="zimage-turbo",
                edit_model="qwen-edit",
                width=512,
                height=512,
                seed_base=1000,
                seed_step=100,
                video=VideoDefaults(backend="mflux", frames=4, fps=8),
            ),
        ),
        characters=[
            Character(
                id="ada",
                name="Ada",
                description="A girl with a red coat",
                refs=[Path("refs/ada.png")],
                ref_strength=0.75,
            )
        ],
        scenes=[
            Scene(
                id="town",
                setting="snowy town square",
                lighting="warm dusk light",
                composition="wide establishing",
                style="cinematic",
            )
        ],
        storyboard=[
            Shot(
                id="s01",
                scene="town",
                characters=["ada"],
                action="Ada walks forward",
                camera="slow dolly-in",
                frames=4,
            )
        ],
    )


@pytest.fixture()
def project_dir(tmp_path: Path, minimal_manifest: ProjectManifest) -> Path:
    """Scaffold a minimal project to disk in a temp directory.

    Why: Tests that exercise loader, CLI, or hashing need a real directory.
    What: Writes xgen-project.yaml and creates refs/ (with a stub ref file).
    Test: Returns the project root Path; use project_dir / "xgen-project.yaml"
         to get the manifest path.
    """
    from xgen.project.loader import save_manifest

    manifest_path = tmp_path / "xgen-project.yaml"
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()

    # Create a stub ref file so file-existence checks pass.
    (refs_dir / "ada.png").write_bytes(b"stub-png")

    save_manifest(minimal_manifest, manifest_path)
    return tmp_path
