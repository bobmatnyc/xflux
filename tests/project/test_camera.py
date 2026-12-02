"""Tests for xgen.project.camera — render_camera() determinism and integration.

Why: The camera module is a pure function with no MLX dependency; it must be
     exercisable offline and produce stable, deterministic output.
What: Verifies render_camera() produces the same prompt fragment + motion params
     for the same spec, that changing any field changes the output, that the
     function is importable without mflux, and that camera changes propagate
     through to the shot hash.
Test: Import camera module; call render_camera() with a CameraSpec; check types.
"""

from __future__ import annotations

import importlib

from xgen.project.schema import (
    CameraAngle,
    CameraMove,
    CameraMoveType,
    CameraSize,
    CameraSpec,
    CameraSpeed,
    MotionMethod,
)

# ---------------------------------------------------------------------------
# Import guard — camera.py must be importable without mflux
# ---------------------------------------------------------------------------


def test_camera_importable_without_mflux() -> None:
    """camera module imports without mflux/mlx being installed.

    Why: The project/ package must remain MLX-free; camera.py is a pure function.
    What: Imports xgen.project.camera fresh; asserts render_camera is present.
    Test: importlib.import_module succeeds; hasattr check for render_camera.
    """
    mod = importlib.import_module("xgen.project.camera")
    assert hasattr(mod, "render_camera")


# ---------------------------------------------------------------------------
# render_camera: basic return types
# ---------------------------------------------------------------------------


class TestRenderCameraReturnType:
    """render_camera returns (str, dict[str, Any])."""

    def test_returns_tuple_of_str_and_dict(self) -> None:
        """Return value is (str, dict) for a minimal spec.

        Why: Callers depend on (fragment, params) shape for prompt assembly.
        What: Call with a minimal CameraSpec; check types of both elements.
        Test: type(fragment) == str; type(params) == dict.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(size=CameraSize.MS)
        fragment, params = render_camera(spec)
        assert isinstance(fragment, str)
        assert isinstance(params, dict)

    def test_minimal_spec_produces_non_empty_fragment(self) -> None:
        """A spec with only size produces a non-empty prompt fragment.

        Why: Even a minimal camera spec should contribute something to the prompt.
        What: CameraSpec(size=MS) → fragment is non-empty.
        Test: assert len(fragment) > 0.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(size=CameraSize.MS)
        fragment, _ = render_camera(spec)
        assert len(fragment) > 0


# ---------------------------------------------------------------------------
# render_camera: determinism
# ---------------------------------------------------------------------------


class TestRenderCameraDeterminism:
    """Same spec always produces the same output."""

    def test_same_spec_same_output(self) -> None:
        """Calling render_camera twice with the same spec yields identical output.

        Why: Determinism is required for content-hash caching — same spec must
             produce the same prompt so hash comparison is valid.
        What: Call render_camera twice with same CameraSpec; assert equality.
        Test: fragment1 == fragment2 and params1 == params2.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(
            size=CameraSize.MCU,
            angle=CameraAngle.low,
            move=CameraMove(type=CameraMoveType.push_in, speed=CameraSpeed.slow),
        )
        fragment1, params1 = render_camera(spec, frames=16, seed=42)
        fragment2, params2 = render_camera(spec, frames=16, seed=42)
        assert fragment1 == fragment2
        assert params1 == params2

    def test_different_seed_same_fragment_different_params(self) -> None:
        """Different seeds produce the same fragment but may differ in params.

        Why: The prompt fragment describes the camera setup statically; the seed
             affects motion randomisation in motion params, not the textual cue.
        What: Call with seed=0 and seed=99; assert fragment is identical.
        Test: fragment0 == fragment99.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(size=CameraSize.WS, angle=CameraAngle.eye_level)
        fragment0, _ = render_camera(spec, seed=0)
        fragment99, _ = render_camera(spec, seed=99)
        assert fragment0 == fragment99


# ---------------------------------------------------------------------------
# render_camera: field sensitivity
# ---------------------------------------------------------------------------


class TestRenderCameraFieldSensitivity:
    """Changing any significant field changes the output."""

    def test_changing_size_changes_fragment(self) -> None:
        """Different camera sizes produce different prompt fragments.

        Why: size maps to very different shot-type cues (e.g. ECU vs WS).
        What: CameraSpec(size=MS) vs CameraSpec(size=WS) → different fragments.
        Test: assert fragment_ms != fragment_ws.
        """
        from xgen.project.camera import render_camera

        frag_ms, _ = render_camera(CameraSpec(size=CameraSize.MS))
        frag_ws, _ = render_camera(CameraSpec(size=CameraSize.WS))
        assert frag_ms != frag_ws

    def test_changing_angle_changes_fragment(self) -> None:
        """Different camera angles produce different prompt fragments.

        Why: eye_level vs dutch_angle are visually and verbally distinct.
        What: Two specs differ only in angle; assert different fragments.
        Test: fragment_eye != fragment_dutch.
        """
        from xgen.project.camera import render_camera

        frag_eye, _ = render_camera(CameraSpec(angle=CameraAngle.eye_level))
        frag_dutch, _ = render_camera(CameraSpec(angle=CameraAngle.dutch))
        assert frag_eye != frag_dutch

    def test_changing_move_changes_params(self) -> None:
        """Different move types produce different motion params.

        Why: Push-in vs static have entirely different transform endpoints.
        What: Specs differ only in move; assert params differ.
        Test: params_static != params_pushin.
        """
        from xgen.project.camera import render_camera

        _, params_static = render_camera(CameraSpec(move=CameraMove(type=CameraMoveType.static)))
        _, params_pushin = render_camera(CameraSpec(move=CameraMove(type=CameraMoveType.push_in)))
        assert params_static != params_pushin

    def test_notes_appear_in_fragment(self) -> None:
        """Notes text is included in the prompt fragment.

        Why: notes is an escape hatch for custom prompt cues that must reach
             the final prompt verbatim.
        What: CameraSpec(notes="extreme rack focus") → fragment contains the text.
        Test: "rack focus" in fragment.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(notes="extreme rack focus")
        fragment, _ = render_camera(spec)
        assert "rack focus" in fragment

    def test_lens_focal_length_in_fragment(self) -> None:
        """A numeric focal_mm value contributes to the prompt fragment.

        Why: Focal length is a cinematographic descriptor that should appear
             in the final still prompt (e.g. "85mm").
        What: CameraSpec(focal_mm=85) → fragment contains "85".
        Test: "85" in fragment.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(focal_mm=85)
        fragment, _ = render_camera(spec)
        assert "85" in fragment

    def test_wan_only_move_sets_requires_wan(self) -> None:
        """orbit and arc moves set requires_wan=True in motion params.

        Why: These moves use real camera motion that only Wan I2V can synthesise;
             the planner uses requires_wan to classify motion cost.
        What: CameraSpec(move=CameraMove(type=orbit)) → params["requires_wan"] == True.
        Test: assert params["requires_wan"] is True.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(move=CameraMove(type=CameraMoveType.orbit))
        _, params = render_camera(spec)
        assert params.get("requires_wan") is True

    def test_static_move_not_requires_wan(self) -> None:
        """Static move does not require Wan.

        Why: Ken-Burns 2.5-D tween of a still handles static shots cheaply.
        What: CameraSpec(move=CameraMove(type=static)) → requires_wan is False.
        Test: assert params.get("requires_wan", False) is False.
        """
        from xgen.project.camera import render_camera

        spec = CameraSpec(move=CameraMove(type=CameraMoveType.static))
        _, params = render_camera(spec)
        assert params.get("requires_wan", False) is False


# ---------------------------------------------------------------------------
# render_camera: empty spec
# ---------------------------------------------------------------------------


def test_empty_spec_ok() -> None:
    """render_camera handles a CameraSpec with no fields set.

    Why: Shots may declare an empty CameraSpec to produce a camera fragment
         that adds nothing but doesn't raise.
    What: CameraSpec() → render_camera returns ('', {}) or similar non-error.
    Test: No exception raised; returns (str, dict).
    """
    from xgen.project.camera import render_camera

    fragment, params = render_camera(CameraSpec())
    assert isinstance(fragment, str)
    assert isinstance(params, dict)


# ---------------------------------------------------------------------------
# Camera spec → hash propagation
# ---------------------------------------------------------------------------


class TestCameraHashPropagation:
    """Camera changes invalidate the shot hash."""

    def _make_resolved(
        self, camera: CameraSpec | None = None, motion: MotionMethod = MotionMethod.none
    ) -> object:
        """Build a minimal ResolvedShot for hashing tests."""

        from xgen.project.resolve import ResolvedShot

        return ResolvedShot(
            shot_id="s01",
            shot_index=0,
            scene_id="sc01",
            character_ids=[],
            character_variants={},
            model="zimage-turbo",
            edit_model="qwen-edit",
            width=512,
            height=512,
            seed=42,
            ref_paths=[],
            ref_strength=0.75,
            style_tokens="",
            video_backend="mflux",
            video_frames=4,
            video_fps=12,
            prompt="a test prompt",
            continuity_from=None,
            camera=camera,
            motion_method=motion,
            keyframes=None,
            preview_width=256,
            preview_height=256,
            preview_model="zimage-turbo",
            preview_steps=4,
        )

    def test_same_camera_same_hash(self) -> None:
        """Identical camera specs produce the same hash.

        Why: Hash must be stable for skip-if-fresh logic.
        What: Two resolved shots with same CameraSpec → same hash.
        Test: hash1 == hash2.
        """
        from pathlib import Path

        from xgen.project.hashing import hash_resolved_shot

        cam = CameraSpec(size=CameraSize.MCU, angle=CameraAngle.low)
        r1 = self._make_resolved(camera=cam)
        r2 = self._make_resolved(camera=cam)
        assert hash_resolved_shot(r1, Path("/tmp")) == hash_resolved_shot(r2, Path("/tmp"))  # type: ignore[arg-type]

    def test_changed_camera_size_changes_hash(self) -> None:
        """Changing camera.size changes the shot hash.

        Why: Camera size affects the still render so must invalidate the cache.
        What: CameraSpec(size=MS) vs CameraSpec(size=WS) → different hashes.
        Test: hash_ms != hash_ws.
        """
        from pathlib import Path

        from xgen.project.hashing import hash_resolved_shot

        r_ms = self._make_resolved(camera=CameraSpec(size=CameraSize.MS))
        r_ws = self._make_resolved(camera=CameraSpec(size=CameraSize.WS))
        assert hash_resolved_shot(r_ms, Path("/tmp")) != hash_resolved_shot(r_ws, Path("/tmp"))  # type: ignore[arg-type]

    def test_changed_motion_method_changes_hash(self) -> None:
        """Changing motion_method changes the shot hash.

        Why: Motion method determines how the clip is synthesised; changing it
             requires a re-render.
        What: MotionMethod.none vs MotionMethod.kenburns → different hashes.
        Test: hash_none != hash_kenburns.
        """
        from pathlib import Path

        from xgen.project.hashing import hash_resolved_shot

        r_none = self._make_resolved(motion=MotionMethod.none)
        r_kb = self._make_resolved(motion=MotionMethod.kenburns)
        assert hash_resolved_shot(r_none, Path("/tmp")) != hash_resolved_shot(r_kb, Path("/tmp"))  # type: ignore[arg-type]

    def test_camera_none_vs_set_different_hash(self) -> None:
        """Absent camera vs present camera produces different hashes.

        Why: Adding a camera spec changes the prompt and params; cache must miss.
        What: camera=None vs camera=CameraSpec(size=CU) → different hashes.
        Test: hash_none != hash_cu.
        """
        from pathlib import Path

        from xgen.project.hashing import hash_resolved_shot

        r_none = self._make_resolved(camera=None)
        r_cu = self._make_resolved(camera=CameraSpec(size=CameraSize.CU))
        assert hash_resolved_shot(r_none, Path("/tmp")) != hash_resolved_shot(r_cu, Path("/tmp"))  # type: ignore[arg-type]
