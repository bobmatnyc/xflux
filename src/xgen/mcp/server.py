"""MCP server factory exposing xgen's full generation surface as MCP tools.

Why: Exposes every xgen generation API — image (t2i + img2img/edit), cloud
     video (t2v + extend), style application, RAW photo develop, and
     infographics — as MCP tools so AI clients (Claude Desktop, Cursor, etc.)
     can call them natively without the REST server or the CLI. A single
     create_mcp_server() factory mirrors create_app() in the REST layer.
What: create_mcp_server() lazily imports FastMCP from the mcp SDK and registers
     the tool surface. Every tool calls the SAME service/pipeline function the
     REST router uses (never a private api/jobs `_*_seam` adapter, never a
     re-implementation): image -> resolve_provider().generate (the local MLX
     provider forwards into xgen._api.generate_image); cloud video ->
     run_cloud_video; video extend -> run_video_extend; style ->
     apply_style/find_style_template + list_style_templates; develop ->
     run_develop; model catalogues -> MODEL_REGISTRY + PROVIDERS[*].CATALOGUE
     and VIDEO_PROVIDERS[*].CATALOGUE (the same sources GET /v1/models and
     GET /v1/video/models read). Each job-style tool runs the synchronous
     pipeline in a worker thread (anyio.to_thread.run_sync) so it blocks until
     the pipeline returns, then yields a dict with an absolute file `path` plus
     metadata (NOT base64, NOT an MCP resource — the tools run locally). Every
     mcp SDK import is deferred to the body of create_mcp_server() so merely
     importing this module never fails when the `mcp` extra is absent, and every
     pipeline/provider import is deferred to the tool bodies so importing this
     module stays cheap and offline-safe.
Test: create_mcp_server(AppConfig(_env_file=None)) returns a FastMCP instance
     named "xgen" that registers all ten tools plus the render_infographic
     alias. Each tool's argument -> pipeline-call wiring is unit-tested by
     monkeypatching the underlying pipeline/provider function (no live
     generation). See tests/test_mcp.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from xgen.config import AppConfig
from xgen.controls import GenerationControls
from xgen.develop.pipeline import AiEnhanceMode, DevelopFormat
from xgen.models import ImageResult

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


def _shape_image_result(result: ImageResult) -> dict[str, object]:
    """Shape an ImageResult into the JSON-serialisable dict MCP tools return.

    Why: generate_image, edit_image, and apply_style all return the same image
         payload; centralising the shape keeps the three tools consistent and
         guarantees the absolute file path is a plain string (MCP JSON transport
         cannot serialise a Path).
    What: Returns path (str)/model/seed/prompt/steps/guidance/width/height —
         the same keys the original generate_image tool returned.
    Test: See tests/test_mcp.py — asserts these keys on the returned dict.
    """
    return {
        "path": str(result.path),
        "model": result.model,
        "seed": result.seed,
        "prompt": result.prompt,
        "steps": result.steps,
        "guidance": result.guidance,
        "width": result.width,
        "height": result.height,
    }


def create_mcp_server(config: AppConfig | None = None) -> FastMCP:  # noqa: PLR0915
    """Create and return a configured FastMCP server with all xgen tools registered.

    Why: A factory lets tests build isolated server instances and the CLI spin
         up the server in one call, matching the create_app() REST pattern.
    What: Lazily imports FastMCP (requires the `mcp` extra) and registers the
         full tool surface — generate_image, edit_image, generate_video,
         extend_video, apply_style, list_style_templates, develop_photo,
         generate_infographic (plus the deprecated render_infographic alias),
         list_models, and list_video_models — on one FastMCP("xgen") instance,
         which is returned so the caller can .run() it or pass it to tests. Each
         tool wraps its blocking pipeline call in anyio.to_thread.run_sync and
         normalises domain/other errors to ToolError (no traceback leak).
    Test: create_mcp_server(AppConfig(_env_file=None)).name == "xgen"; all ten
         tool names plus render_infographic are registered. ImportError is
         raised when the mcp SDK is not installed.
    """
    # Lazy import — keeps xgen.mcp importable without the mcp SDK installed.
    from mcp.server.fastmcp import FastMCP as _FastMCP  # noqa: PLC0415
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: PLC0415

    cfg = config or AppConfig()

    mcp = _FastMCP(
        "xgen",
        instructions=(
            "xgen local generation server on Apple Silicon. Image: generate_image "
            "(text-to-image / single-image img2img) and edit_image (cloud image "
            "edit, one or more source images). Video: generate_video (cloud "
            "text-to-video) and extend_video (extend an existing clip). Photo: "
            "develop_photo (RAW/standard develop: crop, white balance, dehaze, "
            "clarity/tone, generative removal, AI enhance) and apply_style (apply "
            "a named style template). Content: generate_infographic (via "
            "OpenRouter, requires OPENROUTER_API_KEY). Discovery: list_models, "
            "list_video_models, list_style_templates. generate_video, "
            "extend_video, and develop_photo may run for minutes."
        ),
    )

    # -- image generation (shared by generate_image + edit_image) -------------

    def _run_image_generation(
        *,
        prompt: str,
        provider: str,
        model: str,
        image_paths: list[str],
        seed: int | None = None,
        steps: int | None = None,
        width: int | None = None,
        height: int | None = None,
        guidance: float | None = None,
        controls: GenerationControls | None = None,
    ) -> ImageResult:
        """Build a GenerateRequest and run it through the resolved provider.

        Why: generate_image and edit_image share one code path — the SAME
             provider seam POST /v1/generate uses (resolve_provider().generate),
             where the local provider forwards into xgen._api.generate_image and
             the cloud providers perform their own REST call. Calling
             resolve_provider directly (not xgen.api.jobs._generate_image_seam,
             a test monkeypatch point) reuses the real service without the seam.
        What: Constructs a GenerateRequest (image_path = first source, image_paths
             = the full list when more than one — matching the multipart route's
             server-side population) and returns provider.generate(req, cfg).
        Test: See tests/test_mcp.py — resolve_provider is monkeypatched to a fake
             provider that records the request; the local path is exercised by
             monkeypatching xgen._api.generate_image (MlxProvider forwards to it).
        """
        from xgen.api.schemas import GenerateRequest  # noqa: PLC0415
        from xgen.providers import registry  # noqa: PLC0415

        update: dict[str, object] = {}
        if image_paths:
            update["image_path"] = image_paths[0]
            if len(image_paths) > 1:
                update["image_paths"] = list(image_paths)

        req = GenerateRequest(
            prompt=prompt,
            provider=provider,
            model=model,
            seed=seed,
            steps=steps,
            width=width,
            height=height,
            guidance=guidance,
            controls=controls,
            **update,
        )
        provider_impl = registry.resolve_provider(provider)
        return provider_impl.generate(req, cfg)

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def generate_image(
        prompt: str,
        model: str = "dev",
        provider: str = "local",
        image_path: str | None = None,
        seed: int | None = None,
        steps: int | None = None,
        width: int | None = None,
        height: int | None = None,
        guidance: float | None = None,
        controls: GenerationControls | None = None,
    ) -> dict[str, object]:
        """Generate an image and return its file path and metadata.

        Runs the full image pipeline (same as `xgen image` and REST
        POST /v1/generate). With provider="local" (default) this is on-device
        MLX/mflux; pass an image_path for single-image img2img. Cloud providers
        ("fireworks", "together", "atlascloud") run a single REST call. The
        generated PNG is saved locally and its absolute path is returned.
        Generation is GPU/network-intensive and may take 10-120 seconds.

        Args:
            prompt: Text description of the image (3+ characters).
            model: Model key from list_models (default: "dev").
            provider: "local" (MLX, default), "fireworks", "together", or
                "atlascloud".
            image_path: Absolute local path to a single source image for
                img2img (local provider). For multi-image cloud edits use
                edit_image instead.
            seed: Deterministic RNG seed (>= 0). Omit for a random seed.
            steps: Diffusion steps (>= 1). Default: per-model registry value.
            width: Output width in pixels (>= 64). Default: 1152 (local).
            height: Output height in pixels (>= 64). Default: 1536 (local).
            guidance: Guidance scale (>= 0.0). Default: per-model registry value.
            controls: Structured visual-style controls (camera, lighting,
                medium, etc.) merged into the prompt before generation.
        """
        import anyio  # noqa: PLC0415

        from xgen._api import XgenError  # noqa: PLC0415

        if len(prompt.strip()) < 3:
            raise ToolError("prompt must be at least 3 characters")
        if seed is not None and seed < 0:
            raise ToolError("seed must be >= 0")
        if steps is not None and steps < 1:
            raise ToolError("steps must be >= 1")
        if width is not None and width < 64:
            raise ToolError("width must be >= 64")
        if height is not None and height < 64:
            raise ToolError("height must be >= 64")
        if guidance is not None and guidance < 0.0:
            raise ToolError("guidance must be >= 0.0")

        image_paths = [image_path] if image_path is not None else []

        def _sync_call() -> ImageResult:
            return _run_image_generation(
                prompt=prompt,
                provider=provider,
                model=model,
                image_paths=image_paths,
                seed=seed,
                steps=steps,
                width=width,
                height=height,
                guidance=guidance,
                controls=controls,
            )

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except (XgenError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Image generation failed: {exc}") from exc

        return _shape_image_result(result)

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def edit_image(
        prompt: str,
        image_paths: list[str],
        provider: str = "atlascloud",
        model: str = "google/nano-banana-2/edit",
    ) -> dict[str, object]:
        """Edit / compose one or more source images with a cloud edit model.

        Cloud image editing (img2img on an EDIT model). The source images are
        absolute local paths — the provider inlines them (base64 for a single
        image, the `images[]` array for multi-image AtlasCloud models); there is
        no upload step because MCP tools run locally. The result PNG is saved
        locally and its absolute path is returned. Runs a single REST call
        (usually seconds).

        Args:
            prompt: Edit instruction / composition prompt (3+ characters).
            image_paths: One or more absolute local paths to source images. The
                count must not exceed the model's max_images (see list_models).
            provider: "together" or "atlascloud" (default). The local provider
                is not an edit provider — use generate_image with image_path for
                local img2img.
            model: Cloud image-EDIT model slug (see list_models; must be an edit
                model, e.g. "google/nano-banana-2/edit").
        """
        import anyio  # noqa: PLC0415

        # Import xgen.api.schemas first: it bootstraps xgen.api fully so the
        # subsequent xgen.providers.* import doesn't trip the providers.base ->
        # api.schemas -> api.app -> providers-router -> providers.registry
        # partial-init cycle (the REST server avoids it by importing xgen.api
        # first; the MCP tools must reproduce that order — see _run_image_generation).
        import xgen.api.schemas  # noqa: F401, PLC0415
        from xgen._api import XgenError  # noqa: PLC0415
        from xgen.providers.registry import (  # noqa: PLC0415
            provider_model_max_images,
            provider_supports_edit_model,
        )

        if len(prompt.strip()) < 3:
            raise ToolError("prompt must be at least 3 characters")
        if not image_paths:
            raise ToolError("edit_image requires at least one source image path")

        # Mirror POST /v1/generate's source-image guard (routers/generate.py):
        # local takes a single img2img image; a cloud model must be an EDIT
        # model and must accept at least len(image_paths) sources.
        if provider == "local":
            if len(image_paths) > 1:
                raise ToolError(
                    "The local provider accepts a single source image for "
                    "img2img. Use generate_image with image_path for local "
                    "img2img, or a cloud multi-image edit model here."
                )
        elif not provider_supports_edit_model(provider, model):
            raise ToolError(
                f"The {provider} model {model!r} is not an image-edit model and "
                "cannot accept a source image. Select a cloud image-edit model "
                "(see list_models), or use generate_image for local img2img."
            )
        else:
            max_images = provider_model_max_images(provider, model)
            if len(image_paths) > max_images:
                raise ToolError(
                    f"The {provider} model {model!r} accepts at most "
                    f"{max_images} source image(s), but {len(image_paths)} were "
                    "supplied. Remove some source images and retry."
                )

        def _sync_call() -> ImageResult:
            return _run_image_generation(
                prompt=prompt,
                provider=provider,
                model=model,
                image_paths=image_paths,
            )

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except (XgenError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Image edit failed: {exc}") from exc

        return _shape_image_result(result)

    # -- cloud video ----------------------------------------------------------

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def generate_video(
        prompt: str,
        provider: str = "atlascloud",
        model: str = "alibaba/wan-2.7/text-to-video",
        width: int | None = None,
        height: int | None = None,
        duration_s: float | None = None,
        seed: int | None = None,
    ) -> dict[str, object]:
        """Generate a cloud text-to-video clip and return its file path and metadata.

        Submits the prompt to a cloud provider, polls until done, and downloads
        the MP4 locally (same as REST POST /v1/video/generate). MAY RUN FOR
        MINUTES — the tool blocks until the clip is ready. The absolute MP4 path
        is returned.

        Args:
            prompt: Text description of the video (3+ characters).
            provider: "together" or "atlascloud" (default).
            model: Provider model slug (see list_video_models).
            width: Output width in px (mapped to a provider preset).
            height: Output height in px (mapped to a provider preset).
            duration_s: Clip duration in seconds; None = provider default.
            seed: RNG seed (>= 0); None = random.
        """
        import anyio  # noqa: PLC0415

        from xgen.cloud_video import pipeline as cloud_video_pipeline  # noqa: PLC0415

        if len(prompt.strip()) < 3:
            raise ToolError("prompt must be at least 3 characters")
        if seed is not None and seed < 0:
            raise ToolError("seed must be >= 0")

        try:
            spec = cloud_video_pipeline.CloudVideoSpec(
                prompt=prompt,
                provider=provider,
                model=model,
                width=width,
                height=height,
                duration_s=duration_s,
                seed=seed,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        def _sync_call() -> object:
            return cloud_video_pipeline.run_cloud_video(spec, cfg)

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Cloud video generation failed: {exc}") from exc

        assert isinstance(result, cloud_video_pipeline.CloudVideoResult)
        return {
            "path": str(result.path),
            "prompt": result.prompt,
            "provider": result.provider,
            "model": result.model,
            "external_id": result.external_id,
        }

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def extend_video(
        source_path: str,
        prompt: str | None = None,
        frames: int | None = None,
        fps: int | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        backend: str = "local",
        provider: str = "atlascloud",
        cloud_model: str = "alibaba/wan-2.7/image-to-video",
        duration_s: float | None = None,
    ) -> dict[str, object]:
        """Extend an existing video with one AI-generated continuation clip.

        Grabs the source's last frame, describes how it should continue (via a
        vision model when no prompt is given), generates one image-to-video
        continuation clip, and concatenates it onto the source (same as REST
        POST /v1/video/extend). MAY RUN FOR MINUTES — the tool blocks until the
        stitched MP4 is ready. The absolute output path is returned.

        Args:
            source_path: Absolute local path to the video to extend.
            prompt: Continuation prompt; when set, the vision-captioning step is
                skipped. When None, the last frame is captioned automatically.
            frames: Continuation-clip frame count (local backend; default 81).
            fps: Output FPS override (local backend).
            seed: Base RNG seed for the continuation clip (>= 0).
            width: Clip width px (default: source dimensions).
            height: Clip height px (default: source dimensions).
            backend: "local" (Wan2.1 I2V on this machine, default) or "cloud"
                (a cloud i2v provider).
            provider: Cloud i2v provider (cloud backend only): "together" or
                "atlascloud".
            cloud_model: Cloud i2v model slug (cloud backend only).
            duration_s: Cloud clip duration in seconds (cloud backend only).
        """
        import anyio  # noqa: PLC0415

        from xgen.video_extend import pipeline as ve_pipeline  # noqa: PLC0415

        if seed is not None and seed < 0:
            raise ToolError("seed must be >= 0")

        try:
            spec = ve_pipeline.VideoExtendSpec(
                source=Path(source_path),
                prompt=prompt,
                frames=frames,
                fps=fps,
                seed=seed,
                width=width,
                height=height,
                backend=backend,
                provider=provider,
                cloud_model=cloud_model,
                duration_s=duration_s,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        def _sync_call() -> object:
            return ve_pipeline.run_video_extend(spec, cfg)

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Video extend failed: {exc}") from exc

        assert isinstance(result, ve_pipeline.VideoExtendResult)
        return {
            "path": str(result.path),
            "source": str(result.source),
            "description": result.description,
            "prompt_provided": result.prompt_provided,
            "vision_model": result.vision_model,
            "num_frames": result.num_frames,
            "fps": result.fps,
        }

    # -- style ----------------------------------------------------------------

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def apply_style(
        image_path: str,
        template_name: str,
        instruction_override: str | None = None,
        guidance: float | None = None,
        steps: int | None = None,
        target_long_edge: int | None = None,
    ) -> dict[str, object]:
        """Apply a named style template to an image and return the result path.

        Resolves the style template (see list_style_templates), then runs the
        source image through FLUX Kontext (or the template's model) — same as
        REST POST /v1/style/apply. The styled PNG is saved locally and its
        absolute path is returned. MAY RUN FOR TENS OF SECONDS (on-device
        diffusion).

        Args:
            image_path: Absolute local path to the source image.
            template_name: Style template name (from list_style_templates).
            instruction_override: Replace the template's instruction for this run.
            guidance: Override the guidance scale (> 0.0).
            steps: Override the inference steps (> 0).
            target_long_edge: Override the render-canvas long edge in px
                (256-2048); None = the template's value, else the built-in
                default (1024).
        """
        import anyio  # noqa: PLC0415

        from xgen._api import XgenError  # noqa: PLC0415
        from xgen.styles.apply import apply_style as _apply_style  # noqa: PLC0415
        from xgen.styles.loader import (  # noqa: PLC0415
            StyleTemplateLoadError,
            find_style_template,
        )

        try:
            template = find_style_template(template_name)
        except StyleTemplateLoadError as exc:
            raise ToolError(str(exc)) from exc
        if template is None:
            raise ToolError(
                f"Style template {template_name!r} not found. See "
                "list_style_templates for valid names."
            )

        def _sync_call() -> ImageResult:
            return _apply_style(
                Path(image_path),
                template=template,
                instruction_override=instruction_override,
                guidance=guidance,
                steps=steps,
                target_long_edge=target_long_edge,
                config=cfg,
            )

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except (XgenError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Apply style failed: {exc}") from exc

        shaped = _shape_image_result(result)
        shaped["template"] = template_name
        return shaped

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    def list_style_templates() -> list[dict[str, object]]:
        """List all available style templates (project, global, and built-in).

        Returns a list of dicts with keys:
            name: Template name (pass as template_name to apply_style).
            source_root: "project", "global", or "builtin".
            model: The model the template renders with.
            description: Human description of the style.
            tags: List of tag strings.
        """
        from xgen.styles.loader import list_style_templates as _list  # noqa: PLC0415

        return [
            {
                "name": t.spec.name,
                "source_root": t.source_root,
                "model": t.spec.model,
                "description": t.spec.description,
                "tags": list(t.spec.tags),
            }
            for t in _list()
        ]

    # -- develop --------------------------------------------------------------

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def develop_photo(  # noqa: PLR0913
        image_path: str,
        crop: list[int] | None = None,
        crop_aspect: list[int] | None = None,
        wb_temp: float = 0.0,
        wb_tint: float = 0.0,
        wb_auto: bool = False,
        dehaze: float | None = None,
        sharpen: float | None = None,
        defringe: float | None = None,
        clarity: float | None = None,
        tone: float | None = None,
        vibrance: float | None = None,
        acutance: float | None = None,
        remove_mask: str | None = None,
        remove_instruction: str | None = None,
        remove_prompt: str | None = None,
        ai_enhance: bool = False,
        ai_enhance_mode: AiEnhanceMode = "faithful",
        upscale_resolution: str = "2x",
        softness: float = 0.0,
        text_guard: bool = True,
        text_guard_strength: float = 1.0,
        ai_enhance_blend: float = 0.5,
        ai_enhance_amount: float | None = None,
        ai_enhance_instruction: str | None = None,
        aperture: float = 0.0,
        quality: str | None = None,
        output_format: DevelopFormat = "png",
        jpeg_quality: int | None = None,
    ) -> dict[str, object]:
        """Develop a RAW or standard photo and return the output path and metadata.

        Runs the deterministic-ops + optional generative develop pipeline (same
        as `xgen photo develop` and REST POST /v1/develop): crop, white balance,
        dehaze, the lens-upgrade ops (defringe/clarity/tone/vibrance/acutance),
        optional generative object removal, optional generative AI enhance
        (faithful SeedVR2 upscaler or a creative img2img re-render), synthetic
        depth-of-field, then encode. The output is saved locally and its
        absolute path is returned. MAY RUN FOR MINUTES when a generative stage
        (removal / ai_enhance) is requested.

        Args:
            image_path: Absolute local path to the source (RAW or standard).
            crop: Explicit crop box [left, top, right, bottom] (mutually
                exclusive with crop_aspect).
            crop_aspect: Centred crop to aspect [w, h] (mutually exclusive
                with crop).
            wb_temp: White-balance temperature shift (0.0 = no change).
            wb_tint: White-balance tint shift (0.0 = no change).
            wb_auto: Auto white balance (gray-world estimate).
            dehaze: Dehaze strength 0.0-1.0 (None/0.0 = no-op).
            sharpen: Unsharp-mask amount (None/0.0 = no-op).
            defringe: Defringe strength 0.0-1.0.
            clarity: Local-contrast clarity 0.0-1.0.
            tone: Tone-curve strength 0.0-1.0.
            vibrance: Vibrance strength 0.0-1.0.
            acutance: Edge-acutance strength 0.0-1.0.
            remove_mask: Absolute local path to a removal mask (mutually
                exclusive with remove_instruction).
            remove_instruction: Natural-language removal instruction (mutually
                exclusive with remove_mask).
            remove_prompt: Optional custom fill prompt for the removed region.
            ai_enhance: Enable the generative detail pass.
            ai_enhance_mode: "faithful" (SeedVR2 upscaler, default) or "creative"
                (img2img re-render).
            upscale_resolution: SeedVR2 target, e.g. "2x" or "768" (faithful).
            softness: SeedVR2 input pre-downsample 0.0-1.0 (faithful) — a
                1x-8x bicubic round-trip before the model sees the photo;
                0.0 (default) feeds it the source as-is.
            text_guard: Preserve text/fine detail during SeedVR2 (faithful).
            text_guard_strength: Text-guard blend strength 0.0-1.0 (faithful).
            ai_enhance_blend: Blend back toward the plain upscale 0.0-1.0
                (faithful); 0.5 (default) tames SeedVR2's grain-stripping and
                edge over-sharpening, 0.0 is raw SeedVR2.
            ai_enhance_amount: img2img preserve fraction 0.1-0.97 (creative).
            ai_enhance_instruction: img2img prompt override (creative).
            aperture: Synthetic depth-of-field 0.0-1.0 (0.0 = off).
            quality: Develop-speed preset: "fast", "balanced", or "best";
                None = the persisted default.
            output_format: "png" (default), "tiff16", or "jpeg".
            jpeg_quality: JPEG quality (only meaningful for output_format="jpeg").
        """
        import anyio  # noqa: PLC0415

        from xgen.develop import pipeline as develop_pipeline  # noqa: PLC0415

        try:
            spec = develop_pipeline.DevelopSpec(
                source=Path(image_path),
                crop=tuple(crop) if crop is not None else None,
                crop_aspect=tuple(crop_aspect) if crop_aspect is not None else None,
                wb_temp=wb_temp,
                wb_tint=wb_tint,
                wb_auto=wb_auto,
                dehaze=dehaze,
                sharpen=sharpen,
                defringe=defringe,
                clarity=clarity,
                tone=tone,
                vibrance=vibrance,
                acutance=acutance,
                remove_mask=Path(remove_mask) if remove_mask is not None else None,
                remove_instruction=remove_instruction,
                remove_prompt=remove_prompt,
                ai_enhance=ai_enhance,
                ai_enhance_mode=ai_enhance_mode,
                upscale_resolution=upscale_resolution,
                softness=softness,
                text_guard=text_guard,
                text_guard_strength=text_guard_strength,
                ai_enhance_blend=ai_enhance_blend,
                ai_enhance_amount=ai_enhance_amount,
                ai_enhance_instruction=ai_enhance_instruction,
                aperture=aperture,
                quality=quality,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        def _sync_call() -> object:
            return develop_pipeline.run_develop(spec, cfg)

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Develop failed: {exc}") from exc

        assert isinstance(result, develop_pipeline.DevelopResult)
        return {
            "path": str(result.path),
            "source": str(result.source),
            "ops_applied": list(result.ops_applied),
            "output_format": result.output_format,
            "generative_used": result.generative_used,
        }

    # -- infographic (generate_infographic + render_infographic alias) --------

    async def _do_infographic(
        prompt: str,
        format: str,
        width: int | None,
        height: int | None,
        model: str | None,
    ) -> dict[str, object]:
        """Draft an infographic via OpenRouter and render it locally.

        Why: The single implementation shared by the generate_infographic tool
             and its deprecated render_infographic alias, so both stay in
             lockstep with no duplicated logic.
        What: Validates inputs, builds an InfographicSpec, runs run_infographic
             in a worker thread, and returns {path, format, model, prompt}.
        Test: See tests/test_mcp.py + tests/test_infographic_mcp.py.
        """
        import anyio  # noqa: PLC0415

        from xgen.infographic import pipeline as info_pipeline  # noqa: PLC0415
        from xgen.infographic.client import OpenRouterError  # noqa: PLC0415
        from xgen.infographic.generate import ContentGenerationError  # noqa: PLC0415
        from xgen.infographic.render import RasterizeError  # noqa: PLC0415

        if len(prompt.strip()) < 3:
            raise ToolError("prompt must be at least 3 characters")
        if format not in ("markdown", "mermaid", "svg", "png"):
            raise ToolError("format must be one of: markdown, mermaid, svg, png")

        try:
            spec = info_pipeline.InfographicSpec(
                prompt=prompt,
                format=format,
                width=width,
                height=height,
                model=model,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        def _sync_call() -> object:
            return info_pipeline.run_infographic(spec, cfg)

        try:
            result = await anyio.to_thread.run_sync(_sync_call)
        except (OpenRouterError, ContentGenerationError, RasterizeError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Infographic generation failed: {exc}") from exc

        assert isinstance(result, info_pipeline.InfographicResult)
        return {
            "path": str(result.path),
            "format": result.format,
            "model": result.model,
            "prompt": result.prompt,
        }

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    async def generate_infographic(
        prompt: str,
        format: str = "markdown",
        width: int | None = None,
        height: int | None = None,
        model: str | None = None,
    ) -> dict[str, object]:
        """Generate an infographic from a prompt and return its file path and metadata.

        Drafts the infographic content via the OpenRouter API (an optional
        network provider — requires OPENROUTER_API_KEY in the environment or .env.local)
        and renders it locally. The output file is saved locally and its
        absolute path is returned.

        Args:
            prompt: Topic/description of the infographic (3+ characters).
            format: "markdown" (default), "mermaid", "svg", or "png".
            width: Raster width in px — only used for format="png" (default 1200).
            height: Raster height in px — only used for format="png" (default: auto).
            model: OpenRouter model slug override (default: configured model).
        """
        return await _do_infographic(prompt, format, width, height, model)

    @mcp.tool(name="render_infographic")  # type: ignore[misc, unused-ignore]
    async def render_infographic(
        prompt: str,
        format: str = "markdown",
        width: int | None = None,
        height: int | None = None,
        model: str | None = None,
    ) -> dict[str, object]:
        """Deprecated alias for generate_infographic (same behaviour).

        Kept registered so existing clients that call render_infographic keep
        working; prefer generate_infographic for new integrations.

        Args:
            prompt: Topic/description of the infographic (3+ characters).
            format: "markdown" (default), "mermaid", "svg", or "png".
            width: Raster width in px — only used for format="png".
            height: Raster height in px — only used for format="png".
            model: OpenRouter model slug override.
        """
        return await _do_infographic(prompt, format, width, height, model)

    # -- catalogues -----------------------------------------------------------

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    def list_models() -> list[dict[str, object]]:
        """List all image models across providers (local + cloud).

        Mirrors GET /v1/models: one row per local MODEL_REGISTRY entry, then one
        row per cloud provider CATALOGUE entry (fireworks, together, atlascloud).

        Returns a list of dicts with keys:
            name: Model key/slug (pass as `model` to generate_image/edit_image).
            kind: "t2i" (text-to-image) or "edit" (image editing).
            default_steps: Default diffusion step count.
            default_guidance: Default guidance scale, or null (guidance-free).
            provider: "local", "fireworks", "together", or "atlascloud".
            supports_img2img: Whether the serving provider honours a source image.
            moderated: Whether the provider enforces a non-bypassable policy.
            max_images: Max source images an edit model accepts (1 for t2i).
        """
        # Import xgen.api.schemas first to bootstrap xgen.api before
        # xgen.providers — see the note in edit_image / _run_image_generation
        # for the partial-init import cycle this order avoids.
        import xgen.api.schemas  # noqa: F401, PLC0415
        from xgen.model_registry import MODEL_REGISTRY  # noqa: PLC0415
        from xgen.providers.registry import PROVIDERS  # noqa: PLC0415

        local: list[dict[str, object]] = [
            {
                "name": name,
                "kind": spec.kind,
                "default_steps": spec.default_steps,
                "default_guidance": spec.default_guidance,
                "provider": "local",
                "supports_img2img": True,
                "moderated": False,
                "max_images": 1,
            }
            for name, spec in sorted(MODEL_REGISTRY.items())
        ]
        cloud: list[dict[str, object]] = [
            {
                "name": model_spec.name,
                "kind": model_spec.kind,
                "default_steps": model_spec.default_steps,
                "default_guidance": model_spec.default_guidance,
                "provider": provider_name,
                "supports_img2img": provider_cls.supports_img2img,
                "moderated": model_spec.moderated,
                "max_images": model_spec.max_images,
            }
            for provider_name, provider_cls in PROVIDERS.items()
            if provider_name != "local"
            for model_spec in provider_cls.CATALOGUE
        ]
        return local + cloud

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    def list_video_models() -> list[dict[str, object]]:
        """List all cloud text-to-video models across providers.

        Mirrors GET /v1/video/models: flattens each cloud video provider's
        CATALOGUE (together, atlascloud).

        Returns a list of dicts with keys:
            name: Provider model slug (pass as `model` to generate_video).
            provider: "together" or "atlascloud".
            kind: "t2v".
            default_duration_s: Provider default clip length in seconds, or null.
            moderated: Whether the provider enforces a non-bypassable policy.
        """
        from xgen.providers.video_registry import VIDEO_PROVIDERS  # noqa: PLC0415

        return [
            {
                "name": model_spec.name,
                "provider": provider_name,
                "kind": model_spec.kind,
                "default_duration_s": model_spec.default_duration_s,
                "moderated": model_spec.moderated,
            }
            for provider_name, provider_cls in VIDEO_PROVIDERS.items()
            for model_spec in provider_cls.CATALOGUE
        ]

    return mcp
