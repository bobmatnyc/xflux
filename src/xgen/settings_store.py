"""Persisted runtime settings: keep_warm / idle_ttl_seconds / debug_logs.

Why: The desktop app needs a small set of user-facing performance toggles
     (keep the AI model warm between renders? for how long before auto-free?
     verbose debug logging — reserved for a later stage) that survive an app
     restart. A single JSON file under the existing Application Support
     directory (see xgen.paths._xflux_support_dir) keeps this consistent with
     where presets/themes/style-templates already live, without pulling in a
     database for three scalar fields.
What: Settings is the validated schema (pydantic BaseModel, extra="forbid").
      SettingsStore loads it from <support_dir>/settings.json on construction
      (creating the file with defaults if absent, or falling back to defaults
      if the file is corrupt/unreadable — startup must never crash on a bad
      settings file), and persists every update atomically (write to a
      temp file, then os.replace onto the real path — the readable file is
      never partially written). get()/update() are both guarded by a
      threading.Lock so concurrent API-thread reads/writes never race.
Test: See tests/test_settings_store.py — defaults created on first load;
      update() persists and round-trips; an out-of-range idle_ttl_seconds
      raises pydantic.ValidationError from update(); a corrupt settings.json
      falls back to defaults instead of raising; concurrent get()/update()
      calls from multiple threads never corrupt the stored value (guarded by
      the same lock).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from xgen.anatomy_guard import ANATOMY_NEGATIVE_PROMPTS
from xgen.paths import _xflux_support_dir

#: Sane bounds for idle_ttl_seconds — below 30s the warm hold would thrash on
#: any brief pause between renders; above 1h a stale model would sit resident
#: far longer than any realistic between-renders gap.
MIN_IDLE_TTL_SECONDS: int = 30
MAX_IDLE_TTL_SECONDS: int = 3600
DEFAULT_IDLE_TTL_SECONDS: int = 300

#: Sane bounds for ai_enhance_max_long_edge — below 512px the "faithful"
#: SeedVR2 upscale would be pointless; above 16384px a single render is
#: already deep into impractical multi-GB/multi-minute territory regardless
#: of this cap. 0 is a distinct, explicitly-allowed sentinel meaning
#: "uncapped" (see Settings.ai_enhance_max_long_edge) and is NOT bounded by
#: these two constants.
MIN_AI_ENHANCE_MAX_LONG_EDGE: int = 512
MAX_AI_ENHANCE_MAX_LONG_EDGE: int = 16384
#: Default long-edge cap (pixels) on the faithful (SeedVR2) ai_enhance
#: output. Why 4096: SeedVR2 upscales ~2x, and without a cap a large source
#: (e.g. a 24MP camera RAW) produces a tens-of-megapixel output — a multi-
#: minute, tens-of-GB render that also feeds xgen.develop.upscale's
#: text-guard box-blur passes at that same huge size. 4096px is generous
#: (a large, print-quality image) while keeping every faithful ai_enhance
#: run bounded to a practical size by default; see
#: xgen.develop.upscale.apply_seedvr2_upscale for where this is enforced.
DEFAULT_AI_ENHANCE_MAX_LONG_EDGE: int = 4096

#: Fast/Balanced/Best develop-speed control for the generative stages (see
#: xgen.develop.pipeline.QUALITY_PRESETS for the actual step/resolution
#: values each level maps to). Defined here (not in xgen.develop.pipeline)
#: so both Settings (this module) and DevelopSpec/DevelopSpecBody (which
#: already import from xgen.settings_store — see MIN/MAX_IDLE_TTL_SECONDS)
#: can share one type without a circular import: xgen.develop.pipeline
#: imports SettingsStore from here, so this module must never import from
#: xgen.develop.pipeline.
QualityLevel = Literal["fast", "balanced", "best"]

#: Settings.default_quality's default — see that field's docstring for the
#: precedence rule (per-request DevelopSpec.quality wins when set). ONE-LINE
#: CHANGE: this is the single line to edit to change what every develop run
#: gets when neither the caller nor the UI picks a quality explicitly.
DEFAULT_QUALITY: QualityLevel = "balanced"

#: Light/Dark/System UI theme preference (see Settings.theme). Persisted
#: server-side so the choice follows the user across sessions and machines,
#: not just per-browser localStorage. The front-end (static/theme.js) still
#: uses localStorage as the pre-paint no-flash source and reconciles against
#: this server value on load; see that module for the precedence rule.
ThemeMode = Literal["light", "dark", "system"]

#: Settings.theme's default — "system" follows the OS appearance live via CSS
#: prefers-color-scheme, matching the front-end's own default when no
#: preference has ever been stored.
DEFAULT_THEME: ThemeMode = "system"

#: Settings.image_system_prompt's default — a POSITIVE directive appended to
#: EVERY image-generation prompt (all models) at the build_image_request()
#: choke point (see xgen.request_builder). It nudges every render toward
#: correct anatomy/proportions without the user re-typing it each time. This
#: is a plain quality directive, not a model-specific token, so it is safe to
#: append verbatim for any model.
DEFAULT_IMAGE_SYSTEM_PROMPT: str = (
    "anatomically correct, natural hand and finger positioning, "
    "correct number of fingers and limbs, proportionally accurate body"
)

#: Settings.image_negative_prompt's default — the NEGATIVE list merged into the
#: negative prompt for models that actually use classifier-free guidance (see
#: request_builder's guidance gate). Seeded from the SAME curated tuple the
#: anatomy guard uses (xgen.anatomy_guard.ANATOMY_NEGATIVE_PROMPTS) so the two
#: never drift into two hand-maintained near-duplicate lists — this is the one
#: source of truth for anatomy negatives, reused here.
DEFAULT_IMAGE_NEGATIVE_PROMPT: str = ", ".join(ANATOMY_NEGATIVE_PROMPTS)


class Settings(BaseModel):
    """Validated, persistable runtime settings.

    Why: A single typed model is the one source of truth for both the on-disk
         JSON shape and the API request/response validation — GET/PUT
         /v1/settings and SettingsStore all share this exact schema.
    What: keep_warm (default True) — hold the render lock + cached models
          resident between jobs instead of freeing after each one.
          idle_ttl_seconds (default 300, bounded [30, 3600]) — how long the
          warm hold survives with no new job before auto-eviction.
          debug_logs (default False) — reserved for a later stage; stored and
          served now so the settings shape does not need to change when that
          stage lands.
          default_quality (default "balanced", see DEFAULT_QUALITY) — the
          Fast/Balanced/Best develop-speed level applied to a develop run
          when its own DevelopSpec.quality is unset (None); a per-request
          quality always wins over this. See
          xgen.develop.pipeline.QUALITY_PRESETS for what each level actually
          changes.
          ai_enhance_max_long_edge (default 4096, see
          DEFAULT_AI_ENHANCE_MAX_LONG_EDGE) — the long-edge pixel cap on the
          faithful (SeedVR2) ai_enhance output; a source large enough that
          its upscaled output would exceed this is downscaled (Lanczos)
          before SeedVR2 runs, bounding both the diffusion tensor and the
          text-guard's post-process box-blur to a practical size. 0 is the
          explicit "uncapped" escape hatch for a caller that wants the raw,
          unbounded behaviour; any other value must be in
          [MIN_AI_ENHANCE_MAX_LONG_EDGE, MAX_AI_ENHANCE_MAX_LONG_EDGE]. See
          xgen.develop.upscale.apply_seedvr2_upscale for where this is
          enforced.
          theme (default "system", see DEFAULT_THEME) — the light/dark/system
          UI appearance preference. Persisted server-side so the choice
          follows the user across sessions/machines; the front-end
          (static/theme.js) keeps localStorage as the pre-paint no-flash
          source and reconciles against this value on load.
          output_root (default None) — the persisted override for the root
          directory outputs are written under; None falls back to
          AppConfig.output_dir / XGEN_OUTPUT_DIR. A non-None value is stored as
          an expanded, resolved absolute path (see _normalize_output_root).
          vault_enabled (default False) / vault_image_path (default None) —
          private-vault bookkeeping (see xgen.vault); the passphrase and the
          live unlocked state are NEVER persisted here.
          image_system_prompt (default DEFAULT_IMAGE_SYSTEM_PROMPT) — a POSITIVE
          directive appended to every image prompt (all models);
          image_negative_prompt (default DEFAULT_IMAGE_NEGATIVE_PROMPT) — a
          NEGATIVE list merged into the negative prompt only for guidance
          models; image_system_prompt_enabled (default True) — master switch
          for both. All three apply at the build_image_request() choke point
          (GENERATE path only) and can be overridden per request; see
          xgen.request_builder for the precedence rule.
    Test: Settings() has keep_warm=True, idle_ttl_seconds=300,
         debug_logs=False, default_quality="balanced",
         ai_enhance_max_long_edge=4096, theme="system".
         Settings(theme="bogus") raises ValidationError (not a ThemeMode).
         Settings(idle_ttl_seconds=10) raises
         ValidationError (below MIN_IDLE_TTL_SECONDS). Settings(
         default_quality="bogus") raises ValidationError (not a
         QualityLevel). Settings(ai_enhance_max_long_edge=0) is accepted
         (uncapped sentinel). Settings(ai_enhance_max_long_edge=100) raises
         ValidationError (below MIN_AI_ENHANCE_MAX_LONG_EDGE and not 0).
         Settings(bogus=1) raises ValidationError (extra="forbid").
    """

    model_config = ConfigDict(extra="forbid")

    keep_warm: bool = True
    idle_ttl_seconds: int = Field(
        default=DEFAULT_IDLE_TTL_SECONDS, ge=MIN_IDLE_TTL_SECONDS, le=MAX_IDLE_TTL_SECONDS
    )
    debug_logs: bool = False
    default_quality: QualityLevel = DEFAULT_QUALITY
    ai_enhance_max_long_edge: int = DEFAULT_AI_ENHANCE_MAX_LONG_EDGE
    theme: ThemeMode = DEFAULT_THEME
    output_root: str | None = None
    #: Private-vault bookkeeping (see xgen.vault). vault_enabled records that
    #: the user has opened the vault at least once (so the UI can surface the
    #: "🔒 Private" affordance); it is NOT the live unlocked state — that lives
    #: only in server-process memory (xgen.vault.is_unlocked()) and resets to
    #: locked on restart. vault_image_path is the persisted sparsebundle
    #: location override (None -> xgen.vault.default_image_path()). The
    #: passphrase is NEVER persisted here (no plaintext, no hash) — only these
    #: two non-secret fields are.
    vault_enabled: bool = False
    vault_image_path: str | None = None
    #: Image system prompt (see DEFAULT_IMAGE_SYSTEM_PROMPT /
    #: DEFAULT_IMAGE_NEGATIVE_PROMPT). image_system_prompt is a POSITIVE
    #: directive appended to every image prompt for ALL models;
    #: image_negative_prompt is a NEGATIVE list merged into the negative prompt
    #: only for models that use classifier-free guidance (the request_builder
    #: guidance gate); image_system_prompt_enabled is the master switch that
    #: disables both persisted defaults at once (a per-request override still
    #: wins over this — see xgen.request_builder.build_image_request).
    image_system_prompt: str = DEFAULT_IMAGE_SYSTEM_PROMPT
    image_negative_prompt: str = DEFAULT_IMAGE_NEGATIVE_PROMPT
    image_system_prompt_enabled: bool = True

    @field_validator("output_root", "vault_image_path")
    @classmethod
    def _normalize_output_root(cls, v: str | None) -> str | None:
        """Normalise a persisted path field to an expanded absolute path.

        Why: output_root (where outputs are written) and vault_image_path (the
             sparsebundle location) are both persisted filesystem paths; storing
             each already-expanded (~) and resolved to an absolute path means
             every reader (config.py, the CLI's fresh-process import, the API,
             xgen.vault) sees one canonical string rather than each re-deriving
             it. None is the deliberate "no override — fall back to the default"
             sentinel and is passed through untouched.
        What: Returns None when v is None. Otherwise strips it, rejects an
              empty/whitespace-only string (ValueError), and returns
              str(Path(os.path.expanduser(v)).resolve()). Deliberately does NOT
              create anything — output_root's directory creation + writability
              validation belong to PUT /v1/settings (xgen.api.app.put_settings),
              and the vault image is created by xgen.vault.unlock().
        Test: Settings(output_root="~/x").output_root is absolute and expanded.
              Settings(output_root="  ") raises ValidationError. Settings(
              output_root=None).output_root is None. Settings(
              vault_image_path="~/v.sparsebundle").vault_image_path is absolute.
              See tests/test_settings_store.py.
        """
        if v is None:
            return None
        stripped = v.strip()
        if not stripped:
            raise ValueError("output_root must be a non-empty path or null")
        return str(Path(os.path.expanduser(stripped)).resolve())

    @field_validator("ai_enhance_max_long_edge")
    @classmethod
    def _validate_ai_enhance_max_long_edge(cls, v: int) -> int:
        """Reject any value other than 0 (uncapped) or the sane [MIN, MAX] band.

        Why: A plain Field(ge=..., le=...) can't express "0 OR within a
             disjoint higher range" — 0 is a deliberate sentinel, not the
             bottom of the normal range (see MIN_AI_ENHANCE_MAX_LONG_EDGE's
             docstring), so this needs an explicit validator.
        What: Returns v unchanged when v == 0. Otherwise raises ValueError
              unless MIN_AI_ENHANCE_MAX_LONG_EDGE <= v <=
              MAX_AI_ENHANCE_MAX_LONG_EDGE.
        Test: See Settings' own Test note.
        """
        if v == 0:
            return v
        if not (MIN_AI_ENHANCE_MAX_LONG_EDGE <= v <= MAX_AI_ENHANCE_MAX_LONG_EDGE):
            raise ValueError(
                "ai_enhance_max_long_edge must be 0 (uncapped) or in "
                f"[{MIN_AI_ENHANCE_MAX_LONG_EDGE}, {MAX_AI_ENHANCE_MAX_LONG_EDGE}], got {v}"
            )
        return v


def _default_settings_path() -> Path:
    """Return the default on-disk settings path under Application Support.

    Why: Evaluated at call time (not import time) so tests can monkeypatch
         XGEN_SUPPORT_DIR (via xgen.paths._xflux_support_dir) before
         constructing a SettingsStore, mirroring every other *_dir() helper
         in xgen.paths.
    What: Returns _xflux_support_dir() / "settings.json".
    Test: With XGEN_SUPPORT_DIR set to a tmp dir, assert the result equals
         that tmp dir / "settings.json".
    """
    return _xflux_support_dir() / "settings.json"


class SettingsStore:
    """Thread-safe load/get/update of the persisted Settings file.

    Why: Centralises the read-modify-write-atomically dance so the API layer
         (GET/PUT /v1/settings) and the warm manager (reading keep_warm/
         idle_ttl_seconds on the worker thread) never touch the file
         directly or race on the in-memory copy.
    What: __init__ loads (or creates) the settings file once. get() returns
          an immutable copy of the current Settings. update(partial) merges
          partial into the current settings, re-validates the WHOLE model
          (so an out-of-range field is rejected before anything is written),
          persists atomically, and returns the new state. Both methods
          acquire the same lock, so a get() during an update() sees either
          the fully-old or fully-new state, never a torn read.
    Test: SettingsStore(path=tmp/"settings.json") with no existing file
         creates one with defaults. update({"idle_ttl_seconds": 60}) persists
         and get().idle_ttl_seconds == 60. update({"idle_ttl_seconds": 1})
         raises ValidationError and leaves the on-disk file unchanged.
    """

    def __init__(self, path: Path | None = None) -> None:
        """Resolve the settings path and load (or create) the initial state.

        Why: A None path (the production default) is resolved lazily via
             _default_settings_path() so tests can inject an isolated
             tmp_path without touching the real Application Support
             directory; an explicit path is used verbatim (test injection).
        What: Stores self._path and self._lock, then calls _load_or_default()
              to populate self._settings.
        Test: SettingsStore(path=tmp_path / "s.json") stores that exact path.
        """
        self._path: Path = path if path is not None else _default_settings_path()
        self._lock = threading.Lock()
        self._settings: Settings = self._load_or_default()

    def _load_or_default(self) -> Settings:
        """Load settings.json, creating it with defaults if absent or corrupt.

        Why: Startup must never crash because a settings file is missing (first
             run) or corrupt (partial write from a crash, manual edit gone
             wrong) — falling back to defaults and re-persisting them is the
             only choice that keeps the app usable.
        What: Reads self._path; on FileNotFoundError or any parse/validation
              failure, builds Settings() defaults, persists them via
              _atomic_write, and returns them. Otherwise returns the parsed
              Settings.
        Test: No file present -> defaults created on disk. A file containing
             invalid JSON -> defaults created (overwriting the corrupt file).
             A valid file -> its values are returned unchanged.
        """
        try:
            raw = self._path.read_text()
        except OSError:
            settings = Settings()
            self._atomic_write(settings)
            return settings

        try:
            return Settings.model_validate_json(raw)
        except ValueError:
            settings = Settings()
            self._atomic_write(settings)
            return settings

    def _atomic_write(self, settings: Settings) -> None:
        """Write settings to self._path via a temp file + rename (atomic on POSIX).

        Why: A crash or concurrent read mid-write must never observe a
             partially-written settings.json — os.replace is atomic on the
             same filesystem, so readers always see either the old or the
             new complete content.
        What: Ensures the parent directory exists, writes the JSON to a
              sibling temp file (suffixed with the current PID to avoid
              collisions between processes), then os.replace()s it onto
              self._path.
        Test: After _atomic_write, self._path contains valid JSON matching
             settings.model_dump(); no *.tmp-* sibling file remains.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f"{self._path.name}.tmp-{os.getpid()}")
        tmp_path.write_text(settings.model_dump_json(indent=2))
        os.replace(tmp_path, self._path)

    def get(self) -> Settings:
        """Return an immutable copy of the current settings.

        Why: Callers (the status endpoint, the warm manager) must not mutate
             the store's internal state via the returned object.
        What: Acquires self._lock and returns self._settings (a frozen-by-
              convention pydantic model — callers use model_copy(update=...)
              rather than in-place mutation).
        Test: get() immediately after construction returns Settings() defaults.
        """
        with self._lock:
            return self._settings.model_copy()

    def update(self, updates: dict[str, Any]) -> Settings:
        """Validate and persist a partial update; return the new full state.

        Why: A single re-validation of the WHOLE merged model (not just the
             changed fields) guarantees the on-disk file is never left in a
             state that fails Settings' own constraints.
        What: Merges `updates` onto the current settings' dict representation,
              re-validates via Settings.model_validate (raising
              pydantic.ValidationError on any invalid/unknown field —
              extra="forbid" rejects typos before they reach disk), persists
              atomically, updates the in-memory copy, and returns it. On
              validation failure, the on-disk file and in-memory state are
              BOTH left unchanged (the write only happens after validation
              succeeds).
        Test: update({"keep_warm": False}) persists and returns
             Settings(keep_warm=False, ...). update({"idle_ttl_seconds": -1})
             raises ValidationError; a subsequent get() still returns the
             pre-update value.
        """
        with self._lock:
            merged = self._settings.model_dump()
            merged.update(updates)
            validated = Settings.model_validate(merged)
            self._atomic_write(validated)
            self._settings = validated
            return validated.model_copy()
