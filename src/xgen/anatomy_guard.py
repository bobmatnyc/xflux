"""Anatomy/quality guard: two-layer protection against anatomical artifacts.

Why: Diffusion models frequently produce extra limbs, malformed hands, wrong
     finger counts, and similar artifacts. Catching and optionally resampling
     these defects automatically improves batch output quality without user
     intervention.
What: Layer 1 (cheap, always-on for guidance models) — curated anatomy
      negative prompts are appended to the negative_prompt field before
      generation for any model that supports the negative_prompt parameter
      AND uses classifier-free guidance (guidance-free distilled models such
      as zimage-turbo and schnell cannot benefit from negatives).
      Layer 2 (model-agnostic) — a pluggable detector inspects the generated
      image and triggers up to `anatomy_retries` re-generations with
      deterministic seed offsets when a defect is detected.
      The guard degrades gracefully when the detector is unavailable: it logs
      a warning and passes through with verdict "skipped-no-detector".
Test: Import AnatomyGuard; inject a mock detector; assert that a defect
      triggers a retry and that the verdict is "flagged" after all retries
      exhaust. Assert clean detection stops early.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Anatomy negative prompts (Layer 1)
# ---------------------------------------------------------------------------

#: Curated list of negative-prompt tokens that steer guidance models away
#: from anatomical artifacts. Extend via XGEN_ANATOMY_NEGATIVES_EXTRA (list
#: of strings in config) — the extra tokens are appended to this tuple at
#: runtime and never replace it.
ANATOMY_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "extra limbs",
    "extra fingers",
    "missing fingers",
    "fused fingers",
    "malformed hands",
    "deformed hands",
    "extra arms",
    "extra legs",
    "missing limbs",
    "bad anatomy",
    "disfigured",
    "mutated",
    "deformed",
    "extra digits",
    "too many fingers",
    "six fingers",
    "wrong finger count",
    "anatomically incorrect",
)

#: Seed offset applied per retry attempt so each retry is deterministic
#: but distinct from the original seed.
#: Formula: attempt_seed = base_seed + attempt_index * _RETRY_SEED_OFFSET
#: (attempt_index starts at 1 for the first retry).
_RETRY_SEED_OFFSET: int = 37


def build_anatomy_negative(
    existing: str | None,
    extra: list[str] | None = None,
) -> str:
    """Merge existing negative prompt with anatomy tokens and optional extras.

    Why: Callers own the existing negative_prompt string; we must extend it
         without discarding the user's own negatives.
    What: Joins the ANATOMY_NEGATIVE_PROMPTS tuple, any extra tokens from
         config, and the existing string (if non-empty) with ", " separators.
         Deduplication is NOT performed — minor redundancy is harmless and
         avoids complex string diffing.
    Test: Call with existing="blurry" and extra=["six fingers"]; assert result
          contains "extra limbs" (from ANATOMY_NEGATIVE_PROMPTS), "six fingers"
          (from extra), and "blurry" (from existing), all comma-separated.
    """
    tokens: list[str] = list(ANATOMY_NEGATIVE_PROMPTS)
    if extra:
        tokens.extend(extra)
    if existing:
        tokens.append(existing.strip(", "))
    return ", ".join(t for t in tokens if t)


def retry_seed(base_seed: int, attempt: int) -> int:
    """Derive a deterministic seed for a given retry attempt.

    Why: Retries must use a different seed to produce a different image, but
         must be deterministic for reproducibility given the same base seed.
    What: Returns (base_seed + attempt * _RETRY_SEED_OFFSET) % (2**32) to
          keep the value within the valid unsigned-32-bit seed range.
    Test: retry_seed(100, 1) == 137; retry_seed(0, 2) == 74;
          retry_seed(2**32 - 1, 1) == 36 (wraps around).
    """
    return (base_seed + attempt * _RETRY_SEED_OFFSET) % (2**32)


# ---------------------------------------------------------------------------
# Detector interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionResult:
    """Structured output from an anatomy detector.

    Why: A typed result lets callers branch on defect without parsing strings.
    What: defect=True means anatomical artifacts were detected; issues is a
          list of human-readable descriptions returned by the detector.
    Test: Instantiate with defect=True, issues=["extra finger"]; assert both
          fields accessible by name.
    """

    defect: bool
    issues: list[str]


class AnatomyDetector(ABC):
    """Abstract interface for anatomy/quality detectors.

    Why: A pluggable interface lets the guard work with different detection
         backends (Ollama VLM, keypoint detectors, etc.) without changing the
         guard's retry logic.
    What: Subclasses implement detect(image_path) → DetectionResult.
          The guard catches any exception raised by detect() and treats it as
          "detector unavailable" (graceful degradation).
    Test: Implement a minimal concrete subclass; assert detect() returns a
          DetectionResult; assert TypeError on direct AnatomyDetector().
    """

    @abstractmethod
    def detect(self, image_path: Path) -> DetectionResult:
        """Analyse image_path and return a structured detection result.

        Why: Single entry point keeps the guard oblivious to backend details.
        What: Loads or calls the underlying model/API; returns DetectionResult
              with defect=True when anatomical artifacts are found.
        Test: Pass a real or stub image path; assert DetectionResult returned.
        """
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Ollama VLM detector (lazy HTTP, no heavy imports)
# ---------------------------------------------------------------------------

#: Default Ollama base URL — the daemon must be running locally.
_OLLAMA_DEFAULT_URL: str = "http://localhost:11434"

#: Default socket timeout (seconds) for each HTTP call to the Ollama backend.
#: Deliberately short so a down/hung backend fast-fails to the guard's graceful
#: skip instead of stalling generation (issue #112). Callers thread the
#: config value (AppConfig.anatomy_detector_timeout) through AnatomyGuard.
_OLLAMA_DEFAULT_TIMEOUT: float = 5.0

#: Prompt sent to the VLM for anatomy detection.
#:
#: Design notes:
#:   - Uses CONCRETE, realistic example phrases ("extra finger on left hand", …)
#:     instead of the old "..." placeholder.  Even if moondream echoes these
#:     example phrases, the result is human-readable text — not a stringified
#:     Python list or a meaningless "...".
#:   - "Replace the example issues with what you actually observe" explicitly
#:     tells the model to substitute; larger models obey, smaller ones may echo
#:     the examples, but either outcome produces readable list[str] output.
#:   - Kept SHORT so the whole JSON response fits within num_predict tokens.
#:     The old short format (with "...") produced parseable JSON; the same
#:     structure with realistic examples should do the same.
_OLLAMA_DETECT_PROMPT: str = (
    "Examine this image carefully. Does it contain anatomical defects such as: "
    "extra or missing limbs, extra or missing fingers, fused fingers, malformed hands, "
    "wrong number of digits, or other body deformations? "
    "Respond in strict JSON only, exactly this format: "
    '{"defect": true, "issues": ["extra finger on left hand", "fused ring and middle fingers"]} '
    'or {"defect": false, "issues": []}. '
    "Replace the example issues with what you actually observe. No other text."
)

#: Maximum tokens moondream is allowed to generate per detect() call.
#: The expected response is a tiny JSON object (~50–100 chars); 256 tokens is a
#: generous ceiling that prevents runaway verbosity from crashing JSON parsing.
_OLLAMA_MAX_PREDICT: int = 256


class OllamaAnatomyDetector(AnatomyDetector):
    """Anatomy detector that uses an Ollama-hosted vision-language model.

    Why: A local VLM (e.g. moondream ~829 MB) provides flexible anatomy
         detection without heavy Python dependencies or cloud API calls.
         urllib.request (stdlib) handles the HTTP call — no aiohttp/requests
         import required.
    What: Base64-encodes the image, sends it to Ollama's /api/generate
          endpoint with a structured JSON-requesting prompt, parses the
          response, and returns a DetectionResult.  detect() retries on
          transient JSONDecodeError (the VLM may stream incomplete JSON
          on first load); after _DETECT_MAX_RETRIES failures it raises a
          clear RuntimeError with a suggested remedy.
    Test: Monkeypatch urllib.request.urlopen to return a fake Ollama response;
          assert DefectResult(defect=True, issues=["extra finger"]) is
          returned when the mocked response contains that JSON.
          Monkeypatch _run_detect to raise JSONDecodeError once then succeed;
          assert detect() returns a DetectionResult (retry recovered).
          Monkeypatch _run_detect to always raise JSONDecodeError; assert
          detect() raises RuntimeError with a diagnostic message.
    """

    #: Maximum number of attempts for a single detect() call.
    #: Transient JSONDecodeError on the first VLM response is recovered
    #: transparently; exhausting all attempts raises a clear RuntimeError.
    _DETECT_MAX_RETRIES: int = 3

    #: Base sleep (seconds) between detect() retry attempts; multiplied by
    #: attempt index for a simple linear backoff (0.3 s, 0.6 s).
    _DETECT_RETRY_BACKOFF: float = 0.3

    def __init__(
        self,
        model: str = "moondream",
        base_url: str = _OLLAMA_DEFAULT_URL,
        timeout: float = _OLLAMA_DEFAULT_TIMEOUT,
    ) -> None:
        """Configure the Ollama VLM connection.

        Why: Model name and timeout are the main knobs; base_url allows
             pointing at a non-default Ollama instance. The default timeout is
             short (_OLLAMA_DEFAULT_TIMEOUT) so a down or hung backend fast-fails
             to the guard's graceful skip rather than hanging every generation
             (issue #112); it is passed to urlopen and bounds both the connection
             attempt and each streaming read.
        What: Stores model, base_url (stripped of trailing slash), and timeout.
        Test: Instantiate OllamaAnatomyDetector(model="moondream");
              assert self._model == "moondream". Instantiate with timeout=0.5;
              assert self._timeout == 0.5.
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def detect(self, image_path: Path) -> DetectionResult:
        """Send image to Ollama VLM and parse the JSON anatomy verdict.

        Why: Wraps _run_detect with a bounded retry on json.JSONDecodeError
             so that a single malformed streaming response on model init does
             not surface a raw exception to the caller.
        What: Calls _run_detect up to _DETECT_MAX_RETRIES times.  On each
              JSONDecodeError logs a warning and sleeps _DETECT_RETRY_BACKOFF
              * attempt seconds before retrying.  If all retries are exhausted,
              raises RuntimeError with a human-readable diagnostic and remedy.
              Any other exception propagates immediately (e.g. connection
              refused) so AnatomyGuard can degrade gracefully.
        Test: Monkeypatch _run_detect to raise JSONDecodeError once then
              succeed; assert detect() returns a DetectionResult.
              Monkeypatch _run_detect to always raise JSONDecodeError; assert
              RuntimeError is raised with "transient JSON decode" in the message.
        """
        last_exc: json.JSONDecodeError | None = None
        for attempt in range(1, self._DETECT_MAX_RETRIES + 1):
            try:
                return self._run_detect(image_path)
            except json.JSONDecodeError as exc:
                last_exc = exc
                logger.warning(
                    "Anatomy detector (%r): transient JSONDecodeError on attempt %d/%d: %s.",
                    self._model,
                    attempt,
                    self._DETECT_MAX_RETRIES,
                    exc,
                )
                if attempt < self._DETECT_MAX_RETRIES:
                    time.sleep(self._DETECT_RETRY_BACKOFF * attempt)

        raise RuntimeError(
            f"Anatomy detector (model={self._model!r}, url={self._base_url!r}) "
            f"failed to parse a valid JSON response after {self._DETECT_MAX_RETRIES} "
            f"attempts due to a transient JSON decode error during model initialisation. "
            f"Last error: {last_exc}. "
            f"Suggested remedy: ensure Ollama is running, the model is loaded "
            f"(`ollama pull {self._model}`), then retry generation."
        ) from last_exc

    def _run_detect(self, image_path: Path) -> DetectionResult:
        """Execute one HTTP round-trip to the Ollama VLM and parse the result.

        Why: Extracted from detect() so that the retry wrapper in detect() can
             call this helper without repeating the HTTP and JSON logic.
        What: Reads and base64-encodes image_path; POSTs to
              {base_url}/api/generate with model, prompt, and images payload;
              reads the response line by line (Ollama streams JSON objects),
              extracts the concatenated "response" text, and parses the JSON.
              On any error (connection refused, JSON parse failure, missing
              keys), raises the original exception so detect() or
              AnatomyGuard can handle it appropriately.
        Test: Monkeypatch urlopen to return BytesIO of a newline-delimited
              Ollama response; assert returned DetectionResult matches the
              JSON in the mocked response.
        """
        image_bytes = image_path.read_bytes()
        b64 = b64encode(image_bytes).decode("ascii")

        payload = json.dumps(
            {
                "model": self._model,
                "prompt": _OLLAMA_DETECT_PROMPT,
                "images": [b64],
                "stream": True,
                "format": "json",
                # Cap generation to prevent runaway verbosity from crashing JSON parsing.
                # 256 tokens is ample for {"defect": true/false, "issues": [...few phrases]}.
                "options": {"num_predict": _OLLAMA_MAX_PREDICT},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self._base_url}/api/generate",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )

        # Collect streaming response chunks into a single text buffer.
        response_text = ""
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
            for raw_line in resp:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    response_text += chunk.get("response", "")
                except json.JSONDecodeError:
                    continue

        # Parse the accumulated VLM output as JSON.
        # Strip markdown fences that some models add despite format="json".
        cleaned = response_text.strip().strip("`").strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

        verdict = json.loads(cleaned)
        defect: bool = bool(verdict.get("defect", False))

        # Parse issues into a clean list[str].
        # Why: Some VLMs return a nested array (e.g. [["a","b"]] instead of
        #      ["a","b"]) or a non-array type; both must be handled without
        #      crashing.  str()-ing a whole inner list produces one ugly element
        #      like "['a', 'b']" — we flatten one level to prevent that.
        # What: Coerce to list, flatten one level of nesting, strip whitespace,
        #       drop empty entries.  Never str()-s a whole sub-list as one entry.
        # Test: See test_anatomy_guard.py :: TestOllamaDetectorParsing.
        raw_issues = verdict.get("issues", [])
        if not isinstance(raw_issues, list):
            raw_issues = []
        flat_issues: list[object] = []
        for item in raw_issues:
            if isinstance(item, list):
                flat_issues.extend(item)
            else:
                flat_issues.append(item)
        issues: list[str] = [s for s in (str(i).strip() for i in flat_issues) if s]

        return DetectionResult(defect=defect, issues=issues)


# ---------------------------------------------------------------------------
# Guard verdict type
# ---------------------------------------------------------------------------

GuardVerdict = Literal["clean", "flagged", "skipped-no-detector", "disabled"]


@dataclass(frozen=True)
class GuardOutcome:
    """Full outcome of the anatomy guard for one image result.

    Why: A typed summary lets the CLI render and the JSON output report the
         guard's decision without passing multiple boolean flags around.
    What: ran=True when detection was attempted (regardless of outcome).
          verdict summarises the final decision.
          defects_found lists the issues reported by the detector on the
          last attempt (empty when clean or detector unavailable).
          retries_used is the number of retry generations performed.
          attempts is the total number of images generated (1 + retries_used).
    Test: Instantiate with verdict="flagged", retries_used=3, attempts=4;
          assert all fields accessible; assert attempts == retries_used + 1.
    """

    ran: bool
    verdict: GuardVerdict
    defects_found: list[str]
    retries_used: int
    attempts: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable dict for --json output.

        Why: Pydantic is not used here (GuardOutcome is a dataclass);
             to_dict() provides a consistent serialisation path.
        What: Returns a plain dict with all fields; defects_found is a list
              copy so callers can mutate without affecting this instance.
        Test: outcome.to_dict()["verdict"] == outcome.verdict.
        """
        return {
            "ran": self.ran,
            "verdict": self.verdict,
            "defects_found": list(self.defects_found),
            "retries_used": self.retries_used,
            "attempts": self.attempts,
        }


# ---------------------------------------------------------------------------
# Anatomy guard (Layer 1 + Layer 2 coordinator)
# ---------------------------------------------------------------------------


class AnatomyGuard:
    """Orchestrates Layer 1 (negative prompts) and Layer 2 (detection + retry).

    Why: Centralising the guard logic here keeps MFluxImageGenerator's
         generate() method clean and lets the guard be reused by future
         pipeline stages (e.g. project P2) without duplicating retry code.
    What: augment_request() applies Layer 1 for guidance-capable models.
          apply_guard() runs Layer 2 — it detects defects, retries with new
          seeds up to anatomy_retries times, and returns the best result with
          a GuardOutcome.  If the detector is unavailable the outcome is
          "skipped-no-detector" and the original result is returned unchanged.
    Test: Inject a mock detector that returns defect=True N times then clean;
          assert retries_used == N and verdict="clean".
          Inject a detector that always returns defect=True;
          assert retries_used == anatomy_retries and verdict="flagged".
    """

    def __init__(
        self,
        anatomy_retries: int = 3,
        anatomy_negatives_extra: list[str] | None = None,
        detector: AnatomyDetector | None = None,
        detector_timeout: float = _OLLAMA_DEFAULT_TIMEOUT,
    ) -> None:
        """Configure the guard.

        Why: Dependency-inject the detector so tests can pass a mock without
             touching Ollama; make retries and extra negatives configurable
             so config values flow through without globals. detector_timeout is
             threaded through to the lazily-constructed Ollama detector so a
             down/hung backend fast-fails within the configured window instead of
             hanging every generation (issue #112). It is ignored when an explicit
             detector is injected (tests supply their own).
        What: Stores retries (clamped to >=0), the extra-negatives list,
              the detector-connection timeout, and the detector (None = lazy-init
              from the detector factory on first Layer 2 call).
        Test: AnatomyGuard(anatomy_retries=2); assert self._retries == 2.
              AnatomyGuard(detector=mock); assert self._detector is mock.
              AnatomyGuard(detector_timeout=3.0); assert the lazily-built
              OllamaAnatomyDetector has _timeout == 3.0.
        """
        self._retries: int = max(0, anatomy_retries)
        self._extra_negatives: list[str] = list(anatomy_negatives_extra or [])
        self._detector: AnatomyDetector | None = detector
        self._detector_timeout: float = detector_timeout

    # ------------------------------------------------------------------
    # Layer 1 — augment negative prompt
    # ------------------------------------------------------------------

    def augment_request_negatives(
        self,
        prompt: str,
        negative_prompt: str | None,
        supports_negative_prompt: bool,
        default_guidance: float | None,
    ) -> str | None:
        """Return augmented negative prompt for guidance-capable models.

        Why: Distilled guidance-free models (zimage-turbo, schnell) do not use
             negative prompts during inference — augmenting them is a no-op or
             silently ignored. We check both conditions to be precise.
        What: Returns build_anatomy_negative(negative_prompt, extra) when
              supports_negative_prompt=True AND default_guidance is not None.
              Otherwise returns the original negative_prompt unchanged (may be
              None). The prompt argument is unused but accepted for logging.
        Test: Call with supports_negative_prompt=True, default_guidance=3.5;
              assert "extra limbs" in returned string.
              Call with supports_negative_prompt=False; assert result is None.
              Call with default_guidance=None; assert result unchanged.
        """
        if not supports_negative_prompt or default_guidance is None:
            return negative_prompt
        return build_anatomy_negative(negative_prompt, self._extra_negatives)

    # ------------------------------------------------------------------
    # Layer 2 — detection + retry
    # ------------------------------------------------------------------

    def _get_detector(self, detector_model: str = "moondream") -> AnatomyDetector:
        """Return the detector, lazy-initialising OllamaAnatomyDetector if needed.

        Why: We do not want to import urllib or instantiate an HTTP client at
             module load time — the guard must not slow down --help.
        What: If self._detector is already set, returns it directly.
              Otherwise creates an OllamaAnatomyDetector with the given model
              name and the configured self._detector_timeout (so a down backend
              fast-fails — issue #112), and stores it for reuse across multiple
              apply_guard calls.
        Test: Construct AnatomyGuard(detector=None); call _get_detector();
              assert isinstance(result, OllamaAnatomyDetector).
              Construct AnatomyGuard(detector=None, detector_timeout=3.0); call
              _get_detector(); assert result._timeout == 3.0.
        """
        if self._detector is None:
            self._detector = OllamaAnatomyDetector(
                model=detector_model, timeout=self._detector_timeout
            )
        return self._detector

    def apply_guard(
        self,
        initial_image_path: Path,
        base_seed: int,
        detector_model: str,
        generate_fn: AnatomyGenerateFn,
    ) -> GuardApplyResult:
        """Run Layer 2: detect defects on initial_image_path, retry if needed.

        Why: Retry logic belongs here (not in the generator) so different
             callers (image command, batch, future pipeline) can share it
             without duplicating seed-offset arithmetic or detector calls.
        What: Detects on initial_image_path with the configured detector.
              If defect=False, returns immediately with verdict="clean".
              Otherwise regenerates up to _retries times with seed
              retry_seed(base_seed, attempt) and re-detects each result.
              On clean detection mid-retry, returns early.
              If all retries are exhausted and still defective, returns
              verdict="flagged" with the last generated path.
              If the detector raises ANY exception (connection refused, JSON
              error, etc.), logs a warning and returns verdict="skipped-no-detector"
              with the original path (graceful degradation).
              Returns (final_path, outcome) as a named tuple.
        Test: See module docstring and test_anatomy_guard.py.
        """
        detector = self._get_detector(detector_model)

        # Attempt initial detection.
        try:
            result = detector.detect(initial_image_path)
        except Exception as exc:
            logger.warning(
                "Anatomy detector unavailable (%s: %s); skipping guard.",
                type(exc).__name__,
                exc,
            )
            return GuardApplyResult(
                final_path=initial_image_path,
                outcome=GuardOutcome(
                    ran=True,
                    verdict="skipped-no-detector",
                    defects_found=[],
                    retries_used=0,
                    attempts=1,
                ),
            )

        if not result.defect:
            return GuardApplyResult(
                final_path=initial_image_path,
                outcome=GuardOutcome(
                    ran=True,
                    verdict="clean",
                    defects_found=[],
                    retries_used=0,
                    attempts=1,
                ),
            )

        # Defect detected — enter retry loop.
        logger.info(
            "Anatomy defect detected on initial image: %s. Retrying (up to %d).",
            result.issues,
            self._retries,
        )
        current_path = initial_image_path
        last_issues: list[str] = list(result.issues)
        retries_done = 0

        for attempt in range(1, self._retries + 1):
            new_seed = retry_seed(base_seed, attempt)
            logger.info("Anatomy retry %d/%d with seed %d.", attempt, self._retries, new_seed)
            try:
                current_path = generate_fn(new_seed)
            except Exception as gen_exc:
                logger.warning("Anatomy retry %d generation failed: %s.", attempt, gen_exc)
                break

            retries_done = attempt

            try:
                retry_result = detector.detect(current_path)
            except Exception as det_exc:
                logger.warning(
                    "Anatomy detector failed on retry %d (%s: %s); keeping result.",
                    attempt,
                    type(det_exc).__name__,
                    det_exc,
                )
                return GuardApplyResult(
                    final_path=current_path,
                    outcome=GuardOutcome(
                        ran=True,
                        verdict="skipped-no-detector",
                        defects_found=[],
                        retries_used=retries_done,
                        attempts=1 + retries_done,
                    ),
                )

            if not retry_result.defect:
                logger.info("Anatomy guard: clean on retry %d.", attempt)
                return GuardApplyResult(
                    final_path=current_path,
                    outcome=GuardOutcome(
                        ran=True,
                        verdict="clean",
                        defects_found=[],
                        retries_used=retries_done,
                        attempts=1 + retries_done,
                    ),
                )

            last_issues = list(retry_result.issues)
            logger.info("Still defective on retry %d: %s.", attempt, last_issues)

        # All retries exhausted — still defective.
        logger.warning(
            "Anatomy guard: flagging result after %d retries. Last issues: %s.",
            retries_done,
            last_issues,
        )
        return GuardApplyResult(
            final_path=current_path,
            outcome=GuardOutcome(
                ran=True,
                verdict="flagged",
                defects_found=last_issues,
                retries_used=retries_done,
                attempts=1 + retries_done,
            ),
        )


# ---------------------------------------------------------------------------
# Return type for apply_guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardApplyResult:
    """Result of AnatomyGuard.apply_guard().

    Why: A typed pair (path, outcome) is safer than a bare tuple and signals
         intent clearly to callers.
    What: final_path is the path to the best/last generated image (may be the
          same as the initial image if no retries were needed or if the
          detector was unavailable). outcome carries the full guard verdict.
    Test: Instantiate; assert .final_path and .outcome are accessible.
    """

    final_path: Path
    outcome: GuardOutcome


# ---------------------------------------------------------------------------
# Type alias for the generate callback passed to apply_guard
# ---------------------------------------------------------------------------

#: Callable(seed: int) -> Path — must generate one image with the given seed
#: and return the path to the saved PNG. Used by apply_guard for retries.
from collections.abc import Callable  # noqa: E402

AnatomyGenerateFn = Callable[[int], Path]
