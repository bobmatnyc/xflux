"""Pre-flight prompt-length inspection against a model's real text encoders.

Why: mflux tokenizes every prompt with ``truncation=True`` and an explicit
     ``max_length`` (mflux/models/common/tokenizer/tokenizer.py:98-107).  The
     transformers "sequence length is longer than…" warning only fires when
     ``max_length is None`` (tokenization_utils_base.py), so that call shape
     defeats it: the tail of an over-long prompt is dropped and nothing is
     printed on any channel.  Issue #114 measured 36-69% of real prompts
     discarded in silence, with the JSON sidecar still recording the full
     untruncated string as the prompt "actually used".  xgen owns the
     user-facing contract, so xgen is the layer that has to report the cut.
What: ``check_prompt_length(model, prompt, model_name)`` counts the prompt
      with each of the model's OWN loaded tokenizers, compares against each
      encoder's effective limit, logs a stderr warning when anything was cut,
      and returns a ``PromptLengthReport``.  ``prompt_length_fields(report)``
      turns that report into the sidecar keys ``prompt_truncated`` /
      ``prompt_tokens`` / ``prompt_encoded``.  Nothing here imports mflux or
      transformers — the model object is duck-typed, so the module is safe to
      import at CLI start-up and in an environment with no mflux installed.
Test: tests/test_prompt_limits.py — under-limit prompt (no warning, no
      truncation record), over-limit prompt (warning names limit/count/tail,
      sidecar records both prompts), and the no-tokenizer fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

#: How many trailing characters of the surviving text the warning quotes so the
#: user can see exactly which of their prompt blocks fell off the end.
_CUT_POINT_CHARS = 60


@dataclass(frozen=True)
class EncoderPromptLength:
    """Token count and limit for one named text encoder.

    Why: FLUX feeds the same prompt to two encoders with very different limits
         (T5 512, CLIP 77), so a single number cannot describe the cut.  One
         record per encoder keeps the report honest for any model.
    What: ``name`` is mflux's key for the encoder ("t5", "clip", "qwen", …);
          ``tokens`` is the untruncated count; ``limit`` is the effective
          ``max_length`` that encoder tokenizes with.
    Test: tests/test_prompt_limits.py::TestEncoderPromptLength.
    """

    name: str
    tokens: int
    limit: int

    @property
    def truncated(self) -> bool:
        """True when the prompt did not fit this encoder."""
        return self.tokens > self.limit

    @property
    def discarded(self) -> int:
        """Number of tokens dropped from the tail (0 when it fitted)."""
        return max(0, self.tokens - self.limit)

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-serialisable sidecar form of this record."""
        return {
            "tokens": self.tokens,
            "limit": self.limit,
            "truncated": self.truncated,
            "discarded": self.discarded,
        }


@dataclass(frozen=True)
class PromptLengthReport:
    """What every text encoder on one model made of a single prompt.

    Why: The sidecar and the stderr warning need the same facts, and both need
         to distinguish "measured, fitted" from "measured, was cut".  A single
         value object carries both so the two surfaces cannot disagree.
    What: ``encoders`` holds one record per measurable encoder, ordered by
          descending limit — so ``encoders[0]`` is the primary encoder that
          carries the compositional detail (T5 on FLUX).  ``encoded_prompt`` is
          the text that actually reached that primary encoder, decoded back
          from the tokens it kept; it is None when nothing was truncated.
    Test: tests/test_prompt_limits.py::TestPromptLengthReport.
    """

    encoders: tuple[EncoderPromptLength, ...]
    encoded_prompt: str | None = None

    @property
    def truncated(self) -> bool:
        """True when ANY encoder dropped part of the prompt."""
        return any(e.truncated for e in self.encoders)

    @property
    def primary(self) -> EncoderPromptLength | None:
        """The encoder with the largest limit, or None when nothing measured."""
        return self.encoders[0] if self.encoders else None

    def to_dict(self) -> dict[str, object]:
        """Return {encoder_name: record} for the sidecar's prompt_tokens key."""
        return {e.name: e.to_dict() for e in self.encoders}


def prompt_length_fields(report: PromptLengthReport | None) -> dict[str, object]:
    """Return the sidecar keys describing prompt truncation.

    Why: The sidecar is the artifact a user consults to reconstruct a run.
         Before #114 it recorded the full submitted prompt under ``prompt``
         with a comment calling it the prompt actually used, which contradicted
         what the encoder saw.  ``prompt`` keeps its meaning (the effective
         prompt the user asked for) and these three keys record what was
         actually encoded, so the record no longer contradicts itself.
    What: Returns ``prompt_truncated`` (bool, or None when the encoders could
          not be inspected — never False, which would be an unearned claim),
          ``prompt_tokens`` (per-encoder counts and limits, or None), and
          ``prompt_encoded`` (the text the primary encoder actually saw, set
          only when truncation occurred).
    Test: prompt_length_fields(None)["prompt_truncated"] is None.
          A report with no truncation gives prompt_truncated False and
          prompt_encoded None.
    """
    if report is None:
        return {"prompt_truncated": None, "prompt_tokens": None, "prompt_encoded": None}
    return {
        "prompt_truncated": report.truncated,
        "prompt_tokens": report.to_dict(),
        "prompt_encoded": report.encoded_prompt,
    }


def format_truncation_warning(report: PromptLengthReport, model_name: str) -> str:
    """Build the stderr warning text for a truncated prompt.

    Why: Naming the text at the cut point is what would have surfaced #114 on
         the first run instead of the ninth — the user sees which of their
         prompt blocks fell off the end, not just that a number was exceeded.
    What: Reports the primary encoder's count, limit, discarded count and
          percentage, quotes the tail of the surviving text, and appends one
          line per secondary encoder that was also cut.  Caller is responsible
          for only calling this when report.truncated is True.
    Test: tests/test_prompt_limits.py::TestFormatTruncationWarning — the text
          contains the count, the limit, the discarded count and the tail.
    """
    primary = report.primary
    if primary is None or not primary.truncated:
        # Only a secondary encoder was cut (e.g. CLIP but not T5).
        cut = [e for e in report.encoders if e.truncated]
        lines = [f"xflux: warning: prompt exceeds a text-encoder limit for model {model_name!r}."]
        lines += [
            f"  {e.name} encodes only the first {e.limit} tokens "
            f"({e.tokens} submitted, {e.discarded} discarded)."
            for e in cut
        ]
        return "\n".join(lines)

    pct = round(100 * primary.discarded / primary.tokens)
    lines = [
        f"xflux: warning: prompt is {primary.tokens} {primary.name} tokens; "
        f"model {model_name!r} encodes at most {primary.limit}.",
        f"  {primary.discarded} tokens ({pct}%) were discarded — "
        "text at the END of the prompt had no effect on the image.",
    ]
    if report.encoded_prompt:
        tail = report.encoded_prompt[-_CUT_POINT_CHARS:].replace("\n", " ").strip()
        lines.append(f'  The prompt was cut just after: "…{tail}"')
    for e in report.encoders[1:]:
        if e.truncated:
            lines.append(
                f"  Also: {e.name} encodes only the first {e.limit} tokens "
                f"({e.discarded} discarded)."
            )
    return "\n".join(lines)


def check_prompt_length(
    model: Any,
    prompt: str,
    model_name: str,
) -> PromptLengthReport | None:
    """Measure prompt against a loaded model's encoders and warn if it is cut.

    Why: This is the one call sites need.  It runs AFTER the model is loaded
         (so it reuses the tokenizers mflux already holds — no extra download,
         no network, no import-time cost) but BEFORE generate_image, so the
         warning arrives before a multi-minute generation rather than after.
    What: Returns None when the model exposes no inspectable tokenizer — the
          documented fallback, which records "unknown" in the sidecar rather
          than asserting the prompt fitted.  Otherwise returns the report and,
          when anything was truncated, logs format_truncation_warning() at
          WARNING level (Python's last-resort handler puts that on stderr, so
          it is visible in ordinary CLI use with no verbose flag).  Any failure
          inside the inspection is swallowed at DEBUG — a diagnostic must never
          be the reason a generation fails.
    Test: tests/test_prompt_limits.py::TestCheckPromptLength — an over-limit
          prompt warns once and reports truncated; an under-limit prompt warns
          not at all; a model with no tokenizers returns None.
    """
    report = inspect_prompt(model, prompt)
    if report is not None and report.truncated:
        logger.warning("%s", format_truncation_warning(report, model_name))
    return report


def inspect_prompt(model: Any, prompt: str) -> PromptLengthReport | None:
    """Count prompt tokens with every text encoder the model has loaded.

    Why: Only the model's own tokenizer can answer this — a character or word
         estimate is wrong by a factor that varies with the prompt (issue #114
         measured 803 T5 tokens for a 473-word prompt, and 961 for a 587-word
         one).  mflux stores the loaded wrappers on ``model.tokenizers`` and
         has already applied the per-model override
         (``ModelConfig.max_sequence_length`` → ``tokenizer.max_length``,
         flux_initializer.py:173), so ``max_length`` on each wrapper IS the
         value that encoder truncates at: 512 for FLUX.1-dev, 256 for schnell,
         77 for CLIP, 2048 for ERNIE.  Nothing is hardcoded here.
    What: Duck-types ``model.tokenizers`` as ``{name: wrapper}`` where wrapper
          has ``.tokenizer`` (a Hugging Face tokenizer), ``.max_length`` and
          optionally ``.template`` / ``.use_chat_template`` (which mflux
          applies to the prompt before tokenizing — mirrored here so the count
          matches).  Encoders whose limit or tokenizer cannot be read are
          skipped; when none can be read the function returns None.  Encoders
          are ordered by descending limit.
    Test: tests/test_prompt_limits.py::TestInspectPrompt — a fake two-encoder
          model reproduces the FLUX shape; a model without .tokenizers, an
          empty dict, and a wrapper with a non-integer max_length all give None.
    """
    tokenizers = getattr(model, "tokenizers", None)
    if not isinstance(tokenizers, dict) or not tokenizers:
        return None

    measured: list[tuple[EncoderPromptLength, Any, list[int]]] = []
    for raw_name, wrapper in tokenizers.items():
        limit = _encoder_limit(wrapper)
        if limit is None:
            continue
        ids = _encode_untruncated(wrapper, prompt)
        if ids is None:
            continue
        measured.append(
            (EncoderPromptLength(name=str(raw_name), tokens=len(ids), limit=limit), wrapper, ids)
        )

    if not measured:
        return None

    measured.sort(key=lambda item: item[0].limit, reverse=True)
    encoders = tuple(item[0] for item in measured)

    encoded_prompt: str | None = None
    primary, primary_wrapper, primary_ids = measured[0]
    if primary.truncated:
        encoded_prompt = _decode(primary_wrapper, primary_ids[: primary.limit])

    return PromptLengthReport(encoders=encoders, encoded_prompt=encoded_prompt)


def _encoder_limit(wrapper: Any) -> int | None:
    """Return the effective max_length of one tokenizer wrapper, or None."""
    limit = getattr(wrapper, "max_length", None)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        return None
    return limit


def _apply_template(wrapper: Any, prompt: str) -> str:
    """Return the prompt as mflux's LanguageTokenizer would format it.

    Why: Some encoders (FLUX.2's Qwen2 tokenizer, Qwen-Image) wrap the prompt
         in a template or chat template before tokenizing.  Counting the bare
         prompt would under-report by the template's own token cost, which is
         exactly the kind of approximation #114 says not to make.
    What: Mirrors mflux LanguageTokenizer.tokenize — ``template.format(p)``
          when a template string is set, else apply_chat_template when
          use_chat_template is on, else the prompt unchanged.
    Test: Covered by tests/test_prompt_limits.py::TestInspectPrompt's
          templated-encoder case.
    """
    template = getattr(wrapper, "template", None)
    if isinstance(template, str) and template:
        return template.format(prompt)
    if getattr(wrapper, "use_chat_template", False):
        kwargs = getattr(wrapper, "chat_template_kwargs", None) or {}
        formatted = wrapper.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        return str(formatted)
    return prompt


def _encode_untruncated(wrapper: Any, prompt: str) -> list[int] | None:
    """Tokenize prompt with no truncation and return the raw ids, or None.

    Why: The whole point is to learn how long the prompt REALLY is, which is
         the one thing mflux's ``truncation=True`` call can never report.
         ``verbose=False`` keeps transformers' own (differently-guarded)
         length warning off the console so the user sees one clear message,
         not two half-messages.
    What: Calls the Hugging Face tokenizer directly with truncation=False and
          padding=False, honouring the wrapper's add_special_tokens setting so
          the count matches what mflux would have produced.  Returns None on
          any failure — a tokenizer that cannot answer is reported as "unknown"
          rather than guessed at.
    Test: Covered by tests/test_prompt_limits.py — a raising tokenizer is
          skipped rather than propagated.
    """
    hf = getattr(wrapper, "tokenizer", None)
    if hf is None:
        return None
    try:
        text = _apply_template(wrapper, prompt)
        encoded = hf(
            text,
            truncation=False,
            padding=False,
            add_special_tokens=bool(getattr(wrapper, "add_special_tokens", True)),
            return_attention_mask=False,
            verbose=False,
        )
        ids = encoded["input_ids"]
        return [int(i) for i in ids]
    except Exception:  # a diagnostic must never abort a generation
        logger.debug("prompt-length inspection failed for one encoder", exc_info=True)
        return None


def _decode(wrapper: Any, ids: list[int]) -> str | None:
    """Decode kept token ids back to text, or None when the tokenizer refuses."""
    try:
        return str(wrapper.tokenizer.decode(ids, skip_special_tokens=True))
    except Exception:  # a diagnostic must never abort a generation
        logger.debug("decoding the encoded prompt failed", exc_info=True)
        return None
