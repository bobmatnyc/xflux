"""Offline tests for the prompt token-limit guard (issue #114).

No network, no model download, no mflux, no transformers: every tokenizer here
is a whitespace-splitting fake that duck-types the two attributes
xgen.prompt_limits actually reads (``.tokenizer`` and ``.max_length``).

Covers:
  - a prompt under the limit: unchanged, no warning, no truncation record
  - a prompt over the limit: warned on the logging channel that reaches stderr,
    counted with the model's own tokenizer, both prompts kept in the sidecar
  - the no-tokenizer-available fallback: "unknown", never a false "not truncated"
  - end-to-end through MFluxImageGenerator.generate(), sidecar included
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.models import GenerationRequest
from xgen.prompt_limits import (
    EncoderPromptLength,
    PromptLengthReport,
    check_prompt_length,
    format_truncation_warning,
    inspect_prompt,
    prompt_length_fields,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeHFTokenizer:
    """Whitespace tokenizer standing in for a Hugging Face tokenizer.

    One token per word plus an optional trailing special token, so token counts
    in these tests are exactly predictable.  Records every call so a test can
    assert the inspection asked for an UNtruncated encoding.
    """

    _SPECIAL_ID = 0
    _SPECIAL_WORD = "</s>"

    def __init__(self) -> None:
        self._by_word: dict[str, int] = {}
        self._by_id: dict[int, str] = {self._SPECIAL_ID: self._SPECIAL_WORD}
        self.calls: list[dict[str, Any]] = []

    def _token_id(self, word: str) -> int:
        if word not in self._by_word:
            new_id = len(self._by_id)
            self._by_word[word] = new_id
            self._by_id[new_id] = word
        return self._by_word[word]

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        self.calls.append({"text": text, **kwargs})
        ids = [self._token_id(w) for w in text.split()]
        if kwargs.get("add_special_tokens", True):
            ids.append(self._SPECIAL_ID)
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        words = [self._by_id[i] for i in ids]
        if skip_special_tokens:
            words = [w for w in words if w != self._SPECIAL_WORD]
        return " ".join(words)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        return "CHAT PREAMBLE " + messages[0]["content"]


def _wrapper(
    max_length: int,
    *,
    add_special_tokens: bool = True,
    template: str | None = None,
    use_chat_template: bool = False,
    tokenizer: FakeHFTokenizer | None = None,
) -> SimpleNamespace:
    """Return a stand-in for one mflux LanguageTokenizer wrapper."""
    return SimpleNamespace(
        tokenizer=tokenizer if tokenizer is not None else FakeHFTokenizer(),
        max_length=max_length,
        add_special_tokens=add_special_tokens,
        template=template,
        use_chat_template=use_chat_template,
        chat_template_kwargs={},
    )


def _flux_shaped_model(t5_limit: int = 512, clip_limit: int = 77) -> SimpleNamespace:
    """Return a model exposing the two-encoder tokenizer dict FLUX loads."""
    return SimpleNamespace(tokenizers={"clip": _wrapper(clip_limit), "t5": _wrapper(t5_limit)})


def _words(n: int, word: str = "fox") -> str:
    return " ".join([word] * n)


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


class TestEncoderPromptLength:
    """truncated / discarded derive from tokens vs limit, never guessed."""

    def test_fits_reports_no_discard(self) -> None:
        e = EncoderPromptLength(name="t5", tokens=100, limit=512)
        assert e.truncated is False
        assert e.discarded == 0

    def test_exact_limit_is_not_truncation(self) -> None:
        """Why: 512 tokens fit in a 512-token encoder; only 513 is a cut."""
        e = EncoderPromptLength(name="t5", tokens=512, limit=512)
        assert e.truncated is False
        assert e.discarded == 0

    def test_over_limit_reports_the_tail(self) -> None:
        e = EncoderPromptLength(name="t5", tokens=1578, limit=512)
        assert e.truncated is True
        assert e.discarded == 1066
        assert e.to_dict() == {
            "tokens": 1578,
            "limit": 512,
            "truncated": True,
            "discarded": 1066,
        }


class TestPromptLengthReport:
    """The primary encoder is the one with the largest limit."""

    def test_primary_is_the_widest_encoder(self) -> None:
        report = PromptLengthReport(
            encoders=(
                EncoderPromptLength(name="t5", tokens=800, limit=512),
                EncoderPromptLength(name="clip", tokens=800, limit=77),
            )
        )
        assert report.primary is not None
        assert report.primary.name == "t5"

    def test_truncated_is_true_when_any_encoder_cut(self) -> None:
        report = PromptLengthReport(
            encoders=(
                EncoderPromptLength(name="t5", tokens=100, limit=512),
                EncoderPromptLength(name="clip", tokens=100, limit=77),
            )
        )
        assert report.truncated is True

    def test_empty_report_has_no_primary(self) -> None:
        report = PromptLengthReport(encoders=())
        assert report.primary is None
        assert report.truncated is False


# ---------------------------------------------------------------------------
# Requirement 1 — count with the model's real tokenizer
# ---------------------------------------------------------------------------


class TestInspectPrompt:
    """Token counts and limits come from the model, nothing is hardcoded."""

    def test_counts_with_each_encoder_and_orders_by_limit(self) -> None:
        model = _flux_shaped_model()
        report = inspect_prompt(model, _words(600))

        assert report is not None
        assert [e.name for e in report.encoders] == ["t5", "clip"]
        # 600 words + 1 special token.
        assert [e.tokens for e in report.encoders] == [601, 601]
        assert [e.limit for e in report.encoders] == [512, 77]

    def test_limit_is_read_from_the_model_not_hardcoded(self) -> None:
        """Why: schnell truncates at 256 and ERNIE at 2048; 512 is not global."""
        schnell = SimpleNamespace(tokenizers={"t5": _wrapper(256), "clip": _wrapper(77)})
        report = inspect_prompt(schnell, _words(300))
        assert report is not None
        assert report.primary is not None
        assert report.primary.limit == 256
        assert report.primary.truncated is True

        ernie = SimpleNamespace(tokenizers={"ernie": _wrapper(2048)})
        long_report = inspect_prompt(ernie, _words(300))
        assert long_report is not None
        assert long_report.truncated is False

    def test_encoding_is_requested_untruncated_and_quietly(self) -> None:
        """Why: truncation=True is precisely what hides the real length, and
        transformers' own warning would double up on ours."""
        wrapper = _wrapper(512)
        inspect_prompt(SimpleNamespace(tokenizers={"t5": wrapper}), _words(10))

        call = wrapper.tokenizer.calls[0]
        assert call["truncation"] is False
        assert call["padding"] is False
        assert call["verbose"] is False

    def test_encoded_prompt_is_the_text_that_survived(self) -> None:
        model = SimpleNamespace(tokenizers={"t5": _wrapper(5)})
        report = inspect_prompt(model, "one two three four five six seven")

        assert report is not None
        assert report.encoded_prompt == "one two three four five"

    def test_template_is_counted_because_mflux_applies_it(self) -> None:
        """Why: a template's own tokens consume the budget too."""
        plain = _wrapper(512)
        templated = _wrapper(512, template="A B C {}")

        bare = inspect_prompt(SimpleNamespace(tokenizers={"t5": plain}), _words(10))
        wrapped = inspect_prompt(SimpleNamespace(tokenizers={"t5": templated}), _words(10))

        assert bare is not None and wrapped is not None
        assert wrapped.encoders[0].tokens == bare.encoders[0].tokens + 3

    def test_chat_template_is_counted(self) -> None:
        chat = _wrapper(512, use_chat_template=True)
        report = inspect_prompt(SimpleNamespace(tokenizers={"t5": chat}), _words(10))
        assert report is not None
        # "CHAT PREAMBLE " adds two words to the ten-word prompt.
        assert report.encoders[0].tokens == 13


# ---------------------------------------------------------------------------
# Requirement 4 (part) — the documented no-tokenizer fallback
# ---------------------------------------------------------------------------


class TestNoTokenizerFallback:
    """When the encoders cannot be inspected, say "unknown" — never "fine"."""

    def test_model_without_tokenizers_returns_none(self) -> None:
        assert inspect_prompt(SimpleNamespace(), _words(5000)) is None

    def test_empty_tokenizer_dict_returns_none(self) -> None:
        assert inspect_prompt(SimpleNamespace(tokenizers={}), _words(5000)) is None

    def test_magicmock_model_returns_none(self) -> None:
        """Why: the offline test suite drives generate() with MagicMock models;
        the guard must degrade to "unknown" rather than invent a count."""
        assert inspect_prompt(MagicMock(), _words(5000)) is None

    def test_unusable_max_length_is_skipped(self) -> None:
        bad = _wrapper(512)
        bad.max_length = "512"
        assert inspect_prompt(SimpleNamespace(tokenizers={"t5": bad}), _words(5000)) is None

    def test_raising_tokenizer_is_skipped_not_propagated(self) -> None:
        """Why: a diagnostic must never be the reason a generation fails."""
        broken = SimpleNamespace(max_length=512, tokenizer=MagicMock(side_effect=RuntimeError))
        good = _wrapper(77)
        report = inspect_prompt(
            SimpleNamespace(tokenizers={"t5": broken, "clip": good}), _words(200)
        )
        assert report is not None
        assert [e.name for e in report.encoders] == ["clip"]

    def test_sidecar_fields_report_unknown_not_false(self) -> None:
        assert prompt_length_fields(None) == {
            "prompt_truncated": None,
            "prompt_tokens": None,
            "prompt_encoded": None,
        }


# ---------------------------------------------------------------------------
# Requirement 2 — warn on stderr
# ---------------------------------------------------------------------------


class TestFormatTruncationWarning:
    """The warning names the limit, the count, the loss, and the cut point."""

    def test_names_limit_count_loss_and_cut_point(self) -> None:
        model = SimpleNamespace(tokenizers={"t5": _wrapper(5), "clip": _wrapper(2)})
        report = inspect_prompt(model, "one two three four five six seven eight")
        assert report is not None

        text = format_truncation_warning(report, "dev")

        assert "9 t5 tokens" in text  # 8 words + special
        assert "at most 5" in text
        assert "4 tokens" in text
        assert "'dev'" in text
        assert "one two three four five" in text
        assert "clip encodes only the first 2 tokens" in text

    def test_secondary_only_truncation_still_reported(self) -> None:
        """CLIP cuts at 77 long before T5 cuts at 512 — that must still surface."""
        model = SimpleNamespace(tokenizers={"t5": _wrapper(512), "clip": _wrapper(4)})
        report = inspect_prompt(model, _words(10))
        assert report is not None

        text = format_truncation_warning(report, "dev")
        assert "clip encodes only the first 4 tokens" in text


class TestCheckPromptLength:
    """check_prompt_length warns exactly when something was dropped."""

    def test_under_limit_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.WARNING, logger="xgen.prompt_limits")
        report = check_prompt_length(_flux_shaped_model(), _words(20), "dev")

        assert report is not None
        assert report.truncated is False
        assert report.encoded_prompt is None
        assert caplog.records == []

    def test_over_limit_warns_once_at_warning_level(self, caplog: pytest.LogCaptureFixture) -> None:
        """Why: WARNING reaches stderr through logging's last-resort handler,
        so the message is visible in ordinary CLI use with no verbose flag."""
        caplog.set_level(logging.WARNING, logger="xgen.prompt_limits")
        report = check_prompt_length(_flux_shaped_model(), _words(600), "dev")

        assert report is not None
        assert report.truncated is True
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        message = caplog.records[0].getMessage()
        assert "601 t5 tokens" in message
        assert "at most 512" in message
        assert "89 tokens" in message

    def test_no_tokenizers_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.WARNING, logger="xgen.prompt_limits")
        assert check_prompt_length(SimpleNamespace(), _words(5000), "dev") is None
        assert caplog.records == []


# ---------------------------------------------------------------------------
# Requirement 3 — the sidecar records what was actually sent
# ---------------------------------------------------------------------------


class TestPromptLengthFields:
    """Sidecar keys keep the original prompt AND what the encoder saw."""

    def test_untruncated_shape(self) -> None:
        report = check_prompt_length(_flux_shaped_model(), _words(20), "dev")
        fields = prompt_length_fields(report)

        assert fields["prompt_truncated"] is False
        assert fields["prompt_encoded"] is None
        tokens = fields["prompt_tokens"]
        assert isinstance(tokens, dict)
        assert tokens["t5"] == {"tokens": 21, "limit": 512, "truncated": False, "discarded": 0}

    def test_truncated_shape_records_both_counts(self) -> None:
        report = check_prompt_length(_flux_shaped_model(), _words(600), "dev")
        fields = prompt_length_fields(report)

        assert fields["prompt_truncated"] is True
        tokens = fields["prompt_tokens"]
        assert isinstance(tokens, dict)
        assert tokens["t5"] == {
            "tokens": 601,
            "limit": 512,
            "truncated": True,
            "discarded": 89,
        }
        assert tokens["clip"]["truncated"] is True
        encoded = fields["prompt_encoded"]
        assert isinstance(encoded, str)
        assert len(encoded.split()) == 512

    def test_fields_are_json_serialisable(self) -> None:
        report = check_prompt_length(_flux_shaped_model(), _words(600), "dev")
        assert json.loads(json.dumps(prompt_length_fields(report)))["prompt_truncated"] is True


# ---------------------------------------------------------------------------
# End to end through the generator (still fully offline)
# ---------------------------------------------------------------------------


def _mflux_module_patch(model: Any) -> dict[str, Any]:
    """Return the sys.modules patch that makes generate() run without mflux."""
    mock_cls = MagicMock(return_value=model)
    mock_model_config = MagicMock()
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.txt2img": MagicMock(),
        "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
    }


def _fake_flux_model(tokenizers: dict[str, Any] | None) -> MagicMock:
    """Return a MagicMock Flux1 instance that also carries real tokenizers."""
    model = MagicMock()
    generated = MagicMock()
    generated.image = MagicMock(spec=["save"])
    model.generate_image.return_value = generated
    if tokenizers is None:
        del model.tokenizers
    else:
        model.tokenizers = tokenizers
    return model


class TestGeneratorSidecar:
    """MFluxImageGenerator writes the truncation record and warns on stderr."""

    def _run(
        self, tmp_path: Path, prompt: str, tokenizers: dict[str, Any] | None
    ) -> dict[str, Any]:
        from xgen.generators.image import MFluxImageGenerator

        model = _fake_flux_model(tokenizers)
        req = GenerationRequest(prompt=prompt, output_dir=tmp_path, metadata=True)
        gen = MFluxImageGenerator()
        with patch.dict("sys.modules", _mflux_module_patch(model)):
            result = gen.generate(req)
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert isinstance(sidecar, dict)
        return sidecar

    def test_short_prompt_leaves_no_truncation_record(self, tmp_path: Path) -> None:
        sidecar = self._run(tmp_path, _words(20), {"t5": _wrapper(512), "clip": _wrapper(77)})

        assert sidecar["prompt"] == _words(20)
        assert sidecar["prompt_truncated"] is False
        assert sidecar["prompt_encoded"] is None

    def test_long_prompt_records_original_and_encoded(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Why: #114 — the sidecar recorded the full prompt as the one used."""
        caplog.set_level(logging.WARNING, logger="xgen.prompt_limits")
        prompt = _words(600)
        sidecar = self._run(tmp_path, prompt, {"t5": _wrapper(512), "clip": _wrapper(77)})

        # The user's prompt is still there, unmodified...
        assert sidecar["prompt"] == prompt
        # ...alongside an explicit record of what the encoder actually saw.
        assert sidecar["prompt_truncated"] is True
        assert sidecar["prompt_tokens"]["t5"]["tokens"] == 601
        assert sidecar["prompt_tokens"]["t5"]["limit"] == 512
        assert sidecar["prompt_tokens"]["t5"]["discarded"] == 89
        assert len(sidecar["prompt_encoded"].split()) == 512
        warnings = [r for r in caplog.records if r.name == "xgen.prompt_limits"]
        assert len(warnings) == 1
        assert "at most 512" in warnings[0].getMessage()

    def test_no_tokenizers_records_unknown(self, tmp_path: Path) -> None:
        sidecar = self._run(tmp_path, _words(600), None)

        assert sidecar["prompt"] == _words(600)
        assert sidecar["prompt_truncated"] is None
        assert sidecar["prompt_tokens"] is None
