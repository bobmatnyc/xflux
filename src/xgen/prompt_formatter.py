"""Per-model prompt formatting layer.

Why: Different models were trained on different prompt formats. Ideogram-4 was
     trained on structured JSON captions; passing it plain text reduces quality
     and increases safety-filter false positives (mflux emits this warning verbatim).
     This module centralises the per-model transformation so both the image
     generator and the video keyframe path are model-agnostic — callers just
     call format_prompt(prompt, style) and receive the right shape.
What: PromptStyle is a string Literal ("passthrough" | "ideogram"). format_prompt
     dispatches to the appropriate formatter. The ideogram formatter produces a
     minimal valid Ideogram-4 JSON-caption dict (high_level_description +
     compositional_deconstruction).  The passthrough formatter is the identity.
     All transformations are deterministic: the same input always produces the
     same output with no randomness or external calls.
Test: Call format_prompt("a red fox in snow", "ideogram"); assert result is a dict
     with key "high_level_description" equal to the input string.
     Call format_prompt("a red fox in snow", "passthrough"); assert result == prompt.
     Call format_prompt("x", "passthrough"); assert result == "x" (str, not dict).
"""

from __future__ import annotations

import json
from typing import Any, Literal

# Supported prompt-style names.  "passthrough" is the identity transformation;
# "ideogram" converts plain text to the JSON-caption dict Ideogram-4 expects.
PromptStyle = Literal["passthrough", "ideogram"]


def dispatch_prompt_text(dispatch_prompt: str | dict[str, Any]) -> str:
    """Return the exact string a text encoder tokenizes for this dispatch prompt.

    Why: format_prompt returns a dict for the ideogram style, and mflux accepts
         it — but anything that needs to MEASURE the prompt (the #114 pre-flight
         token-length check) needs the string the encoder actually sees, not the
         dict.  mflux's Ideogram4PreparedPrompt.prepare serializes a dict caption
         with json.dumps(..., ensure_ascii=False, separators=(",", ":")) before
         tokenizing, so reproducing that exact call is what makes the measured
         token count match the real one.  Guessing (str(), or json.dumps with
         default separators) inflates the count by every dropped space.
    What: Passes a str through unchanged; serializes a dict with mflux's exact
          json.dumps arguments.
    Test: dispatch_prompt_text("a fox") == "a fox".
          dispatch_prompt_text({"a": 1, "b": 2}) == '{"a":1,"b":2}' — no spaces
          after the separators, matching mflux.
    """
    if isinstance(dispatch_prompt, str):
        return dispatch_prompt
    return json.dumps(dispatch_prompt, ensure_ascii=False, separators=(",", ":"))


def format_prompt(prompt: str, style: PromptStyle) -> str | dict[str, Any]:
    """Format a prompt according to the given style.

    Why: Centralises per-model prompt shaping so neither the generator nor the
         CLI contains model-specific branches.
    What: Dispatches to _format_ideogram when style=="ideogram", otherwise
          returns the prompt string verbatim ("passthrough" is the identity).
    Test: See module docstring examples.
    """
    if style == "ideogram":
        return _format_ideogram(prompt)
    # "passthrough" (and any future unrecognised style) — return verbatim.
    return prompt


def _format_ideogram(prompt: str) -> dict[str, Any]:
    """Convert plain text to the minimal valid Ideogram-4 JSON-caption dict.

    Why: Ideogram 4 was trained on structured JSON captions. Plain-text prompts
         trigger mflux's built-in warning ("Ideogram 4 was trained on structured
         JSON captions; plain text may reduce quality and increase safety-filter
         false positives") and can degrade output quality.  Wrapping the prompt
         in the structured format silences the warning and honours the training
         distribution.
    What: Produces the minimal schema-compliant caption dict:
         - high_level_description: the prompt verbatim.
         - compositional_deconstruction.background: the prompt verbatim.
         - compositional_deconstruction.elements: one "obj" element with bbox
           [100, 100, 900, 900] (y_min, x_min, y_max, x_max in [0, 1000])
           covering approximately 80% of the canvas and desc set to the prompt.
         Key order follows the schema verifier's expectations:
         root → (high_level_description, compositional_deconstruction);
         compositional_deconstruction → (background, elements);
         element → (type, bbox, desc).
         The transform is purely structural — it never infers, expand, or rewrites
         the user's words.
    Test: Call with "a red fox in snow"; assert result["high_level_description"]
          == "a red fox in snow".  Assert "compositional_deconstruction" in result.
          Assert result["compositional_deconstruction"]["elements"][0]["type"] == "obj".
    """
    return {
        "high_level_description": prompt,
        "compositional_deconstruction": {
            "background": prompt,
            "elements": [
                {
                    "type": "obj",
                    "bbox": [100, 100, 900, 900],
                    "desc": prompt,
                }
            ],
        },
    }
