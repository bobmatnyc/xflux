"""Content-Type header parsing shared by the API guards and the cloud providers.

Why: Two independent layers have to read a Content-Type correctly — the request
     guards in `xgen.api.deps` (what shape did the CLIENT send?) and the cloud
     provider response readers in `xgen.providers.*` (what shape did the REMOTE
     SERVER send?). Both need the same RFC 9110 8.3.1 case-insensitive
     comparison, and neither may reach into the other: importing ANY `xgen.api.*`
     module runs `xgen/api/__init__.py`, which eagerly builds the FastAPI app,
     whose routers import `xgen.providers.registry` — so a provider importing
     `xgen.api.deps` would close a runtime import cycle. This module depends on
     nothing inside xgen, so both sides can import it freely. (`xgen.api.schemas`
     was that cycle until GenerateRequest moved to `xgen.generate_request`.)
What: `raw_media_type` (type/subtype, casing intact) and `parsed_media_type`
     (the same segment lowercased). Nothing here decides POLICY — whether a
     media type should be compared by equality or by prefix belongs to the caller,
     because those callers want different things (see `xgen.api.deps`).
Test: TestParsedMediaType in tests/test_generate_api.py.
"""

from __future__ import annotations


def raw_media_type(content_type_header: str) -> str:
    """Return the type/subtype segment of a Content-Type header, casing intact.

    Why: The casing of the media type is itself a fact the upload guard has to
         report on, so one helper isolates the segment WITHOUT normalising it —
         `parsed_media_type` then lowercases that same segment. Splitting on the
         first ';' is exact: RFC 9110 8.3 defines the media type as
         `type "/" subtype`, neither of which may contain ';'.
    What: Returns everything before the first ';', stripped of surrounding
         whitespace. Parameters (including `boundary`) are dropped, never
         rewritten.
    Test: Covered through parsed_media_type — see TestParsedMediaType in
         tests/test_generate_api.py.
    """
    return content_type_header.split(";", 1)[0].strip()


def parsed_media_type(content_type_header: str) -> str:
    """Return a Content-Type header's media type, lowercased, parameters dropped.

    Why: HTTP media types are case-INSENSITIVE (RFC 9110 8.3.1), so comparing a
         raw Content-Type header against a lowercase literal is a defect: a
         request declaring `MULTIPART/FORM-DATA; boundary=…` fails a
         case-sensitive test and slips past whatever that test was gating. This
         is the single seam every such comparison goes through — request-side
         guards and cloud-response readers alike.
    What: Lowercases ONLY the type/subtype segment. Parameter values are
         case-SENSITIVE — `boundary=AbC` and `boundary=abc` frame different
         bodies — so they are dropped from the result rather than lowercased
         with it; blanket-lowercasing the whole header would corrupt them.
         Normalisation only: the result is still just a string, and the caller
         chooses whether to compare it by equality or by prefix.
    Test: TestParsedMediaType in tests/test_generate_api.py (casing table plus
         an explicit uppercase-boundary-not-mangled assertion).
    """
    return raw_media_type(content_type_header).lower()
