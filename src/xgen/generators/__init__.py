"""Generator implementations for image and video production.

Why: Packages generators as a sub-namespace so the CLI can import them cleanly
     and new backends can be added without touching existing modules.
What: Re-exports BaseGenerator for downstream type annotations.
Test: from xgen.generators import BaseGenerator — assert it is an abstract class.
"""

from xgen.generators.base import BaseGenerator

__all__ = ["BaseGenerator"]
