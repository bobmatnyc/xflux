"""Abstract base interface for all generator backends.

Why: Formalises the contract every generator must honour so the CLI can swap
     backends polymorphically and mypy can enforce the interface at type-check time.
What: BaseGenerator[ResultT] is a Generic ABC with a single abstract method
      generate(req) -> ResultT. ResultT is constrained to ImageResult | VideoResult.
Test: Subclass BaseGenerator[ImageResult] without implementing generate(); assert
      that instantiation raises TypeError (abstract method not implemented).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from xgen.models import GenerationRequest, ImageResult, VideoResult


class BaseGenerator[ResultT: (ImageResult, VideoResult)](ABC):
    """Generic abstract generator.

    Why: A shared interface prevents generator-specific branches in the CLI and
         makes it trivial to add a new backend (implement one method, done).
    What: Declares generate(req) -> ResultT which subclasses must implement.
          Carries no state of its own — state belongs in concrete subclasses.
    Test: Assert inspect.isabstract(BaseGenerator) is True. Assert a concrete
          subclass that implements generate() can be instantiated.
    """

    @abstractmethod
    def generate(self, req: GenerationRequest) -> ResultT:
        """Run generation and return a typed result.

        Why: Single entry point keeps callers oblivious to backend details —
             they hand in a GenerationRequest and receive a typed result.
        What: Concrete implementations load their model, run inference, persist
              output to req.output_dir, and return a populated result object.
        Test: Call generate() with a minimal GenerationRequest; assert the
              returned object's path attribute points to an existing file.
        """
        ...  # pragma: no cover
