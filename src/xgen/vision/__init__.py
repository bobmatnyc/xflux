"""Local vision backends (photo classification and tagging).

Why: Tagging a photo library must not upload the photos. This package holds
     clients for vision models the owner runs on their own machines.
What: ``lemonade`` — classify_image() against a Lemonade server's
      OpenAI-compatible /chat/completions endpoint. ``cli`` — `xflux tag`.
Test: tests/test_vision_lemonade.py, tests/test_vision_cli.py.
"""
