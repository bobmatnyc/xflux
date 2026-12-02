"""xgen.project — narrative pipeline: manifest, CRUD, planning, and status.

Why: Groups all pipeline-specific logic under one sub-package so it is
     importable as xgen.project without touching the top-level CLI.
What: Exports the public surface used by tests and other modules.
     Intentionally avoids any mflux/MLX import so validate/plan/status
     commands are instant and require no GPU or network.
Test: import xgen.project; assert 'mflux' not in sys.modules.
"""
