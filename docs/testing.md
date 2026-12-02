# Testing

xflux has two quality gates. They run the same lint and type checks and differ
only in which tests they run.

| Gate | Where | Tests |
|---|---|---|
| `make check` | Apple Silicon Mac | The full suite, minus `integration` |
| `make ci` | Linux (GitHub Actions `ubuntu-latest`) | The suite minus the markers below |

Both gates run `ruff format --check src/ tests/`, `ruff check src/ tests/` and
`mypy --strict src/`. mypy checks all of `src/` on Linux too: the project's
mypy config sets `ignore_missing_imports = true`, so the uninstalled `mlx`
and `torch` packages type as missing imports.

## Linux CI install

GitHub does not offer macOS runners to this public repository, so CI runs on
Linux. `make ci-install` runs `uv sync --frozen` with `--no-install-package`
for `mlx`, `mlx-cuda-13`, `torch`, `triton` and the CUDA/NVIDIA wheels the
lock file resolves for Linux. No test outside the deselected markers imports
them. Do not run `make ci-install` on a Mac: `uv sync` is exact and removes
MLX from the venv. Run `make install` to restore it.

## Markers

Each marker is applied by a decorator on the test, with a comment that gives
the reason. `make ci` deselects all of them.

| Marker | Meaning | Tests |
|---|---|---|
| `integration` | Downloads models and renders for real | Deselected everywhere by default |
| `requires_mlx` | Needs a real `mlx.core` | `tests/test_memory.py::TestMlxShim::test_shim_resolves_real_function_when_present` |
| `requires_host_volume` | Opens model files under the configured `hf_home` | `tests/test_model_paths.py::TestWanCliFramesAndSteps` (2 tests) |
| `timing_sensitive` | Asserts a wall-clock speed ratio | `tests/test_mflux_patches.py::test_inverse_permutation_scatter_is_fast_and_correct` |

A new test that needs MLX, a model volume or a fixed CPU speed takes the
matching marker. Do not add a marker to hide a failure that has another cause.
