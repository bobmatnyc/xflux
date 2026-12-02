.DEFAULT_GOAL := help

.PHONY: help install build test lint format check ci ci-install clean install-cli uninstall-cli release app desktop-app install-app

help:            ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:         ## Install all deps (runtime + dev) into the uv-managed venv
	uv sync

install-cli:     ## Symlink bin/xflux into ~/.local/bin so xflux is on PATH
	@mkdir -p ~/.local/bin
	@ln -sfn "$(PWD)/bin/xflux" ~/.local/bin/xflux
	@echo "Installed: ~/.local/bin/xflux -> $(PWD)/bin/xflux"
	@echo "Ensure ~/.local/bin is on your PATH (add to ~/.zshrc if needed):"
	@echo "  export PATH=\"\$$HOME/.local/bin:\$$PATH\""

uninstall-cli:   ## Remove the xflux symlink from ~/.local/bin
	@rm -f ~/.local/bin/xflux
	@echo "Removed ~/.local/bin/xflux"

build:           ## Build the wheel and sdist into dist/
	uv build

# Desktop app bundle settings.
APP_NAME := xflux
APP_BUNDLE_ID := com.matsuoka.xflux
APP_DIR := dist/$(APP_NAME).app
APP_INSTALL_DIR ?= /Applications
INSTALLED_APP_DIR := $(APP_INSTALL_DIR)/$(APP_NAME).app

app: install-app ## Alias for install-app (build + install into APP_INSTALL_DIR, default /Applications)

desktop-app:     ## Build dist/xflux.app (intermediate; use 'make app'/'make install-app' to deploy)
	@mkdir -p "$(APP_DIR)/Contents/MacOS" "$(APP_DIR)/Contents/Resources"
	@sed 's|__PROJECT_ROOT__|$(PWD)|g' \
		packaging/desktop-app/launch.sh.template > "$(APP_DIR)/Contents/MacOS/$(APP_NAME)"
	@chmod +x "$(APP_DIR)/Contents/MacOS/$(APP_NAME)"
	@sed -e 's|__BUNDLE_NAME__|$(APP_NAME)|g' \
	     -e 's|__BUNDLE_ID__|$(APP_BUNDLE_ID)|g' \
	     -e 's|__VERSION__|$(_VERSION)|g' \
	     -e 's|__EXECUTABLE__|$(APP_NAME)|g' \
	     -e 's|__ICON_FILE__|$(APP_NAME)|g' \
	     packaging/desktop-app/Info.plist.template > "$(APP_DIR)/Contents/Info.plist"
	@cp packaging/desktop-app/xflux.icns "$(APP_DIR)/Contents/Resources/$(APP_NAME).icns"
	@echo "Built: $(APP_DIR)"

install-app: desktop-app ## Build and install xflux.app into APP_INSTALL_DIR (default /Applications), ad-hoc signed (see docs/desktop.md)
	@if ! mkdir -p "$(APP_INSTALL_DIR)" 2>/dev/null || ! rm -rf "$(INSTALLED_APP_DIR)" 2>/dev/null || ! cp -R "$(APP_DIR)" "$(INSTALLED_APP_DIR)" 2>/dev/null; then \
		echo "Permission denied writing to $(APP_INSTALL_DIR)."; \
		echo "Re-run with: sudo make app  (or: make app APP_INSTALL_DIR=~/Applications)"; \
		exit 1; \
	fi
	@if command -v codesign >/dev/null 2>&1; then \
		codesign --force --deep --sign - "$(INSTALLED_APP_DIR)" && \
		echo "Signed (ad-hoc): $(INSTALLED_APP_DIR)"; \
	else \
		echo "WARNING: codesign not found — installed app is unsigned."; \
	fi
	@echo "No manual 'uv sync --extra desktop' needed — the launcher runs 'uv run --extra desktop', so first launch installs the desktop deps if missing."
	@echo "Installed: $(INSTALLED_APP_DIR)"

format:          ## Auto-format code with ruff (format + import sort + fixable lint)
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

lint:            ## Run ruff linter and mypy strict type-check
	uv run ruff format --check src/ tests/
	uv run ruff check src/ tests/
	uv run mypy --strict src/

test:            ## Run pytest (integration tests skipped by default)
	uv run pytest

check: lint test ## Run lint + type-check + the full test suite (macOS gate; CI runs `make ci`)

# Linux CI gate (.github/workflows/ci.yml). mlx, torch and their CUDA/NVIDIA
# wheels are Apple-only or GPU-only weight: nothing outside the deselected
# markers imports them, and mypy reads them as missing imports
# (ignore_missing_imports). See docs/testing.md.
CI_NO_INSTALL := mlx mlx-cuda-13 torch triton cuda-bindings cuda-pathfinder cuda-toolkit \
	nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cudnn-cu13 \
	nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse \
	nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx
CI_MARKERS := not integration and not requires_mlx and not requires_host_volume and not timing_sensitive

ci-install:      ## Install the locked deps minus MLX/torch/CUDA wheels (Linux CI)
	uv sync --frozen $(addprefix --no-install-package ,$(CI_NO_INSTALL))

ci:              ## Linux CI gate: lint + type-check + tests that need no MLX, host volume or fixed CPU speed
	uv run --no-sync ruff format --check src/ tests/
	uv run --no-sync ruff check src/ tests/
	uv run --no-sync mypy --strict src/
	uv run --no-sync pytest -m "$(CI_MARKERS)"

clean:           ## Remove build artefacts, caches, and the venv
	rm -rf dist/ build/ .venv/ __pycache__/ .mypy_cache/ .ruff_cache/ .pytest_cache/ \
	       src/xgen/__pycache__/ src/xgen/generators/__pycache__/ \
	       tests/__pycache__/ *.egg-info src/*.egg-info

# Extract version from pyproject.toml (single source of truth)
_VERSION := $(shell grep '^version = ' pyproject.toml | head -1 | cut -d'"' -f2)

release:         ## Tag, build wheel, and create GitHub release (requires clean main + gh auth)
	@echo "==> Release v$(_VERSION)"
	@# Guard: working tree must be clean
	@git diff --quiet && git diff --cached --quiet || \
	  { echo "ERROR: working tree is not clean — commit or stash changes first"; exit 1; }
	@# Guard: must be on main branch
	@[ "$$(git rev-parse --abbrev-ref HEAD)" = "main" ] || \
	  { echo "ERROR: not on main branch (current: $$(git rev-parse --abbrev-ref HEAD))"; exit 1; }
	@# Guard: tag must not already exist
	@git tag | grep -qx "v$(_VERSION)" && \
	  { echo "ERROR: tag v$(_VERSION) already exists — bump the version first"; exit 1; } || true
	@echo "==> All guards passed."
	@echo "==> Running make check (lint + types + tests)..."
	$(MAKE) check
	@echo "==> Purging stale dist/ artifacts..."
	rm -rf dist/
	@echo "==> Building wheel and sdist..."
	$(MAKE) build
	@echo "==> Creating annotated tag v$(_VERSION)..."
	git tag -a "v$(_VERSION)" -m "Release v$(_VERSION)"
	@echo "==> Pushing tag to origin..."
	git push origin "v$(_VERSION)"
	@echo "==> Creating GitHub release with wheel and sdist..."
	gh release create "v$(_VERSION)" dist/*.whl dist/*.tar.gz \
	  --title "xgen v$(_VERSION)" \
	  --notes-file CHANGELOG.md
	@echo "==> Done. Release v$(_VERSION) is live."
