.PHONY: install update remove clean

ENV_NAME := employee_productivity
ENV_DIR := $(shell pwd)/env
CPU_CAP ?= 16 # CPU cap for JupyterHub

# Detect platform
UNAME := $(shell uname -s)

ifeq ($(UNAME), Darwin)
ENV_FILE := environment-macos.yml
CONDA_PLATFORM := osx-arm64
else ifeq ($(UNAME), Linux)
ENV_FILE := environment-linux.yml
CONDA_PLATFORM := linux-64
else
$(error Unsupported platform: $(UNAME))
endif

install:
	@echo "Detected platform: $(UNAME) (conda: $(CONDA_PLATFORM))"
	@echo "Using environment file: $(ENV_FILE)"
	@if [ -d "$(ENV_DIR)" ]; then \
		echo "Existing environment found, removing..."; \
		conda env remove --prefix "$(ENV_DIR)" -y || true; \
	fi

	@echo "Creating environment and installing kernel..."
	@CONDA_SUBDIR=$(CONDA_PLATFORM) conda env create -f "$(ENV_FILE)" --prefix "$(ENV_DIR)" && \
	mkdir -p "$(ENV_DIR)/etc/conda/activate.d"

ifeq ($(UNAME), Linux)
	@printf '%s\n' \
'#!/bin/sh' \
'# Set CPU limits for numerical libraries' \
'CPU_LIMIT=$${CPU_LIMIT:-$$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)}' \
'# Coerce to integer' \
'CPU_LIMIT=$$(echo "$$CPU_LIMIT" | cut -d. -f1)' \
'case "$$CPU_LIMIT" in (""|*[!0-9]*) CPU_LIMIT=1 ;; esac' \
'# Cap CPU at $(CPU_CAP) on Linux' \
'if [ "$$CPU_LIMIT" -gt $(CPU_CAP) ]; then CPU_LIMIT=$(CPU_CAP); fi' \
'export CPU_LIMIT="$$CPU_LIMIT"' \
'export OMP_NUM_THREADS="$$CPU_LIMIT"' \
'export NUMEXPR_NUM_THREADS="$$CPU_LIMIT"' \
'export MKL_NUM_THREADS="$$CPU_LIMIT"' \
'export NUMBA_NUM_THREADS="$$CPU_LIMIT"' \
'# Avoid oversubscription in bootstrap (cannot be changed at runtime)' \
'export RAYON_NUM_THREADS="1"' \
> "$(ENV_DIR)/etc/conda/activate.d/cpu-limits.sh"
else
	@printf '%s\n' \
'#!/bin/sh' \
'# Flags for building packages from source' \
'export CC="clang"' \
'export CXX="clang++"' \
'export CFLAGS="-Xclang -fopenmp -I$CONDA_PREFIX/include"' \
'export CXXFLAGS="-Xclang -fopenmp -I$CONDA_PREFIX/include"' \
'export LDFLAGS="-L$CONDA_PREFIX/lib -lomp"' \
'export DYLD_LIBRARY_PATH="$CONDA_PREFIX/lib:$DYLD_LIBRARY_PATH"' \
'# Set CPU limits for numerical libraries' \
'CPU_LIMIT=$${CPU_LIMIT:-$$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)}' \
'# Coerce to integer' \
'CPU_LIMIT=$$(echo "$$CPU_LIMIT" | cut -d. -f1)' \
'case "$$CPU_LIMIT" in (""|*[!0-9]*) CPU_LIMIT=1 ;; esac' \
'export CPU_LIMIT="$$CPU_LIMIT"' \
'export OMP_NUM_THREADS="$$CPU_LIMIT"' \
'export NUMEXPR_NUM_THREADS="$$CPU_LIMIT"' \
'export MKL_NUM_THREADS="$$CPU_LIMIT"' \
'export NUMBA_NUM_THREADS="$$CPU_LIMIT"' \
'# Avoid oversubscription in bootstrap (cannot be changed at runtime)' \
'export RAYON_NUM_THREADS="1"' \
> "$(ENV_DIR)/etc/conda/activate.d/cpu-limits.sh"
endif

	@printf '%s\n' \
'#!/bin/sh' \
'# Mute warnings' \
'export KMP_WARNINGS="off"' \
> "$(ENV_DIR)/etc/conda/activate.d/warnings.sh"

	@chmod +x "$(ENV_DIR)/etc/conda/activate.d/cpu-limits.sh"
	@chmod +x "$(ENV_DIR)/etc/conda/activate.d/warnings.sh"
	@jupyter kernelspec remove -f "$(ENV_NAME)" 2>/dev/null || true
	@echo "Installing Jupyter kernel..."
	@conda run -p "$(ENV_DIR)" python -m ipykernel install --user \
		--name "$(ENV_NAME)" \
		--display-name "Python ($(ENV_NAME))"
	@echo "Kernel installed. Use 'make remove' to clean up."

update:
	@if [ ! -d "$(ENV_DIR)" ]; then \
		echo "Environment not found. Run 'make install' first."; \
		exit 1; \
	fi
	@echo "Updating environment..."
	@conda env update -f "$(ENV_FILE)" --prefix "$(ENV_DIR)" --prune

remove:
	@echo "Removing Jupyter kernel..."
	@jupyter kernelspec remove -f "$(ENV_NAME)" 2>/dev/null || true
	@echo "Removing conda environment..."
	@conda env remove --prefix "$(ENV_DIR)" -y 2>/dev/null || true

clean:
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -delete
