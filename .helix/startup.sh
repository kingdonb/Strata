#!/bin/bash
set -euo pipefail

# Project startup script for the Strata fork sandbox (kingdonb/Strata).
# Runs when agents start working on this project. Every step is idempotent and
# non-fatal: a sandbox without network grants at boot still starts fine.

echo "🚀 Starting project: Strata (kingdonb fork)"

STRATA=/home/retro/work/Strata
VENV="$STRATA/.venv"

# --- 1. Python toolchain ------------------------------------------------------
if [ -d "$STRATA/tools/fork" ]; then
    if ! "$VENV/bin/python" -c "import yaml, jinja2, psutil" >/dev/null 2>&1        || [ ! -x "$VENV/bin/cmake" ]; then
        "$STRATA/tools/fork/sandbox_setup.sh" --build-requirements ||             echo "⚠️ sandbox_setup.sh could not finish (no network at boot?). Re-run: tools/fork/sandbox_setup.sh --build-requirements"
    fi
    if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c "import pytest, textual" >/dev/null 2>&1; then
        "$VENV/bin/python" -m pip install --quiet -r "$STRATA/terminal/requirements-dev.txt" || true
    fi
fi

# --- 2. Put the venv on PATH for interactive shells ---------------------------
if [ -x "$VENV/bin/python" ] && [ -f "$HOME/.bashrc" ]    && ! grep -qs 'strata-venv-path' "$HOME/.bashrc"; then
    printf '
# strata-venv-path: the Strata venv (pytest, cmake, ninja, ctest)
case ":$PATH:" in *"%s"*) ;; *) export PATH="%s:$PATH" ;; esac
'         "$VENV/bin" "$VENV/bin" >> "$HOME/.bashrc"
fi

# --- 3. Hardware & CUDA Docker probe ------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)
    [ -n "$GPU_LINE" ] && echo "🎮 GPU: $GPU_LINE"
fi
if command -v docker >/dev/null 2>&1; then
    echo "🐳 Docker available (no host nvcc): compile CUDA targets in nvidia/cuda:13.0.2-devel-ubuntu24.04"
fi

# --- 4. Notes for the agent ---------------------------------------------------
if [ -x "$VENV/bin/python" ]; then
    echo "🧪 Python/Build: $VENV/bin/{python,pytest,cmake,ninja,ctest}"
    echo "   Agent terminals run /bin/sh (dash) — avoid bashisms like 'time (...)' and invoke venv binaries directly:"
    echo "     Cascade-3 CPU: PATH="$VENV/bin:$PATH" $VENV/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && $VENV/bin/cmake --build .scratch/build-c3 -j && timeout 60 $VENV/bin/ctest --test-dir .scratch/build-c3 --output-on-failure"
    echo "     Cleanroom:     python3 tools/check_no_ggml.py --sources"
    echo "   Skip tools/check --only py-tests for pure C++/CUDA engine/src/cascade3/ changes (10-13 min, unrelated)."
    echo "⚠️ Wolf bake (tools/fork/fork_release.py bake . --train wolf) rewrites in place — run only in a throwaway worktree."
fi

echo "✅ Project startup complete"
