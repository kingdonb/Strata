#!/bin/bash
set -euo pipefail

# Project startup script for the Strata fork sandbox.
# Runs when agents start working on this project. Every step is idempotent and
# non-fatal: a sandbox without network grants at boot still starts fine.

echo "🚀 Starting project: Strata (kingdonb fork)"

STRATA=/home/retro/work/Strata
VENV="$STRATA/.venv"

# --- 1. Python toolchain ------------------------------------------------------
# The sandbox's system python3 has no pip and no ensurepip (Strata
# docs/ENVIRONMENT.md). The fork's own provisioner handles the venv bootstrap,
# the pinned runtime deps and the build deps (cmake, ninja); requirements-dev.txt
# (pytest, textual) goes on top, which the CI workflows install too. All steps are
# idempotent, so they are safe to run on every boot; the guards keep warm boots
# instant.
if [ -d "$STRATA/tools/fork" ]; then
    if ! "$VENV/bin/python" -c "import yaml, jinja2, psutil" >/dev/null 2>&1 \
       || [ ! -x "$VENV/bin/cmake" ]; then
        "$STRATA/tools/fork/sandbox_setup.sh" --build-requirements || \
            echo "⚠️ sandbox_setup.sh could not finish (no network at boot?). Re-run it when the network is up: tools/fork/sandbox_setup.sh --build-requirements"
    fi
    if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c "import pytest, textual" >/dev/null 2>&1; then
        "$VENV/bin/python" -m pip install --quiet -r "$STRATA/terminal/requirements-dev.txt" || true
    fi
fi

# --- 2. Put the venv on PATH for interactive shells ---------------------------
# cmake needs ninja on PATH; agents want .venv/bin/pytest. /usr/local/bin is not
# writable here, so wire it into ~/.bashrc (idempotent, marker-commented).
if [ -x "$VENV/bin/python" ] && [ -f "$HOME/.bashrc" ] \
   && ! grep -qs 'strata-venv-path' "$HOME/.bashrc"; then
    printf '\n# strata-venv-path: the Strata venv (pytest, cmake, ninja, ctest)\ncase ":$PATH:" in *"%s"*) ;; *) export PATH="%s:$PATH" ;; esac\n' \
        "$VENV/bin" "$VENV/bin" >> "$HOME/.bashrc"
fi

# --- 3. Notes for the agent ---------------------------------------------------
if [ -x "$VENV/bin/python" ]; then
    echo "🧪 Python: $VENV/bin/python (pytest, cmake, ninja, ctest ready)"
    echo "   The PATH line in ~/.bashrc covers interactive shells only; the agent terminal's /bin/sh"
    echo "   does not source it, so invoke the venv binaries directly:"
    echo "     pytest:   cd $STRATA && .venv/bin/python -m pytest terminal/serve/ -q"
    echo "     cmake:    PATH=\"$STRATA/.venv/bin:\$PATH\" .venv/bin/cmake -S engine/src/cascade3 -B build-c3 -G Ninja"
    echo "⚠️ The wolf bake (tools/fork/fork_release.py bake . --train wolf) rewrites the tree IN PLACE:"
    echo "   run it in a throwaway git worktree, not the working checkout."
fi

echo "✅ Project startup complete"
