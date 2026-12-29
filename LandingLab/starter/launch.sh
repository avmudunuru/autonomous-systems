#!/bin/bash
# Installs into the project folder only. No system package changes.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
VERSION="${1:-v1}"
PY=.venv/bin/python
# Finder launches sometimes inherit a shorter search path than a shell.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating a Python 3.12 environment for Landing Lab…"
    uv venv --python 3.12 .venv
  else
    for cand in python3.12 python3.13 python3.11 python3; do
      if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys;sys.exit(not (3,11) <= sys.version_info[:2] <= (3,13))'; then
        "$cand" -m venv .venv
        break
      fi
    done
  fi
fi
if [ ! -x "$PY" ]; then
  echo 'Install Python 3.12 from https://www.python.org/downloads/macos/ or install uv, then start again.'
  echo 'You can already open LandingLab_Preview.html without Python.'
  exit 1
fi
if [ ! -f .venv/lab-ready ] || [ requirements.txt -nt .venv/lab-ready ] || ! "$PY" -c 'import gymnasium,Box2D,torch,stable_baselines3,numpy' 2>/dev/null; then
  echo "First launch downloads the simulator and training libraries. Keep this window open."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" -r requirements.txt
  else
    "$PY" -m pip install --disable-pip-version-check -r requirements.txt
  fi
  "$PY" -c 'import gymnasium as g, stable_baselines3, torch; e=g.make("LunarLander-v3"); e.reset(seed=0); e.close()'
  touch .venv/lab-ready
fi
exec "$PY" lab.py "$VERSION"
