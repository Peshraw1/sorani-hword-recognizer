#!/usr/bin/env sh
# Sorani-HWord Recognizer - start the web application on Linux or macOS:  sh start_app.sh
cd "$(dirname "$0")" || exit 1
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
if ! "$PY" -c "import torch, torchvision, cv2, flask, rapidfuzz" 2>/dev/null; then
  echo "Installing the required packages into .venv ..."
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip \
    && .venv/bin/python -m pip install -r requirements.txt || exit 1
  PY=.venv/bin/python
fi
[ -f weights/convnext_seed1.pt ] || "$PY" tools/download_weights.py || exit 1
exec "$PY" app.py --open "$@"
