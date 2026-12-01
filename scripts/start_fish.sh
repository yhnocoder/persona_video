#!/bin/sh
# The mlx-audio server that pv.synth talks to, on http://127.0.0.1:8100.
# It loads Fish Audio Drama 3 (4-bit) on the first request: about 26 GB of memory.
cd "$(dirname "$0")/.." && exec .venv-tts/bin/python pv/fish_server.py --host 127.0.0.1 --port 8100 "$@"
