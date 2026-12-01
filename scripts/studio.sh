#!/bin/sh
# The Fish TTS studio: http://127.0.0.1:8200
# It starts and stops the Fish server itself; stopping the studio (Ctrl-C) stops that too.
cd "$(dirname "$0")/.." || exit 1
(sleep 1.5 && open http://127.0.0.1:8200) &
exec .venv-tts/bin/python -m uvicorn studio.app:app --host 127.0.0.1 --port 8200 "$@"
