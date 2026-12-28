#!/usr/bin/env bash
# Installs the free production engines on an Ubuntu ARM server and tests them.
set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq git curl ffmpeg espeak-ng python3-venv
[ -d "$HOME/wise" ] || git clone -q --depth 1 https://github.com/Shaiep/wise-investments-video-renderer "$HOME/wise"
cd "$HOME/wise" && git pull -q
python3 -m venv "$HOME/wise-venv"
"$HOME/wise-venv/bin/pip" install -q soundfile numpy faster-whisper huggingface_hub blue-onnx kokoro-onnx
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
curl -s http://127.0.0.1:11434 >/dev/null || (nohup ollama serve > /tmp/ollama.log 2>&1 &)
sleep 8
ollama pull hf.co/dicta-il/DictaLM-3.0-Nemotron-12B-Instruct-GGUF:Q4_K_M
ollama pull gemma4:12b
PYTHONPATH=zero-cost "$HOME/wise-venv/bin/python" zero-cost/selftest.py
