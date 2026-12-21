#!/usr/bin/env bash
# Fetch the models this benchmark runs. Whisper weights are pulled on first use
# by faster-whisper into $MODEL_DIR; Vosk models are plain archives.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-./models}"
mkdir -p "$MODEL_DIR"

fetch_vosk () {
  local name="$1" url="$2"
  if [ -d "$MODEL_DIR/$name" ]; then
    echo "have $name"
    return
  fi
  echo "fetching $name"
  curl -sL -o "$MODEL_DIR/$name.zip" "$url"
  unzip -q -o "$MODEL_DIR/$name.zip" -d "$MODEL_DIR"
  rm -f "$MODEL_DIR/$name.zip"
}

# 288 MB, Apache-2.0. The smaller/faster Arabic Vosk model used in the table.
fetch_vosk vosk-model-small-ar-0.3 https://alphacephei.com/vosk/models/vosk-model-small-ar-0.3.zip

# Optional, 333 MB, Apache-2.0: trained on MGB-2 (Al Jazeera broadcast, MSA).
# Not used in the published table; here so the comparison can be widened.
# fetch_vosk vosk-model-ar-mgb2-0.4 https://alphacephei.com/vosk/models/vosk-model-ar-mgb2-0.4.zip

# Warm the Whisper downloads (CTranslate2 builds, MIT).
python - <<'PY'
import os
from faster_whisper import WhisperModel
root = os.environ.get("MODEL_DIR", "./models")
for size in ("tiny", "base", "small"):
    WhisperModel(size, device="cpu", compute_type="int8", download_root=root)
    print("have whisper", size)
PY
