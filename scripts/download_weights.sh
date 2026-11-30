#!/usr/bin/env bash
# Downloads the released simulator weights (CC BY-NC 4.0) into the repository root.
set -euo pipefail
VERSION="${1:-v1.0.0}"
FILE="llm_sim_v4_a100k.safetensors"
URL="https://github.com/GUAirtech/AIROD-LLM-Grounding/releases/download/${VERSION}/${FILE}"
cd "$(dirname "$0")/.."
if [ -f "$FILE" ]; then echo "$FILE already exists"; exit 0; fi
curl -fL --retry 3 -o "$FILE.part" "$URL"
mv "$FILE.part" "$FILE"
echo "SHA256: $(sha256sum "$FILE" | cut -d' ' -f1)"
