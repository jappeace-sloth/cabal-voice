#!/usr/bin/env bash
# CABAL Voice - Piper TTS with post-processing DSP chain
# Applies phaser/flanger effect to match CABAL's signature synthetic voice
#
# Usage:
#   echo "Construction complete." | ./cabal_speak.sh
#   echo "Construction complete." | ./cabal_speak.sh output.wav
#   ./cabal_speak.sh output.wav <<< "Construction complete."
#
# Dependencies: piper-tts, sox
# Model files must be in the same directory as this script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$SCRIPT_DIR/en_US-cabal-medium.onnx"
OUTPUT="${1:-/dev/stdout}"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found: $MODEL" >&2
    exit 1
fi

# Generate raw TTS audio with Piper, then apply CABAL DSP chain with SoX
# The DSP chain:
#   1. phaser: CABAL's signature sweeping phaser effect
#   2. flanger: subtle flanger for metallic quality
#   3. bass boost at 200Hz: presence/weight of a synthetic voice
#   4. treble cut at 6kHz: slightly muffled, through-a-speaker quality
#   5. reverb: subtle room/chamber reverb
piper --model "$MODEL" --output-raw \
  | sox -t raw -r 22050 -e signed-integer -b 16 -c 1 - \
        -t wav "$OUTPUT" \
        phaser 0.7 0.7 3 0.5 0.5 -t \
        flanger 1 2 0 71 0.5 sine 25 linear \
        equalizer 200 1.0q +4 \
        equalizer 6000 1.0q -3 \
        reverb 15 50 70 \
        norm -1
