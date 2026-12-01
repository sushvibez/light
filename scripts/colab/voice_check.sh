#!/usr/bin/env bash
# Voice + TTS on a Colab GPU (after scripts/colab/gpu_batch.sh-style setup: /content/light-bin built with CUDA,
# /content/env.sh holding the cgo / LD_LIBRARY_PATH block): Indic Parler-TTS and Kokoro real-time factors on
# the GPU and the CPU, then one Hindi `light voice` turn (Whisper large-v3 -> Qwen3-4B -> Indic Parler-TTS) whose
# input WAV is Parler's own Hindi question. Outputs and per-stage timings in /content/out/voice.
set -x
B=/content/light-bin O=/content/out/voice
mkdir -p $O
hf download ai4bharat/indic-parler-tts > /dev/null || exit 1
hf download openai/whisper-large-v3 --include "*.json" "model.safetensors" "*.txt" > /dev/null || exit 1
hf download Qwen/Qwen3-4B > /dev/null || exit 1
hf download hexgrad/Kokoro-82M > /dev/null || exit 1
source /content/env.sh
HI="नमस्ते! मैं अगले हफ़्ते जयपुर घूमने जा रहा हूँ। वहाँ कौन सी तीन जगहें ज़रूर देखनी चाहिए?"
EN="Light is a pure Go port of Candle. It runs speech, image and video models on the CPU or on a GPU, without Python."
DESC="Divya's voice is clear and expressive, with a moderate pace, recorded in a close, quiet environment."
for d in gpu cpu; do
  /usr/bin/time -f "max RSS %M KB, wall %e s" $B tts -repo ai4bharat/indic-parler-tts -device $d -seed 7 -v -description "$DESC" -o $O/hi_question_parler_$d.wav "$HI"
  /usr/bin/time -f "max RSS %M KB, wall %e s" $B tts -device $d -o $O/kokoro_$d.wav "$EN"
done
/usr/bin/time -v $B voice -chat Qwen/Qwen3-4B -device gpu -stt-device gpu -tts-device gpu -lang hi -o $O/turn $O/hi_question_parler_gpu.wav 2>&1 | grep -vE "^\s+(Page size|Socket|Signals|Swaps|File system|Exit status|Average|Minor|Major|Voluntary|Involuntary|Percent)"
ls -la $O $O/turn
