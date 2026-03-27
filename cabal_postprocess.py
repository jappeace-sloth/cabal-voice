#!/usr/bin/env python3
"""Post-processing DSP chain for CABAL voice effect.

Applies phaser/flanger/EQ to raw Piper TTS output to match
CABAL's signature synthetic voice from C&C Tiberian Sun.

Usage:
    python3 cabal_postprocess.py input.wav output.wav
    python3 cabal_postprocess.py input.wav  # overwrites in-place
"""

import sys
import struct
import math
import wave


def read_wav(path):
    """Read WAV file, return (samples_float, sample_rate, channels)."""
    with wave.open(path, 'rb') as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)

    if sw == 2:
        samples = struct.unpack(f'<{n * ch}h', raw)
        samples = [s / 32768.0 for s in samples]
    elif sw == 1:
        samples = struct.unpack(f'{n * ch}B', raw)
        samples = [(s - 128) / 128.0 for s in samples]
    else:
        raise ValueError(f"Unsupported sample width: {sw}")

    return samples, sr, ch


def write_wav(path, samples, sr, ch=1):
    """Write float samples to 16-bit WAV."""
    int_samples = []
    for s in samples:
        s = max(-1.0, min(1.0, s))
        int_samples.append(int(s * 32767))

    with wave.open(path, 'wb') as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f'<{len(int_samples)}h', *int_samples))


def apply_phaser(samples, sr, depth=0.7, rate=0.5, stages=3, feedback=0.5):
    """Simple phaser effect using cascaded all-pass filters."""
    output = list(samples)
    for stage in range(stages):
        phase_offset = stage * 2 * math.pi / stages
        allpass_state = 0.0
        for i in range(len(output)):
            # LFO modulates the all-pass coefficient
            lfo = math.sin(2 * math.pi * rate * i / sr + phase_offset)
            coeff = 0.5 + 0.4 * depth * lfo

            # All-pass filter: y[n] = coeff * x[n] + x[n-1] - coeff * y[n-1]
            x = output[i]
            y = coeff * x + allpass_state
            allpass_state = x - coeff * y
            output[i] = 0.5 * (samples[i] + y * feedback)

    return output


def apply_flanger(samples, sr, depth=0.5, rate=0.5, delay_ms=1.0, feedback=0.3):
    """Simple flanger effect."""
    max_delay = int(sr * delay_ms / 1000.0) + 1
    buffer = [0.0] * (max_delay * 2 + len(samples))
    output = list(samples)

    for i in range(len(samples)):
        lfo = math.sin(2 * math.pi * rate * i / sr)
        delay = int((1 + depth * lfo) * sr * delay_ms / 1000.0)
        delay = max(1, min(delay, len(buffer) - 1))

        if i >= delay:
            output[i] = samples[i] + feedback * output[i - delay]
        else:
            output[i] = samples[i]

    return output


def apply_biquad_eq(samples, sr, freq, gain_db, q=1.0):
    """Parametric EQ using biquad filter."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * freq / sr
    alpha = math.sin(w0) / (2 * q)

    b0 = 1 + alpha * A
    b1 = -2 * math.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * math.cos(w0)
    a2 = 1 - alpha / A

    # Normalize
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    output = [0.0] * len(samples)
    x1, x2, y1, y2 = 0.0, 0.0, 0.0, 0.0

    for i in range(len(samples)):
        x = samples[i]
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, x
        y2, y1 = y1, y
        output[i] = y

    return output


def normalize(samples, target_db=-1.0):
    """Normalize to target peak dB."""
    peak = max(abs(s) for s in samples) or 1.0
    target = 10 ** (target_db / 20.0)
    gain = target / peak
    return [s * gain for s in samples]


def cabal_process(samples, sr):
    """Apply the full CABAL DSP chain."""
    # 1. Phaser - signature sweeping effect
    out = apply_phaser(samples, sr, depth=0.7, rate=0.5, stages=3, feedback=0.5)

    # 2. Flanger - metallic quality
    out = apply_flanger(out, sr, depth=0.5, rate=0.5, delay_ms=1.0, feedback=0.3)

    # 3. Bass boost at 200Hz
    out = apply_biquad_eq(out, sr, freq=200, gain_db=4.0, q=1.0)

    # 4. Treble cut at 6kHz
    out = apply_biquad_eq(out, sr, freq=6000, gain_db=-3.0, q=1.0)

    # 5. Normalize
    out = normalize(out, target_db=-1.0)

    return out


def main():
    if len(sys.argv) < 2:
        print("Usage: cabal_postprocess.py input.wav [output.wav]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path

    samples, sr, ch = read_wav(input_path)
    print(f"Input: {input_path} ({sr} Hz, {ch} ch, {len(samples)} samples)")

    processed = cabal_process(samples, sr)

    write_wav(output_path, processed, sr, 1)
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
