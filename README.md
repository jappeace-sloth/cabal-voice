# CABAL Voice Model for Piper TTS

A [Piper](https://github.com/rhasspy/piper) text-to-speech voice model for **CABAL** (Computer Assisted Biologically Augmented Lifeform) from Command & Conquer: Tiberian Sun / Firestorm.

CABAL is the Nod AI antagonist — a cold, synthetic intelligence with a distinctive phaser-processed voice. This model was fine-tuned from game audio to reproduce that voice for any arbitrary text.

## Quick Start

### Dependencies

With Nix:
```bash
nix-shell  # uses the included shell.nix
```

Or install manually:
- [piper-tts](https://github.com/rhasspy/piper) (inference engine)
- [SoX](https://sox.sourceforge.net/) (for the post-processing DSP chain)

### Usage

**Raw model output** (no effects):
```bash
echo "Construction complete." | piper --model en_US-cabal-medium.onnx --output_file out.wav
```

**With CABAL phaser/flanger effect** (recommended):
```bash
echo "Construction complete." | ./cabal_speak.sh out.wav
```

**Pipe to speaker** (requires `aplay` or similar):
```bash
echo "The transformation of humanity is inevitable." | ./cabal_speak.sh /dev/stdout | aplay
```

## Files

| File | Description |
|------|-------------|
| `en_US-cabal-medium.onnx` | Piper VITS model (61MB, CPU inference) |
| `en_US-cabal-medium.onnx.json` | Model config (22050 Hz, en-us espeak, single speaker) |
| `cabal_speak.sh` | Wrapper: Piper TTS -> SoX DSP chain (phaser + flanger + EQ + reverb) |
| `cabal_postprocess.py` | Pure Python DSP alternative (no SoX dependency) |
| `shell.nix` | Nix shell with piper-tts and sox |

## How This Model Was Built

This model was created entirely by Claude Code (Anthropic's AI coding agent), working from a plan and with human oversight for compute resources.

### Source Material

273 WAV files (11.7 minutes total) extracted from two C&C Tiberian Sun / Firestorm game archives:
- **Speech02.mix** — 198 files (Tiberian Sun campaign dialogue)
- **E01Vox02.mix** — 75 files (Firestorm expansion dialogue)

Audio format: 22050 Hz, 16-bit PCM, mono — already matching Piper's expected input.

### Step 1: Transcription

169 of 273 files lacked transcriptions. OpenAI Whisper (`base.en` model) was used to transcribe all unknown samples. Game-specific terms required manual correction rules:
- "Diberium" / "Diaperium" -> "Tiberium"
- "tasitus" / "Casutors" -> "Tacitus"
- "her son's" / "Assam" -> "Hassan"
- "Iron Cannon" -> "Ion Cannon"
- etc.

### Step 2: Dataset Curation

Filtered to CABAL-only voices (210 of 273 files). Excluded:
- Human soldier dialogue (prefix patterns `38-n*`, `39-n*`, `40-n*`, `41-n*`, `43-n*`, `47-n*`)
- Human NPC voices from Firestorm (`19-n*`, `38-n*`)
- 17 `unknown_*` files identified as human voices by listening
- Kept 5 `unknown_*` files confirmed as CABAL's synthetic voice

Output: LJSpeech-format `metadata.csv` (pipe-delimited: `wavs/filename.wav|Transcription text`).

### Step 3: Data Augmentation with ChatterBox

11.7 minutes is thin for TTS training. [ChatterBox](https://github.com/resemble-ai/chatterbox) zero-shot voice cloning was used to generate 190 additional synthetic samples in CABAL's voice from a single reference clip (`00-i360.wav` — "Time to erase the human factor from this equation").

The 190 sentences covered:
- Game-themed / CABAL-style tactical lines
- Harvard sentences (phonetically balanced)
- Military/technical register
- Varied sentence structures (conditionals, subordinate clauses)
- Short command phrases ("Acknowledged.", "Weapons free.", "Execute now.")

ChatterBox output (24 kHz) was resampled to 22050 Hz to match the original data.

**Final dataset: 400 samples (210 original + 190 synthetic).**

### Step 4: Training Environment

Rented an RTX 3090 on [Vast.ai](https://vast.ai/) (~$0.15/hr). Setup:
- Cloned [piper1-gpl](https://github.com/OHF-Voice/piper1-gpl)
- Built the Cython monotonic alignment module
- Downloaded the pre-trained `en_US-lessac-medium` checkpoint from HuggingFace (epoch 2164)

### Step 5: Fine-tuning

Fine-tuned the VITS model (23.7M generator + 46.7M discriminator = 70.4M params) from the lessac-medium checkpoint:

```bash
python3 -m piper.train fit \
  --data.voice_name "cabal" \
  --data.csv_path metadata.csv \
  --data.audio_dir /workspace/cabal-dataset/ \
  --model.sample_rate 22050 \
  --data.espeak_voice "en-us" \
  --data.batch_size 16 \
  --ckpt_path lessac-medium.ckpt
```

Training ran for 331 fine-tuning epochs (base epoch 2164 -> final epoch 2495). Convergence metrics:
- Generator loss: ~34.5
- Discriminator loss: ~1.84
- Validation loss: ~40.9

Total GPU time: ~8 hours on RTX 3090. Total cost: ~$1.25.

### Step 6: ONNX Export

Exported the best checkpoint to ONNX for CPU inference:
```bash
python3 -m piper.train.export_onnx \
  --checkpoint epoch=2495-step=15226.ckpt \
  --output-file en_US-cabal-medium.onnx
```

### Step 7: Post-processing DSP Chain

CABAL's signature voice has a phaser/flanger effect baked into the game audio. The neural model learns some of this naturally from training data, but a post-processing SoX chain enhances the effect:

1. **Phaser** (0.7 depth, 3-stage) — the signature sweeping effect
2. **Flanger** (1ms delay, 2ms depth) — metallic quality
3. **Bass EQ** (+4dB at 200Hz) — synthetic voice weight/presence
4. **Treble cut** (-3dB at 6kHz) — slightly muffled, through-a-speaker quality
5. **Reverb** (15% wet) — subtle chamber ambience
6. **Normalize** (-1dB peak)

### Challenges Encountered

- **PyTorch 2.6 breaking change**: `weights_only=True` became the default, rejecting `PosixPath` in checkpoints. Fixed by calling `torch.serialization.add_safe_globals([PosixPath])` before loading.
- **Legacy checkpoint hyperparameters**: The pre-trained checkpoint contained 59 parameters not accepted by the current VitsModel. Cleaned by extracting only the 38 accepted params via `inspect.signature()`.
- **ChatterBox class name**: The actual import is `ChatterboxTTS` (lowercase 'b'), not `ChatterBoxTTS` as documented in some places.
- **Missing Cython module**: The `espeakbridge` C extension needed `scikit-build` and manual compilation with `setup.py build_ext --inplace`.
- **Shell escaping through SSH**: Checkpoint filenames contain `=` characters which get mangled through multi-layer SSH commands. Solved by writing a Python script to the remote that uses `glob` to find checkpoints dynamically.

## Model Details

| Property | Value |
|----------|-------|
| Architecture | VITS (Conditional Variational Autoencoder with Adversarial Learning) |
| Parameters | 23.7M (generator only, used at inference) |
| Sample Rate | 22050 Hz |
| Phonemizer | espeak-ng (en-us) |
| Base Checkpoint | en_US-lessac-medium (epoch 2164) |
| Fine-tuning Epochs | 331 |
| Training Data | 400 samples (210 game audio + 190 ChatterBox synthetic) |
| Format | ONNX (CPU inference) |
| Piper Version | 1.3.0 |

## License

The model weights are derived from game audio assets owned by Electronic Arts. This model is provided for personal, non-commercial, and educational use only. The Piper training framework is GPL-3.0 licensed.

## Credits

- **CABAL voice**: Command & Conquer: Tiberian Sun / Firestorm (Westwood Studios / EA)
- **Piper TTS**: [rhasspy/piper](https://github.com/rhasspy/piper) and [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl)
- **ChatterBox TTS**: [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) (zero-shot voice cloning for data augmentation)
- **Base checkpoint**: [rhasspy/piper-checkpoints](https://huggingface.co/datasets/rhasspy/piper-checkpoints) (en_US-lessac-medium)
- **Built by**: Claude Code (Anthropic) with human oversight

---

<details>
<summary>Original Build Plan</summary>

# Plan: Build CABAL Piper TTS Voice Model

## Context

We want to create a Piper TTS voice model for CABAL (Computer Assisted Biologically Augmented Lifeform) from Command & Conquer: Tiberian Sun / Firestorm. We have already:
- Collected 273 WAV files (11.7 min total) from Tiberian Sun (198 files) and Firestorm (75 files)
- Audio is 22050 Hz, 16-bit PCM, mono -- already in Piper's expected format

The challenge: 11.7 minutes is thin for training. We'll augment with ChatterBox zero-shot cloning and fine-tune from a pre-trained checkpoint. The phaser/flanger effect is baked into the game audio, so the model will learn some of it natively; we add a post-processing DSP chain for the full CABAL sound.

**Compute**: Vast.ai cloud GPU (~$2-10 total for a 3090/4090, 3-12 hours).

## Step 1: Transcribe the untranscribed samples (local)

169 of 273 files lack transcriptions. Use OpenAI Whisper to transcribe them.

**Output**: Updated `CABAL_VOICE_MAP.txt` with all 273 lines transcribed.

## Step 2: Build the metadata CSV (local)

Create a unified dataset in LJSpeech format that Piper expects.

**Format**: `<relative_path>|<text>` (pipe-delimited)

Single-speaker, espeak phonemization. Audio dir = CSV parent directory.

**Output**: `metadata.csv` + `wavs/` directory with all filtered files.

## Step 3: Generate synthetic augmentation data with ChatterBox (GPU)

Use ChatterBox TTS to generate additional phrases in CABAL's voice from a reference clip.

1. Select best reference clip (clean, representative ~10s CABAL sample)
2. Prepare text corpus (~200 diverse English sentences)
3. Generate with ChatterBox zero-shot cloning
4. Append to metadata.csv

## Step 4: Set up training environment on Vast.ai

1. Rent a GPU (RTX 3090 or 4090)
2. Clone and install piper1-gpl with training extras
3. Build monotonic_align Cython extension
4. Download pre-trained English checkpoint (en_US-lessac-medium)

## Step 5: Fine-tune the model (3-12 hours on GPU)

```bash
python3 -m piper.train fit \
  --data.voice_name "cabal" \
  --data.csv_path metadata.csv \
  --data.audio_dir /path/to/dataset/ \
  --model.sample_rate 22050 \
  --data.espeak_voice "en-us" \
  --data.batch_size 16 \
  --ckpt_path lessac-medium.ckpt
```

Monitor with TensorBoard. Stop when discriminator loss plateaus.

## Step 6: Export to ONNX

```bash
python3 -m piper.train.export_onnx \
  --checkpoint best-checkpoint.ckpt \
  --output-file en_US-cabal-medium.onnx
```

## Step 7: Post-processing DSP chain for the phaser effect

SoX chain: phaser + flanger + EQ + reverb to match CABAL's signature sound.

## Step 8: Test and package

Verify inference works, compare against original game audio, package the final model.

## Cost & Time Estimate

| Phase | Time | Cost |
|-------|------|------|
| Transcription + CSV | 45 min | Free (local) |
| ChatterBox augmentation | 1-2 hrs | Part of GPU rental |
| Vast.ai setup + training | 4-12 hrs | ~$2-10 |
| Export + post-processing | 1-2 hrs | Free (local) |
| **Total** | **~1-2 days** | **~$2-10** |

</details>
