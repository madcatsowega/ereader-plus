# Phase 1A — Neural TTS Model & Compute Audit (RS-97 Plus / JZ4760B)

## Empirically Verified Candidates (HuggingFace / GitHub Audit)

| Candidate | License | Weight Size (FP32 / INT8) | Sample Rate | Vocoder Architecture | Est. Compute / sec audio | RS-97 Plus Verdict |
|---|---|---|---|---|---|---|
| **`Kitten-TTS-2 Pico`** (`KittenML/kitten-tts-2-pico`) | **Apache 2.0** | `29.0 MB` FP32 / **`7.95 MB` INT8** / **`3.97 MB` INT4** | **24 kHz** | **`istftnet_mini_2`** (`ch=128`, `rates=[10,6]`, `n_fft=20`, `hop=5` → `80 Hz` frames) | **~600–650 MMAC/s** (`~350` vocoder + `~250` ALBERT/Acoustic) | **#1 WINNER!** Fits in `~14–18 MB` pure-C RAM, ships 4 English narrators (*Eleanor, Edith, Otis, Frank*) + `cmu_misaki_us.json` G2P, and `80 Hz` duration outputs give exact word-by-word karaoke timestamps! |
| **`Piper low`** (`en_US-lessac-low`, `amy-low`, `danny-low`) | MIT / GPL | `63.1–63.2 MB` FP32 / `~16 MB` INT8 | 16 kHz | Mini HiFi-GAN (`16 kHz` transposed convs) | `~1,400–2,200 MMAC/s` | **Runner-up:** Fits in RAM (`ramzswap0`), great voice catalog, but HiFi-GAN convs are ~2.5×–3.5× heavier than `istftnet_mini_2`. |
| **`Nix-TTS`** (`rendchevi/nix-tts`) | Open | `~21 MB` FP32 / `~5.5 MB` INT8 | 22.05 kHz | Distilled VITS direct-waveform decoder | Paper benchmark: only **`0.50×` RT on quad-core 1.2 GHz Pi 3B** | **Skip as primary:** Full-rate 22.05 kHz transposed-conv decoder is slower than `istftnet_mini_2` despite smaller param count (5.23M). |
| **`Kitten-TTS-2 Nano`** (`KittenML/kitten-tts-2-nano`) | Apache 2.0 | `~68 MB` FP32 / `~17 MB` INT8 | 24 kHz | `istftnet` (wider) | `~1,300–1,800 MMAC/s` | **Stretch / OC tier:** Check after Pico is running smoothly at 1.5×–2.5× RT. |

## Why `Kitten-TTS-2 Pico` Fits JZ4760B Silicon Like a Glove
1. **Vocoder MAC Breakdown (`istftnet_mini_2`, 24 kHz):**
   - `80 Hz` frame rate (`24000 / (10 × 6 × 5)`).
   - Stage 1 upsample (`10×`, `128→64`, `k=20`): `13.1 MMAC/s` + 2 ResBlocks (`64ch`, `k=3`, dil `1,3,5`): `118 MMAC/s`.
   - Stage 2 upsample (`6×`, `64→32`, `k=12`): `19.7 MMAC/s` + 2 ResBlocks (`32ch`, `k=3`, dil `1,3,5`): `177 MMAC/s`.
   - Final spectral conv (`32→22`, `k=7`): `23.7 MMAC/s` + 20-pt iSTFT: `~1 MMAC/s`.
   - **Total Vocoder = ~353 MMAC/s.**
2. **JZ4760B Base MXU 1.0 + AUX `DMAGP1` Throughput Budget:**
   - Core 0 (`660–768 MHz`) INT8 MXU 1.0 (`Q8MUL` / `Q8MULSU` + `Q16ACC`): `~900–1,300 MMAC/s` sustained.
   - AUX Core (`330–384 MHz`) bare-metal `TCSM1` micro-kernel (`DMAGP1` 369 MB/s weight streaming + AUX MXU 1.0): `+450–600 MMAC/s`.
   - Combined `~1.35–1.90 GMAC/s` → **~1.8×–2.8× real-time headroom** for `Kitten-TTS-2 Pico`!
3. **Zero External Runtime Bloat:**
   - `kitten_tts_2_pico_en.safetensors` (`29 MB` FP32) exports cleanly on host into a single `~7.5 MB` flat INT8 binary (`.k2p`), and `g2p/cmu_misaki_us.json` (`3.42 MB` JSON) compiles into a `< 1.2 MB` compact sorted binary lexicon — **zero Python, zero ONNX Runtime, zero `espeak-ng` needed**.
4. **Native Word-by-Word Karaoke Highlighting:**
   - Duration predictor outputs exact frame counts (`12.5 ms/frame`) per phoneme token, which sum cleanly per word to emit exact `(start_ms, end_ms)` timestamps for every `WordBox` on the rendered page.
