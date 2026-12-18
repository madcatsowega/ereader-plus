# E-Reader+ for RS-97 Plus

**A modern, distraction-free e-book reader and real-time offline neural audiobook player — built natively for Anbernic's early RS97 Plus handheld which runs on a 2009-era 32-bit MIPS chip.**

[**Download Latest Release (`ereader-plus.opk`)**](https://github.com/madcatsowega/ereader-plus/releases/latest)

---

## What It Does

E-Reader+ turns an **RS-97 Plus (Ingenic JZ4760B, RetroFW 2.3+)** into a razor-sharp pocket e-reader and offline audiobook player with **no internet, no cloud APIs required**.

### Reading Experience
- **Crisp Native Typography (Zero Scaling Blur):** Renders 1:1 to the `320×480` IPS panel with aspect-corrected FreeType2 fonts (5 bundled serif/sans/mono families + drop-in `.ttf`/`.otf` support), daylight stem darkening, and low-glare night anti-bloom.
- **Cover-Art Bookshelf & Sorting:** Browse your library in a **Cover-Art Shelf Grid** or **Classic List**, filter by *All / Reading / Unread / Finished*, and sort by *Recent, Title, Author,* or *Progress*.
- **Reads Common Formats:** `EPUB 2/3` (with covers, chapters, footnotes & inline illustrations), `TXT`, `Markdown`, `FB2`, `HTML`, and `MOBI`.
- **Comfort & Navigation:** Landscape & Portrait rotation (both hands), smooth `0–100%` hardware blue-light warmth filter (Vivante GC200), 6 day/night themes, 140 ms page slides, Page Flip scrubber, Bookmarks, Footnote Peek, Offline Dictionary, **In-Book Full-Text Search**, and **Interactive Passage Highlighting** with a searchable cross-book Highlights Browser + `highlights.md` export.

### Real-Time Offline Neural Audiobooks (8 Natural Voices)
Press **`A`** on any page and E-Reader+ reads your book aloud with **word-by-word karaoke highlighting**, auto-page-turning, and natural full-sentence inflection — powered by **8 built-in US & British Kokoro neural voices**:

| US Voices | British Voices |
|---|---|
| **Kokoro Heart** (Warm US Female) | **Kokoro George** (Classic UK Male) |
| **Kokoro Bella** (Expressive US Female) | **Kokoro Emma** (Refined UK Female) |
| **Kokoro Michael** (Smooth US Male) | **Kokoro Isabella** (Warm UK Female) |
| **Kokoro Fenrir** (Deep US Male) | **Kokoro Lewis** (Crisp UK Male) |

- **Pocket Audiobook Mode with Key-Lock:** Turns the screen completely off while listening and locks out stray pocket button bumps (double-tap `START` to unlock).
- **Smart Resume:** Automatically replays the active (or previous) sentence when you unpause so you never lose your place.
- **Unfamiliar Name Scanner + Live Audition:** Scans sci-fi/fantasy books against Kokoro's 370,000-word US & UK dictionaries to find unfamiliar names (IE things like *Dejah*, *Thoris*, *Mnementh*, *F'lar*), lets you **hear Kokoro say each name out loud on the spot (`Y`)**, and lets you type a phonetic respelling right on the handheld (`pronunciations.txt`, supporting both plain respellings and `/IPA/`).
- **Pre-Bake Chapters or Whole Books (4:1 ADPCM):** Instead of having the TTS engine process each sentence as it plays, you can pre-process a chapter or the whole book. Later playback then utlizes very little CPU and gives you much better battery life.

---

## Quick Install (RS-97 Plus / RetroFW 2.3+)

1. Download **`ereader-plus.opk`** from the [**Latest Release**](https://github.com/madcatsowega/ereader-plus/releases/latest) (`9.65 MB`, self-contained with all 8 Kokoro voices, 370K US/UK dictionaries, and 5 font families).
2. Copy `ereader-plus.opk` to `/media/RETROFW/apps/` on your SD card.
3. Drop your `.epub` / `.txt` / `.md` / `.mobi` books into `/media/RETROFW/ebooks/`.
4. *(Recommended for real-time neural TTS)* Set E-Reader+'s per-app CPU clock in GMenuNX to **`660 MHz`** (the sweet spot on RS-97 Plus with `jz_aux.ko` + `gc200.ko` loaded, as baked into RetroFW 2.4+).

### Essential Controls

| Context | Controls |
|---|---|
| **Library** | **D-Pad:** Browse covers · **`A`:** Open · **`L`/`R`:** Filter shelf · **`Select`:** Grid / List · **`X`:** Style · **`Y`:** Day/Night · **`Start`:** Library Menu (Sort, Highlights, Quit) |
| **Reading** | **`L`/`R` or D-Pad:** Turn page (or skip sentence while playing) · **`A`:** Play / Pause Voice · **`B`:** Stop Voice / Bookmark · **`X`:** Quick Settings (Font, Warmth, Voice, Speed) · **`Y`:** Day/Night (or Pocket Mode while playing) · **`Select`:** Footer style · **`Start`:** Book Menu (Search, Highlight, Scan Names, Pre-Bake, TOC) |
| **Pocket Audio** | All buttons locked · **Double-tap `START`** within 2 s to unlock |

---

## One of the Lowest-Spec Real-Time Kokoro Neural TTS devices on Earth

Running modern neural text-to-speech locally normally expects a modern multi-core laptop, smartphone, or at minimum a 64-bit quad-core ARM single-board computer with 512 MB–1 GB of RAM.

**The RS-97 Plus runs an Ingenic JZ4760B — a 2009-era 65 nm 32-bit MIPS chip with 128 MB of RAM, 16 KB of L1 cache, and Linux 2.6.31.** On paper, these specs are far under what is needed to run a natural sounding neural TTS at reading speeds. But thanks to a number of bare metal optimizations, this is actually running quite smoothly! In fact this is the lowest end hardware I've seen running something like this (that I'm aware of at least) which is a testament to how efficient these engines are becoming. 

### How Does It Compare to Typical Kokoro Setups?

| Setup | Hardware | Runtime & Footprint | Real-Time Factor (RTF, lower is faster) |
|---|---|---|---|
| **Kokoro-82M (`kokoro-onnx` INT8)** | Raspberry Pi Zero 2 W (Quad-core 64-bit Cortex-A53, 512 MB RAM) | ONNX Runtime (~80 MB weights) | ~`1.5× – 3.0×` *(slower than real time)* |
| **Kokoro-82M (`kokoro-onnx` INT8)** | Raspberry Pi 4 (Quad-core 64-bit Cortex-A72, 2–8 GB RAM) | ONNX Runtime (~80 MB weights) | ~`0.7× – 1.0×` *(near real time)* |
| **`nano-edge-tts-standalone` (Upstream)** | Modern x86 / Apple Silicon CPU | PyTorch / ONNX Runtime (`13 MB` weights, **`600–710 MB` RAM**) | ~`0.005×` |
| **E-Reader+ Kokoro Nano (This Project)** | **RS-97 Plus — Ingenic JZ4760B (2009 65 nm 32-bit MIPS32r1, `660 MHz` + `330 MHz` VPU, `128 MB` RAM, Linux 2.6)** | **Zero-dependency C++17 + MIPS MXU 1.0 ASM + 6.3 KB bare-metal VPU firmware (`3.3 MB` INT8 weights, `~7 MB` peak RAM!)** | **`0.91× – 0.96×` effective RTF @ 100% speed** *(faster than real time!)* |

> **Credit where credit is due:** None of this would be possible without **`drmhse` (Mike Chumba)** and the brilliant Apache-2.0 [`nano-edge-tts-standalone`](https://huggingface.co/drmhse/nano-edge-tts-standalone) architecture, which distills Kokoro down to 3.27M parameters using a vocoder-free harmonic + creak + noise DDSP renderer. Taking that model from **`600–710 MB` of Python/ONNX Runtime RAM** down to **`~7 MB` of working RAM running faster than real time on a 2009 32-bit MIPS chip** is where the bare-metal engineering came in.

---

## How the Optimization Works

Our very first port of Kokoro Nano to the RS-97 Plus took **16.5 seconds to generate 4.2 seconds of speech** (`3.90×` RTF — nearly 4× too slow). Getting it past real-time (`0.91×–0.96×` effective RTF at 660 MHz, **100% bit-exact** between CPU and coprocessor) took a full-stack hardware assault:

1. **Waking Up the Hidden Second CPU (`330 MHz` VPU / AUX Core):**
   The JZ4760B has a second MIPS32 core sitting inside its video decoder block, normally unused outside video playback. We wrote a **`6,384`-byte bare-metal firmware** (`aux/tiny_aux_fw.c`) running out of its 1-cycle zero-wait `TCSM1` SRAM (`32 KB`), fed by the VPU's 2D hardware DMA engine (`DMAGP1`, `258–369 MB/s`). Because the main CPU handles quantization, dequantization, and activations while the AUX core crunches pure matrix math in zero-wait SRAM, sweeping the split on live silicon revealed the exact sweet spot wasn't 50/50 — it was **`72% AUX / 28% Main CPU`** (`68%` for 16-bit layers), cutting neural GEMM time by **-43%** with **0 sample differences out of 149,400**!
2. **Hand-Written Ingenic MXU 1.0 SIMD Assembly (`src/mxu_d16_mips.S`):**
   Standard MIPS32 FPU math runs at ~`20 MFLOP/s` on this chip. Using Ingenic's proprietary Base MXU 1.0 SIMD engine (`2×3` register-blocked `Q8MAC` asymmetric `u6 × u7` + `D16MAC` 16-bit kernels), we hit **`~467 MMAC/s` on Core 0 + `~233 MMAC/s` on AUX (~`700 MMAC/s` dual-core)** — over **30× faster** than scalar floating point, while preserving crisp 16-bit precision on the pitch/phase-sensitive input/output and `TextSide` layers.
3. **Zero-Copy Cached DMA & Startup Slot Pre-Reservation:**
   Linux 2.6 fragments DDR2 quickly once SDL2 and FreeType allocate memory. Pre-reserving 3.5 MB of contiguous cached DMA slots at boot and quantizing/dequantizing directly in place eliminates every extra memory copy across both cores.
4. **Slaying Hidden Embedded Bottlenecks:**
   - Replaced slow `uClibc` `libm` calls (`erff`, `expf`, `logf`, `sinf`, `cosf`, `lrintf`, Box-Muller `randn`) with plain global lookup tables and branch-free IEEE-754 bit math.
   - Built custom **first-stage Radix-8 Stockham FFTs** (`600 = 8×3×5×5`, `120 = 8×3×5`) with **2-for-1 zero-creak STFT packing** (nearly halving 600-point FFTs with zero error) and cache-sequential log-space sliding-window noise sharpening.
   - Releasing each neural stage's scratch buffers immediately cut peak RAM from **`~35 MB` → `~7 MB`**, slashing swap usage by **26×** (`11.4 MB → 0.4 MB`).
   - Packed the 370,000-word US & UK lexicons into file-backed block-indexed binary search tables using **`< 100 KB` of RAM**.

### Verified RS-97 Plus Silicon Benchmarks (`RC=0`, `0` Bit-Exact Diffs)

| Voice | `420 MHz` Idle Benchmark | Projected Raw @ `660 MHz` | **Effective @ `660 MHz` (w/ 500 ms sentence pause)** |
|---|---:|---:|---:|
| **Kokoro George (UK M)** | `1.523×` | **`0.969×`** | **`0.907×`** *(faster than real time)* |
| **Kokoro Heart (US F)** | `1.627×` | `1.035×` | **`0.951×`** *(faster than real time)* |
| **Kokoro Emma (UK F)** | `1.622×` | `1.032×` | **`0.955×`** *(faster than real time)* |

---

## Building from Source

Requires the RetroFW SDK 2.3 toolchain (`GCC 11.2.0`) and `retrofw-aux` headers (`libjzaux`).

```bash
# Run host unit tests (ASan + UBSan) and Kokoro Nano quality parity tests
make test
make test-nano

# Cross-compile RS-97 Plus binary and package gzip SquashFS OPK
make -j4 opk
```

## Credits & Licenses
- **Kokoro Nano (`nano-edge-tts-standalone` v2.4)** — Created by `drmhse` (Mike Chumba), Apache-2.0 ([Hugging Face](https://huggingface.co/drmhse/nano-edge-tts-standalone))
- **Bundled Fonts** — Linux Libertine / Biolinum (OFL), Liberation Sans (OFL), DejaVu Serif / Sans Mono (Bitstream Vera)
- **RS-97 Plus Hardware Stack** — RetroFW 2.4+, `jz_aux.ko`, `gc200.ko`, SDL 2.30.11

---

## About This Project

This is a personal hobby project built for my own RS-97 Plus using AI-assisted workflows, with all features and builds tested on real hardware. I'm sharing it as-is in case others find it useful, but I'm not accepting pull requests or providing ongoing support / issue triage. Feel free to fork the repository and adapt it however you like!
