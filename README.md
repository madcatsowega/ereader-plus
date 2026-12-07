# E-Reader+ (`v0.7.0`) — Modern E-Reader & Real-Time Dual-Core Neural TTS for RS-97 Plus

A distraction-free e-book reader and offline neural audiobook player built natively for the **RS-97 Plus (Ingenic JZ4760B, RetroFW 2.3+ / 2.4+)**.

## Highlights
- **True 1:1 Native `320×480` IPS Typography (Zero IPU Blur):** Optical aspect-corrected FreeType2 rendering (`54×108` Landscape / `108×54` Portrait), perceptual gamma ink-contrast LUTs (`a^0.72` daylight stem darkening, `a^0.92` night anti-bloom), 5 bundled fonts + custom `.ttf`/`.otf` support, EPUB 2/3, TXT, MD, FB2, HTML, and MOBI.
- **Vivante GC200 Hardware-Accelerated UI:** Cover-Art Shelf Grid & List views with sorting (`Recent / Title / Author / Progress`), smooth `0–100%` blue-light warmth (`BLEND_MOD`), 140 ms page slide transitions, frosted-glass overlays, Page Flip scrubber, In-Book Full-Text Search with handheld OSK, interactive Sentence/Passage Highlighting with warm page wash + Highlights Browser & Search (`This Book` / `All Books` + `highlights.md` export), Footnote Peek, Offline Dictionary, `/proc/jz/backlight` control, and **Pocket Audiobook Mode with Key-Lock** (double-tap `START` to unlock).
- **Real-Time Offline Dual-Core Neural TTS (10 Voices, 24 kHz):**
  - **Flagship `Kokoro Nano` (`drmhse/nano-edge-tts-standalone` v2.4, 3.27M, Apache-2.0):** 8 US & UK voices (`Heart`, `George`, `Bella`, `Michael`, `Fenrir`, `Emma`, `Isabella`, `Lewis`), 370K-word US/UK block-indexed lexicons with 691 POS homographs, **In-App Book OOV Name Scanner with 1-tap `Y: Hear` Live Audition** + **Custom Pronunciation Overrides (`pronunciations.txt` — plain respelling or `/IPA/`)**, **4:1 IMA-ADPCM (`TTC2`) Audiobook Cache + Resumable Chapter / Whole-Book Pre-Baker** (dedicated `/audiobooks/<book_id>/` storage with auto-dim overnight mode!), **Smart Resume**, pure C++17 ConvNeXt + DDSP renderer with Radix-8 Stockham FFTs, zero-creak 2-for-1 STFT packing, Base MXU 1.0 `2×3 Q8MAC` + `D16MAC`, zero-copy cached DMA `X`/`Y`, L1-hot `TextSide` attention, and **`72% Q8 / 68% D16` dual-core offload across all 30 Q8 + 10 D16 layers on the 330 MHz JZ4760B AUX core**!
  - **Real-Time Performance at `660 MHz` (`330 MHz` AUX):** **`0.94×` effective RTF at 100% speed** (`1.583×` @ 420 MHz idle → `1.007×` raw / `0.942×` w/ 500 ms inter-sentence pauses @ 660 MHz), `~7 MB` peak working RAM, 6-sentence RAM lookahead, rolling 20 MB LRU disk cache, and word-by-word karaoke highlighting.
  - **Secondary `Micro-Voca` (`Micro Story F/M`, 2.29M):** Lightweight 24 kHz fallback voices sharing the same `6,384 B` bare-metal AUX firmware (`aux/tiny_aux_fw.c`).

## Building & Testing
```bash
# Run host unit tests (ASan+UBSan) and Kokoro Nano quality parity tests
make test
make test-nano

# Build RS-97 Plus binary & gzip-compressed SquashFS OPK (requires RetroFW SDK 2.3 + retrofw-aux)
make -j4 opk
```

## Credits
- **Kokoro Nano (`nano-edge-tts-standalone` v2.4)** — Apache-2.0 (`drmhse/nano-edge-tts-standalone`)
- **Micro-Voca English** — lightweight neural TTS voice backend
- **RetroFW 2.4+ / `jz_aux` / `gc200`** — RS-97 Plus hardware acceleration stack
