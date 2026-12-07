# E-Reader+ — Product & Technical Specification (v0.1 Draft)

> **Target:** RS-97 Plus (Ingenic JZ4760B, RetroFW 2.3+ / 2.4+, Kernel+ #12+)  
> **Status:** Living draft — open for iteration as we finalize design & Neural TTS architecture.

---

## 1. Vision & Design Principles

Build a **genuinely modern, cozy, pocket-sized e-reader and neural audiobook player** for the RS-97 Plus that feels closer to a contemporary Kindle / Kobo / Apple Books app than a retro homebrew utility:

1. **Typography First:** Razor-sharp anti-aliased fonts properly aspect-corrected for the `320×480` IPS panel, generous whitespace, clean margins, and rock-solid layout preservation across font-size and rotation changes.
2. **Eye Comfort Everywhere:** Day & Night modes, curated paper themes, and a smooth **scaling blue-light / warmth filter** (hardware-accelerated with zero RGB565 banding).
3. **One-Handed & Rotatable Ergonomics:** Read in **Landscape** or rotate **`90°` / `270°` into Portrait** for a tall paperback aspect ratio (`3:4`) with tactile **L / R shoulder-button page turns**.
4. **Natural Neural TTS:** High-quality, low-latency **on-device Neural TTS** engineered specifically for the JZ4760B (INT8/INT16 + Base MXU 1.0 + optional 330 MHz AUX offload), with synchronized sentence highlighting, auto-page-turns, and screen-off **Pocket Audiobook Mode**.
5. **Hardware-Crafted Polish:** Smooth 60 FPS Vivante GC200 page transitions, 9-tap frosted-glass quick-settings drawers, and zero-overhead idle power efficiency.

---

## 2. Display, Themes & Blue-Light Comfort

### 2.1 Color Themes (Display Modes)
Users can quick-toggle **Day ↔ Night** or pick from curated modern palettes:

| Mode | Background | Primary Text | Accent / Highlight | Intent |
|---|---|---|---|---|
| **Day (Warm Paper)** | `#F8F5EE` | `#1E1D1B` | `#3B6EA5` | Default crisp daylight reading |
| **Pure Paper** | `#FFFFFF` | `#121212` | `#2563EB` | Maximum daytime contrast |
| **Sepia Vintage** | `#F2E5CE` | `#3B2B1C` | `#A65D2E` | Soft parchment warmth |
| **Night (Slate Dark)** | `#16191E` | `#D8DEE9` | `#6AA9FF` | Comfortable low-glare dark mode |
| **Night (True Black)** | `#080809` | `#B8BDC7` | `#D49B54` | Ultra-dim bedtime reading |
| **Sage Calm** | `#E8EFE6` | `#1F2B21` | `#3D7A52` | Gentle muted green tint |

### 2.2 Scaling Blue-Light Adjustment (Warmth Slider)
- **Control:** Smooth continuous/stepped slider from **`0%` (Neutral 6500K)** to **`100%` (Deep Candlelight ~2500K)** in `5%` or `10%` increments, independent of theme (works in both Day and Night modes!).
- **Visual Behavior:** Attenuates the blue channel (and gently softens green) across **text, page background, UI overlays, and book covers** uniformly so no bright-white UI element ever breaks night vision.
- **Hardware Implementation:** Applied cleanly in a single pass via **Vivante GC200 `BLEND_MOD` color-temperature multiply + 4×4 Bayer hardware ordered dithering** (`libgc200.a`), keeping CPU usage at ~0% and eliminating RGB565 gradient banding on dark/warm palettes.
- **Brightness Integration:** Direct in-app backlight slider (`1..100%` + `0%` PWM-off for audiobook listening) via RetroFW sysfs backlight control.

---

## 3. Typography & Bundled Fonts

Rendered directly with **FreeType2** (`libfreetype.so.6.17.4` in SDK 2.3 sysroot) into a cached alpha glyph atlas (with kerning and subpixel-quality anti-aliasing), accounting accurately for the `Y030XX067A` panel's physical pixel aspect ratio on the **`480×320` RetroFW SDL2 framebuffer** (`4:3` physical screen → `8:9` pixel pitch):
- **Landscape (`480×320`):** `FT_Set_Char_Size(..., horz_dpi = 81, vert_dpi = 72)` (`9:8` exact optical proportion).
- **Portrait (`320×480` rotated 90°/270°):** `FT_Set_Char_Size(..., horz_dpi = 64, vert_dpi = 72)` (`8:9` exact optical proportion).

### 3.1 Bundled Open-Source (OFL) Fonts
1. **Linux Libertine / Literata** *(Book Serif — Default)* — Full Regular, Italic, Bold, Bold-Italic family for true literary typesetting.
2. **Linux Biolinum / Atkinson Hyperlegible** *(Humanist Sans)* — High character distinction and effortless scanning.
3. **DejaVu Serif** *(Classic High-Contrast Serif)* — Bold, crisp small-size legibility.
4. **Liberation Sans / Inter** *(Clean Modern Sans)* — Crisp UI chrome and modern sans reading option.
5. **DejaVu Sans Mono** *(Monospace)* — Clean technical / code reading option.
- **Custom User Fonts:** Drop any `.ttf` / `.otf` into `/media/RETROFW/.ereader-plus/fonts/` and it automatically appears in the font picker.

### 3.2 Kindle-Grade Micro-Typography & Layout
- **Font Size:** 7 granular steps (`14 pt` to `26 pt`).
- **Line Spacing:** Tight (`1.20×`), Balanced (`1.38×`), Airy (`1.58×`).
- **Margins:** Narrow, Medium, Wide.
- **Alignment:** Left-aligned (ragged right) or **Justified with Automatic English Hyphenation** (embedded TeX Liang hyphenation patterns so narrow 3:4 Portrait pages never suffer ugly word-spacing rivers!).
- **Widow & Orphan Control:** Prevents single stranded lines at the top or bottom of pages.
- **Chapter Opener Pages:** Generous top breathing room, small-caps chapter label, subtle hairline divider, and clean chapter title styling.
- **Rich Text & Inline Illustrations:** Proper rendering of *italics*, **bold**, headings, blockquotes, scene dividers (`* * *`), and aspect-scaled inline EPUB illustrations (automatically soft-dimmed/tinted in Night & Sepia modes so white art never blinds you at night).
- **Word-Level Bounding Boxes:** Every laid-out word stores its `(chapter, byte_offset, byte_len, x, y, w, h)` so **word-by-word Neural TTS karaoke highlighting** and **offline word dictionary lookup** glide with pixel precision!
- **Zero-Drift Reflow:** Reading position is anchored to the exact `(chapter_index, utf8_byte_offset)` so changing font size, margins, or screen rotation keeps you on the exact same sentence.

---

## 4. Screen Rotation & Handheld Controls

### 4.1 Orientation Modes
| Orientation | Logical Reading Canvas | Aspect | Ideal Grip |
|---|---|---|---|
| **Landscape (`0°`)** | Wide (`480×320` native) | 4:3 | Classic two-handed handheld |
| **Portrait Right (`90° CW`)** | Tall (`320×480` native-grid rotated) | **3:4 (Paperback!)** | Vertical hold — **L/R along side edge** |
| **Portrait Left (`270° CCW`)** | Tall (`320×480` native-grid rotated) | **3:4 (Paperback!)** | Flipped vertical hold for opposite hand |

- **Crisp Native-Grid Rendering:** In Portrait mode, FreeType rasterizes glyphs onto the rotated target pixel grid directly (rather than rotating a blurred bitmap), preserving full panel sharpness.
- **Auto-Rotated D-Pad:** Up/Down/Left/Right automatically remap to match the active screen orientation.
- **Quick-Rotate Shortcut:** Available inside the Quick Drawer or via a configurable combo (e.g., `Select + Y`).

### 4.2 Control Scheme (Reader Mode)
| Input | Landscape (`0°`) | Portrait (`90°` / `270°`) |
|---|---|---|
| **R Shoulder** | Next Page | Next Page *(swappable with L in settings)* |
| **L Shoulder** | Previous Page | Previous Page *(swappable with R in settings)* |
| **D-Pad Right / Down** | Next Page | Next Page (auto-oriented) |
| **D-Pad Left / Up** | Previous Page | Previous Page (auto-oriented) |
| **A** | Play / Pause Neural TTS | Play / Pause Neural TTS |
| **B** | Back / Dismiss Overlay (Hold: Toggle Bookmark) | Back / Dismiss Overlay |
| **X** | Open Quick Reader Drawer (Theme / Warmth / Font / Rotate / TTS) | Open Quick Reader Drawer |
| **Y** | Quick Day ↔ Night Toggle (or Screen-Off Audio Mode while TTS active) | Quick Day ↔ Night Toggle / Screen-Off Audio |
| **Start** | Book Menu (Table of Contents, Bookmarks, Go to %, Library) | Book Menu |
| **Select** | Toggle Minimal Footer / Status Bar | Toggle Minimal Footer / Status Bar |

*(Note: Exact L/R direction in Portrait will include a 1-tap "Swap L/R Page Turn" toggle so whichever side feels natural for "Next Page" matches your thumb/index finger!)*

---

## 5. Modern UI Architecture (SDL2 + Vivante GC200)

- **Library Home Screen:**
  - **"Continue Reading" Hero Card** at the top with cover thumbnail, title, author, chapter name, and completion percentage.
  - **Smart Shelves & Filters:** `All`, `Reading`, `Unread`, `Finished`, `By Author`, `Recently Added`.
  - **Auto-Generated Cloth Book Covers:** Coverless `.epub` / `.txt` books automatically receive a tasteful typographic cover (muted cloth palette hashed from the title + crisp serif typography + GC200 Bayer-dithered spine gradient) so the shelf never shows blank boxes.
  - **Bookshelf View** (toggleable Cover Grid vs. Clean List) scanning `/media/RETROFW/books` (and `/home/retrofw/books`), with cached thumbnails in `/media/RETROFW/.ereader-plus/cache/`.
  - **Instant Resume:** Optionally launches straight into the last book & exact sentence (with 1-button jump to Library).
- **Reader View (Kindle / Kobo Polish):**
  - **Smart Progress & Time-Left Footer:** Ultra-thin **2 px bottom progress hairline with chapter tick-marks**, plus dynamically calibrated `"12 min left in chapter"` / `"4h 20m left in book"` (or exact TTS duration), live `/proc/jz/battery` indicator, and clock. Tap `Select` to cycle: *Time Left → Page X of Y → Book % → Complete Zen Mode*.
  - **Page Flip Timeline Scrubber + Return Breadcrumb:** Hold/scrub smoothly across pages/chapters with instant preview, and press `B` to snap right back to your previous page.
  - **Floating Footnote Peek:** Displays EPUB footnotes in a frosted-glass bottom card without leaving the current page.
  - **Animated Bookmark Ribbon & Quote Saver:** Drop a sleek corner bookmark ribbon (`Hold B`) or save the active TTS sentence / paragraph to `/media/RETROFW/.ereader-plus/highlights/` (clean Markdown).
  - **Offline Mini Dictionary Lookup:** Enter quick word-cursor mode on any page to pop a frosted-glass definition card using an offline compressed English dictionary on SD.
  - **Tactile GC200 Transitions:** Fast `~140 ms` eased slide/dissolve page turns (plus `Instant` mode) and optional whisper-subtle paper vignette/grain (4×4 Bayer dithered).
- **Quick Reader Drawer (`X`):**
  - Slides smoothly over the live page with a **9-tap Vivante GC200 frosted-glass backdrop blur** (`libgc200.a`), giving instant live preview as you adjust:
    - Theme swatches (Day / Paper / Sepia / Slate / Night / Sage)
    - Blue-Light Warmth slider (`0%–100%`) & `/proc/jz/backlight` Brightness slider
    - Font family, size, spacing, margins & hyphenated justification
    - Orientation (`0° / 90° / 270°`) + L/R page-turn swap
    - TTS Voice, Speed (`0.75×–2.0×`), Word Highlight toggle, and Sleep Timer (`Off / 15m / 30m / 60m / End of Chapter`)
- **Power-Aware Idle Loop:**
  - When no animation or TTS synthesis is running, the app blocks cleanly on `SDL_WaitEvent()` (0% CPU, minimal battery draw).

---

## 6. E-Book Format Support

All parsing in lightweight, streaming native C/C++ (using SDK 2.3 sysroot `libzip`, `libexpat`, `libpng`, `libjpeg`):

1. **Tier 1 (Launch):**
   - **EPUB 2 / EPUB 3 (`.epub`):** `META-INF/container.xml`, OPF spine & metadata (title, author, cover), NCX & EPUB3 `nav.xhtml` TOC, inline images, footnotes, bold/italic/heading/blockquote spans, chapter pagination cache.
   - **Plain Text (`.txt`) & Markdown (`.md`):** Automatic UTF-8 / Latin-1 detection, **smart Project Gutenberg hard-wrap unwrapping**, automatic chapter heading detection, and Markdown formatting.
2. **Tier 2 (Built-In Lightweight Extensions):**
   - **FB2 / FB2.ZIP (`.fb2`, `.fb2.zip`)** & **HTML (`.html`, `.htm`)** — reuses `libexpat` + `libzip`.
   - **DRM-free MOBI / PalmDOC (`.mobi`, `.prc`)** — pure-C PalmDB + LZ77 decompression feeding our HTML text extractor.

---

## 7. Neural Text-to-Speech (TTS) Engine Architecture

### 7.1 Hardware Envelope & Real-Time Target
- **Compute:** Main Core0 (`660 MHz` default / up to `816 MHz`, Base MXU 1.0) + AUX Core1 (`330 MHz`, Base MXU 1.0, `60 KB` zero-wait SRAM, `258–369 MB/s` `DMAGP1` DDR2 streaming).
- **RAM Budget:** Keep entire TTS runtime + weights + audio ring buffer under **25–35 MB** (out of 128 MB DDR2).
- **Target Performance:** **≥ 1.0× real-time** (ideally `1.5×–2.5×` real-time so synthesis bursts complete ahead of playback and CPU can sleep/scale down between sentences).
- **Output:** Clean 16 kHz or 22.05 kHz 16-bit mono/stereo PCM to JZ4760B's 24-bit DAC via SDL2 Audio.

### 7.2 Neural TTS Pipeline
```text
Book Text (Current Sentence)
   │
   ▼
[1. Text Normalizer & Sentence Chunker]
   (Numbers, abbreviations, punctuation pauses, exact char-offset map for highlighting)
   │
   ▼
[2. Lightweight Offline G2P / Phonemizer]
   (Compact CMUdict lexicon + rule/tiny-neural OOV fallback, or lightweight eSpeak-NG phonemizer)
   │
   ▼
[3. Pure-C INT8/INT16 Neural Acoustic Model + Fast Vocoder]  ◄── Core0 MXU 1.0 (+ AUX DMAGP1 offload)
   • Predicts durations (gives exact word/sentence highlight timing!) + acoustic features at ~60–86 Hz
   • Reconstructs waveform via frame-rate neural vocoder (Vocos / iSTFTNet) or sparse-GRU (LPCNet)
   │
   ▼
[4. Sentence Lookahead Ring Buffer (2–3 sentences ahead)]
   │
   ▼
[5. SDL2 Audio Output + Live Karaoke Highlight + Auto Page-Turn]
```

### 7.3 Candidate On-Device Neural Models to Benchmark (Phase 1 Research Spike)
Before committing to a single model, we will benchmark real MAC counts, RAM footprint, voice naturalness, and MIPS32 + Base MXU 1.0 + AUX `DMAGP1` speed on actual RS-97 Plus silicon (all exported to flat INT8 binary weights — **zero Python, zero ONNX Runtime**):

1. **Option A — `Nix-TTS` (5.23M params, Distilled End-to-End VITS, `~5.5 MB` INT8):**
   - *Why it shines:* Specifically distilled from a 29M VITS teacher down to **5.23M params** (`6.03M` with stochastic duration predictor) for edge CPUs; non-autoregressive, single forward pass, tiny RAM footprint (**~12–18 MB** total in pure C).
2. **Option B — `Kitten-TTS-2 Pico` (~7.2M params, StyleTTS2-lite + iSTFTNet, `~4–7 MB` INT8/INT4, Apache 2.0):**
   - *Why it shines:* Expressive StyleTTS2-derived prosody paired with an **iSTFTNet** vocoder (predicts spectral frames at low rate + fast inverse FFT rather than heavy sample-rate transposed convolutions), making it a top candidate for natural long-form reading in **~12–18 MB** RAM.
3. **Option C — `Piper x_low` (VITS 16 kHz, ~5–7M params, `~6–8 MB` INT8):**
   - *Why check:* Massive library of pre-trained voices (`lessac`, `ryan`, `amy`, etc.) with built-in duration modeling; we will benchmark whether its 16 kHz mini HiFi-GAN hits `≥ 1.0×` real-time with Core 0 + AUX MXU 1.0 INT8 kernels.
4. **Option D — `tiny-tts` (1.6M params) / Tiny Acoustic + `LPCNet` / `Vocos-micro`:**
   - Ultra-fast fallback ceiling if heavier models fall short of `1.0×` RT; plus optional **`espeak-ng` + MBROLA diphone** ultra-low-battery instant mode (< 8 MB RAM).
5. **Optional Bonus Mode — Pre-Synthesized / Companion Synced Audiobook Mode:**
   - Ability to also load sidecar neural audio + timestamp files (for massive multi-voice studio audiobooks) while keeping **100% offline on-device Neural TTS** as the primary hero feature.

### 7.4 Real JZ4760B Dual-Core ("AUX NPU") & MXU 1.0 Execution Model
*(Important: JZ4760B is **not** SMP Linux — `sched_setaffinity(CPU1)` does not exist; the second core is the bare-metal 330 MHz AUX/VPU core, and the GPU is the 2D Vivante **GC200**, not GC860.)*
- **Core 0 (660–816 MHz, Linux):** Runs SDL2 UI, EPUB parser, G2P/phonemizer, text chunker, audio ring buffer, and half of the INT8 GEMM/Conv1D work using verified **Base MXU 1.0** `.word` macros (`Q8MUL`/`Q8MULSU`, `D16MUL`/`D16MAC`, `Q16ACC`, `D32ASUM` — cross-checked against `jz_mxu.h` and silicon-tested; GCC 11.2 does not take `-mmxu`).
- **AUX Core (330 MHz bare-metal via `jz_aux.ko`):** Acts as a **custom tiled INT8 Neural Coprocessor ("DIY NPU")** — pulls INT8 weight/activation tiles directly from contiguous DDR2 into 1-cycle `TCSM1` via **`DMAGP1` (`258–369 MB/s`) + `VPUTLB`**, runs its own Base MXU 1.0 dot-products/Conv1D or `iSTFT`, and pushes output tiles back to DDR2 asynchronously while Core 0 handles the other half + audio playback!
- **Mandatory `cpu_idle()` Safety Guard:** Any AUX neural job **must** arm our silicon-proven `SCHED_IDLE` (`policy = 5`) anti-idle guard thread *only* while `aux_busy == 1` (disarmed when idle) so Linux `cpu_idle()` MIPS `wait` never corrupts an active AUX job.

### 7.5 Prosody-Aware E-Reader Backend (`ProsodyParser`)
Because the e-reader understands document structure (chapters, headings, paragraphs, dialogue quotes, italics), it feeds rhythmically annotated `SpeechChunk` units to the neural synthesizer so long-form listening sounds like a calm, natural audiobook narrator:

```cpp
enum class BoundaryType {
    CLAUSE_COMMA,      // ~180 ms (only when splitting sentences > 180 chars)
    SEMICOLON_COLON,   // ~320 ms
    SENTENCE_END,      // ~480 ms (.)
    QUESTION_EXCLAIM,  // ~580 ms (?, !)
    DIALOGUE_TURN,     // ~680 ms (speaker switch between quoted paragraphs)
    PARAGRAPH_BREAK,   // ~950 ms (\n\n)
    CHAPTER_HEADER     // ~1400 ms (section / chapter title)
};

struct SpeechChunk {
    std::string text;          // Clean UTF-8 text WITH trailing punctuation intact
    uint16_t pause_after_ms;   // Deterministic silence appended AFTER vocoder tail-trim
    float length_scale;        // 1.02 dialogue, 1.08 narration, 1.15 chapter header
    float noise_scale;         // 0.65 narration, 0.72–0.75 dialogue expressiveness
    float noise_scale_w;       // ~0.80 stochastic duration variance (non-metronomic)
    uint32_t text_offset;      // Exact byte offset in chapter for live highlight + sync
    uint16_t text_length;      // Byte length of highlighted span
};
```

#### Parsing & Audio-Stitching Rules
1. **Normalize "TTS-Breaker" Punctuation:** Convert word-adjacent em-dashes (`—` / `--`) to `, `, normalize mid-sentence ellipses (`...` / `…`) to `, ` and terminal ellipses to `.`, and normalize smart quotes (`“ ” ‘ ’` → `" '`) while preserving dialogue quotes.
2. **Abbreviation & Initial Protection:** Never false-split on honorifics or initials (`Mr.`, `Mrs.`, `Ms.`, `Dr.`, `St.`, `vs.`, `U.S.`, single-letter initials like `J. R. R.`).
3. **Keep Clauses Intact (up to ~180 chars):** Only split at commas/semicolons/colons on very long sentences so the neural model naturally handles mid-sentence pitch lifts and terminal cadence drops.
4. **Dialogue & Header Modulation:**
   - Detect speaker turns (`..."` followed by `"...`) → crisp `680 ms` `DIALOGUE_TURN` instead of a full `950 ms` narrative break.
   - Dialogue lines: slightly livelier (`length_scale ≈ 1.02`, `noise_scale ≈ 0.74`).
   - Narrative prose: calm audiobook cadence (`length_scale ≈ 1.08`, `noise_scale ≈ 0.65`).
   - Chapter/section headers: deliberate (`length_scale ≈ 1.15`, `pause_after_ms = 1400`).
5. **Custom Pronunciation Dictionary:** Optional user file `/media/RETROFW/.ereader-plus/pronunciations.txt` (`word = phonetic/respelling`) for fantasy, sci-fi, and proper names before phonemization.
6. **Vocoder Tail-Trimming + Cosine Crossfade:** Scan backward from synthesized PCM until `abs(sample) > 80` (~-52 dB), keep `15 ms` of natural decay, apply a `6–8 ms` cosine fade-out/fade-in, and append exact `pause_after_ms` of zeroed PCM (eliminating both unpredictable double-pauses and click artifacts).

### 7.6 Memory Budget on RS-97 Plus (128 MB DDR2 + 48 MB LZO `ramzswap0`)
- **Physical DDR2 (128 MB):**
  - RetroFW kernel + SDL2 + GC200 surfaces + FreeType glyph cache: `~24–28 MB`
  - Active INT8 neural weights (kept resident in DDR2): `~5–22 MB` (model-dependent)
  - Static activation scratchpad + 3-sentence lookahead PCM ring buffer: `~10–18 MB`
  - Remaining free DDR2 / page cache headroom: `~60–85 MB`
- **Active ZRAM (`/dev/ramzswap0`, 48 MB LZO, prio 100):**
  - Safely absorbs cold buffers (single-language `espeak-ng` tables, parsed EPUB chapter text, cover cache) without OOM spikes.

### 7.7 TTS Reading Features
- **Live Word-by-Word + Sentence Karaoke Highlighting:** Uses the neural duration predictor's exact phoneme/frame durations mapped back to each word's `(text_offset, text_length)` to glide a soft translucent pill highlight **word-by-word** in real time (with subtle sentence underline and automatic page turns!).
- **Speed Control:** `0.75×`, `0.9×`, `1.0×`, `1.15×`, `1.25×`, `1.5×`, `1.75×`, `2.0×` (directly scales neural duration predictor — natural pitch without chipmunk artifacts!).
- **Sentence Scrubbing:** Tap L/R while reading aloud to jump back/forward by sentence or paragraph.
- **Pocket Audiobook Mode (Screen-Off Listening):** 1-tap turns LCD backlight completely off (`backlight=0` via Kernel+ PWM-off) while Neural TTS continues smoothly to headphones; L/R still skips sentences and volume still works.
- **Sleep Timer:** Fade-out audio smoothly after 15 / 30 / 60 minutes or at end of current chapter, auto-saving exact sentence bookmark.

---

## 8. Storage, Packaging & Device Paths

- **OPK Package:** `/media/RETROFW/apps/ereader-plus.opk` (built with `mksquashfs -comp gzip`, bundled fonts + default neural voice model).
- **Books Directory:** `/media/RETROFW/books/` (auto-created if missing; also scans subdirectories).
- **User Data & Cache:** `/media/RETROFW/.ereader-plus/`
  - `config.ini` (global theme, warmth, font, orientation, TTS voice/speed)
  - `library.db` or compact binary/JSON index (reading progress, bookmarks, per-book metadata)
  - `cache/` (decoded cover thumbnails, chapter pagination caches)
  - `fonts/` (optional user `.ttf` / `.otf` fonts)
  - `voices/` (optional additional neural voice packs)

---

## 9. Phased Implementation Roadmap

### Phase 1 — Neural TTS Feasibility & Silicon Benchmark Spike
- Evaluate candidate lightweight neural TTS models (Vocos/iSTFTNet-based tiny TTS, KittenTTS/Piper-nano, LPCNet) on host & cross-compile a standalone pure-C INT8 + MXU 1.0 micro-benchmark to RS-97 Plus.
- Measure real-time factor (RTF), RAM usage, audio clarity (16 vs 22.05 kHz), and Core0 vs. Core0+AUX throughput on real JZ4760B hardware.
- Lock in the winning neural model + voice pack format.

### Phase 2 — Core Modern E-Reader Engine (Visual Foundation)
- SDL 2.30.11 + `libgc200.a` renderer with `0° / 90° / 270°` native-grid rotation & aspect-corrected FreeType2 typography.
- Streaming EPUB + TXT/MD parser (`libzip` + `libexpat`), zero-drift reflow engine, and instant pagination cache.
- All 6 Day/Night themes + GC200 hardware scaling Blue-Light Warmth filter + 4×4 Bayer dithering.
- Modern Library Bookshelf (cover art + Continue Reading) and 9-tap frosted-glass Quick Reader Drawer.

### Phase 3 — Integrated Neural TTS & Audiobook Experience
- Wire the Phase 1 pure-C Neural TTS engine into the Reader with sentence chunking, lookahead ring buffer, and synchronized highlight + auto-page-turn.
- Add natural duration-scaled playback speed, sentence scrubbing, Sleep Timer, and `backlight=0` Pocket Audiobook Mode.

### Phase 4 — Polish, Battery Tuning & OPK Release
- Power/idle profiling (0% idle CPU when reading silently; clock-aware TTS bursts).
- Multi-voice pack support, custom user fonts, and final `-comp gzip` OPK packaging & live verification on RS-97 Plus.
