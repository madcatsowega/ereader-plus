# E-Reader+ Studio (PC Companion Baker)

Multi-core desktop companion for **E-Reader+** on the RS-97 Plus (`169.254.1.1`).

## Features
- **~78× Real-Time Multi-Core Baking:** Compiles the exact same C++ `BookParser`, `ProsodyParser`, `NanoG2P`, `NanoTtsEngine`, and 4:1 IMA-ADPCM (`TTC2`) format as E-Reader+ — zero cache misses and exact word-by-word karaoke sync on your handheld.
- **Studio 16-bit (`D16_ALL`) or Fast 8-bit (`Q8`) Quality:** Bake entire 7-hour novels in ~5 minutes on a 4-core PC, then listen on your RS-97 Plus at **0% synthesis CPU**.
- **Pronunciation Studio & Live Audition:** Scan any book for unfamiliar character/place names in `< 0.2s`, hear how Kokoro Nano speaks each word live on your PC speakers in ~40 ms, edit respellings or `/Kokoro IPA/`, and sync `pronunciations.txt` to your handheld.
- **1-Click RS-97 Plus USB Sync:** Pull books from `/media/RETROFW/ebooks/`, upload new EPUBs, sync only new baked `.ttc` chunks + `pronunciations.txt`, or free SD space.

## Quick Start
```bash
# Build native engine + launch GUI
./companion/run_baker.sh
```
Requires: `g++`, `libexpat1-dev`, `zlib1g-dev`, `python3-pyqt5`, and an audio player (`pw-play`, `paplay`, `aplay`, or `ffplay`).
