# E-Reader+ Studio (Desktop Reader, Baker & RS-97 Plus Companion)

Cross-platform (**Linux + Windows**) desktop companion for **E-Reader+** on the RS-97 Plus (`169.254.1.1`).

## Features
- **Desktop E-Reader & Live Kokoro Nano Karaoke:** Read & listen on your PC with Warm Paper / Sepia / Night / AMOLED themes, serif typography, Studio 16-bit neural voices (`~40 ms` per sentence via persistent daemon), instant `<1 ms` playback of pre-baked chapters, smooth 30 Hz word-by-word karaoke highlighting, double-click any sentence to listen, and right-click any word to audition or fix its pronunciation!
- **2-Way RS-97 Plus Progress & Highlights Sync:** Pull your exact chapter, byte offset, bookmarks, and highlights from `/media/RETROFW/.ereader-plus/books_state/<book_id>.ini`, read/listen on PC, and push your updated place right back to the handheld.
- **Multi-Core Audiobook Baker (~78× Real Time on 4 Cores):** Uses the exact same C++ `BookParser`, `ProsodyParser`, `NanoG2P`, `NanoTtsEngine`, and 4:1 IMA-ADPCM (`TTC2`) format as E-Reader+ for 100% cache hit rate and 0% synthesis CPU on the handheld.
- **Pronunciation Studio & OOV Name Scanner:** Scan any book for unfamiliar character/place names in `<0.2s`, hear how Kokoro speaks them live, edit respellings or `/Kokoro IPA/`, and sync `pronunciations.txt` to your handheld.
- **RS-97 Plus Device Manager & Power Control:** Browse handheld books & baked SD usage, instant-match local copies in `~/Downloads`, auto-retry USB FTP sync, upload/delete books, and safely view/adjust GMenuNX+ `backlightTimeout` (`gmenu2x.conf`).

## Linux Quick Start
```bash
./companion/run_baker.sh
```
Requires: `g++`, `libexpat1-dev`, `zlib1g-dev`, `python3-pyqt5`, and an audio player (`pw-play`, `paplay`, `aplay`, or `ffplay`).

## Windows Quick Start
Download the standalone **`E-Reader-Plus-Studio-Windows.zip`** from the GitHub Releases (or Actions artifacts), unzip, and double-click **`E-Reader-Plus-Studio.exe`** — zero Python or compiler install needed!
