#!/usr/bin/env python3
"""
E-Reader+ Studio — Desktop Reader & Live Kokoro Nano Karaoke Player Widget
Supports:
  - Warm Paper / Sepia / Night / AMOLED reading themes & serif typography
  - Persistent Kokoro Nano Studio 16-bit TTS daemon with 2-sentence prefetch
  - Instant playback of pre-baked TTC2 audiobooks (<1 ms decode)
  - 30 Hz smooth sentence + word-by-word karaoke highlighting
  - Double-click any sentence to read from there; right-click any word to audition/fix pronunciation
  - 2-Way reading progress, bookmarks & highlights sync with RS-97 Plus books_state/<book_id>.ini
"""

import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import (
    QColor, QFont, QTextCharFormat, QTextCursor, QTextBlockFormat
)
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QTextEdit, QMenu, QAction, QMessageBox, QFrame, QApplication
)

IS_WINDOWS = (sys.platform == "win32")
SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0

READER_THEMES = {
    "Warm Paper": {
        "bg": "#F7F1E3", "fg": "#28221C", "sent_hl": "#EFE1BE",
        "word_hl": "#E4A847", "word_fg": "#1B150E", "hl_mark": "#F6E2A4",
        "border": "#DDD2BC", "meta": "#746858",
    },
    "Sepia": {
        "bg": "#EFE2C6", "fg": "#362819", "sent_hl": "#E4CFA5",
        "word_hl": "#D48B32", "word_fg": "#181008", "hl_mark": "#EED48A",
        "border": "#D1BC94", "meta": "#6F5940",
    },
    "Night": {
        "bg": "#181C23", "fg": "#DED8CE", "sent_hl": "#262E3C",
        "word_hl": "#D98A3C", "word_fg": "#16181E", "hl_mark": "#3A3322",
        "border": "#2E3543", "meta": "#929BAA",
    },
    "AMOLED": {
        "bg": "#0B0D10", "fg": "#D4CFC6", "sent_hl": "#1A202B",
        "word_hl": "#E09443", "word_fg": "#101216", "hl_mark": "#332B1A",
        "border": "#222730", "meta": "#808998",
    },
}


def find_linux_player():
    for cmd in ("pw-play", "paplay", "aplay"):
        p = shutil.which(cmd)
        if p:
            return [p]
    p = shutil.which("ffplay")
    if p:
        return [p, "-nodisp", "-autoexit", "-loglevel", "quiet"]
    return None


def parse_book_state_ini(text: str) -> dict:
    st = {
        "chapter": 0, "offset": 0, "progress": 0.0,
        "opened": int(time.time()), "read_sec": 0, "finished": 0,
        "bookmarks": [], "highlights": [],
    }
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k == "chapter":
            try: st["chapter"] = int(v)
            except ValueError: pass
        elif k == "offset":
            try: st["offset"] = int(v)
            except ValueError: pass
        elif k == "progress":
            try: st["progress"] = float(v)
            except ValueError: pass
        elif k == "opened":
            try: st["opened"] = int(v)
            except ValueError: pass
        elif k == "read_sec":
            try: st["read_sec"] = int(v)
            except ValueError: pass
        elif k == "finished":
            try: st["finished"] = int(v)
            except ValueError: pass
        elif k == "bm":
            parts = v.split("|", 2)
            if len(parts) == 3:
                try:
                    st["bookmarks"].append({
                        "chapter": int(parts[0]), "offset": int(parts[1]), "label": parts[2]
                    })
                except ValueError:
                    pass
        elif k == "hl":
            parts = v.split("|", 5)
            if len(parts) == 6:
                try:
                    st["highlights"].append({
                        "chapter": int(parts[0]), "start": int(parts[1]), "end": int(parts[2]),
                        "ts": int(parts[3]), "ch_title": parts[4], "text": parts[5],
                    })
                except ValueError:
                    pass
    return st


def serialize_book_state_ini(st: dict) -> str:
    def san(s: str) -> str:
        return s.replace("|", " ").replace("\r", " ").replace("\n", " ")

    lines = [
        f"chapter={int(st.get('chapter', 0))}",
        f"offset={int(st.get('offset', 0))}",
        f"progress={float(st.get('progress', 0.0)):.2f}",
        f"opened={int(st.get('opened', int(time.time())))}",
        f"read_sec={int(st.get('read_sec', 0))}",
        f"finished={int(st.get('finished', 0))}",
    ]
    for bm in st.get("bookmarks", []):
        lines.append(f"bm={bm['chapter']}|{bm['offset']}|{san(bm['label'])}")
    for hl in st.get("highlights", []):
        lines.append(
            f"hl={hl['chapter']}|{hl['start']}|{hl['end']}|{hl['ts']}|"
            f"{san(hl['ch_title'])}|{san(hl['text'])}"
        )
    return "\n".join(lines) + "\n"


class PersistentTtsServer:
    """Keeps ONE ereader-baker-cli serve process alive for ~40 ms Studio 16-bit rendering."""

    def __init__(self, cli_bin: Path, assets_dir: Path, pron_path: Path):
        self.cli_bin = cli_bin
        self.assets_dir = assets_dir
        self.pron_path = pron_path
        self._proc = None
        self._lock = threading.Lock()

    def ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        args = [
            str(self.cli_bin), "serve",
            "--assets", str(self.assets_dir),
            "--pron", str(self.pron_path),
        ]
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=SUBPROC_FLAGS,
        )
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("Kokoro TTS server failed to start.")
        obj = json.loads(line)
        if not obj.get("ready"):
            raise RuntimeError(f"Kokoro TTS server error: {obj}")

    def reload_pronunciations(self):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(f"RELOAD\t{self.pron_path}\n")
                self._proc.stdin.flush()
                self._proc.stdout.readline()
            except Exception:
                self.close()

    def render(self, voice_idx: int, speed_pct: int, quality: str,
               chunk: dict, ttc_path: str, wav_path: str) -> dict:
        clean_txt = chunk["text"].replace("\t", " ").replace("\r", " ").replace("\n", " ")
        req = (
            f"RENDER\t{voice_idx}\t{speed_pct}\t{quality}\t"
            f"{chunk.get('boundary', 2)}\t{chunk.get('pause_ms', 200)}\t"
            f"{chunk.get('length_scale', 1.05)}\t{len(chunk.get('words', []))}\t"
            f"{ttc_path}\t{wav_path}\t{clean_txt}\n"
        )
        with self._lock:
            self.ensure_started()
            self._proc.stdin.write(req)
            self._proc.stdin.flush()
            resp = self._proc.stdout.readline()
            if not resp:
                self.close()
                raise RuntimeError("Kokoro TTS server closed unexpectedly.")
            return json.loads(resp)

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._proc = None


class ReaderAudioController(QObject):
    """Gapless double-buffered audiobook player with exact word-by-word karaoke signals."""

    chunk_started = pyqtSignal(int, bool, int, list)  # chunk_idx, from_cache, duration_ms, timings
    word_active = pyqtSignal(int, int)                # chunk_idx, word_idx
    chapter_finished = pyqtSignal()
    state_changed = pyqtSignal(bool, bool)            # playing, paused
    error = pyqtSignal(str)

    def __init__(self, tts_server: PersistentTtsServer, tmp_dir: Path):
        super().__init__()
        self.server = tts_server
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.chunks = []
        self.baked_dir: Path = None
        self.voice_idx = 5
        self.speed_pct = 100
        self.quality = "studio"

        self._playing = False
        self._paused = False
        self._gen = 0
        self._cur_idx = 0
        self._cur_timings = []
        self._cur_play_start = 0.0
        self._cur_proc = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread = None

        self._karaoke_timer = QTimer(self)
        self._karaoke_timer.setInterval(33)  # 30 Hz smooth word highlight
        self._karaoke_timer.timeout.connect(self._tick_karaoke)

    def is_playing(self) -> bool:
        return self._playing

    def is_paused(self) -> bool:
        return self._paused

    def current_chunk_index(self) -> int:
        return self._cur_idx

    def start(self, chunks: list, start_idx: int, baked_dir: Path,
              voice_idx: int, speed_pct: int, quality: str):
        self.stop()
        if not chunks:
            return
        self.chunks = chunks
        self.baked_dir = baked_dir
        self.voice_idx = voice_idx
        self.speed_pct = speed_pct
        self.quality = quality
        self._cur_idx = max(0, min(len(chunks) - 1, start_idx))
        self._playing = True
        self._paused = False
        self._gen += 1
        gen = self._gen
        self._stop_evt.clear()
        self.state_changed.emit(True, False)
        self._karaoke_timer.start()

        self._thread = threading.Thread(target=self._run_loop, args=(gen, self._cur_idx), daemon=True)
        self._thread.start()

    def pause_toggle(self):
        if not self._playing:
            return
        if not self._paused:
            self._paused = True
            self._kill_audio_proc()
            self._stop_evt.set()
            self._karaoke_timer.stop()
            self.state_changed.emit(True, True)
        else:
            # Smart Resume: replay active sentence cleanly from its beginning!
            self.start(self.chunks, self._cur_idx, self.baked_dir,
                       self.voice_idx, self.speed_pct, self.quality)

    def skip(self, delta: int):
        if not self.chunks:
            return
        target = max(0, min(len(self.chunks) - 1, self._cur_idx + delta))
        if self._playing:
            self.start(self.chunks, target, self.baked_dir,
                       self.voice_idx, self.speed_pct, self.quality)
        else:
            self._cur_idx = target

    def stop(self):
        self._gen += 1
        self._playing = False
        self._paused = False
        self._stop_evt.set()
        self._kill_audio_proc()
        self._karaoke_timer.stop()
        self.state_changed.emit(False, False)

    def _kill_audio_proc(self):
        with self._lock:
            p = self._cur_proc
            self._cur_proc = None
        if IS_WINDOWS:
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=0.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def _play_wav_blocking(self, wav_path: str, gen: int) -> bool:
        if self._stop_evt.is_set() or gen != self._gen:
            return False
        if IS_WINDOWS:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME)
            return not self._stop_evt.is_set() and gen == self._gen

        player = find_linux_player()
        if not player:
            self.error.emit("No audio player found (install pw-play, paplay, aplay, or ffplay).")
            return False
        proc = subprocess.Popen(
            player + [wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._lock:
            self._cur_proc = proc
        while proc.poll() is None:
            if self._stop_evt.is_set() or gen != self._gen:
                self._kill_audio_proc()
                return False
            time.sleep(0.02)
        with self._lock:
            if self._cur_proc is proc:
                self._cur_proc = None
        return not self._stop_evt.is_set() and gen == self._gen

    def _run_loop(self, gen: int, start_idx: int):
        # Producer-consumer queue with 2-sentence lookahead for 100% gapless playback!
        ready_q: queue.Queue = queue.Queue(maxsize=2)
        prod_done = threading.Event()

        def producer():
            idx = start_idx
            while idx < len(self.chunks) and not self._stop_evt.is_set() and gen == self._gen:
                ch = self.chunks[idx]
                ttc_p = ""
                if self.baked_dir is not None and ch.get("cache_file"):
                    cand = self.baked_dir / ch["cache_file"]
                    if cand.is_file() and cand.stat().st_size > 20:
                        ttc_p = str(cand)
                wav_p = str(self.tmp_dir / f"reader_slot_{idx % 4}.wav")
                try:
                    res = self.server.render(
                        self.voice_idx, self.speed_pct, self.quality, ch, ttc_p, wav_p
                    )
                except Exception as e:
                    if not self._stop_evt.is_set() and gen == self._gen:
                        self.error.emit(str(e))
                    break
                if not res.get("ok"):
                    if not self._stop_evt.is_set() and gen == self._gen:
                        self.error.emit(res.get("error", "TTS synthesis failed"))
                    break
                while not self._stop_evt.is_set() and gen == self._gen:
                    try:
                        ready_q.put((idx, wav_p, res), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                idx += 1
            prod_done.set()

        pt = threading.Thread(target=producer, daemon=True)
        pt.start()

        finished_naturally = True
        while not self._stop_evt.is_set() and gen == self._gen:
            try:
                idx, wav_p, res = ready_q.get(timeout=0.1)
            except queue.Empty:
                if prod_done.is_set():
                    break
                continue

            if self._stop_evt.is_set() or gen != self._gen:
                finished_naturally = False
                break

            self._cur_idx = idx
            self._cur_timings = res.get("timings", [])
            self._cur_play_start = time.monotonic()
            self.chunk_started.emit(
                idx,
                bool(res.get("from_cache", False)),
                int(res.get("duration_ms", 0)),
                self._cur_timings,
            )
            ok = self._play_wav_blocking(wav_p, gen)
            if not ok:
                finished_naturally = False
                break

        if finished_naturally and gen == self._gen and not self._stop_evt.is_set():
            self._playing = False
            self._paused = False
            self.state_changed.emit(False, False)
            self.chapter_finished.emit()

    def _tick_karaoke(self):
        if not self._playing or self._paused or not self._cur_timings:
            return
        el_ms = int((time.monotonic() - self._cur_play_start) * 1000.0)
        best = 0
        for i, pair in enumerate(self._cur_timings):
            if el_ms >= pair[0]:
                best = i
            else:
                break
        self.word_active.emit(self._cur_idx, best)


class ReaderTabWidget(QWidget):
    """Full-featured desktop e-reader with live Kokoro Nano karaoke & 2-way RS-97 sync."""

    request_fix_pronunciation = pyqtSignal(str)
    request_audition_word = pyqtSignal(str)
    status_message = pyqtSignal(str)

    def __init__(self, parent_window):
        super().__init__()
        self.main = parent_window
        self.book_path: Path = None
        self.book_info: dict = None
        self.chapter_data: dict = None
        self.chapter_idx = 0
        self.book_state: dict = parse_book_state_ini("")
        self.theme_name = "Warm Paper"
        self.font_pt = 18

        # Mapping from E-Reader+ chapter_byte_offset -> QTextDocument character position
        self._para_doc_spans = []  # [(ch_off, doc_start, text_str)]
        self._chunk_doc_spans = [] # [(doc_start, doc_end)]
        self._word_doc_spans = []  # [ [(doc_start, doc_end), ...], ... ]
        self._active_chunk_idx = -1
        self._active_word_idx = -1

        self.tts_server = PersistentTtsServer(
            self.main.cli_bin, self.main.assets_dir, self.main.local_pron_path
        )
        self.player = ReaderAudioController(self.tts_server, self.main.work_dir / "reader_tmp")
        self.player.chunk_started.connect(self._on_chunk_started)
        self.player.word_active.connect(self._on_word_active)
        self.player.chapter_finished.connect(self._on_chapter_finished)
        self.player.state_changed.connect(self._on_player_state)
        self.player.error.connect(self._on_player_error)

        self._build_ui()
        self._apply_reader_theme()

    def shutdown(self):
        self.player.stop()
        self.tts_server.close()

    def reload_pronunciations(self):
        self.tts_server.reload_pronunciations()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Top Reading & Sync Toolbars (2 compact rows so laptop screens never clip!)
        bar1 = QHBoxLayout()
        self.btn_prev_ch = QPushButton("◀ Prev")
        self.btn_prev_ch.clicked.connect(lambda: self.load_chapter(self.chapter_idx - 1))
        self.cmb_chapter = QComboBox()
        self.cmb_chapter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_chapter.setMinimumContentsLength(18)
        self.cmb_chapter.currentIndexChanged.connect(self._on_chapter_combo)
        self.btn_next_ch = QPushButton("Next ▶")
        self.btn_next_ch.clicked.connect(lambda: self.load_chapter(self.chapter_idx + 1))

        bar1.addWidget(self.btn_prev_ch)
        bar1.addWidget(self.cmb_chapter, 2)
        bar1.addWidget(self.btn_next_ch)

        bar1.addSpacing(8)
        self.cmb_theme = QComboBox()
        for t in READER_THEMES.keys():
            self.cmb_theme.addItem(t)
        self.cmb_theme.currentTextChanged.connect(self._on_theme_changed)
        bar1.addWidget(self.cmb_theme)

        btn_f_dec = QPushButton("A-")
        btn_f_dec.setFixedWidth(36)
        btn_f_dec.clicked.connect(lambda: self._change_font_size(-2))
        btn_f_inc = QPushButton("A+")
        btn_f_inc.setFixedWidth(36)
        btn_f_inc.clicked.connect(lambda: self._change_font_size(2))
        bar1.addWidget(btn_f_dec)
        bar1.addWidget(btn_f_inc)
        root.addLayout(bar1)

        bar1b = QHBoxLayout()
        btn_hl = QPushButton("★ Highlight")
        btn_hl.clicked.connect(self._highlight_selection)
        bar1b.addWidget(btn_hl)
        bar1b.addStretch()
        self.btn_pull_pos = QPushButton("↓ Pull RS-97 Progress")
        self.btn_pull_pos.clicked.connect(self.pull_state_from_rs97)
        self.btn_push_pos = QPushButton("↑ Push to RS-97")
        self.btn_push_pos.setObjectName("SyncBtn")
        self.btn_push_pos.clicked.connect(self.push_state_to_rs97)
        bar1b.addWidget(self.btn_pull_pos)
        bar1b.addWidget(self.btn_push_pos)
        root.addLayout(bar1b)

        # Reading Canvas
        self.viewer = QTextEdit()
        self.viewer.setReadOnly(True)
        self.viewer.setContextMenuPolicy(Qt.CustomContextMenu)
        self.viewer.customContextMenuRequested.connect(self._show_context_menu)
        self.viewer.mouseDoubleClickEvent = self._on_viewer_double_click
        self.viewer.setPlaceholderText(
            "Load an e-book on the Audiobook Baker tab (or from RS-97 Plus Manager) to start reading & listening with Kokoro Nano!"
        )
        root.addWidget(self.viewer, 1)

        # Bottom Audio Transport Bar
        bar2 = QHBoxLayout()
        self.btn_play = QPushButton("▶ Listen (Kokoro Nano)")
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._on_play_pause)

        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.player.stop)

        self.btn_prev_s = QPushButton("⏮ -1 Sent")
        self.btn_prev_s.setEnabled(False)
        self.btn_prev_s.clicked.connect(lambda: self.player.skip(-1))

        self.btn_next_s = QPushButton("⏭ +1 Sent")
        self.btn_next_s.setEnabled(False)
        self.btn_next_s.clicked.connect(lambda: self.player.skip(1))

        self.lbl_audio_badge = QLabel("Idle — double-click any sentence to listen")
        self.lbl_audio_badge.setStyleSheet("color: #A8B0BE; font-weight: 600;")
        self.lbl_audio_badge.setWordWrap(True)

        bar2.addWidget(self.btn_play)
        bar2.addWidget(self.btn_stop)
        bar2.addWidget(self.btn_prev_s)
        bar2.addWidget(self.btn_next_s)
        bar2.addSpacing(12)
        bar2.addWidget(self.lbl_audio_badge, 1)
        root.addLayout(bar2)

    def _apply_reader_theme(self):
        th = READER_THEMES[self.theme_name]
        self.viewer.setStyleSheet(
            f"QTextEdit {{ background-color: {th['bg']}; color: {th['fg']}; "
            f"border: 1px solid {th['border']}; border-radius: 6px; "
            f"padding: 26px 48px; line-height: 1.6; }}"
        )
        f = QFont("Georgia", self.font_pt)
        if not f.exactMatch():
            f = QFont("DejaVu Serif", self.font_pt)
        self.viewer.setFont(f)
        self._refresh_extra_selections()

    def _on_theme_changed(self, name: str):
        if name in READER_THEMES:
            self.theme_name = name
            self._apply_reader_theme()

    def _change_font_size(self, delta: int):
        self.font_pt = max(12, min(28, self.font_pt + delta))
        self._apply_reader_theme()

    # ------------------------------------------------------------------
    # Book & Chapter Loading
    # ------------------------------------------------------------------
    def set_book(self, book_path: Path, book_info: dict):
        self.player.stop()
        self.book_path = book_path
        self.book_info = book_info
        self._load_local_book_state()

        self.cmb_chapter.blockSignals(True)
        self.cmb_chapter.clear()
        for ch in book_info.get("chapters", []):
            title = ch["title"] or f"Chapter {ch['index'] + 1}"
            self.cmb_chapter.addItem(f"{ch['index'] + 1}. {title} ({ch['chunks']} sent)")
        self.cmb_chapter.blockSignals(False)

        start_ch = max(0, min(len(book_info.get("chapters", [])) - 1, int(self.book_state.get("chapter", 0))))
        self.load_chapter(start_ch, jump_offset=int(self.book_state.get("offset", 0)))

    def _local_state_path(self) -> Path:
        d = self.main.work_dir / "books_state"
        d.mkdir(parents=True, exist_ok=True)
        bid = self.book_info["book_id"] if self.book_info else "unknown"
        return d / f"{bid}.ini"

    def _load_local_book_state(self):
        p = self._local_state_path()
        if p.is_file():
            self.book_state = parse_book_state_ini(p.read_text(encoding="utf-8", errors="replace"))
        else:
            self.book_state = parse_book_state_ini("")

    def _save_local_book_state(self):
        if not self.book_info:
            return
        self.book_state["chapter"] = self.chapter_idx
        self.book_state["opened"] = int(time.time())
        nch = max(1, len(self.book_info.get("chapters", [])))
        self.book_state["progress"] = min(100.0, (self.chapter_idx * 100.0) / nch)
        self._local_state_path().write_text(serialize_book_state_ini(self.book_state), encoding="utf-8")

    def _on_chapter_combo(self, idx: int):
        if idx >= 0 and self.book_info and idx != self.chapter_idx:
            self.load_chapter(idx)

    def load_chapter(self, idx: int, jump_offset: int = 0, auto_play: bool = False):
        if not self.book_path or not self.book_info:
            return
        nch = len(self.book_info.get("chapters", []))
        if nch == 0:
            return
        idx = max(0, min(nch - 1, idx))
        self.player.stop()
        self.chapter_idx = idx
        self.cmb_chapter.blockSignals(True)
        self.cmb_chapter.setCurrentIndex(idx)
        self.cmb_chapter.blockSignals(False)
        self.btn_prev_ch.setEnabled(idx > 0)
        self.btn_next_ch.setEnabled(idx + 1 < nch)

        try:
            voice_idx = self.main.cmb_voice.currentData()
            speed_pct = self.main.spn_speed.value()
            ch = self.main._run_cli_json([
                "chapter",
                "--book", str(self.book_path),
                "--remote-path", self.book_info["remote_path"],
                "--chapter", str(idx),
                "--pron", str(self.main.local_pron_path),
                "--voice", str(voice_idx),
                "--speed", str(speed_pct),
            ])
        except Exception as e:
            QMessageBox.critical(self, "Chapter Load Error", str(e))
            return

        self.chapter_data = ch
        self._render_chapter_document(ch)
        self._active_chunk_idx = -1
        self._active_word_idx = -1
        self.btn_play.setEnabled(len(ch.get("chunks", [])) > 0)
        self.btn_prev_s.setEnabled(len(ch.get("chunks", [])) > 0)
        self.btn_next_s.setEnabled(len(ch.get("chunks", [])) > 0)

        if jump_offset > 0:
            doc_pos = self._byte_offset_to_doc_pos(jump_offset)
            cur = self.viewer.textCursor()
            cur.setPosition(doc_pos)
            self.viewer.setTextCursor(cur)
            self.viewer.centerCursor()

        self._save_local_book_state()
        self._refresh_extra_selections()
        self.lbl_audio_badge.setText(
            f"Chapter {idx + 1}/{nch}: {ch.get('chapter_title', '')} ({len(ch.get('chunks', []))} sentences)"
        )
        if auto_play and ch.get("chunks"):
            self._start_playback_at(0)

    def _render_chapter_document(self, ch: dict):
        self.viewer.clear()
        self._para_doc_spans = []
        cursor = self.viewer.textCursor()

        paras = ch.get("paragraphs", [])
        for i, p in enumerate(paras):
            if i > 0:
                cursor.insertBlock()
            bf = QTextBlockFormat()
            cf = QTextCharFormat()
            kind = p.get("kind", 0)
            if kind in (1, 2):  # CHAPTER_TITLE / HEADING
                bf.setTopMargin(14)
                bf.setBottomMargin(12)
                bf.setAlignment(Qt.AlignCenter if kind == 1 else Qt.AlignLeft)
                cf.setFontWeight(QFont.Bold)
                cf.setFontPointSize(self.font_pt + (4 if kind == 1 else 2))
            elif kind == 3:  # BLOCKQUOTE
                bf.setLeftMargin(32)
                bf.setRightMargin(32)
                bf.setTopMargin(8)
                bf.setBottomMargin(8)
                cf.setFontItalic(True)
            elif kind == 4:  # SCENE_BREAK
                bf.setAlignment(Qt.AlignCenter)
                bf.setTopMargin(12)
                bf.setBottomMargin(12)
            else:
                bf.setBottomMargin(10)
                bf.setTextIndent(22)
                bf.setLineHeight(155, QTextBlockFormat.ProportionalHeight)

            cursor.setBlockFormat(bf)
            doc_start = cursor.position()
            txt = p.get("text", "")
            cursor.insertText(txt, cf)
            self._para_doc_spans.append((int(p.get("offset", 0)), doc_start, txt))

        # Precompute exact QTextDocument character ranges for every chunk and every word!
        self._chunk_doc_spans = []
        self._word_doc_spans = []
        for c in ch.get("chunks", []):
            ds = self._byte_offset_to_doc_pos(int(c["offset"]))
            de = self._byte_offset_to_doc_pos(int(c["offset"]) + int(c["len"]))
            self._chunk_doc_spans.append((ds, max(ds, de)))
            wspans = []
            for w in c.get("words", []):
                ws = self._byte_offset_to_doc_pos(int(w["o"]))
                we = self._byte_offset_to_doc_pos(int(w["o"]) + int(w["l"]))
                wspans.append((ws, max(ws, we)))
            self._word_doc_spans.append(wspans)

        # Scroll to top
        cur = self.viewer.textCursor()
        cur.movePosition(QTextCursor.Start)
        self.viewer.setTextCursor(cur)

    def _byte_offset_to_doc_pos(self, byte_off: int) -> int:
        """Convert UTF-8 chapter_byte_offset -> QTextDocument UTF-16 character index."""
        if not self._para_doc_spans:
            return 0
        # Find last paragraph with p_off <= byte_off
        best = self._para_doc_spans[0]
        for p in self._para_doc_spans:
            if p[0] <= byte_off:
                best = p
            else:
                break
        p_off, doc_start, txt = best
        rel = max(0, byte_off - p_off)
        raw = txt.encode("utf-8")
        if rel >= len(raw):
            return doc_start + len(txt)
        prefix = raw[:rel].decode("utf-8", errors="ignore")
        return doc_start + len(prefix)

    def _doc_pos_to_chunk_idx(self, doc_pos: int) -> int:
        if not self._chunk_doc_spans:
            return 0
        for i, (s, e) in enumerate(self._chunk_doc_spans):
            if s <= doc_pos <= e:
                return i
            if s > doc_pos:
                return max(0, i - 1)
        return len(self._chunk_doc_spans) - 1

    # ------------------------------------------------------------------
    # Playback & Live Karaoke Highlighting
    # ------------------------------------------------------------------
    def _start_playback_at(self, chunk_idx: int):
        if not self.chapter_data or not self.chapter_data.get("chunks"):
            return
        voice_idx = self.main.cmb_voice.currentData()
        speed_pct = self.main.spn_speed.value()
        quality = self.main.cmb_quality.currentData()
        baked_dir = self.main.baked_root_dir / self.book_info["book_id"]

        # Re-query chapter cache hashes if voice/speed changed since load
        self.player.start(
            self.chapter_data["chunks"], chunk_idx, baked_dir,
            voice_idx, speed_pct, quality
        )

    def _on_play_pause(self):
        if self.player.is_playing():
            self.player.pause_toggle()
        else:
            start_idx = self._active_chunk_idx if self._active_chunk_idx >= 0 else 0
            self._start_playback_at(start_idx)

    def _on_player_state(self, playing: bool, paused: bool):
        self.btn_stop.setEnabled(playing)
        if not playing:
            self.btn_play.setText("▶ Listen (Kokoro Nano)")
        elif paused:
            self.btn_play.setText("▶ Resume")
        else:
            self.btn_play.setText("⏸ Pause")

    def _on_chunk_started(self, idx: int, from_cache: bool, dur_ms: int, timings: list):
        self._active_chunk_idx = idx
        self._active_word_idx = 0
        chunks = self.chapter_data.get("chunks", []) if self.chapter_data else []
        if 0 <= idx < len(chunks):
            self.book_state["offset"] = int(chunks[idx]["offset"])
            self._save_local_book_state()
        badge = "⚡ Pre-Baked TTC2" if from_cache else "✦ Live Studio 16-bit"
        self.lbl_audio_badge.setText(
            f"{badge}  •  Sentence {idx + 1}/{len(chunks)}  •  {self.main.cmb_voice.currentText().split('—')[0].strip()} ({self.main.spn_speed.value()}%)"
        )
        self._refresh_extra_selections(scroll_into_view=True)

    def _on_word_active(self, chunk_idx: int, word_idx: int):
        if chunk_idx == self._active_chunk_idx and word_idx == self._active_word_idx:
            return
        self._active_chunk_idx = chunk_idx
        self._active_word_idx = word_idx
        self._refresh_extra_selections(scroll_into_view=False)

    def _on_chapter_finished(self):
        if not self.book_info:
            return
        nch = len(self.book_info.get("chapters", []))
        if self.chapter_idx + 1 < nch:
            self.load_chapter(self.chapter_idx + 1, auto_play=True)
        else:
            self.lbl_audio_badge.setText("Finished book!")

    def _on_player_error(self, msg: str):
        self.lbl_audio_badge.setText(f"Audio error: {msg}")

    def _refresh_extra_selections(self, scroll_into_view: bool = False):
        th = READER_THEMES[self.theme_name]
        sels = []

        # 1. Saved highlights in this chapter
        for hl in self.book_state.get("highlights", []):
            if hl.get("chapter") != self.chapter_idx:
                continue
            ds = self._byte_offset_to_doc_pos(int(hl["start"]))
            de = self._byte_offset_to_doc_pos(int(hl["end"]))
            if de > ds:
                sel = QTextEdit.ExtraSelection()
                cur = self.viewer.textCursor()
                cur.setPosition(ds)
                cur.setPosition(de, QTextCursor.KeepAnchor)
                sel.cursor = cur
                sel.format.setBackground(QColor(th["hl_mark"]))
                sels.append(sel)

        # 2. Active sentence wash
        if 0 <= self._active_chunk_idx < len(self._chunk_doc_spans):
            s, e = self._chunk_doc_spans[self._active_chunk_idx]
            if e > s:
                sel = QTextEdit.ExtraSelection()
                cur = self.viewer.textCursor()
                cur.setPosition(s)
                cur.setPosition(e, QTextCursor.KeepAnchor)
                sel.cursor = cur
                sel.format.setBackground(QColor(th["sent_hl"]))
                sels.append(sel)
                if scroll_into_view:
                    sc = self.viewer.textCursor()
                    sc.setPosition(s)
                    self.viewer.setTextCursor(sc)
                    self.viewer.ensureCursorVisible()

        # 3. Active word karaoke pill
        if (0 <= self._active_chunk_idx < len(self._word_doc_spans) and
                0 <= self._active_word_idx < len(self._word_doc_spans[self._active_chunk_idx])):
            ws, we = self._word_doc_spans[self._active_chunk_idx][self._active_word_idx]
            if we > ws:
                sel = QTextEdit.ExtraSelection()
                cur = self.viewer.textCursor()
                cur.setPosition(ws)
                cur.setPosition(we, QTextCursor.KeepAnchor)
                sel.cursor = cur
                sel.format.setBackground(QColor(th["word_hl"]))
                sel.format.setForeground(QColor(th["word_fg"]))
                sel.format.setFontWeight(QFont.Bold)
                sels.append(sel)

        self.viewer.setExtraSelections(sels)

    # ------------------------------------------------------------------
    # Mouse Interactions (Double-Click to Read, Right-Click Pronunciation/Highlight)
    # ------------------------------------------------------------------
    def _on_viewer_double_click(self, event):
        cur = self.viewer.cursorForPosition(event.pos())
        idx = self._doc_pos_to_chunk_idx(cur.position())
        self._start_playback_at(idx)

    def _show_context_menu(self, pos):
        cur = self.viewer.cursorForPosition(pos)
        click_pos = cur.position()
        sel_text = self.viewer.textCursor().selectedText().strip()
        cur.select(QTextCursor.WordUnderCursor)
        word = cur.selectedText().strip(".,;:!?\"'()[]—– ")

        menu = QMenu(self)
        act_read = QAction("▶ Start Listening From Here", self)
        act_read.triggered.connect(lambda: self._start_playback_at(self._doc_pos_to_chunk_idx(click_pos)))
        menu.addAction(act_read)

        if word:
            act_hear = QAction(f"🔊 Hear Word '{word}'", self)
            act_hear.triggered.connect(lambda: self.request_audition_word.emit(word))
            menu.addAction(act_hear)

            act_fix = QAction(f"✏ Fix Pronunciation of '{word}'...", self)
            act_fix.triggered.connect(lambda: self.request_fix_pronunciation.emit(word))
            menu.addAction(act_fix)

        menu.addSeparator()
        act_hl = QAction("★ Highlight Selection / Sentence", self)
        act_hl.triggered.connect(self._highlight_selection)
        menu.addAction(act_hl)
        menu.exec_(self.viewer.mapToGlobal(pos))

    def _highlight_selection(self):
        if not self.chapter_data or not self.book_info:
            return
        cur = self.viewer.textCursor()
        txt = cur.selectedText().strip()
        if not txt and 0 <= self._active_chunk_idx < len(self.chapter_data.get("chunks", [])):
            c = self.chapter_data["chunks"][self._active_chunk_idx]
            start_b = int(c["offset"])
            end_b = start_b + int(c["len"])
            txt = c["text"]
        elif txt:
            idx = self._doc_pos_to_chunk_idx(cur.selectionStart())
            c = self.chapter_data["chunks"][idx]
            start_b = int(c["offset"])
            end_b = start_b + len(txt.encode("utf-8"))
        else:
            return

        self.book_state["highlights"].append({
            "chapter": self.chapter_idx,
            "start": start_b,
            "end": end_b,
            "ts": int(time.time()),
            "ch_title": self.chapter_data.get("chapter_title", f"Chapter {self.chapter_idx + 1}"),
            "text": txt[:240],
        })
        self._save_local_book_state()
        self._refresh_extra_selections()
        self.lbl_audio_badge.setText(f"★ Saved highlight ({len(self.book_state['highlights'])} in book) — click 'Push to RS-97' to sync!")

    # ------------------------------------------------------------------
    # 2-Way Reading Progress & Highlights Sync with RS-97 Plus
    # ------------------------------------------------------------------
    def pull_state_from_rs97(self):
        if not self.book_info:
            QMessageBox.information(self, "No Book Loaded", "Load a book first to sync its progress.")
            return
        if not self.main.check_reachable_now():
            QMessageBox.warning(self, "RS-97 Plus Not Connected", "Connect/wake your RS-97 Plus via USB first.")
            return
        bid = self.book_info["book_id"]
        try:
            ftp = self.main.open_ftp(timeout=10.0)
            ftp.cwd("/media/RETROFW/.ereader-plus/books_state")
            buf = io.BytesIO()
            ftp.retrbinary(f"RETR {bid}.ini", buf.write)
            ftp.quit()
            raw = buf.getvalue().decode("utf-8", errors="replace")
            self.book_state = parse_book_state_ini(raw)
            self._local_state_path().write_text(raw, encoding="utf-8")
            self.load_chapter(int(self.book_state["chapter"]), jump_offset=int(self.book_state["offset"]))
            QMessageBox.information(
                self, "Progress Pulled!",
                f"Synced from your RS-97 Plus:\n"
                f"• Chapter {self.book_state['chapter'] + 1} ({self.book_state['progress']:.1f}%)\n"
                f"• {len(self.book_state['highlights'])} highlights, {len(self.book_state['bookmarks'])} bookmarks"
            )
        except Exception as e:
            QMessageBox.information(
                self, "No State Found on RS-97",
                f"Could not read books_state/{bid}.ini from RS-97 Plus (book may not have been opened on the handheld yet).\n\nDetails: {e}"
            )

    def push_state_to_rs97(self):
        if not self.book_info:
            QMessageBox.information(self, "No Book Loaded", "Load a book first to push progress.")
            return
        if not self.main.check_reachable_now():
            QMessageBox.warning(self, "RS-97 Plus Not Connected", "Connect/wake your RS-97 Plus via USB first.")
            return
        self._save_local_book_state()
        bid = self.book_info["book_id"]
        try:
            ftp = self.main.open_ftp(timeout=10.0)
            self.main.ensure_ftp_dir(ftp, "/media/RETROFW/.ereader-plus/books_state")
            ftp.cwd("/media/RETROFW/.ereader-plus/books_state")
            data = serialize_book_state_ini(self.book_state).encode("utf-8")
            ftp.storbinary(f"STOR {bid}.ini", io.BytesIO(data))
            ftp.quit()
            QMessageBox.information(
                self, "Progress Pushed!",
                f"Updated your RS-97 Plus reading position!\n"
                f"• Chapter {self.chapter_idx + 1} ({self.book_state['progress']:.1f}%)\n"
                f"• {len(self.book_state['highlights'])} highlights synced"
            )
        except Exception as e:
            QMessageBox.critical(self, "Sync Failed", str(e))
