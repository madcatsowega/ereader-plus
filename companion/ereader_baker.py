#!/usr/bin/env python3
"""
E-Reader+ Studio — PC Companion Audiobook Baker & Pronunciation Studio
Multi-core Kokoro Nano audiobook pre-baker + OOV name scanner + live audio
audition + 1-click USB FTP sync for the RS-97 Plus (169.254.1.1).
"""

import ftplib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QColor, QIcon
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QComboBox, QSpinBox, QSlider,
    QCheckBox, QLineEdit, QFileDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QProgressBar, QMessageBox, QGroupBox, QSplitter,
    QAbstractItemView, QDialog, QListWidget, QDialogButtonBox, QFrame,
    QScrollArea
)

from reader_widget import ReaderTabWidget

IS_WINDOWS = (sys.platform == "win32")
SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0

if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(sys.executable).resolve().parent
    COMPANION_DIR = BUNDLE_DIR
    REPO_DIR = BUNDLE_DIR
    CLI_BIN = BUNDLE_DIR / ("ereader-baker-cli.exe" if IS_WINDOWS else "ereader-baker-cli")
    ASSETS_DIR = BUNDLE_DIR / "assets" / "tts"
else:
    COMPANION_DIR = Path(__file__).resolve().parent
    REPO_DIR = COMPANION_DIR.parent
    CLI_BIN = COMPANION_DIR / ("ereader-baker-cli.exe" if IS_WINDOWS else "ereader-baker-cli")
    ASSETS_DIR = REPO_DIR / "assets" / "tts"

DEFAULT_PRON_PATH = COMPANION_DIR / "default_pronunciations.txt"
WORK_DIR = Path.home() / ".ereader-plus-studio"
LOCAL_PRON_PATH = WORK_DIR / "pronunciations.txt"
BAKED_ROOT_DIR = WORK_DIR / "audiobooks"
PULLED_BOOKS_DIR = WORK_DIR / "pulled_books"

RS97_IP = "169.254.1.1"
RS97_EBOOKS_DIR = "/media/RETROFW/ebooks"
RS97_DATA_DIR = "/media/RETROFW/.ereader-plus"
RS97_AUDIOBOOKS_DIR = f"{RS97_DATA_DIR}/audiobooks"
RS97_GMENU_CONF = "/home/retrofw/apps/gmenu2x/gmenu2x.conf"

VOICES = [
    (0, "Kokoro Heart (US) — Warm Female"),
    (1, "Kokoro George (UK) — Classic Male"),
    (2, "Kokoro Bella (US) — Expressive Female"),
    (3, "Kokoro Michael (US) — Smooth Male"),
    (4, "Kokoro Fenrir (US) — Deep Baritone Male"),
    (5, "Kokoro Emma (UK) — Refined Female"),
    (6, "Kokoro Isabella (UK) — Warm Female"),
    (7, "Kokoro Lewis (UK) — Crisp Male"),
]


def fnv1a_64_hex(s: str) -> str:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def fmt_duration(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024 * 1024:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 * 1024:
        return f"{n / (1024 ** 2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


def ensure_workspace():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    BAKED_ROOT_DIR.mkdir(parents=True, exist_ok=True)
    PULLED_BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    if not LOCAL_PRON_PATH.exists():
        if DEFAULT_PRON_PATH.exists():
            shutil.copy2(DEFAULT_PRON_PATH, LOCAL_PRON_PATH)
        else:
            LOCAL_PRON_PATH.write_text(
                "# E-Reader+ Custom Pronunciation Overrides\n"
                "# Format: Word = phonetic respelling  OR  Word = /kokoro_ipa/\n",
                encoding="utf-8",
            )


def find_audio_player():
    for cmd in ("pw-play", "paplay", "aplay"):
        p = shutil.which(cmd)
        if p:
            return [p]
    p = shutil.which("ffplay")
    if p:
        return [p, "-nodisp", "-autoexit", "-loglevel", "quiet"]
    return None


def play_wav_async(wav_path: str):
    if IS_WINDOWS:
        try:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return True
        except Exception:
            return False
    player = find_audio_player()
    if not player:
        return False
    subprocess.Popen(
        player + [wav_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


def parse_pronunciations_file(path: Path) -> list:
    """Return list of (word, value) preserving file order."""
    entries = []
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        sep = t.find("=")
        if sep < 0:
            sep = t.find("\t")
        if sep < 0:
            continue
        k = t[:sep].strip()
        v = t[sep + 1 :].strip()
        if k and v:
            entries.append((k, v))
    return entries


def upsert_pronunciation_file(path: Path, word: str, value: str):
    word = word.strip()
    value = value.strip()
    if not word:
        return
    key_l = word.lower()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    new_lines = []
    updated = False
    for line in lines:
        t = line.strip()
        if t and not t.startswith("#"):
            sep = t.find("=")
            if sep < 0:
                sep = t.find("\t")
            if sep > 0 and t[:sep].strip().lower() == key_l:
                if value:
                    new_lines.append(f"{word} = {value}")
                updated = True
                continue
        new_lines.append(line)
    if not updated and value:
        new_lines.append(f"{word} = {value}")
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def telnet_exec(cmd: str, timeout: float = 15.0) -> str:
    """Run a quick command on RS-97 Plus over Telnet with a clean sentinel."""
    s = socket.create_connection((RS97_IP, 23), timeout=5.0)
    def recv_until(marker: bytes, lim: float) -> bytes:
        s.settimeout(lim)
        buf = b""
        t0 = time.time()
        while time.time() - t0 < lim:
            try:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
                if marker in buf:
                    break
            except socket.timeout:
                break
        return buf

    recv_until(b"login:", 5.0)
    s.sendall(b"root\n")
    recv_until(b"# ", 5.0)
    s.sendall((cmd + "; printf '__FIN_%s__\\n' 'OK'\n").encode("utf-8"))
    out = recv_until(b"__FIN_OK__", timeout)
    try:
        s.sendall(b"exit\n")
    except Exception:
        pass
    s.close()
    return out.decode("latin1", errors="replace")


def ftp_connect(timeout=8.0) -> ftplib.FTP:
    ftp = ftplib.FTP()
    ftp.connect(RS97_IP, 21, timeout=timeout)
    ftp.login("root", "")
    return ftp


def rs97_is_reachable() -> bool:
    """Fast ICMP ping check — avoids spamming RetroFW inetd/bftpd on port 21."""
    try:
        cmd = ["ping", "-n", "1", "-w", "1000", RS97_IP] if IS_WINDOWS else ["ping", "-c", "1", "-W", "1", RS97_IP]
        r = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            creationflags=SUBPROC_FLAGS,
        )
        return r.returncode == 0
    except Exception:
        return False


def ftp_ensure_dir(ftp: ftplib.FTP, remote_dir: str):
    parts = [p for p in remote_dir.split("/") if p]
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            ftp.mkd(cur)
        except ftplib.error_perm:
            pass


def ftp_list_names(ftp: ftplib.FTP, remote_dir: str) -> list:
    try:
        ftp.cwd(remote_dir)
        lines = []
        ftp.retrlines("LIST", lines.append)
        out = []
        for ln in lines:
            parts = ln.split(None, 8)
            if len(parts) >= 9:
                name = parts[8]
                if name in (".", ".."):
                    continue
                is_dir = ln.startswith("d")
                try:
                    size = int(parts[4])
                except ValueError:
                    size = 0
                out.append((name, is_dir, size))
        return out
    except Exception:
        return []


# =========================================================================
# Background Worker Threads
# =========================================================================

class BakeWorker(QThread):
    progress = pyqtSignal(dict)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, args: list):
        super().__init__()
        self.args = args
        self._proc = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def run(self):
        try:
            self._proc = subprocess.Popen(
                self.args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=SUBPROC_FLAGS,
            )
            last_done = None
            for line in self._proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get("type")
                if t in ("start", "progress"):
                    self.progress.emit(obj)
                elif t == "done":
                    last_done = obj
            err_txt = self._proc.stderr.read()
            rc = self._proc.wait()
            if self._cancelled:
                self.failed.emit("Baking cancelled by user.")
            elif rc != 0:
                self.failed.emit(err_txt.strip() or f"Baker exited with code {rc}")
            else:
                self.finished_ok.emit(last_done or {})
        except Exception as e:
            self.failed.emit(str(e))


class SyncWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, book_id: str, local_audio_dir: Path, pron_path: Path,
                 local_book_path: Path = None, upload_book: bool = False):
        super().__init__()
        self.book_id = book_id
        self.local_audio_dir = local_audio_dir
        self.pron_path = pron_path
        self.local_book_path = local_book_path
        self.upload_book = upload_book
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            ftp = ftp_connect(timeout=15.0)
            ftp_ensure_dir(ftp, RS97_DATA_DIR)
            ftp_ensure_dir(ftp, RS97_AUDIOBOOKS_DIR)
            remote_book_dir = f"{RS97_AUDIOBOOKS_DIR}/{self.book_id}"
            ftp_ensure_dir(ftp, remote_book_dir)

            # 1. Sync pronunciations.txt so pron_hash_ matches 100% on handheld!
            if self.pron_path and self.pron_path.exists():
                self.progress.emit(0, 1, "Syncing pronunciations.txt to RS-97 Plus...")
                ftp.cwd(RS97_DATA_DIR)
                with open(self.pron_path, "rb") as f:
                    ftp.storbinary("STOR pronunciations.txt", f, blocksize=32768)

            # 2. Optional: upload e-book itself if missing on RS-97
            uploaded_book_msg = ""
            if self.upload_book and self.local_book_path and self.local_book_path.exists():
                ftp_ensure_dir(ftp, RS97_EBOOKS_DIR)
                existing_books = {n for n, _, _ in ftp_list_names(ftp, RS97_EBOOKS_DIR)}
                bname = self.local_book_path.name
                if bname not in existing_books:
                    self.progress.emit(0, 1, f"Uploading e-book {bname}...")
                    ftp.cwd(RS97_EBOOKS_DIR)
                    with open(self.local_book_path, "rb") as f:
                        ftp.storbinary(f"STOR {bname}", f, blocksize=65536)
                    uploaded_book_msg = f" + e-book '{bname}'"

            # 3. Upload only missing .ttc files (use fast Telnet ls so 4,000+ file folders never time out bftpd!)
            local_files = sorted(self.local_audio_dir.glob("*.ttc"))
            remote_existing = set()
            try:
                out = telnet_exec(f"ls '{remote_book_dir}' 2>/dev/null", timeout=15.0)
                for ln in out.splitlines():
                    for tok in ln.split():
                        if tok.endswith(".ttc"):
                            remote_existing.add(tok)
            except Exception:
                try:
                    ftp.cwd(remote_book_dir)
                    remote_existing = {os.path.basename(n) for n in ftp.nlst() if n.endswith(".ttc")}
                except Exception:
                    remote_existing = set()
            to_send = [p for p in local_files if p.name not in remote_existing]
            skipped = len(local_files) - len(to_send)

            ftp.cwd(remote_book_dir)
            total = max(1, len(to_send))
            sent_bytes = 0
            for idx, p in enumerate(to_send):
                if self._cancelled:
                    try: ftp.quit()
                    except Exception: pass
                    self.failed.emit("Upload cancelled.")
                    return
                for attempt in range(3):
                    try:
                        with open(p, "rb") as f:
                            ftp.storbinary(f"STOR {p.name}", f, blocksize=65536)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        try: ftp.close()
                        except Exception: pass
                        time.sleep(1.0)
                        ftp = ftp_connect(timeout=25.0)
                        ftp.cwd(remote_book_dir)
                sent_bytes += p.stat().st_size
                if idx % 5 == 0 or idx + 1 == len(to_send):
                    self.progress.emit(
                        idx + 1, total,
                        f"Uploading audio {idx + 1}/{len(to_send)} ({fmt_bytes(sent_bytes)}) — {skipped} already on SD"
                    )

            # Write tiny manifest.json so Refresh Library reads exact count & bytes in 0.01s!
            try:
                tot_local_bytes = sum(p.stat().st_size for p in local_files)
                man = json.dumps({"files": len(local_files), "bytes": tot_local_bytes}).encode("utf-8")
                ftp.cwd(remote_book_dir)
                ftp.storbinary("STOR manifest.json", io.BytesIO(man))
            except Exception:
                pass

            ftp.quit()
            # Trigger sync via telnet best-effort so FAT32 flushes cleanly
            try:
                telnet_exec("sync", timeout=8.0)
            except Exception:
                pass

            self.finished_ok.emit(
                f"Synced {len(to_send)} new audio chunks ({fmt_bytes(sent_bytes)}), "
                f"skipped {skipped} already on SD, synced pronunciations.txt{uploaded_book_msg}!"
            )
        except Exception as e:
            self.failed.emit(f"RS-97 Plus sync failed: {e}")


class ConnCheckWorker(QThread):
    status = pyqtSignal(bool)

    def run(self):
        self.status.emit(rs97_is_reachable())


class DownloadBookWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(str, str)
    failed = pyqtSignal(str)

    def __init__(self, filename: str, local_dst: Path, expected_size: int = 0):
        super().__init__()
        self.filename = filename
        self.local_dst = local_dst
        self.expected_size = expected_size
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        tmp_path = self.local_dst.with_suffix(self.local_dst.suffix + ".tmp")
        try:
            ftp = ftp_connect(timeout=60.0)
            ftp.cwd(RS97_EBOOKS_DIR)
            total = self.expected_size
            if total <= 0:
                try:
                    total = ftp.size(self.filename) or 0
                except Exception:
                    total = 0

            got = [0]
            t0 = time.time()
            last_emit = [t0]

            with open(tmp_path, "wb") as f:
                def on_chunk(data: bytes):
                    if self._cancelled:
                        raise RuntimeError("Download cancelled.")
                    f.write(data)
                    got[0] += len(data)
                    now = time.time()
                    if now - last_emit[0] >= 0.15:
                        last_emit[0] = now
                        rate = got[0] / max(0.05, now - t0)
                        msg = (
                            f"Downloading {self.filename}: {fmt_bytes(got[0])}"
                            + (f" / {fmt_bytes(total)}" if total > 0 else "")
                            + f" ({fmt_bytes(int(rate))}/s)"
                        )
                        self.progress.emit(got[0], max(total, got[0], 1), msg)

                ftp.retrbinary(f"RETR {self.filename}", on_chunk, blocksize=65536)
            ftp.quit()

            if tmp_path.stat().st_size == 0:
                tmp_path.unlink(missing_ok=True)
                self.failed.emit("Downloaded 0 bytes — check connection and retry.")
                return
            tmp_path.replace(self.local_dst)
            self.finished_ok.emit(str(self.local_dst), f"{RS97_EBOOKS_DIR}/{self.filename}")
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            err = str(e)
            if "timed out" in err.lower() or "refused" in err.lower():
                err += "\n\nTip: Your RS-97 Plus may have entered screen sleep (80s idle). Tap a button on the handheld to wake it and try again!"
            self.failed.emit(err)


class DeviceScanWorker(QThread):
    loaded = pyqtSignal(list, str)
    failed = pyqtSignal(str)

    def run(self):
        try:
            ftp = ftp_connect(timeout=12.0)
            books = ftp_list_names(ftp, RS97_EBOOKS_DIR)
            ab_dirs = ftp_list_names(ftp, RS97_AUDIOBOOKS_DIR)
            pron_info = "Not found"
            for name, is_dir, sz in ftp_list_names(ftp, RS97_DATA_DIR):
                if name == "pronunciations.txt" and not is_dir:
                    pron_info = f"{fmt_bytes(sz)}"
                    break

            baked_map = {}
            need_telnet = []
            for dname, is_dir, _ in ab_dirs:
                if not is_dir:
                    continue
                # Fast path: read manifest.json (0.01s even for 5,000+ baked sentences!)
                try:
                    buf = io.BytesIO()
                    ftp.retrbinary(f"RETR {RS97_AUDIOBOOKS_DIR}/{dname}/manifest.json", buf.write)
                    m = json.loads(buf.getvalue().decode("utf-8"))
                    baked_map[dname] = (int(m.get("files", 0)), int(m.get("bytes", 0)))
                except Exception:
                    need_telnet.append(dname)
            ftp.quit()

            # Fast Telnet count for any book dir without manifest.json (avoids bftpd LIST timeout!)
            if need_telnet:
                try:
                    cmd = (
                        f"for d in {RS97_AUDIOBOOKS_DIR}/*; do "
                        "[ -d \"$d\" ] && echo \"AB:$(basename \"$d\") $(ls \"$d\" | wc -l)\"; done"
                    )
                    out = telnet_exec(cmd, timeout=15.0)
                    for ln in out.splitlines():
                        if ln.startswith("AB:"):
                            parts = ln[3:].strip().split()
                            if len(parts) >= 2 and parts[0] in need_telnet:
                                cnt = int(parts[1])
                                baked_map[parts[0]] = (cnt, cnt * 60000)
                except Exception:
                    for dname in need_telnet:
                        baked_map[dname] = (1, 0)

            rows = []
            for name, is_dir, sz in sorted(books, key=lambda x: x[0].lower()):
                if is_dir:
                    continue
                rpath = f"{RS97_EBOOKS_DIR}/{name}"
                bid = fnv1a_64_hex(rpath)
                bcnt, bbytes = baked_map.get(bid, (0, 0))
                rows.append({
                    "name": name,
                    "remote_path": rpath,
                    "size": sz,
                    "book_id": bid,
                    "baked_files": bcnt,
                    "baked_bytes": bbytes,
                })
            self.loaded.emit(rows, pron_info)
        except Exception as e:
            self.failed.emit(str(e))


# =========================================================================
# Main Window
# =========================================================================

APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1B1E24;
    color: #EAE6DF;
    font-family: "DejaVu Sans", "Noto Sans", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #303642;
    border-radius: 6px;
    background-color: #21252D;
    padding: 6px;
}
QTabBar::tab {
    background: #272C36;
    color: #B4B0A8;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #D98A3C;
    color: #181A1F;
}
QGroupBox {
    border: 1px solid #323846;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
    color: #E3B678;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QPushButton {
    background-color: #2E3440;
    border: 1px solid #434C5E;
    border-radius: 5px;
    padding: 7px 14px;
    color: #ECE8E1;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #3B4252;
    border-color: #D98A3C;
}
QPushButton:disabled {
    background-color: #232730;
    color: #6B7280;
    border-color: #2D323E;
}
QPushButton#PrimaryBtn {
    background-color: #D98A3C;
    color: #181A1F;
    border: none;
    padding: 9px 18px;
    font-size: 13.5px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #E79B4F;
}
QPushButton#SyncBtn {
    background-color: #3D9970;
    color: #101614;
    border: none;
    padding: 9px 18px;
    font-size: 13.5px;
}
QPushButton#SyncBtn:hover {
    background-color: #4CB385;
}
QPushButton#DangerBtn {
    background-color: #9E3B3B;
    color: #FFF;
    border: none;
}
QPushButton#DangerBtn:hover {
    background-color: #B94848;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #171A20;
    border: 1px solid #3B4252;
    border-radius: 4px;
    padding: 5px 8px;
    color: #F2EFE9;
}
QTableWidget {
    background-color: #171A20;
    alternate-background-color: #1D2129;
    gridline-color: #2A303C;
    border: 1px solid #323846;
    border-radius: 4px;
    selection-background-color: #3B4A61;
}
QHeaderView::section {
    background-color: #262B35;
    color: #E3B678;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #3A4150;
    font-weight: 600;
}
QProgressBar {
    border: 1px solid #3B4252;
    border-radius: 5px;
    background-color: #16191F;
    text-align: center;
    height: 22px;
    color: #FFFFFF;
    font-weight: 700;
}
QProgressBar::chunk {
    background-color: #D98A3C;
    border-radius: 4px;
}
"""


class EReaderStudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("E-Reader+ Studio — Reader, Kokoro Nano Baker & RS-97 Sync")
        self.setMinimumSize(780, 560)
        self.resize(960, 680)
        self.setAcceptDrops(True)

        self.cli_bin = CLI_BIN
        self.assets_dir = ASSETS_DIR
        self.local_pron_path = LOCAL_PRON_PATH
        self.work_dir = WORK_DIR
        self.baked_root_dir = BAKED_ROOT_DIR

        self.current_book_path: Path = None
        self.current_book_info: dict = None
        self.current_oov_rows: list = []
        self.bake_worker: BakeWorker = None
        self.sync_worker: SyncWorker = None
        self.dev_worker: DeviceScanWorker = None
        self.dl_worker: DownloadBookWorker = None
        self.conn_worker: ConnCheckWorker = None
        self.device_books_cache: list = []

        self._build_ui()
        self._update_pron_badge()
        self._check_device_status()

        self.conn_timer = QTimer(self)
        self.conn_timer.timeout.connect(self._check_device_status)
        self.conn_timer.start(8000)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header Bar
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        lbl_title = QLabel("E-Reader+ Studio")
        lbl_title.setFont(QFont("DejaVu Sans", 16, QFont.Bold))
        lbl_title.setStyleSheet("color: #F2C382;")
        lbl_sub = QLabel("Desktop Reader & Live Karaoke • Multi-Core Kokoro Nano Baker • Pronunciation Studio • RS-97 Plus Sync")
        lbl_sub.setStyleSheet("color: #9DA4B2; font-size: 12px;")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        hdr.addLayout(title_box)
        hdr.addStretch()

        self.lbl_conn = QLabel("Checking RS-97 Plus...")
        self.lbl_conn.setStyleSheet(
            "background:#2A2F3A; padding:6px 12px; border-radius:12px; font-weight:600; color:#D4D0C8;"
        )
        btn_recheck = QPushButton("Check USB")
        btn_recheck.clicked.connect(self._check_device_status)
        hdr.addWidget(self.lbl_conn)
        hdr.addWidget(btn_recheck)
        root.addLayout(hdr)

        # Tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_baker_tab(), "  Audiobook Baker  ")
        self.reader_tab = ReaderTabWidget(self)
        self.reader_tab.request_fix_pronunciation.connect(self._jump_to_fix_pronunciation)
        self.reader_tab.request_audition_word.connect(
            lambda w: self._audition_text(w, self.cmb_voice.currentData(), self.spn_speed.value())
        )
        self.tabs.addTab(self.reader_tab, "  Read & Listen  ")
        self.tabs.addTab(self._build_pron_tab(), "  Pronunciation Studio  ")
        self.tabs.addTab(self._build_device_tab(), "  RS-97 Plus Manager  ")

    def closeEvent(self, event):
        if hasattr(self, "reader_tab"):
            self.reader_tab.shutdown()
        super().closeEvent(event)

    def check_reachable_now(self) -> bool:
        return rs97_is_reachable()

    def open_ftp(self, timeout=10.0) -> ftplib.FTP:
        return ftp_connect(timeout=timeout)

    def ensure_ftp_dir(self, ftp: ftplib.FTP, remote_dir: str):
        ftp_ensure_dir(ftp, remote_dir)

    def _jump_to_fix_pronunciation(self, word: str):
        self.tabs.setCurrentIndex(2)
        self.ed_p_word.setText(word)
        existing = ""
        for k, v in parse_pronunciations_file(LOCAL_PRON_PATH):
            if k.lower() == word.lower():
                existing = v
                break
        self.ed_p_val.setText(existing)
        self.ed_p_val.setFocus()

    # ------------------------------------------------------------------
    # Tab 1: Audiobook Baker (scrollable upper config/chapters + pinned bottom transport)
    # ------------------------------------------------------------------
    def _build_baker_tab(self) -> QWidget:
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 2, 6, 4)
        lay.setSpacing(8)

        # Book selection group
        gb_book = QGroupBox("1. Choose E-Book (or Drag & Drop EPUB / TXT / MD / FB2 / HTML / MOBI)")
        b_lay = QVBoxLayout(gb_book)
        row1 = QHBoxLayout()
        self.ed_book_path = QLineEdit()
        self.ed_book_path.setReadOnly(True)
        self.ed_book_path.setPlaceholderText("No book loaded yet — click Browse or Pick from RS-97 Plus...")
        btn_browse = QPushButton("Browse PC...")
        btn_browse.clicked.connect(self._browse_book)
        btn_pick_dev = QPushButton("Pick from RS-97 Plus...")
        btn_pick_dev.clicked.connect(self._pick_book_from_device)
        row1.addWidget(self.ed_book_path, 1)
        row1.addWidget(btn_browse)
        row1.addWidget(btn_pick_dev)
        b_lay.addLayout(row1)

        self.lbl_book_meta = QLabel("Tip: Your RS-97 Plus book ID is matched automatically so baked audio plays with 0% CPU.")
        self.lbl_book_meta.setStyleSheet("color: #A8B0BE;")
        self.lbl_book_meta.setWordWrap(True)
        b_lay.addWidget(self.lbl_book_meta)
        lay.addWidget(gb_book)

        # Voice & Bake settings
        gb_set = QGroupBox("2. Voice, Quality & Pronunciation Settings")
        s_lay = QVBoxLayout(gb_set)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Voice:"))
        self.cmb_voice = QComboBox()
        self.cmb_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_voice.setMinimumContentsLength(16)
        for vid, vname in VOICES:
            self.cmb_voice.addItem(vname, vid)
        self.cmb_voice.setCurrentIndex(5)  # Default Emma UK!
        btn_prev_voice = QPushButton("Preview")
        btn_prev_voice.clicked.connect(self._preview_selected_voice)

        r1.addWidget(self.cmb_voice, 2)
        r1.addWidget(btn_prev_voice)
        r1.addSpacing(6)
        r1.addWidget(QLabel("Speed:"))
        self.spn_speed = QSpinBox()
        self.spn_speed.setRange(75, 200)
        self.spn_speed.setSingleStep(5)
        self.spn_speed.setValue(100)
        self.spn_speed.setSuffix("%")
        r1.addWidget(self.spn_speed)

        r1.addSpacing(6)
        r1.addWidget(QLabel("Quality:"))
        self.cmb_quality = QComboBox()
        self.cmb_quality.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_quality.setMinimumContentsLength(10)
        self.cmb_quality.addItem("Studio 16-bit", "studio")
        self.cmb_quality.addItem("Fast 8-bit", "fast")
        r1.addWidget(self.cmb_quality)

        r1.addSpacing(6)
        r1.addWidget(QLabel("Cores:"))
        self.spn_threads = QSpinBox()
        self.spn_threads.setRange(1, max(1, os.cpu_count() or 4))
        self.spn_threads.setValue(max(1, os.cpu_count() or 4))
        r1.addWidget(self.spn_threads)
        s_lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.lbl_pron_badge = QLabel("Pronunciations: 0 overrides")
        self.lbl_pron_badge.setStyleSheet("color: #9CD6B5; font-weight: 600;")
        btn_edit_pron = QPushButton("Edit Pronunciations")
        btn_edit_pron.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        self.chk_export_wav = QCheckBox("Also save .wav")
        r2.addWidget(self.lbl_pron_badge)
        r2.addWidget(btn_edit_pron)
        r2.addStretch()
        r2.addWidget(self.chk_export_wav)
        s_lay.addLayout(r2)
        lay.addWidget(gb_set)

        # Chapter Table
        gb_ch = QGroupBox("3. Select Chapters to Bake")
        c_lay = QVBoxLayout(gb_ch)
        ch_tools = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_none = QPushButton("Select None")
        btn_all.clicked.connect(lambda: self._set_all_chapters(True))
        btn_none.clicked.connect(lambda: self._set_all_chapters(False))
        self.lbl_sel_est = QLabel("Selected: 0 sentences")
        self.lbl_sel_est.setStyleSheet("color: #E3B678; font-weight: 600;")
        ch_tools.addWidget(btn_all)
        ch_tools.addWidget(btn_none)
        ch_tools.addStretch()
        ch_tools.addWidget(self.lbl_sel_est)
        c_lay.addLayout(ch_tools)

        self.tbl_chapters = QTableWidget(0, 5)
        self.tbl_chapters.setHorizontalHeaderLabels(["Bake", "#", "Chapter Title", "Sentences", "Est. Audio / Size"])
        self.tbl_chapters.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_chapters.setColumnWidth(0, 55)
        self.tbl_chapters.setColumnWidth(1, 45)
        self.tbl_chapters.setColumnWidth(3, 95)
        self.tbl_chapters.setColumnWidth(4, 155)
        self.tbl_chapters.setAlternatingRowColors(True)
        self.tbl_chapters.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_chapters.setMinimumHeight(250)
        self.tbl_chapters.itemChanged.connect(self._update_selected_estimate)
        c_lay.addWidget(self.tbl_chapters, 1)
        lay.addWidget(gb_ch, 1)

        scroll.setWidget(w)
        outer_lay.addWidget(scroll, 1)

        # Pinned Action & Progress Bar (always visible at bottom!)
        prog_box = QHBoxLayout()
        self.btn_bake = QPushButton("Bake Selected Chapters")
        self.btn_bake.setObjectName("PrimaryBtn")
        self.btn_bake.setEnabled(False)
        self.btn_bake.clicked.connect(self._start_bake)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("DangerBtn")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_active_job)

        self.btn_sync = QPushButton("Sync Baked Audio to RS-97 Plus")
        self.btn_sync.setObjectName("SyncBtn")
        self.btn_sync.setEnabled(False)
        self.btn_sync.clicked.connect(self._sync_baked_to_device)

        prog_box.addWidget(self.btn_bake)
        prog_box.addWidget(self.btn_cancel)
        prog_box.addStretch()
        prog_box.addWidget(self.btn_sync)
        outer_lay.addLayout(prog_box)

        self.pbar = QProgressBar()
        self.pbar.setValue(0)
        outer_lay.addWidget(self.pbar)

        self.lbl_status = QLabel("Ready. Load an e-book to begin.")
        self.lbl_status.setStyleSheet("color: #B4BCC8;")
        self.lbl_status.setWordWrap(True)
        outer_lay.addWidget(self.lbl_status)

        return outer

    # ------------------------------------------------------------------
    # Tab 2: Pronunciation Studio
    # ------------------------------------------------------------------
    def _build_pron_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        top = QHBoxLayout()
        btn_scan = QPushButton("Scan Book Names")
        btn_scan.setObjectName("PrimaryBtn")
        btn_scan.clicked.connect(self._scan_book_oov)

        btn_show_saved = QPushButton("All Overrides")
        btn_show_saved.clicked.connect(self._load_saved_overrides_into_table)

        self.ed_pron_filter = QLineEdit()
        self.ed_pron_filter.setPlaceholderText("Filter words...")
        self.ed_pron_filter.textChanged.connect(self._filter_pron_table)

        btn_pull_pron = QPushButton("Pull from RS-97")
        btn_pull_pron.clicked.connect(self._pull_pronunciations_from_rs97)

        btn_push_pron = QPushButton("Push to RS-97")
        btn_push_pron.setObjectName("SyncBtn")
        btn_push_pron.clicked.connect(self._push_pronunciations_to_rs97)

        top.addWidget(btn_scan)
        top.addWidget(btn_show_saved)
        top.addWidget(self.ed_pron_filter, 1)
        top.addWidget(btn_pull_pron)
        top.addWidget(btn_push_pron)
        lay.addLayout(top)

        self.tbl_pron = QTableWidget(0, 5)
        self.tbl_pron.setHorizontalHeaderLabels([
            "Word / Name", "Count", "Proper?", "Override (Respelling or /IPA/)", "Kokoro IPA Preview"
        ])
        self.tbl_pron.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_pron.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_pron.setColumnWidth(0, 175)
        self.tbl_pron.setColumnWidth(1, 65)
        self.tbl_pron.setColumnWidth(2, 70)
        self.tbl_pron.setAlternatingRowColors(True)
        self.tbl_pron.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_pron.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_pron.itemSelectionChanged.connect(self._on_pron_row_selected)
        lay.addWidget(self.tbl_pron, 1)

        # Quick Editor + Live Audition Panel
        gb_ed = QGroupBox("Edit & Audition Pronunciation Live (uses Voice selected on Baker tab)")
        e_lay = QVBoxLayout(gb_ed)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Word:"))
        self.ed_p_word = QLineEdit()
        self.ed_p_word.setPlaceholderText("e.g. Dejah")
        r1.addWidget(self.ed_p_word, 1)

        r1.addWidget(QLabel("Pronunciation:"))
        self.ed_p_val = QLineEdit()
        self.ed_p_val.setPlaceholderText("Plain respelling (day zhah) OR Kokoro IPA (/dˈAʒɑ/)")
        r1.addWidget(self.ed_p_val, 2)

        btn_hear = QPushButton("Hear Word")
        btn_hear.setObjectName("PrimaryBtn")
        btn_hear.clicked.connect(self._audition_current_word)

        btn_save_ov = QPushButton("Save Override")
        btn_save_ov.setObjectName("SyncBtn")
        btn_save_ov.clicked.connect(self._save_current_override)

        btn_del_ov = QPushButton("Remove")
        btn_del_ov.setObjectName("DangerBtn")
        btn_del_ov.clicked.connect(self._delete_current_override)

        r1.addWidget(btn_hear)
        r1.addWidget(btn_save_ov)
        r1.addWidget(btn_del_ov)
        e_lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Test Sentence:"))
        self.ed_test_sent = QLineEdit("Dejah Thoris and John Carter rode across Barsoom while Captain Blood sailed past Tortuga.")
        btn_hear_sent = QPushButton("Hear Sentence")
        btn_hear_sent.clicked.connect(self._audition_test_sentence)
        r2.addWidget(self.ed_test_sent, 1)
        r2.addWidget(btn_hear_sent)
        e_lay.addLayout(r2)

        cheat = QLabel(
            "Kokoro IPA:  A=ay  I=eye  O=oh  W=ow  Y=oy  ɑ=ah  æ=cat  ɔ=aw  ɛ=eh  ɪ=ih  i=ee  u=oo  "
            "ʌ=uh  ə=schwa  ɜ=er  ʒ=zh  ʃ=sh  ʧ=ch  ʤ=j  θ=th  ɹ=r  ˈ=stress  ː=long"
        )
        cheat.setStyleSheet("color: #8F99A8; font-size: 11.5px;")
        cheat.setWordWrap(True)
        e_lay.addWidget(cheat)

        self.lbl_pron_status = QLabel(f"Local dictionary: {LOCAL_PRON_PATH}")
        self.lbl_pron_status.setStyleSheet("color: #9CD6B5;")
        self.lbl_pron_status.setWordWrap(True)
        e_lay.addWidget(self.lbl_pron_status)

        lay.addWidget(gb_ed)
        self._load_saved_overrides_into_table()
        return w

    # ------------------------------------------------------------------
    # Tab 3: RS-97 Plus Device Manager
    # ------------------------------------------------------------------
    def _build_device_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        bar = QHBoxLayout()
        btn_ref = QPushButton("Refresh")
        btn_ref.setObjectName("PrimaryBtn")
        btn_ref.clicked.connect(self._refresh_device_library)

        btn_up_epub = QPushButton("Upload E-Books...")
        btn_up_epub.setObjectName("SyncBtn")
        btn_up_epub.clicked.connect(self._upload_ebooks_to_device)

        btn_pull_bake = QPushButton("Open in Baker & Reader")
        btn_pull_bake.clicked.connect(self._load_selected_device_book)

        btn_del_baked = QPushButton("Delete Baked Audio")
        btn_del_baked.setObjectName("DangerBtn")
        btn_del_baked.clicked.connect(self._delete_selected_device_baked)

        bar.addWidget(btn_ref)
        bar.addWidget(btn_up_epub)
        bar.addWidget(btn_pull_bake)
        bar.addStretch()
        bar.addWidget(btn_del_baked)
        lay.addLayout(bar)

        self.tbl_dev = QTableWidget(0, 5)
        self.tbl_dev.setHorizontalHeaderLabels([
            "Book Filename on RS-97", "E-Book Size", "Book ID", "Baked Sentences", "Baked SD Size"
        ])
        self.tbl_dev.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_dev.setColumnWidth(1, 95)
        self.tbl_dev.setColumnWidth(2, 145)
        self.tbl_dev.setColumnWidth(3, 120)
        self.tbl_dev.setColumnWidth(4, 115)
        self.tbl_dev.setAlternatingRowColors(True)
        self.tbl_dev.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_dev.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.tbl_dev, 1)

        self.lbl_dev_status = QLabel("Connect your RS-97 Plus via USB and click Refresh RS-97 Library.")
        self.lbl_dev_status.setStyleSheet("color: #A8B0BE;")
        self.lbl_dev_status.setWordWrap(True)
        lay.addWidget(self.lbl_dev_status)

        # RS-97 Plus Power / Suspend Timeout Control (safe, explicit, reversible)
        gb_pwr = QGroupBox("RS-97 Plus Suspend Timeout (GMenuNX+ gmenu2x.conf)")
        pv_lay = QVBoxLayout(gb_pwr)
        p_lay = QHBoxLayout()
        self.lbl_suspend_cur = QLabel("Current: (click Read)")
        self.lbl_suspend_cur.setStyleSheet("color: #E3B678; font-weight: 600;")
        self.cmb_suspend = QComboBox()
        for label, secs in [
            ("Off — Never Suspend (0s)", 0),
            ("30 seconds", 30),
            ("60 seconds", 60),
            ("120 seconds (2 min)", 120),
            ("300 seconds (5 min)", 300),
        ]:
            self.cmb_suspend.addItem(label, secs)
        btn_read_susp = QPushButton("Read Setting")
        btn_read_susp.clicked.connect(self._read_rs97_suspend)
        btn_apply_susp = QPushButton("Apply to RS-97")
        btn_apply_susp.setObjectName("SyncBtn")
        btn_apply_susp.clicked.connect(self._apply_rs97_suspend)
        p_lay.addWidget(self.lbl_suspend_cur)
        p_lay.addWidget(self.cmb_suspend)
        p_lay.addWidget(btn_read_susp)
        p_lay.addWidget(btn_apply_susp)
        p_lay.addStretch()
        pv_lay.addLayout(p_lay)
        lbl_note = QLabel("GMenuNX+ already disables auto-poweroff while USB is plugged in; suspend changes apply on next menu restart.")
        lbl_note.setStyleSheet("color: #8F99A8; font-size: 11.5px;")
        lbl_note.setWordWrap(True)
        pv_lay.addWidget(lbl_note)
        lay.addWidget(gb_pwr)
        return w

    # ------------------------------------------------------------------
    # Drag & Drop Support
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            p = Path(urls[0].toLocalFile())
            if p.is_file():
                self.tabs.setCurrentIndex(0)
                self._load_book_file(p)

    # ------------------------------------------------------------------
    # Device Connectivity & Helpers
    # ------------------------------------------------------------------
    def _check_device_status(self):
        if self.conn_worker and self.conn_worker.isRunning():
            return
        self.conn_worker = ConnCheckWorker()
        self.conn_worker.status.connect(self._on_device_status)
        self.conn_worker.start()

    def _on_device_status(self, ok: bool):
        if ok:
            self.lbl_conn.setText(f"● RS-97 Plus Connected ({RS97_IP})")
            self.lbl_conn.setStyleSheet(
                "background:#1F3A2E; padding:6px 12px; border-radius:12px; font-weight:700; color:#7CE0B0;"
            )
        else:
            self.lbl_conn.setText("○ RS-97 Plus Not Detected (Asleep / Unplugged)")
            self.lbl_conn.setStyleSheet(
                "background:#352B23; padding:6px 12px; border-radius:12px; font-weight:600; color:#E0AD74;"
            )

    def _update_pron_badge(self):
        entries = parse_pronunciations_file(LOCAL_PRON_PATH)
        self.lbl_pron_badge.setText(f"Pronunciations: {len(entries)} custom overrides active")

    def _run_cli_json(self, args: list) -> dict:
        if not CLI_BIN.exists():
            raise RuntimeError(f"Baker CLI binary not found at {CLI_BIN}. Run 'make companion' first.")
        res = subprocess.run(
            [str(CLI_BIN)] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            creationflags=SUBPROC_FLAGS,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"CLI error {res.returncode}")
        return json.loads(res.stdout.strip())

    # ------------------------------------------------------------------
    # Book Loading & Chapter Table
    # ------------------------------------------------------------------
    def _browse_book(self):
        start_dir = str(Path.home() / "Downloads")
        if not Path(start_dir).exists():
            start_dir = str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(
            self, "Select E-Book", start_dir,
            "E-Books (*.epub *.txt *.md *.markdown *.fb2 *.fb2.zip *.html *.htm *.mobi *.prc *.azw);;All Files (*)"
        )
        if fn:
            self._load_book_file(Path(fn))

    def _load_book_file(self, path: Path, remote_path: str = None):
        self.lbl_status.setText(f"Parsing {path.name}...")
        QApplication.processEvents()
        try:
            args = ["info", "--book", str(path), "--pron", str(LOCAL_PRON_PATH)]
            if remote_path:
                args += ["--remote-path", remote_path]
            info = self._run_cli_json(args)
        except Exception as e:
            QMessageBox.critical(self, "Book Parse Error", str(e))
            self.lbl_status.setText("Failed to parse book.")
            return

        self.current_book_path = path
        self.current_book_info = info
        self.ed_book_path.setText(str(path))

        tot_chunks = info.get("total_chunks", 0)
        est_sec = tot_chunks * 4.5
        est_mb = est_sec * 12000 / (1024 * 1024)
        self.lbl_book_meta.setText(
            f"<b>{info['title']}</b> — {info['author']}  |  "
            f"RS-97 Book ID: <code>{info['book_id']}</code>  |  "
            f"{len(info['chapters'])} chapters, {tot_chunks:,} sentences "
            f"(~{fmt_duration(est_sec)}, ~{est_mb:.0f} MB compressed)"
        )

        self.tbl_chapters.blockSignals(True)
        self.tbl_chapters.setRowCount(len(info["chapters"]))
        for r, ch in enumerate(info["chapters"]):
            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk_item.setCheckState(Qt.Checked if ch["chunks"] > 0 else Qt.Unchecked)
            self.tbl_chapters.setItem(r, 0, chk_item)

            idx_item = QTableWidgetItem(str(ch["index"] + 1))
            idx_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            idx_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_chapters.setItem(r, 1, idx_item)

            t_item = QTableWidgetItem(ch["title"] or f"Chapter {ch['index'] + 1}")
            t_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.tbl_chapters.setItem(r, 2, t_item)

            c_item = QTableWidgetItem(str(ch["chunks"]))
            c_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            c_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl_chapters.setItem(r, 3, c_item)

            csec = ch["chunks"] * 4.5
            cmb = csec * 12000 / (1024 * 1024)
            e_item = QTableWidgetItem(f"~{fmt_duration(csec)} / {cmb:.1f} MB")
            e_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            e_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl_chapters.setItem(r, 4, e_item)
        self.tbl_chapters.blockSignals(False)

        self._update_selected_estimate()
        self.btn_bake.setEnabled(True)
        local_baked = BAKED_ROOT_DIR / info["book_id"]
        has_local = local_baked.exists() and any(local_baked.glob("*.ttc"))
        self.btn_sync.setEnabled(has_local)
        if hasattr(self, "reader_tab"):
            self.reader_tab.set_book(path, info)
        self.lbl_status.setText(f"Loaded '{info['title']}'. Ready to read or bake!")

    def _set_all_chapters(self, checked: bool):
        self.tbl_chapters.blockSignals(True)
        st = Qt.Checked if checked else Qt.Unchecked
        for r in range(self.tbl_chapters.rowCount()):
            it = self.tbl_chapters.item(r, 0)
            if it:
                it.setCheckState(st)
        self.tbl_chapters.blockSignals(False)
        self._update_selected_estimate()

    def _selected_chapter_indices(self) -> list:
        sel = []
        for r in range(self.tbl_chapters.rowCount()):
            it = self.tbl_chapters.item(r, 0)
            if it and it.checkState() == Qt.Checked:
                sel.append(r)
        return sel

    def _update_selected_estimate(self):
        if not self.current_book_info:
            return
        sel = self._selected_chapter_indices()
        chunks = sum(self.current_book_info["chapters"][i]["chunks"] for i in sel)
        est_sec = chunks * 4.5
        est_mb = est_sec * 12000 / (1024 * 1024)
        self.lbl_sel_est.setText(
            f"Selected: {len(sel)} ch ({chunks:,} sentences • ~{fmt_duration(est_sec)} audio • ~{est_mb:.1f} MB)"
        )

    def _pick_book_from_device(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "RS-97 Plus Not Connected",
                                "Plug in your RS-97 Plus via USB (169.254.1.1) and try again.")
            return
        try:
            ftp = ftp_connect(timeout=8.0)
            books = [n for n, is_dir, _ in ftp_list_names(ftp, RS97_EBOOKS_DIR) if not is_dir]
            ftp.quit()
        except Exception as e:
            QMessageBox.critical(self, "FTP Error", str(e))
            return
        if not books:
            QMessageBox.information(self, "No Books", f"No e-books found in {RS97_EBOOKS_DIR}.")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Pick Book from RS-97 Plus")
        dlg.resize(520, 400)
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel("Select an e-book on your RS-97 Plus to pull locally and bake:"))
        lw = QListWidget()
        for b in sorted(books, key=str.lower):
            lw.addItem(b)
        lw.setCurrentRow(0)
        v.addWidget(lw, 1)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        v.addWidget(btns)
        if dlg.exec_() == QDialog.Accepted and lw.currentItem():
            self._pull_and_load_device_book(lw.currentItem().text())

    def _pull_and_load_device_book(self, filename: str, expected_size: int = 0):
        rpath = f"{RS97_EBOOKS_DIR}/{filename}"
        # 1. Instant local match if already downloaded or sitting in ~/Downloads!
        for cand in (PULLED_BOOKS_DIR / filename, Path.home() / "Downloads" / filename):
            if cand.is_file() and cand.stat().st_size > 0:
                if expected_size <= 0 or cand.stat().st_size == expected_size:
                    self._load_book_file(cand, remote_path=rpath)
                    return

        if not rs97_is_reachable():
            QMessageBox.warning(
                self, "RS-97 Plus Asleep or Disconnected",
                "Could not reach RS-97 Plus (169.254.1.1).\n\n"
                "Tap any button on your handheld to wake it from screen sleep, then try again."
            )
            return

        local_dst = PULLED_BOOKS_DIR / filename
        self.btn_bake.setEnabled(False)
        self.btn_sync.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.lbl_status.setText(f"Downloading {filename} from RS-97 Plus...")

        self.dl_worker = DownloadBookWorker(filename, local_dst, expected_size)
        self.dl_worker.progress.connect(
            lambda cur, tot, msg: (self.pbar.setValue(int(cur * 100 / max(1, tot))), self.lbl_status.setText(msg))
        )
        self.dl_worker.finished_ok.connect(self._on_download_book_ok)
        self.dl_worker.failed.connect(self._on_download_book_failed)
        self.dl_worker.start()

    def _on_download_book_ok(self, local_path: str, remote_path: str):
        self.btn_cancel.setEnabled(False)
        self.pbar.setValue(100)
        self._load_book_file(Path(local_path), remote_path=remote_path)

    def _on_download_book_failed(self, err: str):
        self.btn_cancel.setEnabled(False)
        self.btn_bake.setEnabled(self.current_book_path is not None)
        self.lbl_status.setText("Download failed.")
        QMessageBox.critical(self, "Download Failed", err)

    # ------------------------------------------------------------------
    # Baking Execution
    # ------------------------------------------------------------------
    def _preview_selected_voice(self):
        voice_idx = self.cmb_voice.currentData()
        speed_pct = self.spn_speed.value()
        quality = self.cmb_quality.currentData()
        sample = "Dejah Thoris looked out across the crimson plains of Barsoom as Captain Blood set sail for Tortuga."
        self._audition_text(sample, voice_idx, speed_pct, quality)

    def _audition_text(self, text: str, voice_idx: int, speed_pct: int, quality: str = "studio"):
        if not text.strip():
            return
        tmp_wav = str(WORK_DIR / "audition_preview.wav")
        try:
            res = self._run_cli_json([
                "audition",
                "--text", text,
                "--out", tmp_wav,
                "--assets", str(ASSETS_DIR),
                "--pron", str(LOCAL_PRON_PATH),
                "--voice", str(voice_idx),
                "--speed", str(speed_pct),
                "--quality", quality,
            ])
            if not play_wav_async(tmp_wav):
                QMessageBox.warning(self, "Audio Player Not Found",
                                    f"Rendered {tmp_wav}, but no pw-play/paplay/aplay/ffplay found.")
            else:
                self.lbl_pron_status.setText(
                    f"Auditioned '{text[:48]}' ({res.get('duration_ms', 0)} ms audio in {res.get('synth_ms', 0)} ms)  IPA: /{res.get('ipa', '')}/"
                )
        except Exception as e:
            QMessageBox.critical(self, "Audition Error", str(e))

    def _start_bake(self):
        if not self.current_book_path or not self.current_book_info:
            return
        sel = self._selected_chapter_indices()
        if not sel:
            QMessageBox.warning(self, "No Chapters Selected", "Check at least one chapter to bake.")
            return

        voice_idx = self.cmb_voice.currentData()
        speed_pct = self.spn_speed.value()
        quality = self.cmb_quality.currentData()
        threads = self.spn_threads.value()
        ch_spec = "all" if len(sel) == len(self.current_book_info["chapters"]) else ",".join(str(i) for i in sel)

        args = [
            str(CLI_BIN), "bake",
            "--book", str(self.current_book_path),
            "--remote-path", self.current_book_info["remote_path"],
            "--out-dir", str(BAKED_ROOT_DIR),
            "--assets", str(ASSETS_DIR),
            "--pron", str(LOCAL_PRON_PATH),
            "--voice", str(voice_idx),
            "--speed", str(speed_pct),
            "--chapters", ch_spec,
            "--threads", str(threads),
            "--quality", quality,
        ]
        if self.chk_export_wav.isChecked():
            safe_title = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.current_book_info["title"]).strip()
            wav_dst = WORK_DIR / f"{safe_title or 'audiobook'}_voice{voice_idx}.wav"
            args += ["--export-wav", str(wav_dst)]

        self.btn_bake.setEnabled(False)
        self.btn_sync.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.lbl_status.setText("Loading Kokoro Nano models across CPU cores...")

        self.bake_worker = BakeWorker(args)
        self.bake_worker.progress.connect(self._on_bake_progress)
        self.bake_worker.finished_ok.connect(self._on_bake_done)
        self.bake_worker.failed.connect(self._on_bake_failed)
        self.bake_worker.start()

    def _on_bake_progress(self, obj: dict):
        if obj.get("type") == "start":
            self.lbl_status.setText(
                f"Baking {obj.get('total', 0):,} sentences on {obj.get('threads', 1)} cores "
                f"({obj.get('voice', '')}, {obj.get('quality', '')})..."
            )
            return
        done = obj.get("done", 0)
        total = max(1, obj.get("total", 1))
        skipped = obj.get("skipped", 0)
        asec = obj.get("audio_sec", 0.0)
        el = max(0.001, obj.get("elapsed_sec", 0.001))
        rts = obj.get("rt_speed", 0.0)
        b = obj.get("bytes", 0)
        pct = int(done * 100 / total)
        self.pbar.setValue(pct)
        rem_chunks = max(0, total - done)
        eta = (el / max(1, done)) * rem_chunks
        self.lbl_status.setText(
            f"Baked {done:,}/{total:,} ({skipped} cached)  •  {rts:.1f}× RT  •  "
            f"Audio: {fmt_duration(asec)}  •  Size: {fmt_bytes(b)}  •  ETA: {fmt_duration(eta)}"
        )

    def _on_bake_done(self, obj: dict):
        self.btn_bake.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_sync.setEnabled(True)
        self.pbar.setValue(100)
        asec = obj.get("audio_sec", 0.0)
        el = obj.get("elapsed_sec", 0.0)
        rts = obj.get("rt_speed", 0.0)
        b = obj.get("bytes", 0)
        msg = (
            f"Done! Baked {obj.get('done', 0):,} sentences ({obj.get('skipped', 0)} already cached) "
            f"— {fmt_duration(asec)} audio in {fmt_duration(el)} ({rts:.1f}× RT, {fmt_bytes(b)})."
        )
        self.lbl_status.setText(msg)
        QMessageBox.information(self, "Baking Complete", msg + "\n\nClick 'Sync Baked Audio to RS-97 Plus' to transfer to your handheld!")

    def _on_bake_failed(self, err: str):
        self.btn_bake.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.lbl_status.setText(f"Bake stopped: {err}")
        if "cancelled" not in err.lower():
            QMessageBox.critical(self, "Bake Error", err)

    def _cancel_active_job(self):
        if self.bake_worker and self.bake_worker.isRunning():
            self.bake_worker.cancel()
        if self.sync_worker and self.sync_worker.isRunning():
            self.sync_worker.cancel()
        if self.dl_worker and self.dl_worker.isRunning():
            self.dl_worker.cancel()

    def _sync_baked_to_device(self):
        if not self.current_book_info:
            return
        if not rs97_is_reachable():
            QMessageBox.warning(self, "RS-97 Plus Not Connected",
                                "Connect your RS-97 Plus via USB (169.254.1.1) and try again.")
            return
        bid = self.current_book_info["book_id"]
        local_dir = BAKED_ROOT_DIR / bid
        if not local_dir.exists() or not any(local_dir.glob("*.ttc")):
            QMessageBox.warning(self, "No Baked Audio", "Bake at least one chapter first.")
            return

        self.btn_bake.setEnabled(False)
        self.btn_sync.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.lbl_status.setText("Connecting to RS-97 Plus over USB FTP...")

        self.sync_worker = SyncWorker(
            book_id=bid,
            local_audio_dir=local_dir,
            pron_path=LOCAL_PRON_PATH,
            local_book_path=self.current_book_path,
            upload_book=True,
        )
        self.sync_worker.progress.connect(self._on_sync_progress)
        self.sync_worker.finished_ok.connect(self._on_sync_done)
        self.sync_worker.failed.connect(self._on_sync_failed)
        self.sync_worker.start()

    def _on_sync_progress(self, cur: int, tot: int, msg: str):
        self.pbar.setValue(int(cur * 100 / max(1, tot)))
        self.lbl_status.setText(msg)

    def _on_sync_done(self, msg: str):
        self.btn_bake.setEnabled(True)
        self.btn_sync.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.pbar.setValue(100)
        self.lbl_status.setText(msg)
        QMessageBox.information(self, "RS-97 Plus Sync Complete", msg)

    def _on_sync_failed(self, err: str):
        self.btn_bake.setEnabled(True)
        self.btn_sync.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.lbl_status.setText(err)
        QMessageBox.critical(self, "Sync Error", err)

    # ------------------------------------------------------------------
    # Tab 2: Pronunciation Studio Logic
    # ------------------------------------------------------------------
    def _scan_book_oov(self):
        if not self.current_book_path:
            QMessageBox.information(self, "No Book Loaded",
                                    "Load a book on the 'Audiobook Baker' tab first, then click Scan.")
            return
        self.lbl_pron_status.setText("Scanning entire book for unfamiliar names & words...")
        QApplication.processEvents()
        try:
            voice_idx = self.cmb_voice.currentData()
            res = self._run_cli_json([
                "scan-oov",
                "--book", str(self.current_book_path),
                "--assets", str(ASSETS_DIR),
                "--pron", str(LOCAL_PRON_PATH),
                "--voice", str(voice_idx),
                "--limit", "250",
            ])
            self.current_oov_rows = res.get("words", [])
            self._populate_pron_table(self.current_oov_rows)
            self.lbl_pron_status.setText(
                f"Found {len(self.current_oov_rows)} unfamiliar/overridden words in '{res.get('title', '')}'. "
                "Click any row to audition or edit!"
            )
        except Exception as e:
            QMessageBox.critical(self, "OOV Scan Error", str(e))

    def _load_saved_overrides_into_table(self):
        entries = parse_pronunciations_file(LOCAL_PRON_PATH)
        rows = [
            {"word": w, "count": 0, "proper": True, "override": v, "ipa": v if v.startswith("/") else ""}
            for w, v in entries
        ]
        self.current_oov_rows = rows
        self._populate_pron_table(rows)
        self._update_pron_badge()

    def _populate_pron_table(self, rows: list):
        flt = self.ed_pron_filter.text().strip().lower()
        vis = [r for r in rows if not flt or flt in r["word"].lower() or flt in r.get("override", "").lower()]
        self.tbl_pron.setRowCount(len(vis))
        for i, r in enumerate(vis):
            w_it = QTableWidgetItem(r["word"])
            c_it = QTableWidgetItem(str(r["count"]) if r["count"] > 0 else "—")
            c_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            p_it = QTableWidgetItem("Name" if r.get("proper") else "word")
            p_it.setTextAlignment(Qt.AlignCenter)
            ov = r.get("override", "")
            ov_it = QTableWidgetItem(ov)
            if ov:
                ov_it.setForeground(QColor("#82E0AA"))
            ipa_s = r.get("ipa", "")
            ipa_it = QTableWidgetItem(f"/{ipa_s}/" if ipa_s and not ipa_s.startswith("/") else ipa_s)
            ipa_it.setForeground(QColor("#9CB4D4"))
            self.tbl_pron.setItem(i, 0, w_it)
            self.tbl_pron.setItem(i, 1, c_it)
            self.tbl_pron.setItem(i, 2, p_it)
            self.tbl_pron.setItem(i, 3, ov_it)
            self.tbl_pron.setItem(i, 4, ipa_it)

    def _filter_pron_table(self):
        self._populate_pron_table(self.current_oov_rows)

    def _on_pron_row_selected(self):
        sel = self.tbl_pron.selectedItems()
        if not sel:
            return
        row = sel[0].row()
        w = self.tbl_pron.item(row, 0).text()
        ov = self.tbl_pron.item(row, 3).text()
        self.ed_p_word.setText(w)
        self.ed_p_val.setText(ov)

    def _audition_current_word(self):
        w = self.ed_p_word.text().strip()
        ov = self.ed_p_val.text().strip()
        if not w and not ov:
            return
        # Test with a temporary copy of pronunciations.txt including the live edit (before saving!)
        tmp_pron = WORK_DIR / "_tmp_audition_pron.txt"
        shutil.copy2(LOCAL_PRON_PATH, tmp_pron)
        if w and ov:
            upsert_pronunciation_file(tmp_pron, w, ov)
        tmp_wav = str(WORK_DIR / "audition_word.wav")
        voice_idx = self.cmb_voice.currentData()
        speed_pct = self.spn_speed.value()
        try:
            res = self._run_cli_json([
                "audition",
                "--text", w or ov,
                "--out", tmp_wav,
                "--assets", str(ASSETS_DIR),
                "--pron", str(tmp_pron),
                "--voice", str(voice_idx),
                "--speed", str(speed_pct),
            ])
            play_wav_async(tmp_wav)
            self.lbl_pron_status.setText(
                f"Auditioned '{w}' -> IPA: /{res.get('ipa', '')}/ ({res.get('duration_ms', 0)} ms)"
            )
        except Exception as e:
            QMessageBox.critical(self, "Audition Error", str(e))

    def _audition_test_sentence(self):
        sent = self.ed_test_sent.text().strip()
        if sent:
            self._audition_text(sent, self.cmb_voice.currentData(), self.spn_speed.value())

    def _save_current_override(self):
        w = self.ed_p_word.text().strip()
        v = self.ed_p_val.text().strip()
        if not w or not v:
            QMessageBox.warning(self, "Missing Input", "Enter both a Word and its Pronunciation (respelling or /IPA/).")
            return
        upsert_pronunciation_file(LOCAL_PRON_PATH, w, v)
        self._update_pron_badge()
        # Refresh matching row in table
        found = False
        for r in self.current_oov_rows:
            if r["word"].lower() == w.lower():
                r["override"] = v
                found = True
        if not found:
            self.current_oov_rows.insert(0, {"word": w, "count": 0, "proper": True, "override": v, "ipa": v})
        self._populate_pron_table(self.current_oov_rows)
        if hasattr(self, "reader_tab"):
            self.reader_tab.reload_pronunciations()
        self.lbl_pron_status.setText(f"Saved override: {w} = {v}  (active immediately in Reader; click 'Push to RS-97' to sync)")

    def _delete_current_override(self):
        w = self.ed_p_word.text().strip()
        if not w:
            return
        upsert_pronunciation_file(LOCAL_PRON_PATH, w, "")
        self._update_pron_badge()
        for r in self.current_oov_rows:
            if r["word"].lower() == w.lower():
                r["override"] = ""
        self._populate_pron_table(self.current_oov_rows)
        self.ed_p_val.clear()
        self.lbl_pron_status.setText(f"Removed custom override for '{w}'.")

    def _pull_pronunciations_from_rs97(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect your RS-97 Plus via USB first.")
            return
        try:
            ftp = ftp_connect(timeout=8.0)
            buf = io.BytesIO()
            ftp.cwd(RS97_DATA_DIR)
            ftp.retrbinary("RETR pronunciations.txt", buf.write)
            ftp.quit()
            LOCAL_PRON_PATH.write_bytes(buf.getvalue())
            self._load_saved_overrides_into_table()
            if hasattr(self, "reader_tab"):
                self.reader_tab.reload_pronunciations()
            self.lbl_pron_status.setText("Pulled pronunciations.txt from RS-97 Plus!")
        except Exception as e:
            QMessageBox.critical(self, "Pull Failed", str(e))

    def _push_pronunciations_to_rs97(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect your RS-97 Plus via USB first.")
            return
        try:
            ftp = ftp_connect(timeout=8.0)
            ftp_ensure_dir(ftp, RS97_DATA_DIR)
            ftp.cwd(RS97_DATA_DIR)
            with open(LOCAL_PRON_PATH, "rb") as f:
                ftp.storbinary("STOR pronunciations.txt", f)
            ftp.quit()
            self.lbl_pron_status.setText("Pushed pronunciations.txt to RS-97 Plus (/media/RETROFW/.ereader-plus/)!")
            QMessageBox.information(self, "Synced", "Updated pronunciations.txt on your RS-97 Plus!")
        except Exception as e:
            QMessageBox.critical(self, "Push Failed", str(e))

    # ------------------------------------------------------------------
    # Tab 3: RS-97 Plus Manager Logic
    # ------------------------------------------------------------------
    def _refresh_device_library(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect your RS-97 Plus via USB (169.254.1.1) first.")
            return
        self.lbl_dev_status.setText("Scanning RS-97 Plus library & baked audiobooks...")
        self.dev_worker = DeviceScanWorker()
        self.dev_worker.loaded.connect(self._on_device_library_loaded)
        self.dev_worker.failed.connect(lambda e: self.lbl_dev_status.setText(f"Scan failed: {e}"))
        self.dev_worker.start()

    def _on_device_library_loaded(self, rows: list, pron_info: str):
        self.device_books_cache = rows
        self.tbl_dev.setRowCount(len(rows))
        tot_baked = 0
        for i, r in enumerate(rows):
            self.tbl_dev.setItem(i, 0, QTableWidgetItem(r["name"]))
            s_it = QTableWidgetItem(fmt_bytes(r["size"]))
            s_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl_dev.setItem(i, 1, s_it)
            self.tbl_dev.setItem(i, 2, QTableWidgetItem(r["book_id"]))
            c_it = QTableWidgetItem(str(r["baked_files"]) if r["baked_files"] > 0 else "—")
            c_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if r["baked_files"] > 0:
                c_it.setForeground(QColor("#82E0AA"))
            self.tbl_dev.setItem(i, 3, c_it)
            b_it = QTableWidgetItem(fmt_bytes(r["baked_bytes"]) if r["baked_bytes"] > 0 else "—")
            b_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl_dev.setItem(i, 4, b_it)
            tot_baked += r["baked_bytes"]
        self.lbl_dev_status.setText(
            f"Found {len(rows)} e-books on RS-97 Plus  •  Total baked audio: {fmt_bytes(tot_baked)}  •  "
            f"Device pronunciations.txt: {pron_info}"
        )

    def _upload_ebooks_to_device(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect your RS-97 Plus via USB first.")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "Upload E-Books to RS-97 Plus", str(Path.home() / "Downloads"),
            "E-Books (*.epub *.txt *.md *.fb2 *.fb2.zip *.html *.mobi);;All Files (*)"
        )
        if not files:
            return
        try:
            ftp = ftp_connect(timeout=15.0)
            ftp_ensure_dir(ftp, RS97_EBOOKS_DIR)
            ftp.cwd(RS97_EBOOKS_DIR)
            for fn in files:
                p = Path(fn)
                self.lbl_dev_status.setText(f"Uploading {p.name}...")
                QApplication.processEvents()
                with open(p, "rb") as f:
                    ftp.storbinary(f"STOR {p.name}", f, blocksize=65536)
            ftp.quit()
            self._refresh_device_library()
            QMessageBox.information(self, "Uploaded", f"Uploaded {len(files)} e-book(s) to {RS97_EBOOKS_DIR}!")
        except Exception as e:
            QMessageBox.critical(self, "Upload Error", str(e))

    def _load_selected_device_book(self):
        sel = self.tbl_dev.selectedItems()
        if not sel:
            return
        row = sel[0].row()
        fname = self.tbl_dev.item(row, 0).text()
        expected_sz = self.device_books_cache[row]["size"] if row < len(self.device_books_cache) else 0
        self.tabs.setCurrentIndex(0)
        self._pull_and_load_device_book(fname, expected_size=expected_sz)

    def _delete_selected_device_baked(self):
        sel = self.tbl_dev.selectedItems()
        if not sel:
            return
        row = sel[0].row()
        fname = self.tbl_dev.item(row, 0).text()
        bid = self.tbl_dev.item(row, 2).text()
        ans = QMessageBox.question(
            self, "Delete Baked Audio?",
            f"Delete all baked audiobook files for:\n{fname}\n({RS97_AUDIOBOOKS_DIR}/{bid})?\n\n"
            "(The e-book itself and your bookmarks will NOT be touched.)"
        )
        if ans != QMessageBox.Yes:
            return
        try:
            # Validate book_id is strictly 16 hex chars before fast Telnet rm -rf!
            if len(bid) == 16 and all(c in "0123456789abcdef" for c in bid):
                telnet_exec(f"rm -rf '{RS97_AUDIOBOOKS_DIR}/{bid}' && sync", timeout=20.0)
                self._refresh_device_library()
                QMessageBox.information(self, "Deleted", f"Deleted baked audiobook folder for {fname}.")
                return
            ftp = ftp_connect(timeout=15.0)
            rdir = f"{RS97_AUDIOBOOKS_DIR}/{bid}"
            files = ftp_list_names(ftp, rdir)
            ftp.cwd(rdir)
            removed = 0
            for n, is_dir, _ in files:
                if not is_dir:
                    ftp.delete(n)
                    removed += 1
            ftp.cwd(RS97_AUDIOBOOKS_DIR)
            try:
                ftp.rmd(bid)
            except Exception:
                pass
            ftp.quit()
            self._refresh_device_library()
            QMessageBox.information(self, "Deleted", f"Removed {removed} baked audio file(s).")
        except Exception as e:
            QMessageBox.critical(self, "Delete Error", str(e))

    def _read_rs97_suspend(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect/wake your RS-97 Plus via USB first.")
            return
        try:
            ftp = ftp_connect(timeout=8.0)
            buf = io.BytesIO()
            ftp.retrbinary(f"RETR {RS97_GMENU_CONF}", buf.write)
            ftp.quit()
            val = None
            for line in buf.getvalue().decode("utf-8", errors="replace").splitlines():
                if line.strip().startswith("backlightTimeout="):
                    val = int(line.split("=", 1)[1].strip())
                    break
            if val is None:
                self.lbl_suspend_cur.setText("Current: default (30s)")
            else:
                self.lbl_suspend_cur.setText(f"Current: {'Off (0s)' if val == 0 else f'{val}s'}")
                for i in range(self.cmb_suspend.count()):
                    if self.cmb_suspend.itemData(i) == val:
                        self.cmb_suspend.setCurrentIndex(i)
                        break
        except Exception as e:
            QMessageBox.critical(self, "Read Failed", f"Could not read {RS97_GMENU_CONF}:\n{e}")

    def _apply_rs97_suspend(self):
        if not rs97_is_reachable():
            QMessageBox.warning(self, "Not Connected", "Connect/wake your RS-97 Plus via USB first.")
            return
        new_val = int(self.cmb_suspend.currentData())
        try:
            ftp = ftp_connect(timeout=10.0)
            buf = io.BytesIO()
            ftp.retrbinary(f"RETR {RS97_GMENU_CONF}", buf.write)
            lines = buf.getvalue().decode("utf-8", errors="replace").splitlines()
            updated = False
            for i, ln in enumerate(lines):
                if ln.strip().startswith("backlightTimeout="):
                    lines[i] = f"backlightTimeout={new_val}"
                    updated = True
                    break
            if not updated:
                lines.append(f"backlightTimeout={new_val}")
            out_bytes = ("\n".join(lines) + "\n").encode("utf-8")
            ftp.storbinary(f"STOR {RS97_GMENU_CONF}", io.BytesIO(out_bytes))
            ftp.quit()
            self.lbl_suspend_cur.setText(f"Current: {'Off (0s)' if new_val == 0 else f'{new_val}s'}")
            QMessageBox.information(
                self, "Suspend Timeout Updated",
                f"Set backlightTimeout={new_val} in {RS97_GMENU_CONF}.\n"
                "(Takes effect on next GMenuNX restart / reboot.)"
            )
        except Exception as e:
            QMessageBox.critical(self, "Update Failed", str(e))


def main():
    ensure_workspace()
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    win = EReaderStudioWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
