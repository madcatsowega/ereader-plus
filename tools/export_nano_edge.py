#!/usr/bin/env python3
"""
Zero-dependency pure-Python exporter for drmhse/nano-edge-tts-standalone (v2.4)
into compact RS-97 Plus / E-Reader+ binary assets:

  1. assets/tts/nano_edge.ne8    (~3.5 MB)  - Per-row INT8 linear/embedding weights + FP32 biases/norms/dw
  2. assets/tts/nano_voices.bin  (~1.0 MB)  - 8 curated Kokoro US & UK voices (all 510 rows, per-row INT8)
  3. assets/tts/nano_lex_us.bin  (~3.2 MB)  - Block-indexed US English Kokoro IPA lexicon + POS homographs
  4. assets/tts/nano_lex_gb.bin  (~3.5 MB)  - Block-indexed UK English Kokoro IPA lexicon + POS homographs
"""

import gzip
import json
import math
import os
import struct
import sys

SRC_DIR = "/home/sean/ereader-plus/tts_assets/nano_edge"
OUT_DIR = "/home/sean/ereader-plus/assets/tts"

CURATED_VOICES = [
    ("af_heart",    "Kokoro Heart (US F)",    ord("a")),
    ("af_bella",    "Kokoro Bella (US F)",    ord("a")),
    ("am_michael",  "Kokoro Michael (US M)",  ord("a")),
    ("am_fenrir",   "Kokoro Fenrir (US M)",   ord("a")),
    ("bf_emma",     "Kokoro Emma (UK F)",     ord("b")),
    ("bf_isabella", "Kokoro Isabella (UK F)", ord("b")),
    ("bm_george",   "Kokoro George (UK M)",   ord("b")),
    ("bm_lewis",    "Kokoro Lewis (UK M)",    ord("b")),
]

POS_KEY_MAP = {
    "DEFAULT": 0,
    "NOUN": 1,
    "VERB": 2,
    "ADJ": 3,
    "ADV": 4,
    "VBD": 5,
    "VBN": 6,
    "VBP": 7,
    "DT": 8,
}


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        tensors = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            f.seek(base + off0)
            raw = f.read(off1 - off0)
            assert info["dtype"] == "F32", f"Unsupported dtype {info['dtype']} for {name}"
            cnt = (off1 - off0) // 4
            vals = struct.unpack("<" + str(cnt) + "f", raw)
            tensors[name] = (info["shape"], vals)
    return tensors


def quantize_rows_i8(vals, rows, cols):
    scales = []
    qbytes = bytearray(rows * cols)
    sq_err = 0.0
    sq_sig = 0.0
    for r in range(rows):
        base = r * cols
        row = vals[base:base + cols]
        m = 0.0
        for v in row:
            av = -v if v < 0.0 else v
            if av > m:
                m = av
        sc = (m / 127.0) if m > 1e-12 else 1.0
        inv = 1.0 / sc
        scales.append(sc)
        for c, v in enumerate(row):
            q = int(round(v * inv))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            qbytes[base + c] = q & 0xFF
            e = v - q * sc
            sq_err += e * e
            sq_sig += v * v
    snr = 10.0 * math.log10(sq_sig / max(sq_err, 1e-20))
    return scales, bytes(qbytes), snr


def export_model():
    print("[1/3] Exporting nano-tts.safetensors -> nano_edge.ne8 ...")
    tensors = read_safetensors(os.path.join(SRC_DIR, "nano-tts.safetensors"))
    names = sorted(tensors.keys())

    # Decide dtype per tensor:
    # Use Q8_ROW for 2D [R, C] or 3D [R, C, 1] weights with R >= 16 and C >= 16,
    # except tiny text.attn.step.weight [16, 256] (keep F32 for exact step embeddings).
    entries = []
    payloads = []
    min_snr = 999.0
    q8_params = 0
    f32_params = 0

    for name in names:
        shape, vals = tensors[name]
        use_q8 = False
        rows = cols = 0
        if name != "text.attn.step.weight":
            if len(shape) == 2 and shape[0] >= 16 and shape[1] >= 16:
                use_q8 = True
                rows, cols = shape[0], shape[1]
            elif len(shape) == 3 and shape[2] == 1 and shape[0] >= 16 and shape[1] >= 16:
                use_q8 = True
                rows, cols = shape[0], shape[1]

        if use_q8:
            scales, qbytes, snr = quantize_rows_i8(vals, rows, cols)
            if snr < min_snr:
                min_snr = snr
            blob = struct.pack("<" + str(rows) + "f", *scales) + qbytes
            dtype = 1  # Q8_ROW
            q8_params += rows * cols
        else:
            blob = struct.pack("<" + str(len(vals)) + "f", *vals)
            dtype = 0  # F32
            f32_params += len(vals)

        entries.append((name, dtype, shape, len(blob)))
        payloads.append(blob)

    # Header: 16 bytes + 96 bytes * N, padded to 16-byte boundary
    hdr_size = 16 + 96 * len(entries)
    off = (hdr_size + 15) & ~15
    offsets = []
    for _, _, _, sz in entries:
        offsets.append(off)
        off = (off + sz + 15) & ~15

    out_path = os.path.join(OUT_DIR, "nano_edge.ne8")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"NE08", 1, len(entries), 0))
        for (name, dtype, shape, sz), doff in zip(entries, offsets):
            nb = name.encode("ascii")
            assert len(nb) < 64
            nb_pad = nb + b"\x00" * (64 - len(nb))
            s4 = list(shape) + [0] * (4 - len(shape))
            f.write(struct.pack("<64sIIIIIIII",
                                nb_pad, dtype, len(shape), s4[0], s4[1], s4[2], s4[3], doff, sz))
        cur = f.tell()
        for blob, doff in zip(payloads, offsets):
            if doff > cur:
                f.write(b"\x00" * (doff - cur))
                cur = doff
            f.write(blob)
            cur += len(blob)

    fsize = os.path.getsize(out_path)
    print(f"  Wrote {out_path}: {fsize/1024/1024:.2f} MB ({len(entries)} tensors, "
          f"q8={q8_params:,}, f32={f32_params:,}, min Q8 SNR={min_snr:.1f} dB)")


def export_voices():
    print("[2/3] Exporting voices.safetensors -> nano_voices.bin ...")
    tensors = read_safetensors(os.path.join(SRC_DIR, "voices.safetensors"))

    hdr_size = 20 + 64 * len(CURATED_VOICES)
    off = (hdr_size + 15) & ~15
    blobs = []
    offsets = []
    for vid, disp, acc in CURATED_VOICES:
        shape, vals = tensors[vid]
        assert shape == [510, 256], f"Unexpected voice shape {shape} for {vid}"
        scales, qbytes, snr = quantize_rows_i8(vals, 510, 256)
        blob = struct.pack("<510f", *scales) + qbytes
        blobs.append(blob)
        offsets.append(off)
        off = (off + len(blob) + 15) & ~15
        print(f"  Voice {vid:12s} ({disp:22s}) SNR={snr:.1f} dB")

    out_path = os.path.join(OUT_DIR, "nano_voices.bin")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"NV01", 1, len(CURATED_VOICES), 510, 256))
        for (vid, disp, acc), doff in zip(CURATED_VOICES, offsets):
            vb = vid.encode("ascii")[:15]
            vb += b"\x00" * (16 - len(vb))
            db = disp.encode("ascii")[:31]
            db += b"\x00" * (32 - len(db))
            f.write(struct.pack("<16s32sBBBBIII", vb, db, acc, 0, 0, 0, doff, 0, 0))
        cur = f.tell()
        for blob, doff in zip(blobs, offsets):
            if doff > cur:
                f.write(b"\x00" * (doff - cur))
                cur = doff
            f.write(blob)
            cur += len(blob)

    fsize = os.path.getsize(out_path)
    print(f"  Wrote {out_path}: {fsize/1024/1024:.2f} MB ({len(CURATED_VOICES)} voices)")


def encode_phones(ps, vocab):
    out = bytearray()
    for ch in ps:
        tid = vocab.get(ch)
        if tid is not None:
            out.append(tid)
    return bytes(out)


def export_lexicon(tsv_gz_name, out_bin_name, vocab):
    in_path = os.path.join(SRC_DIR, tsv_gz_name)
    out_path = os.path.join(OUT_DIR, out_bin_name)

    gold = {}
    silver = {}
    with gzip.open(in_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            kind, word, val = parts
            if kind == "g":
                gold[word] = val
            else:
                silver[word] = val

    merged = dict(silver)
    merged.update(gold)

    # Build main entries (bytes word -> bytes phone_ids) and POS homograph overrides
    main_dict = {}
    pos_dict = {}

    for word, val in merged.items():
        wb = word.encode("utf-8")
        if not (1 <= len(wb) <= 63):
            continue
        if val.startswith("{"):
            d = json.loads(val)
            def_ps = d.get("DEFAULT")
            if def_ps:
                pb = encode_phones(def_ps, vocab)
                if 1 <= len(pb) <= 63:
                    main_dict[wb] = pb
            overrides = []
            for k, v in d.items():
                if k == "DEFAULT" or k not in POS_KEY_MAP:
                    continue
                if v is None:
                    continue
                pb = encode_phones(v, vocab)
                if 1 <= len(pb) <= 63:
                    overrides.append((POS_KEY_MAP[k], pb))
            if overrides:
                pos_dict[wb] = sorted(overrides)
        else:
            pb = encode_phones(val, vocab)
            if 1 <= len(pb) <= 63:
                main_dict[wb] = pb

    # Deduplicate uppercase entries whose pronunciation is identical to lowercase
    filtered = {}
    for wb, pb in main_dict.items():
        wlo = wb.decode("utf-8").lower().encode("utf-8")
        if wb != wlo and main_dict.get(wlo) == pb:
            continue
        filtered[wb] = pb

    items = sorted(filtered.items(), key=lambda kv: kv[0])
    BLOCK_SIZE = 16
    n_words = len(items)
    n_blocks = (n_words + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Build packed word blocks
    block_offsets = []
    word_blob = bytearray()
    for i, (wb, pb) in enumerate(items):
        if i % BLOCK_SIZE == 0:
            block_offsets.append(len(word_blob))
        word_blob.append(len(wb))
        word_blob.append(len(pb))
        word_blob.extend(wb)
        word_blob.extend(pb)

    # Build POS table: sorted by word bytes
    # Format: uint8 wlen, uint8 n_ov, char word[wlen], then n_ov * {uint8 pos_id, uint8 plen, uint8 phones[plen]}
    pos_items = sorted(pos_dict.items(), key=lambda kv: kv[0])
    pos_blob = bytearray()
    for wb, ovs in pos_items:
        pos_blob.append(len(wb))
        pos_blob.append(len(ovs))
        pos_blob.extend(wb)
        for pos_id, pb in ovs:
            pos_blob.append(pos_id)
            pos_blob.append(len(pb))
            pos_blob.extend(pb)

    # Header: 36 bytes
    # magic(4), ver(4), n_words(4), block_size(4), n_blocks(4),
    # index_off(4), data_off(4), pos_count(4), pos_off(4)
    index_off = 36
    data_off = index_off + n_blocks * 4
    pos_off = data_off + len(word_blob)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIIIIIII",
                            b"NL01", 1, n_words, BLOCK_SIZE, n_blocks,
                            index_off, data_off, len(pos_items), pos_off))
        f.write(struct.pack("<" + str(n_blocks) + "I", *block_offsets))
        f.write(word_blob)
        f.write(pos_blob)

    fsize = os.path.getsize(out_path)
    print(f"  Wrote {out_path}: {fsize/1024/1024:.2f} MB ({n_words:,} words, {n_blocks:,} blocks, {len(pos_items)} POS homographs)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(SRC_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    vocab = cfg["vocab"]

    export_model()
    export_voices()
    print("[3/3] Exporting US & UK Kokoro lexicons ...")
    export_lexicon("lexicon-us.tsv.gz", "nano_lex_us.bin", vocab)
    export_lexicon("lexicon-gb.tsv.gz", "nano_lex_gb.bin", vocab)
    print("Done!")


if __name__ == "__main__":
    main()
