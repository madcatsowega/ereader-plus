#!/usr/bin/env python3
"""
Zero-dependency exporter for n4ze3m/tiny-voca (4.5M, vocoder-free FastSpeech2 + DSP Source-Filter):
  1. assets/tts/tinyvoca_en.tv8 : 184 model/* tensors (per-row INT8 Linear + FP32 small tensors)
  2. assets/tts/voca_lex.bin    : Compact sorted 124,926-word dizione IPA+stress binary lexicon (1 byte/phone)
"""
import json
import math
import os
import struct
from array import array

ROOT = "/home/sean/ereader-plus"
GGUF_PATH = os.path.join(ROOT, "tts_assets/tinyvoca/tiny-voca-q8_0.gguf")
CFG_PATH  = os.path.join(ROOT, "tts_assets/tinyvoca/config.json")
LEX_PATH  = os.path.join(ROOT, "tts_assets/tinyvoca/lexicon.tsv")
OUT_MODEL = os.path.join(ROOT, "assets/tts/tinyvoca_en.tv8")
OUT_LEX   = os.path.join(ROOT, "assets/tts/voca_lex.bin")

def fp16_to_f32(h):
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        if m == 0:
            return -0.0 if s else 0.0
        val = math.ldexp(m / 1024.0, -14)
    elif e == 31:
        val = float("inf") if m == 0 else float("nan")
    else:
        val = math.ldexp(1.0 + m / 1024.0, e - 15)
    return -val if s else val

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def skip_val(f, vt):
    sz = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    if vt in sz:
        val = f.read(sz[vt])
        return val
    if vt == 8:
        return read_str(f)
    if vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in sz:
            f.seek(cnt * sz[et], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                skip_val(f, et)
        return None
    raise ValueError(f"Unsupported GGUF value type {vt}")

def dequantize_q8_0(raw_bytes, n_elems):
    """GGUF Q8_0: blocks of 32 elements = 2-byte fp16 scale + 32 signed int8."""
    assert n_elems % 32 == 0
    n_blocks = n_elems // 32
    out = array("f", [0.0] * n_elems)
    for b in range(n_blocks):
        off = b * 34
        d = fp16_to_f32(struct.unpack_from("<H", raw_bytes, off)[0])
        qs = struct.unpack_from("<32b", raw_bytes, off + 2)
        base = b * 32
        for i in range(32):
            out[base + i] = qs[i] * d
    return out

def quantize_per_row_i8(vals, rows, cols):
    scales = array("f", [0.0] * rows)
    q = array("b", [0] * (rows * cols))
    for r in range(rows):
        base = r * cols
        mx = 0.0
        for c in range(cols):
            av = abs(vals[base + c])
            if av > mx:
                mx = av
        if mx < 1e-12:
            scales[r] = 0.0
            continue
        scales[r] = mx / 127.0
        inv = 127.0 / mx
        for c in range(cols):
            v = int(round(vals[base + c] * inv))
            if v > 127: v = 127
            elif v < -127: v = -127
            q[base + c] = v
    return scales, q

def export_model():
    print(f"Loading GGUF: {GGUF_PATH}")
    with open(GGUF_PATH, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3
        alignment = 32
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = skip_val(f, vt)
            if k == "general.alignment" and isinstance(v, bytes) and len(v) == 4:
                alignment = struct.unpack("<I", v)[0]

        infos = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, off))

        data_start = (f.tell() + alignment - 1) // alignment * alignment

        entries = []  # (name, dtype, dims_logical, scales_bytes, data_bytes)
        # dtype: 0 = f32, 1 = per-row int8 [rows, cols]
        for name, dims, ttype, off in infos:
            if not name.startswith("model/"):
                continue
            short_name = name[6:]
            n_elems = 1
            for d in dims:
                n_elems *= d
            f.seek(data_start + off)
            if ttype == 0:  # F32
                raw = f.read(n_elems * 4)
                # Reverse ggml dims to logical C row-major [outer .. inner]
                logical_dims = list(reversed(dims))
                # Special case: duration.conv1/conv2 [C_out, C_in, K] -> reorder to [C_out, K, C_in]
                if short_name in ("duration.conv1.weight", "duration.conv2.weight"):
                    co, ci, k = logical_dims
                    vals = array("f")
                    vals.frombytes(raw)
                    reord = array("f", [0.0] * (co * k * ci))
                    for o in range(co):
                        for t in range(k):
                            dst_b = (o * k + t) * ci
                            for i in range(ci):
                                reord[dst_b + i] = vals[(o * ci + i) * k + t]
                    entries.append((short_name, 0, [co, k, ci], b"", reord.tobytes()))
                else:
                    entries.append((short_name, 0, logical_dims, b"", raw))
            elif ttype == 8:  # Q8_0 (all 44 Transformer Linear layers!)
                raw = f.read((n_elems // 32) * 34)
                vals = dequantize_q8_0(raw, n_elems)
                # ggml dims = [C_in, C_out] -> logical row-major = [C_out, C_in]
                cols, rows = dims[0], dims[1]
                scales, q = quantize_per_row_i8(vals, rows, cols)
                entries.append((short_name, 1, [rows, cols], scales.tobytes(), q.tobytes()))
            else:
                raise ValueError(f"Unexpected tensor type {ttype} for {name}")

    # Write TV08 binary (same clean 96-byte directory format as TT16!)
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    header_size = 16
    dir_entry_size = 96
    blob_start = header_size + len(entries) * dir_entry_size
    dir_bytes = bytearray()
    payload = bytearray()

    for name, dtype, dims, sc_b, dt_b in entries:
        nb = name.encode("ascii")
        assert len(nb) < 64, f"Name too long: {name}"
        nb_pad = nb + b"\x00" * (64 - len(nb))
        d4 = list(dims) + [0] * (4 - len(dims))
        while len(payload) % 4 != 0: payload.append(0)
        sc_off = (blob_start + len(payload)) if sc_b else 0
        payload.extend(sc_b)
        while len(payload) % 4 != 0: payload.append(0)
        dt_off = blob_start + len(payload)
        payload.extend(dt_b)
        dir_bytes.extend(struct.pack("<64sIIIIIIII", nb_pad, dtype, len(dims),
                                     d4[0], d4[1], d4[2], d4[3], sc_off, dt_off))

    with open(OUT_MODEL, "wb") as out_f:
        out_f.write(struct.pack("<4sIII", b"TV08", 1, len(entries), 0))
        out_f.write(dir_bytes)
        out_f.write(payload)

    sz = os.path.getsize(OUT_MODEL)
    print(f"Wrote {OUT_MODEL}: {len(entries)} tensors, {sz:,} bytes ({sz/1024/1024:.2f} MB)")

def export_lexicon():
    cfg = json.load(open(CFG_PATH, "r", encoding="utf-8"))
    vocab = cfg["vocab"]  # symbol -> id (0..75)
    assert len(vocab) == 76

    words = []
    skipped = 0
    with open(LEX_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or "\t" not in line:
                continue
            w, ph_str = line.split("\t", 1)
            wl = w.strip().lower()
            if not wl or len(wl) > 48:
                continue
            try:
                wb = wl.encode("ascii")
            except UnicodeEncodeError:
                skipped += 1
                continue
            codes = bytearray()
            ok = True
            for unit in ph_str.split():
                stress = 0
                if "ˈ" in unit:
                    stress = 1
                    unit = unit.replace("ˈ", "")
                elif "ˌ" in unit:
                    stress = 2
                    unit = unit.replace("ˌ", "")
                sid = vocab.get(unit)
                if sid is None:
                    ok = False
                    break
                codes.append(sid + 76 * stress)
            if ok and codes:
                words.append((wb, bytes(codes)))

    words.sort(key=lambda x: x[0])
    # Deduplicate keeping first entry
    dedup = []
    prev_w = None
    for wb, pb in words:
        if wb != prev_w:
            dedup.append((wb, pb))
            prev_w = wb

    blob = bytearray()
    offsets = array("I")
    for wb, pb in dedup:
        offsets.append(len(blob))
        blob.append(len(wb))
        blob.extend(wb)
        blob.append(len(pb))
        blob.extend(pb)

    os.makedirs(os.path.dirname(OUT_LEX), exist_ok=True)
    with open(OUT_LEX, "wb") as f:
        f.write(struct.pack("<4sIII", b"VLX1", 1, len(dedup), 0))
        f.write(offsets.tobytes())
        f.write(blob)

    sz = os.path.getsize(OUT_LEX)
    print(f"Wrote {OUT_LEX}: {len(dedup):,} words (skipped {skipped}), {sz:,} bytes ({sz/1024/1024:.2f} MB)")

if __name__ == "__main__":
    export_model()
    export_lexicon()
