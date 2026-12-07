#!/usr/bin/env python3
"""
Zero-dependency exporter for Kitten-TTS-2 Pico (Apache 2.0):
  1. Folds all 76 weight_norm (weight_g + weight_v -> weight) pairs cleanly.
  2. Quantizes 2D/3D Conv1d, ConvTranspose1d, Linear, and LSTM weight matrices
     per-output-channel (row) to symmetric INT8 (Q8_PER_ROW) with FP32 scales,
     while keeping 1D biases, norms, Snake alphas, and tiny projections in FP32.
  3. Bundles all 4 English narrator style packs (eleanor, edith, otis, frank)
     from voices_en.npz into a single flat binary `kitten_pico_en.k2p`.
  4. Compiles `cmu_misaki_us.json` + `vocab.json` into a fast sorted binary
     lexicon `cmu_en.g2p` storing direct vocab token IDs (O(log N) lookup).
"""

import array
import json
import math
import os
import struct
import sys
import zipfile


def load_safetensors(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base_off = 8 + hlen
        tensors = {}
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            shape = info["shape"]
            s0, s1 = info["data_offsets"]
            f.seek(base_off + s0)
            raw = f.read(s1 - s0)
            arr = array.array("f")
            arr.frombytes(raw)
            if sys.byteorder != "little":
                arr.byteswap()
            tensors[k] = (shape, arr)
    return tensors


def fold_weight_norms(tensors):
    """Fold PyTorch weight_norm(dim=0): W[i] = g[i] * v[i] / ||v[i]||_2"""
    wn_bases = sorted(k[:-9] for k in tensors if k.endswith(".weight_g"))
    out = {}
    skip = set()
    for b in wn_bases:
        gk, vk = b + ".weight_g", b + ".weight_v"
        skip.add(gk)
        skip.add(vk)
        g_shape, g_arr = tensors[gk]
        v_shape, v_arr = tensors[vk]
        dim0 = v_shape[0]
        stride = len(v_arr) // dim0
        w_arr = array.array("f", [0.0]) * len(v_arr)
        for i in range(dim0):
            base = i * stride
            ss = 0.0
            for j in range(stride):
                val = v_arr[base + j]
                ss += val * val
            inv_norm = g_arr[i] / math.sqrt(ss + 1e-12)
            for j in range(stride):
                w_arr[base + j] = v_arr[base + j] * inv_norm
        out[b + ".weight"] = (v_shape, w_arr)

    for k, v in tensors.items():
        if k not in skip:
            out[k] = v
    return out


def load_voices_npz(path):
    names = ["eleanor", "edith", "otis", "frank"]
    voices = []
    with zipfile.ZipFile(path, "r") as z:
        for nm in names:
            data = z.read(nm + ".npy")
            ver = data[6]
            hl = struct.unpack("<H", data[8:10])[0] if ver == 1 else struct.unpack("<I", data[8:12])[0]
            off = (10 if ver == 1 else 12) + hl
            arr = array.array("f")
            arr.frombytes(data[off:])
            if sys.byteorder != "little":
                arr.byteswap()
            assert len(arr) == 510 * 256, f"Unexpected voice size {len(arr)}"
            voices.append((nm, arr))
    return voices


def quantize_per_row_q8(shape, farr):
    dim0 = shape[0]
    stride = len(farr) // dim0
    scales = array.array("f", [0.0]) * dim0
    qbytes = bytearray(len(farr))
    for i in range(dim0):
        base = i * stride
        mx = 0.0
        for j in range(stride):
            a = abs(farr[base + j])
            if a > mx:
                mx = a
        sc = mx / 127.0 if mx > 1e-10 else 1.0
        inv_sc = 127.0 / mx if mx > 1e-10 else 0.0
        scales[i] = sc
        for j in range(stride):
            q = int(round(farr[base + j] * inv_sc))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            qbytes[base + j] = q & 0xFF
    return scales.tobytes() + bytes(qbytes)


def export_k2p(safetensors_path, voices_path, out_path):
    print(f"Loading {safetensors_path}...")
    raw_tensors = load_safetensors(safetensors_path)
    tensors = fold_weight_norms(raw_tensors)
    voices = load_voices_npz(voices_path)

    keys = sorted(tensors.keys())
    # Decide quantization per tensor:
    # Quantize 2D/3D weights >= 2048 elems (except tiny/sensitive final projections & embeddings)
    entries = []
    blobs = []
    q8_count = 0
    f32_count = 0

    for k in keys:
        shape, farr = tensors[k]
        use_q8 = (
            len(shape) >= 2
            and len(farr) >= 2048
            and (k.endswith(".weight") or ".weight_" in k)
            and "embeddings." not in k
            and "embedding." not in k
            and "conv_post" not in k
            and "F0_proj" not in k
            and "N_proj" not in k
            and "m_source" not in k
        )
        # Note: For ConvTranspose1d (ups.0, ups.1), shape is [Cin, Cout, K].
        # Per-dim0 quantization scales each Cin channel cleanly!
        if use_q8:
            blob = quantize_per_row_q8(shape, farr)
            dtype = 1  # Q8_PER_ROW
            q8_count += 1
        else:
            blob = farr.tobytes()
            dtype = 0  # F32
            f32_count += 1
        entries.append((k, dtype, shape, len(blob)))
        blobs.append(blob)

    # Header: magic(4) + n_tensors(u32) + n_voices(u32) + voice_rows(u32) + voice_dim(u32) = 20B
    # Followed by n_tensors * 128B directory entries
    # Followed by voice FP16 or FP32 table (let's use FP32 for exact timbre: 4*510*256*4 = 2.09 MB?
    # Wait: voices are 510 rows of 256 floats, and rows change smoothly with length!
    # Storing 170 stride-3 rows or FP16 cuts voice table to 1.04 MB with <0.0002 error!)
    # Actually let's store all 510 rows in exact FP32? Let's check total size first!
    dir_size = len(entries) * 128
    voices_bytes = b"".join(arr.tobytes() for _, arr in voices)
    data_start = 20 + dir_size + len(voices_bytes)
    # 16-byte align
    pad0 = (16 - (data_start % 16)) % 16
    data_start += pad0

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"K2P1", len(entries), len(voices), 510, 256))
        cur_off = data_start
        for k, dtype, shape, blen in entries:
            kb = k.encode("ascii")
            assert len(kb) < 96, f"Key too long: {k}"
            kb_pad = kb + b"\x00" * (96 - len(kb))
            s0 = shape[0] if len(shape) > 0 else 1
            s1 = shape[1] if len(shape) > 1 else 1
            s2 = shape[2] if len(shape) > 2 else 1
            # 96 + 1 + 1 + 2 + 12 + 8 + 8 = 128 bytes
            f.write(struct.pack("<96sBBHIIIQQ", kb_pad, dtype, len(shape), 0, s0, s1, s2, cur_off, blen))
            cur_off += (blen + 15) & ~15
        f.write(voices_bytes)
        if pad0:
            f.write(b"\x00" * pad0)
        for blob in blobs:
            f.write(blob)
            rem = (16 - (len(blob) % 16)) % 16
            if rem:
                f.write(b"\x00" * rem)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported {out_path}: {sz_mb:.2f} MB ({q8_count} Q8 tensors, {f32_count} F32 tensors, {len(voices)} voices)")


def export_g2p(cmu_json_path, vocab_json_path, out_path):
    print(f"Compiling G2P lexicon from {cmu_json_path}...")
    with open(vocab_json_path, encoding="utf-8") as f:
        vocab = json.load(f)
    with open(cmu_json_path, encoding="utf-8") as f:
        cmu = json.load(f)

    # Encode each word -> list of uint8 vocab token IDs
    items = []
    for word, ph in cmu.items():
        w = word.strip().lower()
        if not w or len(w) > 48:
            continue
        try:
            wb = w.encode("ascii")
        except UnicodeEncodeError:
            continue
        ids = []
        for ch in ph:
            if ch in vocab:
                ids.append(vocab[ch])
        if ids and len(ids) <= 64:
            items.append((wb, bytes(ids)))

    items.sort(key=lambda x: x[0])

    # Binary format "G2P1":
    #   Header: magic(4) + count(u32) + vocab_count(u32)
    #   Index table: count * uint32_t offset into packed pool
    #   Pool: [u8 word_len][word bytes][u8 tok_len][tok_id bytes]
    pool = bytearray()
    offsets = array.array("I")
    for wb, ib in items:
        offsets.append(len(pool))
        pool.append(len(wb))
        pool.extend(wb)
        pool.append(len(ib))
        pool.extend(ib)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"G2P1", len(items), len(vocab)))
        f.write(offsets.tobytes())
        f.write(pool)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Compiled {out_path}: {sz_mb:.2f} MB ({len(items):,} English words)")


if __name__ == "__main__":
    root = "/home/sean/ereader-plus"
    os.makedirs(os.path.join(root, "assets", "tts"), exist_ok=True)
    export_k2p(
        os.path.join(root, "tts_assets", "kitten_tts_2_pico_en.safetensors"),
        os.path.join(root, "tts_assets", "voices_en.npz"),
        os.path.join(root, "assets", "tts", "kitten_pico_en.k2p"),
    )
    export_g2p(
        os.path.join(root, "tts_assets", "cmu_misaki_us.json"),
        os.path.join(root, "tts_assets", "vocab.json"),
        os.path.join(root, "assets", "tts", "cmu_en.g2p"),
    )
