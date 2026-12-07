#!/usr/bin/env python3
"""
Zero-dependency exporter for TinyTTS (1.22M) -> RS-97 Plus native binary assets:
  1. assets/tts/tinytts_en.t16 : Folded INT16 per-channel weights (D16MAC ready) + FP32 norms/biases
  2. assets/tts/tiny_cmu.g2p   : Compact sorted binary CMU dictionary (1 byte/phoneme)
"""
import json
import math
import os
import struct
import sys
from array import array

ROOT = "/home/sean/ereader-plus"
ONNX_PATH = os.path.join(ROOT, "tts_assets/tinytts/tinytts.onnx")
CMU_PATH = os.path.join(ROOT, "tts_assets/tinytts/cmudict.json")
OUT_MODEL = os.path.join(ROOT, "assets/tts/tinytts_en.t16")
OUT_G2P = os.path.join(ROOT, "assets/tts/tiny_cmu.g2p")

# Exact 219-symbol table from tiny_tts/text/symbols.py / npm_index.js
SYMBOLS = [
    "_", "\"", "(", ")", "*", "/", ":", "AA", "E", "EE", "En", "N", "OO", "Q", "V",
    "[", "\\", "]", "^", "a", "a:", "aa", "ae", "ah", "ai", "an", "ang", "ao", "aw",
    "ay", "b", "by", "c", "ch", "d", "dh", "dy", "e", "e:", "eh", "ei", "en", "eng",
    "er", "ey", "f", "g", "gy", "h", "hh", "hy", "i", "i0", "i:", "ia", "ian", "iang",
    "iao", "ie", "ih", "in", "ing", "iong", "ir", "iu", "iy", "j", "jh", "k", "ky",
    "l", "m", "my", "n", "ng", "ny", "o", "o:", "ong", "ou", "ow", "oy", "p", "py",
    "q", "r", "ry", "s", "sh", "t", "th", "ts", "ty", "u", "u:", "ua", "uai", "uan",
    "uang", "uh", "ui", "un", "uo", "uw", "v", "van", "ve", "vn", "w", "x", "y", "z",
    "zh", "zy", "~", "\u00e6", "\u00e7", "\u00f0", "\u00f8", "\u014b", "\u0153",
    "\u0250", "\u0251", "\u0252", "\u0254", "\u0255", "\u0259", "\u025b", "\u025c",
    "\u0261", "\u0263", "\u0265", "\u0266", "\u026a", "\u026b", "\u026c", "\u026d",
    "\u026f", "\u0272", "\u0275", "\u0278", "\u0279", "\u027e", "\u0281", "\u0283",
    "\u028a", "\u028c", "\u028e", "\u028f", "\u0291", "\u0292", "\u029d", "\u02b2",
    "\u02c8", "\u02cc", "\u02d0", "\u0303", "\u0329", "\u03b2", "\u03b8", "\u1100",
    "\u1101", "\u1102", "\u1103", "\u1104", "\u1105", "\u1106", "\u1107", "\u1108",
    "\u1109", "\u110a", "\u110b", "\u110c", "\u110d", "\u110e", "\u110f", "\u1110",
    "\u1111", "\u1112", "\u1161", "\u1162", "\u1163", "\u1164", "\u1165", "\u1166",
    "\u1167", "\u1168", "\u1169", "\u116a", "\u116b", "\u116c", "\u116d", "\u116e",
    "\u116f", "\u1170", "\u1171", "\u1172", "\u1173", "\u1174", "\u1175", "\u11a8",
    "\u11ab", "\u11ae", "\u11af", "\u11b7", "\u11b8", "\u11bc", "\u3138",
    "!", "?", "\u2026", ",", ".", "'", "-", "\u00bf", "\u00a1", "SP", "UNK"
]
SYM = {s: i for i, s in enumerate(SYMBOLS)}
TONE_OFFSET = 7

# ---------------------------------------------------------------------------
# Minimal Protobuf Parser for ONNX
# ---------------------------------------------------------------------------
def read_varint(buf, pos):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7

def parse_fields(buf):
    pos = 0
    n = len(buf)
    out = []
    while pos < n:
        tag, pos = read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = read_varint(buf, pos)
            out.append((fn, wt, v))
        elif wt == 1:
            out.append((fn, wt, buf[pos:pos+8]))
            pos += 8
        elif wt == 2:
            ln, pos = read_varint(buf, pos)
            out.append((fn, wt, buf[pos:pos+ln]))
            pos += ln
        elif wt == 5:
            out.append((fn, wt, buf[pos:pos+4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wt}")
    return out

def load_onnx_initializers_and_matmuls(path):
    data = open(path, "rb").read()
    graph_buf = None
    for fn, wt, v in parse_fields(data):
        if fn == 7 and wt == 2:
            graph_buf = v
            break
    assert graph_buf is not None

    tensors = {}
    matmul_map = {}

    for fn, wt, v in parse_fields(graph_buf):
        if fn == 1:
            nf = parse_fields(v)
            ins, op, name = [], "", ""
            for f2, w2, v2 in nf:
                if f2 == 1:
                    ins.append(v2.decode())
                elif f2 == 3:
                    name = v2.decode()
                elif f2 == 4:
                    op = v2.decode()
            if op == "MatMul" and "spk_emb_linear" in name and len(ins) >= 2:
                matmul_map[name] = ins[1]
        elif fn == 5:
            tf = parse_fields(v)
            dims = []
            dtype = 0
            tname = ""
            raw = None
            floats = []
            for f2, w2, v2 in tf:
                if f2 == 1:
                    dims.append(v2)
                elif f2 == 2:
                    dtype = v2
                elif f2 == 4:
                    if w2 == 2:
                        cnt = len(v2) // 4
                        floats.extend(struct.unpack(f"<{cnt}f", v2))
                    else:
                        floats.append(struct.unpack("<f", v2)[0])
                elif f2 == 8:
                    tname = v2.decode()
                elif f2 == 9:
                    raw = v2
            if dtype == 1:  # FLOAT32
                if raw is not None:
                    arr = array("f")
                    arr.frombytes(raw)
                else:
                    arr = array("f", floats)
                tensors[tname] = (dims, arr)
    return tensors, matmul_map

def matvec_rowmajor(x, W, rows, cols):
    """x[rows] @ W[rows, cols] -> out[cols]"""
    out = [0.0] * cols
    for r in range(rows):
        xr = x[r]
        base = r * cols
        for c in range(cols):
            out[c] += xr * W[base + c]
    return out

def conv1x1_vec(x, W, b, co, ci):
    """W[co, ci, 1] @ x[ci] + b[co]"""
    out = [0.0] * co
    for o in range(co):
        s = b[o]
        base = o * ci
        for i in range(ci):
            s += W[base + i] * x[i]
        out[o] = s
    return out

def quantize_per_channel_i16(flat_vals, n_ch, ch_stride):
    """Quantize [n_ch, ch_stride] float32 into per-channel scale[n_ch] + int16[n_ch * ch_stride]."""
    scales = array("f", [0.0] * n_ch)
    q = array("h", [0] * (n_ch * ch_stride))
    for c in range(n_ch):
        base = c * ch_stride
        mx = 0.0
        for i in range(ch_stride):
            av = abs(flat_vals[base + i])
            if av > mx:
                mx = av
        if mx < 1e-12:
            scales[c] = 0.0
            continue
        sc = mx / 32767.0
        inv_sc = 32767.0 / mx
        scales[c] = sc
        for i in range(ch_stride):
            v = int(round(flat_vals[base + i] * inv_sc))
            if v > 32767:
                v = 32767
            elif v < -32767:
                v = -32767
            q[base + i] = v
    return scales, q

def pack_conv1d_co_k_ci(vals, co, ci, k):
    """Reorder [co, ci, k] -> [co, k, ci] so C_in is contiguous per tap for D16MAC on [T, C]."""
    out = array("f", [0.0] * (co * k * ci))
    for o in range(co):
        for t in range(k):
            dst_base = (o * k + t) * ci
            for i in range(ci):
                out[dst_base + i] = vals[(o * ci + i) * k + t]
    return out

def pack_convtranspose_polyphase(vals, ci, co, k, stride):
    """
    ConvTranspose1d weight [ci, co, k] -> polyphase [stride, co, k_sub, ci]
    where k_sub = k // stride, pad = (k - stride) // 2.
    For output t_out = q * stride + r (0 <= r < stride):
      t_in = q - m, with k_idx = m * stride + r + pad in [0, k).
      m runs from m_min = -((r + pad) // stride) for k_sub consecutive integers:
        m = m_min + j, j = 0 .. k_sub - 1 -> t_in = q - (m_min + j).
      So sub-tap j corresponds to k_idx = (m_min + j) * stride + r + pad.
    """
    assert k % stride == 0
    k_sub = k // stride
    pad = (k - stride) // 2
    out = array("f", [0.0] * (stride * co * k_sub * ci))
    for r in range(stride):
        m_min = -((r + pad) // stride)
        for o in range(co):
            for j in range(k_sub):
                m = m_min + j
                k_idx = m * stride + r + pad
                assert 0 <= k_idx < k
                dst_base = ((r * co + o) * k_sub + j) * ci
                for i in range(ci):
                    out[dst_base + i] = vals[(i * co + o) * k + k_idx]
    return out, k_sub

def export_model():
    print(f"Loading ONNX: {ONNX_PATH}")
    tensors, matmul_map = load_onnx_initializers_and_matmuls(ONNX_PATH)
    print(f"Loaded {len(tensors)} float32 initializers, {len(matmul_map)} spk_emb_linear MatMuls")
    for k, v in sorted(matmul_map.items()):
        print(f"  {k} -> {v}")

    emb_g = tensors["model.emb_g.weight"][1]  # [1, 128]
    assert len(emb_g) == 128

    entries = []  # (name, dtype, dims, scales_bytes, data_bytes)

    def add_f32(name, dims, vals):
        arr = array("f", vals)
        entries.append((name, 0, list(dims), b"", arr.tobytes()))

    def add_conv1d_i16(name, onnx_name):
        dims, vals = tensors[onnx_name]
        assert len(dims) == 3, f"{onnx_name} dims={dims}"
        co, ci, k = dims
        reordered = pack_conv1d_co_k_ci(vals, co, ci, k)
        scales, q = quantize_per_channel_i16(reordered, co, k * ci)
        entries.append((name, 1, [co, k, ci], scales.tobytes(), q.tobytes()))

    def add_convt_poly_i16(name, onnx_name, stride):
        dims, vals = tensors[onnx_name]
        assert len(dims) == 3
        ci, co, k = dims
        poly, k_sub = pack_convtranspose_polyphase(vals, ci, co, k, stride)
        scales, q = quantize_per_channel_i16(poly, stride * co, k_sub * ci)
        entries.append((name, 1, [stride, co, k_sub, ci], scales.tobytes(), q.tobytes()))

    # 1. Precomputed speaker/BERT constant conditioning vectors
    bert_b = tensors["model.enc_p.bert_proj.bias"][1]
    jab_b = tensors["model.enc_p.ja_bert_proj.bias"][1]
    add_f32("enc_p.bert_bias", [32], [bert_b[i] + jab_b[i] for i in range(32)])

    def fold_spk_linear(out_name, mm_node_substr, bias_onnx):
        mm_init = None
        for k, v in matmul_map.items():
            if mm_node_substr in k:
                mm_init = v
                break
        assert mm_init is not None, f"Missing MatMul for {mm_node_substr}"
        W = tensors[mm_init][1]  # [128, 32]
        b = tensors[bias_onnx][1]  # [32]
        vec = matvec_rowmajor(emb_g, W, 128, 32)
        add_f32(out_name, [32], [vec[i] + b[i] for i in range(32)])

    fold_spk_linear("enc_p.spk_bias", "/enc_p/encoder/spk_emb_linear", "model.enc_p.encoder.spk_emb_linear.bias")
    for fi in (0, 2, 4, 6):
        fold_spk_linear(f"flow.{fi}.spk_bias", f"/flow/flows.{fi}/enc/spk_emb_linear",
                        f"model.flow.flows.{fi}.enc.spk_emb_linear.bias")

    dp_cond = conv1x1_vec(emb_g, tensors["model.dp.cond.weight"][1], tensors["model.dp.cond.bias"][1], 32, 128)
    add_f32("dp.cond_bias", [32], dp_cond)

    dec_cond = conv1x1_vec(emb_g, tensors["model.dec.cond.weight"][1], tensors["model.dec.cond.bias"][1], 64, 128)
    dec_pre_b = tensors["model.dec.conv_pre.bias"][1]
    add_f32("dec.conv_pre.bias", [64], [dec_pre_b[i] + dec_cond[i] for i in range(64)])

    # 2. Phoneme Encoder (enc_p)
    for k in ("emb", "tone_emb", "language_emb"):
        dims, vals = tensors[f"model.enc_p.{k}.weight"]
        add_f32(f"enc_p.{k}", dims, vals)

    def add_transformer(prefix_out, prefix_onnx, n_layers):
        for l in range(n_layers):
            for proj in ("conv_q", "conv_k", "conv_v", "conv_o"):
                add_conv1d_i16(f"{prefix_out}.l{l}.attn.{proj}.w", f"{prefix_onnx}.attn_layers.{l}.{proj}.weight")
                dims, vals = tensors[f"{prefix_onnx}.attn_layers.{l}.{proj}.bias"]
                add_f32(f"{prefix_out}.l{l}.attn.{proj}.b", dims, vals)
            for rel in ("emb_rel_k", "emb_rel_v"):
                dims, vals = tensors[f"{prefix_onnx}.attn_layers.{l}.{rel}"]
                add_f32(f"{prefix_out}.l{l}.attn.{rel}", [dims[1], dims[2]], vals)
            for ni in (1, 2):
                for p in ("gamma", "beta"):
                    dims, vals = tensors[f"{prefix_onnx}.norm_layers_{ni}.{l}.{p}"]
                    add_f32(f"{prefix_out}.l{l}.norm{ni}.{p}", dims, vals)
            for ci in (1, 2):
                add_conv1d_i16(f"{prefix_out}.l{l}.ffn.c{ci}.w", f"{prefix_onnx}.ffn_layers.{l}.conv_{ci}.weight")
                dims, vals = tensors[f"{prefix_onnx}.ffn_layers.{l}.conv_{ci}.bias"]
                add_f32(f"{prefix_out}.l{l}.ffn.c{ci}.b", dims, vals)

    add_transformer("enc_p.enc", "model.enc_p.encoder", 3)
    add_conv1d_i16("enc_p.proj.w", "model.enc_p.proj.weight")
    add_f32("enc_p.proj.b", *tensors["model.enc_p.proj.bias"])

    # 3. Deterministic Duration Predictor (dp)
    for ci in (1, 2):
        add_conv1d_i16(f"dp.c{ci}.w", f"model.dp.conv_{ci}.weight")
        add_f32(f"dp.c{ci}.b", *tensors[f"model.dp.conv_{ci}.bias"])
        add_f32(f"dp.n{ci}.gamma", *tensors[f"model.dp.norm_{ci}.gamma"])
        add_f32(f"dp.n{ci}.beta", *tensors[f"model.dp.norm_{ci}.beta"])
    add_conv1d_i16("dp.proj.w", "model.dp.proj.weight")
    add_f32("dp.proj.b", *tensors["model.dp.proj.bias"])

    # 4. AttentionFlowBlock (flows 0, 2, 4, 6)
    for fi in (0, 2, 4, 6):
        add_conv1d_i16(f"flow.{fi}.pre.w", f"model.flow.flows.{fi}.pre.weight")
        add_f32(f"flow.{fi}.pre.b", *tensors[f"model.flow.flows.{fi}.pre.bias"])
        add_transformer(f"flow.{fi}.enc", f"model.flow.flows.{fi}.enc", 3)
        add_conv1d_i16(f"flow.{fi}.post.w", f"model.flow.flows.{fi}.post.weight")
        add_f32(f"flow.{fi}.post.b", *tensors[f"model.flow.flows.{fi}.post.bias"])

    # 5. WaveformDecoder (dec)
    add_conv1d_i16("dec.conv_pre.w", "model.dec.conv_pre.weight")
    # (dec.conv_pre.bias already added with folded cond!)
    ups_rates = [8, 8, 2, 2, 2]
    for i, u in enumerate(ups_rates):
        add_convt_poly_i16(f"dec.ups.{i}.w", f"model.dec.ups.{i}.weight", u)
        add_f32(f"dec.ups.{i}.b", *tensors[f"model.dec.ups.{i}.bias"])
    for r in range(15):
        for g in (1, 2):
            for c in range(3):
                add_conv1d_i16(f"dec.rb.{r}.c{g}.{c}.w", f"model.dec.resblocks.{r}.convs{g}.{c}.weight")
                add_f32(f"dec.rb.{r}.c{g}.{c}.b", *tensors[f"model.dec.resblocks.{r}.convs{g}.{c}.bias"])
    add_conv1d_i16("dec.conv_post.w", "model.dec.conv_post.weight")

    # Serialize .t16 binary:
    # Header: magic[4] = "TT16", version(u32)=1, n_tensors(u32), reserved(u32)=0
    # Directory: n_tensors * 96 bytes:
    #   name[64], dtype(u32), ndim(u32), dims[4](4*u32), scale_off(u32), data_off(u32) -> 64+32 = 96 bytes
    # Payload: 4-byte aligned blobs
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    header_size = 16
    dir_entry_size = 96
    data_start = header_size + len(entries) * dir_entry_size

    payload = bytearray()
    dir_bytes = bytearray()

    for name, dtype, dims, sc_b, dt_b in entries:
        nb = name.encode("ascii")
        assert len(nb) < 64, f"Tensor name too long: {name}"
        nb_pad = nb + b"\x00" * (64 - len(nb))
        d4 = list(dims) + [0] * (4 - len(dims))

        # Align payload to 4 bytes
        while len(payload) % 4 != 0:
            payload.append(0)
        sc_off = data_start + len(payload) if len(sc_b) > 0 else 0
        payload.extend(sc_b)

        while len(payload) % 4 != 0:
            payload.append(0)
        dt_off = data_start + len(payload)
        payload.extend(dt_b)

        dir_bytes.extend(struct.pack("<64sIIIIIIII", nb_pad, dtype, len(dims),
                                     d4[0], d4[1], d4[2], d4[3], sc_off, dt_off))

    with open(OUT_MODEL, "wb") as f:
        f.write(struct.pack("<4sIII", b"TT16", 1, len(entries), 0))
        f.write(dir_bytes)
        f.write(payload)

    sz = os.path.getsize(OUT_MODEL)
    print(f"Wrote {OUT_MODEL}: {len(entries)} tensors, {sz:,} bytes ({sz/1024/1024:.2f} MB)")

def export_g2p():
    print(f"Loading CMU dict: {CMU_PATH}")
    cmu = json.load(open(CMU_PATH, "r", encoding="utf-8"))

    # Collect unique raw ARPAbet phones and build compact 1-byte table
    raw_phones = sorted({ph for plist in cmu.values() for ph in plist})
    assert len(raw_phones) <= 255
    phone_to_idx = {ph: i for i, ph in enumerate(raw_phones)}

    table_pairs = []
    for ph in raw_phones:
        if ph[-1].isdigit():
            base = ph[:-1].lower()
            tone = int(ph[-1]) + 1
        else:
            base = ph.lower()
            tone = 0
        if base == "v":
            base = "V"
        sym_id = SYM.get(base, SYM["UNK"])
        table_pairs.append((sym_id, tone + TONE_OFFSET))

    # Keep clean ASCII uppercase words (no weird parens duplicates if any)
    words = []
    for w, plist in cmu.items():
        wu = w.upper().strip()
        if not wu or len(wu) > 48:
            continue
        try:
            wb = wu.encode("ascii")
        except UnicodeEncodeError:
            continue
        pb = bytes(phone_to_idx[p] for p in plist)
        words.append((wb, pb))
    words.sort(key=lambda x: x[0])

    # Format "TG2P":
    # Header: magic[4]="TG2P", version(u32)=1, n_table(u32), n_words(u32)
    # Table: n_table * 2 bytes (sym_id: u8, tone_id: u8)
    # Offsets: n_words * u32 (offset into blob for each entry)
    # Blob: for each word: u8 word_len, word_bytes[word_len], u8 ph_len, ph_bytes[ph_len]
    blob = bytearray()
    offsets = array("I")
    for wb, pb in words:
        offsets.append(len(blob))
        blob.append(len(wb))
        blob.extend(wb)
        blob.append(len(pb))
        blob.extend(pb)

    os.makedirs(os.path.dirname(OUT_G2P), exist_ok=True)
    with open(OUT_G2P, "wb") as f:
        f.write(struct.pack("<4sIII", b"TG2P", 1, len(table_pairs), len(words)))
        for sid, tid in table_pairs:
            f.write(struct.pack("<BB", sid, tid))
        f.write(offsets.tobytes())
        f.write(blob)

    sz = os.path.getsize(OUT_G2P)
    print(f"Wrote {OUT_G2P}: {len(words):,} words, {len(table_pairs)} phone codes, {sz:,} bytes ({sz/1024/1024:.2f} MB)")

if __name__ == "__main__":
    export_model()
    export_g2p()
