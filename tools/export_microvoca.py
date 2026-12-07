#!/usr/bin/env python3
"""
Zero-dependency exporter for oddadmix/micro-voca-english (2.29M, Apache-2.0, 8 voices):
  Converts model.safetensors -> assets/tts/microvoca_en.tv8 (TV08 v1 format, ~2.6 MB!)
  Uses the exact same voca_lex.bin lexicon as tiny-voca (100% byte-identical dizione vocab).
"""
import json
import os
import struct
from array import array

ROOT = "/home/sean/ereader-plus"
ST_PATH = os.path.join(ROOT, "tts_assets/microvoca/model.safetensors")
OUT_MODEL = os.path.join(ROOT, "assets/tts/microvoca_en.tv8")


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
            if v > 127:
                v = 127
            elif v < -127:
                v = -127
            q[base + c] = v
    return scales, q


def is_quant_linear(name):
    return (
        name.endswith(".attention.qkv.weight")
        or name.endswith(".attention.out.weight")
        or name.endswith(".expand.weight")
        or name.endswith(".project.weight")
    )


def export_model():
    print(f"Loading safetensors: {ST_PATH}")
    with open(ST_PATH, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen

        entries = []
        n_q = 0
        for name in sorted(hdr.keys()):
            if name == "__metadata__":
                continue
            info = hdr[name]
            assert info["dtype"] == "F32", f"Unexpected dtype {info['dtype']} for {name}"
            shape = list(info["shape"])
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)

            if name in ("duration.conv1.weight", "duration.conv2.weight"):
                co, ci, k = shape
                vals = array("f")
                vals.frombytes(raw)
                reord = array("f", [0.0] * (co * k * ci))
                for o in range(co):
                    for t in range(k):
                        dst_b = (o * k + t) * ci
                        for i in range(ci):
                            reord[dst_b + i] = vals[(o * ci + i) * k + t]
                entries.append((name, 0, [co, k, ci], b"", reord.tobytes()))
            elif is_quant_linear(name):
                rows, cols = shape
                vals = array("f")
                vals.frombytes(raw)
                scales, q = quantize_per_row_i8(vals, rows, cols)
                entries.append((name, 1, [rows, cols], scales.tobytes(), q.tobytes()))
                n_q += 1
            else:
                entries.append((name, 0, shape, b"", raw))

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
        while len(payload) % 4 != 0:
            payload.append(0)
        sc_off = (blob_start + len(payload)) if sc_b else 0
        payload.extend(sc_b)
        while len(payload) % 4 != 0:
            payload.append(0)
        dt_off = blob_start + len(payload)
        payload.extend(dt_b)
        dir_bytes.extend(
            struct.pack(
                "<64sIIIIIIII",
                nb_pad,
                dtype,
                len(dims),
                d4[0],
                d4[1],
                d4[2],
                d4[3],
                sc_off,
                dt_off,
            )
        )

    with open(OUT_MODEL, "wb") as out_f:
        out_f.write(struct.pack("<4sIII", b"TV08", 1, len(entries), 0))
        out_f.write(dir_bytes)
        out_f.write(payload)

    sz = os.path.getsize(OUT_MODEL)
    print(
        f"Wrote {OUT_MODEL}: {len(entries)} tensors ({n_q} INT8 linears), "
        f"{sz:,} bytes ({sz/1024/1024:.2f} MB)"
    )


if __name__ == "__main__":
    export_model()
