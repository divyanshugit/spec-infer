"""Flat binary weight serializer (INFOPT01) for C++ Metal engines."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

DTYPE_CODE = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.int8): 2,
    np.dtype(np.int32): 3,
}


def quantize_int8_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel (row-wise) INT8 quantization for [N, K] linear weights."""
    w_f32 = w.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(w_f32), axis=-1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w_f32 / scales[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales.astype(np.float16))


def quantize_int4_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 INT4 quantization for [N, K] linear weights (K % 32 == 0).
    Packs two signed-offset nibbles (val + 8 in [1..15]) per byte -> uint8 viewed as int8 [N, K//2],
    plus FP16 scales [N, K//32].
    """
    w_f32 = w.astype(np.float32, copy=False)
    N, K = w_f32.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32 for INT4 g32"
    G = K // 32
    wg = w_f32.reshape(N, G, 32)
    max_abs = np.max(np.abs(wg), axis=-1)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.round(wg / scales[:, :, None]), -7, 7).astype(np.int32) + 8  # [1..15]
    q_flat = q.reshape(N, K // 2, 2)
    packed = (q_flat[:, :, 0] | (q_flat[:, :, 1] << 4)).astype(np.uint8).view(np.int8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales.astype(np.float16))


def save_infopt_bundle(path: str | Path, config: dict, tensors: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_bytes = json.dumps(config, separators=(",", ":")).encode("utf-8")

    # Prepare contiguous arrays and header size
    items: list[tuple[bytes, int, tuple[int, ...], bytes]] = []
    header_size = 8 + 4 + 4 + len(cfg_bytes)
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype not in DTYPE_CODE:
            raise ValueError(f"Unsupported dtype {arr.dtype} for {name}")
        name_b = name.encode("utf-8")
        raw = arr.tobytes()
        items.append((name_b, DTYPE_CODE[arr.dtype], arr.shape, raw))
        header_size += 4 + len(name_b) + 4 + 4 + 4 * len(arr.shape) + 8 + 8

    # Align data section to 64 bytes and each tensor to 64 bytes
    cur_offset = (header_size + 63) & ~63
    offsets: list[int] = []
    for _, _, _, raw in items:
        offsets.append(cur_offset)
        cur_offset = (cur_offset + len(raw) + 63) & ~63

    with open(path, "wb") as f:
        f.write(b"INFOPT01")
        f.write(struct.pack("<II", len(cfg_bytes), len(items)))
        f.write(cfg_bytes)
        for (name_b, dtype_c, shape, raw), off in zip(items, offsets):
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<II", dtype_c, len(shape)))
            for dim in shape:
                f.write(struct.pack("<I", int(dim)))
            f.write(struct.pack("<QQ", off, len(raw)))

        for (_, _, _, raw), off in zip(items, offsets):
            pos = f.tell()
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(raw)
