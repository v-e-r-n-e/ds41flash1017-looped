"""Standards-compliant pure-Python + NumPy `.safetensors` reader and writer.

Supports both full weight files (`entry.safetensors`, `core/*.safetensors`, `coda/*.safetensors`)
and NVIDIA Flare's metadata-only `.safetensors` runtime package manifests.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Dict, Mapping, Optional, Tuple

import numpy as np


_NUMPY_TO_ST_DTYPE: Dict[np.dtype, str] = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.float64): "F64",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.int16): "I16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
    np.dtype(np.bool_): "BOOL",
}

_ST_TO_NUMPY_DTYPE: Dict[str, np.dtype] = {v: k for k, v in _NUMPY_TO_ST_DTYPE.items()}


def _float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert FP32 array to packed little-endian BF16 (uint16) bytes with RNE rounding."""
    a32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = a32.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def _bf16_bytes_to_float32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def write_safetensors(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
    bf16_keys: Optional[set] = None,
) -> None:
    """Write tensors and optional `__metadata__` to a `.safetensors` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bf16_keys = bf16_keys or set()

    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if name in bf16_keys:
            dtype_str = "BF16"
            raw = _float32_to_bf16_bytes(arr)
        else:
            dt = np.dtype(arr.dtype)
            if dt not in _NUMPY_TO_ST_DTYPE:
                raise ValueError(f"Unsupported dtype {dt} for tensor {name!r}")
            dtype_str = _NUMPY_TO_ST_DTYPE[dt]
            raw = arr.astype(dt.newbyteorder("<"), copy=False).tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": [int(dim) for dim in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def write_metadata_only_manifest(
    path: Path,
    metadata: Mapping[str, str],
) -> None:
    """Write a Flare metadata-only `.safetensors` runtime package manifest (0 payload bytes)."""
    write_safetensors(path, tensors={}, metadata=metadata)


def read_safetensors_header(path: Path) -> Tuple[Dict[str, object], Dict[str, str], int]:
    """Read `(header_dict, metadata_dict, data_start_offset)` from a `.safetensors` file."""
    path = Path(path)
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError(f"{path} is too short to be a valid .safetensors file")
        (header_len,) = struct.unpack("<Q", prefix)
        header_raw = fh.read(header_len)
        if len(header_raw) < header_len:
            raise ValueError(f"{path} truncated inside safetensors JSON header")
    header = json.loads(header_raw.decode("utf-8"))
    meta = dict(header.get("__metadata__") or {})
    return header, meta, 8 + header_len


def read_safetensors(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load all tensors and `__metadata__` from a `.safetensors` file."""
    path = Path(path)
    header, meta, data_start = read_safetensors_header(path)
    with path.open("rb") as fh:
        fh.seek(data_start)
        body = fh.read()

    tensors: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert isinstance(info, dict)
        dtype_str = str(info["dtype"])
        shape = tuple(int(s) for s in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        raw = body[start:end]
        if dtype_str == "BF16":
            tensors[name] = _bf16_bytes_to_float32(raw, shape)
        elif dtype_str in _ST_TO_NUMPY_DTYPE:
            dt = _ST_TO_NUMPY_DTYPE[dtype_str].newbyteorder("<")
            tensors[name] = np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r}")
    return tensors, meta
