"""Runtime compatibility bridge between ``dsv41_recurrent_depth`` adapters and upstream ``vllm_loop`` (``dsv41_loop``).

Bridges three verified differences between checkpoints exported by our Modal trainer
(``dsv41_recurrent_depth``, e.g. ``sft_tier1_pilot``) and upstream
``jasontitus/mlx-stq-trainer/vllm_loop`` (``sushi-dsv41-loop-v1``, e.g. ``R5-A@300``):

  1. ``loop.json`` schema & exclusive ``core`` bounds:
     - Ours: ``core_layers: [24, 35]`` (inclusive), ``coda_layers: [36, 39]``,
       ``lora_rank: 32``, ``lora_alpha: 64.0``, ``entry_gate_mode: "gated_rmsnorm"``.
     - Upstream ``vllm_loop``: ``format: "sushi-dsv41-loop-v1"``, ``core: [24, 36]`` (exclusive end),
       ``coda: [36, 37, 38, 39]``, ``lora_rank: 32``, ``lora_scale: 2.0``, ``hidden: 5120``,
       ``hc_mult: 4``, ``passes: 2``, ``entry_sha256``, ``adapters: {core, coda}``.
  2. Core & Coda LoRA filenames, tensor keys, and weight layouts:
     - Ours: ``{core,coda}/adapter_model.safetensors`` with PEFT keys
       ``model.layers.{L}.{attn|ffn.shared_experts}.{proj}.lora_{A,B}.weight``
       shaped ``[r, in]`` / ``[out, r]``.
     - Upstream ``vllm_loop``: ``{core,coda}/adapter.safetensors`` + ``adapter_config.json``
       with keys ``blocks.{L}.attn.linears.{proj}.lora_{a,b}`` and
       ``blocks.{L}.ffn.shared_experts.w{1,2,3}.lora_{a,b}`` shaped ``[in, r]`` / ``[r, out]``.
  3. Workspace EntryGate math (``entry.safetensors``):
     - Upstream ``sushi-dsv41-loop-v1`` runs
       ``a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), rms_norm(a)] @ A @ B)``.
     - Our trained checkpoints (``entry_gate_mode: "gated_rmsnorm"``) run
       ``a + RMSNorm(h_prev; weight=entry_gate.norm_weight, eps=1e-6) * entry_gate.gamma_gate``
       (plus optional ``entry_gate.pass_step_embeddings``).

Zero hard top-level dependency on ``torch`` or ``safetensors`` so local CLI parsing
(``modal run modal/eval_runner.py --help``) and pure-NumPy unit tests run cleanly everywhere.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import shutil
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # optional at parse time for standalone `modal run`
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

PATCH_MARKER = "DS41_GATED_RMSNORM_PATCH_V1"

# Safetensors dtype metadata: (numpy_storage_dtype_name, itemsize_bytes)
_ST_DTYPE_INFO: Dict[str, Tuple[str, int]] = {
    "BF16": ("uint16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F64": ("float64", 8),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "U16": ("uint16", 2),
}

_PEFT_KEY_RE = re.compile(
    r"^(?:model\.layers|layers|blocks)\.(\d+)\.(.+?)\.(lora_A|lora_B)\.weight$"
)
_SUSHI_KEY_RE = re.compile(
    r"^blocks\.(\d+)\.(.+?)\.(lora_a|lora_b)$"
)
_PASS_AUX_RE = re.compile(r"(?:^|\.)pass_\d+(?:$|_|\.)")
_WO_A_GROUP_RE = re.compile(r"^(?:attn\.linears\.|attn\.|self_attn\.)?wo_a\.g(\d+)$")

_SUSHI_SUBPATH_MAP: Dict[str, str] = {
    "attn.wkv": "attn.linears.wkv",
    "self_attn.wkv": "attn.linears.wkv",
    "attn.linears.wkv": "attn.linears.wkv",
    "attn.wo_b": "attn.linears.wo_b",
    "self_attn.wo_b": "attn.linears.wo_b",
    "attn.linears.wo_b": "attn.linears.wo_b",
    "attn.wq_a": "attn.linears.wq_a",
    "self_attn.wq_a": "attn.linears.wq_a",
    "attn.linears.wq_a": "attn.linears.wq_a",
    "attn.wq_b": "attn.linears.wq_b",
    "self_attn.wq_b": "attn.linears.wq_b",
    "attn.linears.wq_b": "attn.linears.wq_b",
    "ffn.shared_experts.w1": "ffn.shared_experts.w1",
    "mlp.shared_experts.gate_proj": "ffn.shared_experts.w1",
    "ffn.shared_experts.w2": "ffn.shared_experts.w2",
    "mlp.shared_experts.down_proj": "ffn.shared_experts.w2",
    "ffn.shared_experts.w3": "ffn.shared_experts.w3",
    "mlp.shared_experts.up_proj": "ffn.shared_experts.w3",
}

_SUBPATH_TO_TARGET_NAME: Dict[str, str] = {
    "attn.linears.wkv": "wkv",
    "attn.linears.wo_b": "wo_b",
    "attn.linears.wq_a": "wq_a",
    "attn.linears.wq_b": "wq_b",
    "ffn.shared_experts.w1": "shexp_w1",
    "ffn.shared_experts.w2": "shexp_w2",
    "ffn.shared_experts.w3": "shexp_w3",
}


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> Any:
    """Decode raw little-endian BF16 bytes into a float32 NumPy ndarray."""
    if np is None:
        raise RuntimeError("numpy is required for bf16_bytes_to_f32")
    u16 = np.frombuffer(raw, dtype="<u2").reshape(tuple(int(d) for d in shape))
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bytes(arr: Any) -> bytes:
    """Encode a float32 NumPy ndarray into little-endian BF16 bytes (round-to-nearest-even)."""
    if np is None:
        raise RuntimeError("numpy is required for f32_to_bf16_bytes")
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # IEEE round-to-nearest-even for BF16 (preserve NaNs)
    is_nan = np.isnan(f32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> 16).astype("<u2")
    if np.any(is_nan):
        u16 = np.where(is_nan, np.uint16(0x7FC0), u16).astype("<u2")
    return u16.tobytes()


def read_safetensors_raw(
    path: Union[str, Path],
) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], Optional[Dict[str, str]]]:
    """Read a safetensors file without requiring ``torch`` or ``safetensors``.

    Returns ``(tensors, metadata)`` where each tensor maps
    ``key -> (st_dtype, shape, raw_bytes)``.
    """
    p = Path(path)
    with p.open("rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {p}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON in {p}")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        metadata = hdr.pop("__metadata__", None)
        data_base = 8 + hdr_len
        tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
        for key, info in hdr.items():
            dtype = str(info["dtype"])
            shape = [int(d) for d in info["shape"]]
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            fh.seek(data_base + start)
            raw = fh.read(end - start)
            if len(raw) != (end - start):
                raise ValueError(
                    f"Truncated tensor '{key}' in {p}: expected {end - start} bytes, got {len(raw)}"
                )
            tensors[key] = (dtype, shape, raw)
    return tensors, metadata


def write_safetensors_raw(
    path: Union[str, Path],
    tensors: Mapping[str, Tuple[str, Sequence[int], bytes]],
    *,
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    """Atomically write a safetensors file from ``key -> (st_dtype, shape, raw_bytes)``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.parent / f".{p.name}.tmp"

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: List[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        st_dtype, shape, raw = tensors[key]
        end = offset + len(raw)
        header[key] = {
            "dtype": str(st_dtype),
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    tmp_path.replace(p)
    return p


def _transpose_raw_2d(st_dtype: str, shape: Sequence[int], raw: bytes) -> Tuple[List[int], bytes]:
    """Losslessly transpose a 2D raw tensor (including BF16) without precision loss."""
    if len(shape) != 2:
        raise ValueError(f"Expected 2D LoRA matrix for transpose, got shape={list(shape)}")
    rows, cols = int(shape[0]), int(shape[1])
    if st_dtype not in _ST_DTYPE_INFO:
        raise ValueError(f"Unsupported safetensors dtype '{st_dtype}' for transpose")
    np_dtype_name, itemsize = _ST_DTYPE_INFO[st_dtype]
    expected_bytes = rows * cols * itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Byte length mismatch for dtype={st_dtype} shape={[rows, cols]}: "
            f"expected {expected_bytes}, got {len(raw)}"
        )

    if np is not None:
        arr = np.frombuffer(raw, dtype=np.dtype(np_dtype_name).newbyteorder("<")).reshape(rows, cols)
        transposed = np.ascontiguousarray(arr.T)
        return [cols, rows], transposed.tobytes()

    # Pure-Python fallback (no numpy installed)
    mv = memoryview(raw)
    out = bytearray(expected_bytes)
    for r in range(rows):
        row_base = r * cols
        for c in range(cols):
            src_off = (row_base + c) * itemsize
            dst_off = (c * rows + r) * itemsize
            out[dst_off : dst_off + itemsize] = mv[src_off : src_off + itemsize]
    return [cols, rows], bytes(out)


def _tensor_raw_is_all_zero(st_dtype: str, shape: Sequence[int], raw: bytes) -> bool:
    """Check whether a raw tensor contains only numerical zeros."""
    if not raw:
        return True
    if np is not None:
        if st_dtype == "BF16":
            vals = bf16_bytes_to_f32(raw, shape)
            return bool(np.count_nonzero(vals) == 0)
        if st_dtype in _ST_DTYPE_INFO:
            np_dtype_name, _ = _ST_DTYPE_INFO[st_dtype]
            vals = np.frombuffer(raw, dtype=np.dtype(np_dtype_name).newbyteorder("<"))
            return bool(np.count_nonzero(vals) == 0)
    return all(b == 0 for b in raw)


def map_peft_key_to_vllm_loop(key: str) -> Optional[Tuple[str, bool]]:
    """Map a PEFT or ``sushi-dsv41-loop-v1`` LoRA key to canonical ``vllm_loop`` key.

    Returns ``(mapped_key, should_transpose)`` or ``None`` for non-primary auxiliary
    keys (such as Tier 2 per-pass mirror keys ``*.pass_0.*`` or router biases).
    """
    if _PASS_AUX_RE.search(key) or key.endswith("_bias"):
        return None

    m_sushi = _SUSHI_KEY_RE.match(key)
    if m_sushi is not None:
        return key, False

    m_peft = _PEFT_KEY_RE.match(key)
    if m_peft is None:
        raise ValueError(f"Unrecognized LoRA tensor key format: {key!r}")

    layer_idx = int(m_peft.group(1))
    subpath = m_peft.group(2)
    ab_raw = m_peft.group(3)
    ab_dst = "lora_a" if ab_raw == "lora_A" else "lora_b"

    m_woa = _WO_A_GROUP_RE.match(subpath)
    if m_woa is not None:
        group_idx = int(m_woa.group(1))
        return f"blocks.{layer_idx}.attn.linears.wo_a.g{group_idx}.{ab_dst}", True

    mapped_sub = _SUSHI_SUBPATH_MAP.get(subpath)
    if mapped_sub is None:
        raise ValueError(f"Unsupported DeepSeek-V4.1 LoRA module subpath {subpath!r} in key {key!r}")

    return f"blocks.{layer_idx}.{mapped_sub}.{ab_dst}", True


def extract_sushi_targets_and_layers(
    mapped_keys: Sequence[str],
) -> Tuple[List[int], List[str], int]:
    """Derive sorted ``(adapter_layers, targets, wo_a_groups)`` from canonical ``blocks.{L}.*`` keys."""
    layers: set[int] = set()
    targets: set[str] = set()
    wo_a_groups: set[int] = set()

    for key in mapped_keys:
        m = _SUSHI_KEY_RE.match(key)
        if m is None:
            raise ValueError(f"Expected canonical sushi-dsv41-loop-v1 key, got {key!r}")
        layers.add(int(m.group(1)))
        sub = m.group(2)
        m_woa = _WO_A_GROUP_RE.match(sub)
        if m_woa is not None:
            targets.add("wo_a")
            wo_a_groups.add(int(m_woa.group(1)))
        elif sub in _SUBPATH_TO_TARGET_NAME:
            targets.add(_SUBPATH_TO_TARGET_NAME[sub])
        else:
            raise ValueError(f"Unmapped canonical sushi subpath {sub!r} in key {key!r}")

    return sorted(layers), sorted(targets), (len(wo_a_groups) if wo_a_groups else 8)


def is_sushi_v1_adapter_dir(adapter_dir: Union[str, Path]) -> bool:
    """Return True if ``adapter_dir`` is already directly consumable by upstream ``vllm_loop``."""
    root = Path(adapter_dir)
    # Raw mlx-stq-trainer checkpoint layout
    if (root / "loop_config.json").is_file() or (root / "loop" / "loop_config.json").is_file():
        return True

    loop_json_path = root / "loop.json"
    if not loop_json_path.is_file() or not (root / "entry.safetensors").is_file():
        return False

    try:
        meta = json.loads(loop_json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    if meta.get("format") != "sushi-dsv41-loop-v1":
        return False

    # Verify required sushi fields and adapter.safetensors presence
    if "core" not in meta or "passes" not in meta or "lora_scale" not in meta:
        return False
    for sub in ("core", "coda"):
        sub_dir = root / sub
        if (sub_dir / "adapter_config.json").is_file() and not (sub_dir / "adapter.safetensors").is_file():
            return False
    return True


def _convert_component_lora(
    src_component_dir: Path,
    dst_component_dir: Path,
    *,
    fallback_rank: int,
    fallback_alpha: float,
    source_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Convert ``core`` or ``coda`` PEFT safetensors into ``vllm_loop`` layout."""
    src_st = src_component_dir / "adapter_model.safetensors"
    if not src_st.is_file():
        src_st = src_component_dir / "adapter.safetensors"
    if not src_st.is_file():
        raise FileNotFoundError(
            f"Expected adapter_model.safetensors or adapter.safetensors in {src_component_dir}"
        )

    src_cfg: Dict[str, Any] = {}
    src_cfg_path = src_component_dir / "adapter_config.json"
    if src_cfg_path.is_file():
        loaded_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_cfg, dict):
            src_cfg = loaded_cfg

    rank = int(src_cfg.get("r", src_cfg.get("rank", fallback_rank)))
    alpha = float(src_cfg.get("lora_alpha", src_cfg.get("alpha", fallback_alpha)))

    raw_tensors, _src_meta = read_safetensors_raw(src_st)
    converted: Dict[str, Tuple[str, List[int], bytes]] = {}

    for key, (st_dtype, shape, raw_bytes) in sorted(raw_tensors.items()):
        mapped = map_peft_key_to_vllm_loop(key)
        if mapped is None:
            continue
        dst_key, should_transpose = mapped
        if dst_key in converted:
            raise ValueError(f"Duplicate mapped LoRA key {dst_key!r} from source key {key!r}")
        if should_transpose:
            new_shape, new_bytes = _transpose_raw_2d(st_dtype, shape, raw_bytes)
        else:
            new_shape, new_bytes = list(shape), raw_bytes
        converted[dst_key] = (st_dtype, new_shape, new_bytes)

    if not converted:
        raise ValueError(f"No LoRA tensors converted from {src_st}")

    # Validate shapes match [in, r] for lora_a and [r, out] for lora_b
    for k, (_dt, shp, _b) in converted.items():
        if len(shp) != 2:
            raise ValueError(f"Expected 2D tensor for {k}, got shape={shp}")
        if k.endswith(".lora_a") and shp[1] != rank:
            raise ValueError(f"{k}: expected shape [in, r={rank}], got {shp}")
        if k.endswith(".lora_b") and shp[0] != rank:
            raise ValueError(f"{k}: expected shape [r={rank}, out], got {shp}")

    layers, targets, wo_a_groups = extract_sushi_targets_and_layers(list(converted.keys()))
    dst_component_dir.mkdir(parents=True, exist_ok=True)
    dst_st_path = write_safetensors_raw(dst_component_dir / "adapter.safetensors", converted)
    adapter_sha256 = sha256_file(dst_st_path)

    train_meta = source_meta.get("training_metadata")
    step_val = int(train_meta.get("steps_completed", 0)) if isinstance(train_meta, Mapping) else 0
    adapter_cfg: Dict[str, Any] = {
        "format": "exl3-mlx-deepseek-short-text-v1-wide1",
        "adapter_sha256": adapter_sha256,
        "rank": rank,
        "alpha": alpha,
        "adapter_layers": layers,
        "expert_adapter_layers": [],
        "targets": targets,
        "wo_a_groups": wo_a_groups,
        "training": {
            "source": {
                "adapter_id": str(source_meta.get("adapter_id", "dsv41_recurrent_depth")),
                "architecture": str(source_meta.get("architecture", "dsv41_recurrent_depth")),
                "step": step_val,
            },
            "step": step_val,
            "zeroed": False,
        },
    }
    tmp_cfg = dst_component_dir / ".adapter_config.json.tmp"
    tmp_cfg.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    tmp_cfg.replace(dst_component_dir / "adapter_config.json")

    return {
        "layers": layers,
        "targets": targets,
        "wo_a_groups": wo_a_groups,
        "rank": rank,
        "alpha": alpha,
        "adapter_sha256": adapter_sha256,
        "tensor_count": len(converted),
    }


def prepare_vllm_loop_adapter_dir(
    adapter_dir: Union[str, Path],
    staging_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Return a directory directly loadable by upstream ``vllm_loop`` (``dsv41_loop``).

    - If ``adapter_dir`` is ALREADY ``sushi-dsv41-loop-v1`` (e.g. ``R5-A@300``) or raw
      ``mlx-stq-trainer`` format, returns ``Path(adapter_dir)`` unchanged.
    - If ``adapter_dir`` is our ``dsv41_recurrent_depth`` format (e.g. ``sft_tier1_pilot``),
      converts and stages it cleanly into ``staging_dir`` with:
        * Transposed & renamed ``core/adapter.safetensors`` & ``coda/adapter.safetensors``
        * Exact ``sushi-dsv41-loop-v1`` ``core/adapter_config.json`` & ``coda/adapter_config.json``
        * Verbatim ``entry.safetensors`` (preserving ``entry_gate.gamma_gate`` & ``entry_gate.norm_weight``)
        * Exact ``loop.json`` with ``"format": "sushi-dsv41-loop-v1"``,
          ``"entry_gate_mode": "gated_rmsnorm"``, exclusive ``"core": [start, end_excl]``,
          ``"coda": [36, 37, 38, 39]``, ``"lora_scale"``, and matching SHA-256 digests.
    """
    src = Path(adapter_dir)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {src}")

    if is_sushi_v1_adapter_dir(src):
        return src

    loop_json_path = src / "loop.json"
    entry_src_path = src / "entry.safetensors"
    if not loop_json_path.is_file():
        raise FileNotFoundError(f"Missing loop.json in adapter directory: {src}")
    if not entry_src_path.is_file():
        raise FileNotFoundError(f"Missing entry.safetensors in adapter directory: {src}")

    src_meta = json.loads(loop_json_path.read_text(encoding="utf-8"))
    if not isinstance(src_meta, dict):
        raise ValueError(f"Invalid loop.json object in {src}")

    if staging_dir is None:
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", src.name or "adapter").strip("_") or "adapter"
        digest = hashlib.sha256(str(src.resolve()).encode("utf-8")).hexdigest()[:10]
        dst = Path(tempfile.gettempdir()) / "dsv41_vllm_loop_staging" / f"{tag}_{digest}"
    else:
        dst = Path(staging_dir)

    dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy entry.safetensors verbatim & inspect tensors
    entry_dst_path = dst / "entry.safetensors"
    tmp_entry = dst / ".entry.safetensors.tmp"
    shutil.copy2(entry_src_path, tmp_entry)
    tmp_entry.replace(entry_dst_path)
    entry_sha256 = sha256_file(entry_dst_path)

    entry_raw, _ = read_safetensors_raw(entry_dst_path)
    has_gated_rmsnorm = "entry_gate.gamma_gate" in entry_raw
    entry_gate_mode = str(
        src_meta.get("entry_gate_mode") or ("gated_rmsnorm" if has_gated_rmsnorm else "sushi")
    )
    entry_eps = float(src_meta.get("entry_eps", 1e-6))

    if has_gated_rmsnorm:
        g_dt, g_shape, g_bytes = entry_raw["entry_gate.gamma_gate"]
        hc_mult = int(g_shape[0]) if len(g_shape) == 2 else int(src_meta.get("n_streams", 4))
        hidden = int(g_shape[1]) if len(g_shape) == 2 else int(src_meta.get("hidden_size", 5120))
        entry_rank = 0
        is_zero_gate = _tensor_raw_is_all_zero(g_dt, g_shape, g_bytes)
        if "entry_gate.pass_step_embeddings" in entry_raw:
            s_dt, s_shape, s_bytes = entry_raw["entry_gate.pass_step_embeddings"]
            is_zero_gate = is_zero_gate and _tensor_raw_is_all_zero(s_dt, s_shape, s_bytes)
    else:
        hc_mult = int(src_meta.get("hc_mult", src_meta.get("n_streams", 4)))
        hidden = int(src_meta.get("hidden", src_meta.get("hidden_size", 5120)))
        entry_rank = int(src_meta.get("entry_rank", 128))
        is_zero_gate = False

    # 2. Convert Core & Coda LoRA checkpoints
    core_rank_cfg = int(src_meta.get("core_lora_rank", src_meta.get("lora_rank", 32)))
    core_alpha_cfg = float(src_meta.get("core_lora_alpha", src_meta.get("lora_alpha", 2.0 * core_rank_cfg)))
    coda_rank_cfg = int(src_meta.get("coda_lora_rank", core_rank_cfg))
    coda_alpha_cfg = float(src_meta.get("coda_lora_alpha", core_alpha_cfg))

    adapters_manifest: Dict[str, Any] = {}
    core_info: Optional[Dict[str, Any]] = None
    coda_info: Optional[Dict[str, Any]] = None

    if (src / "core").is_dir():
        core_info = _convert_component_lora(
            src / "core",
            dst / "core",
            fallback_rank=core_rank_cfg,
            fallback_alpha=core_alpha_cfg,
            source_meta=src_meta,
        )
        adapters_manifest["core"] = {
            "layers": core_info["layers"],
            "adapter_sha256": core_info["adapter_sha256"],
            "targets": core_info["targets"],
        }

    if (src / "coda").is_dir():
        coda_info = _convert_component_lora(
            src / "coda",
            dst / "coda",
            fallback_rank=coda_rank_cfg,
            fallback_alpha=coda_alpha_cfg,
            source_meta=src_meta,
        )
        adapters_manifest["coda"] = {
            "layers": coda_info["layers"],
            "adapter_sha256": coda_info["adapter_sha256"],
            "targets": coda_info["targets"],
        }

    # 3. Resolve exclusive core bounds [core_start, core_end_exclusive] and explicit coda list
    if core_info is not None and core_info["layers"]:
        core_start = int(core_info["layers"][0])
        core_end_exclusive = int(core_info["layers"][-1]) + 1
    else:
        core_start = int(src_meta.get("core_start_layer", src_meta.get("loop_start", 24)))
        core_end_exclusive = int(src_meta.get("core_end_layer", src_meta.get("loop_end", 35))) + 1

    if coda_info is not None and coda_info["layers"]:
        coda_layers = list(coda_info["layers"])
    else:
        coda_start = int(src_meta.get("coda_start_layer", src_meta.get("coda_start", 36)))
        coda_end = int(src_meta.get("coda_end_layer", src_meta.get("coda_end", 39)))
        coda_layers = list(range(coda_start, coda_end + 1))

    effective_rank = int(core_info["rank"]) if core_info is not None else core_rank_cfg
    effective_alpha = float(core_info["alpha"]) if core_info is not None else core_alpha_cfg
    lora_scale = effective_alpha / float(effective_rank)
    if coda_info is not None:
        coda_scale = float(coda_info["alpha"]) / float(coda_info["rank"])
        if abs(coda_scale - lora_scale) > 1e-6:
            raise ValueError(
                f"vllm_loop uses a single lora_scale across core and coda, but core scale="
                f"{lora_scale} != coda scale={coda_scale}"
            )

    passes = max(
        2,
        int(src_meta.get("max_loop_depth", src_meta.get("max_depth", src_meta.get("default_loop_depth", 2)))),
    )

    train_meta = src_meta.get("training_metadata")
    source_block: Dict[str, Any] = {
        "adapter_id": str(src_meta.get("adapter_id", src.name)),
        "architecture": str(src_meta.get("architecture", "dsv41_recurrent_depth")),
    }
    if isinstance(train_meta, Mapping):
        if "steps_completed" in train_meta:
            source_block["step"] = int(train_meta["steps_completed"])
        for k in ("tier", "initial_loss", "final_loss"):
            if k in train_meta:
                source_block[k] = train_meta[k]

    sushi_loop_json: Dict[str, Any] = {
        "format": "sushi-dsv41-loop-v1",
        "core": [core_start, core_end_exclusive],
        "coda": coda_layers,
        "passes": passes,
        "entry_rank": entry_rank,
        "entry_gate_mode": entry_gate_mode,
        "entry_eps": entry_eps,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "lora_rank": effective_rank,
        "lora_scale": lora_scale,
        "lora_round": "trainer",
        "control": False,
        "zero_gates": {f"p{q}": bool(is_zero_gate) for q in range(1, passes)},
        "entry_sha256": entry_sha256,
        "adapters": adapters_manifest,
        "entry": (
            "per hc stream: x = a + RMSNorm(h_prev; weight=entry_gate.norm_weight, eps=1e-6) * entry_gate.gamma_gate"
            if entry_gate_mode == "gated_rmsnorm"
            else "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), rms_norm(a)] @ A @ B)"
        ),
        "source": source_block,
    }

    tmp_loop = dst / ".loop.json.tmp"
    tmp_loop.write_text(json.dumps(sushi_loop_json, indent=2) + "\n", encoding="utf-8")
    tmp_loop.replace(dst / "loop.json")
    return dst


def gated_rmsnorm_entry_numpy(
    anchor: Any,
    h_prev: Any,
    gamma_gate: Any,
    norm_weight: Any,
    *,
    eps: float = 1e-6,
    step_embed: Optional[Any] = None,
) -> Any:
    """Pure-NumPy reference implementation of ``dsv41_recurrent_depth`` ``gated_rmsnorm`` EntryGate.

    Matches ``modal/models.py`` ``TorchRMSNormEntryGate.forward`` and the patched
    ``dsv41_loop.math_ops.entry_apply_gated_rmsnorm`` bit-for-bit in fp32:

        out = anchor + (h_prev * rsqrt(mean(h_prev^2, axis=-1, keepdims=True) + eps) * norm_weight) * gamma_gate
              [+ step_embed]
    """
    if np is None:
        raise RuntimeError("numpy is required for gated_rmsnorm_entry_numpy")
    af = np.asarray(anchor, dtype=np.float32)
    sf = np.asarray(h_prev, dtype=np.float32)
    if af.shape != sf.shape:
        raise ValueError(f"anchor shape {af.shape} != h_prev shape {sf.shape}")
    g = np.asarray(gamma_gate, dtype=np.float32)
    nw = np.asarray(norm_weight, dtype=np.float32)
    rms_inv = np.float32(1.0) / np.sqrt(
        np.mean(sf * sf, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps),
        dtype=np.float32,
    )
    normed = sf * rms_inv
    out = af + (normed * nw) * g
    if step_embed is not None:
        out = out + np.asarray(step_embed, dtype=np.float32)
    return out.astype(np.asarray(anchor).dtype if np.asarray(anchor).dtype != np.float64 else np.float32)


# ---------------------------------------------------------------------------
# Site-patch for upstream `jasontitus/mlx-stq-trainer/vllm_loop` (`dsv41_loop`)
# ---------------------------------------------------------------------------
# Single source of truth executed both in local unit tests (`patch_vllm_loop_package`)
# and inside `eval_vllm_image` during `_VLLM_LOOP_INSTALL_CMD`.

_SITE_PATCH_SCRIPT = r'''
import ast
import importlib.util
from pathlib import Path

PATCH_MARKER = "DS41_GATED_RMSNORM_PATCH_V1"


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"vllm_loop site-patch anchor '{label}' matched {count} times (expected exactly 1)"
        )
    return text.replace(old, new, 1)


def _replace_any_once(text: str, variants: list[tuple[str, str]], *, label: str) -> str:
    for old, new in variants:
        if text.count(old) == 1:
            return text.replace(old, new, 1)
    raise RuntimeError(
        f"vllm_loop site-patch anchor '{label}' matched none of {len(variants)} variants"
    )


def patch_vllm_loop_dir(pkg_dir: Path) -> dict:
    pkg_dir = Path(pkg_dir)
    math_path = pkg_dir / "math_ops.py"
    plugin_path = pkg_dir / "plugin.py"
    if not math_path.is_file() or not plugin_path.is_file():
        raise FileNotFoundError(
            f"Expected math_ops.py and plugin.py inside dsv41_loop package dir: {pkg_dir}"
        )

    math_src = math_path.read_text(encoding="utf-8")
    plugin_src = plugin_path.read_text(encoding="utf-8")

    math_changed = False
    plugin_changed = False

    if PATCH_MARKER not in math_src:
        # 1. Add entry_apply_gated_rmsnorm helper and dispatch inside entry_apply (supports both vllm_loop revisions)
        _helper_def = """# DS41_GATED_RMSNORM_PATCH_V1
def entry_apply_gated_rmsnorm(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gamma_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = ENTRY_EPS,
    step_embed: torch.Tensor | None = None,
) -> torch.Tensor:
    \"\"\"Gated RMSNorm WorkspaceEntry matching dsv41_recurrent_depth (TorchRMSNormEntryGate).\"\"\"
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_inv = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = sf * rms_inv
    g = gamma_gate.to(device=sf.device, dtype=torch.float32)
    nw = norm_weight.to(device=sf.device, dtype=torch.float32)
    out = af + (normed * nw) * g
    if step_embed is not None:
        out = out + step_embed.to(device=sf.device, dtype=torch.float32)
    return out.to(anchor.dtype)


"""
        math_src = _replace_any_once(
            math_src,
            [
                (
                    """def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    delta_rms_match: bool = False,
) -> torch.Tensor:""",
                    _helper_def
                    + """def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    delta_rms_match: bool = False,
    entry_gate_mode: str = "sushi",
    entry_eps: float = ENTRY_EPS,
    step_embed: torch.Tensor | None = None,
) -> torch.Tensor:""",
                ),
                (
                    """def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
) -> torch.Tensor:""",
                    _helper_def
                    + """def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    entry_gate_mode: str = "sushi",
    entry_eps: float = ENTRY_EPS,
    step_embed: torch.Tensor | None = None,
) -> torch.Tensor:""",
                ),
            ],
            label="entry_apply_sig",
        )

        math_src = _replace_once(
            math_src,
            """    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor""",
            """    if entry_gate_mode == "gated_rmsnorm":
        if zero_short_circuit and torch.count_nonzero(gs) == 0 and (
            step_embed is None or torch.count_nonzero(step_embed) == 0
        ):
            return anchor
        return entry_apply_gated_rmsnorm(
            anchor, s, gs, gm, eps=entry_eps, step_embed=step_embed
        )
    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor""",
            label="entry_apply_dispatch",
        )

        # 2. Extend WorkspaceEntryWeights with entry_gate_mode / entry_eps / step_embed defaults
        math_src = _replace_once(
            math_src,
            """@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        return WorkspaceEntryWeights(
            gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
            gm=self.gm.to(device=device, dtype=torch.float32).contiguous(),
            a=self.a.to(device=device, dtype=torch.float32).contiguous(),
            b=self.b.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        \"\"\"Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`.\"\"\"
        d = self.gs.shape[-1]""",
            """@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32 (or gamma_gate when entry_gate_mode == "gated_rmsnorm")
    gm: torch.Tensor  # [hc, D] fp32 (or norm_weight when entry_gate_mode == "gated_rmsnorm")
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool
    entry_gate_mode: str = "sushi"
    entry_eps: float = ENTRY_EPS
    step_embed: torch.Tensor | None = None

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        return WorkspaceEntryWeights(
            gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
            gm=self.gm.to(device=device, dtype=torch.float32).contiguous(),
            a=self.a.to(device=device, dtype=torch.float32).contiguous(),
            b=self.b.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
            entry_gate_mode=self.entry_gate_mode,
            entry_eps=self.entry_eps,
            step_embed=(
                None
                if self.step_embed is None
                else self.step_embed.to(device=device, dtype=torch.float32).contiguous()
            ),
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        \"\"\"Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`.\"\"\"
        if self.entry_gate_mode == "gated_rmsnorm":
            gs_zero = torch.zeros_like(self.gs)
            is_zero = bool(
                self.step_embed is None or torch.count_nonzero(self.step_embed) == 0
            )
            return WorkspaceEntryWeights(
                gs=gs_zero,
                gm=self.gm.clone(),
                a=self.a.clone(),
                b=self.b.clone(),
                is_zero=is_zero,
                entry_gate_mode=self.entry_gate_mode,
                entry_eps=self.entry_eps,
                step_embed=None if self.step_embed is None else self.step_embed.clone(),
            )
        d = self.gs.shape[-1]""",
            label="workspace_entry_weights",
        )

        # 3. Extend LoopAdapterBundle and its zeroed() helper
        math_src = _replace_any_once(
            math_src,
            [
                (
                    """    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    delta_rms_match: bool = False""",
                    """    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    delta_rms_match: bool = False
    entry_gate_mode: str = "sushi"
    entry_eps: float = ENTRY_EPS""",
                ),
                (
                    """    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA

    def entry_for_pass""",
                    """    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    entry_gate_mode: str = "sushi"
    entry_eps: float = ENTRY_EPS

    def entry_for_pass""",
                ),
            ],
            label="bundle_fields",
        )

        math_src = _replace_once(
            math_src,
            """        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
            )
            for q, e in self.entries.items()
        }""",
            """        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
                entry_gate_mode=e.entry_gate_mode,
                entry_eps=e.entry_eps,
                step_embed=None if e.step_embed is None else torch.zeros_like(e.step_embed),
            )
            for q, e in self.entries.items()
        }""",
            label="bundle_zeroed_entries",
        )

        math_src = _replace_any_once(
            math_src,
            [
                (
                    """            delta_rms_match=self.delta_rms_match,
        )""",
                    """            delta_rms_match=self.delta_rms_match,
            entry_gate_mode=self.entry_gate_mode,
            entry_eps=self.entry_eps,
        )""",
                ),
                (
                    """            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
        )""",
                    """            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
            entry_gate_mode=self.entry_gate_mode,
            entry_eps=self.entry_eps,
        )""",
                ),
            ],
            label="bundle_zeroed_return",
        )

        # 4. Support gated_rmsnorm in _load_from_sushi_export_dir (leaving sushi untouched)
        math_src = _replace_once(
            math_src,
            """    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)""",
            """    entry_gate_mode = str(meta.get("entry_gate_mode", "")).strip()
    if not entry_gate_mode and "entry_gate.gamma_gate" in et:
        entry_gate_mode = "gated_rmsnorm"
    if not entry_gate_mode:
        entry_gate_mode = "sushi"
    entry_eps = float(meta.get("entry_eps", ENTRY_EPS))

    entries: dict[int, WorkspaceEntryWeights] = {}
    if entry_gate_mode == "gated_rmsnorm":
        gamma_gate = et["entry_gate.gamma_gate"].to(torch.float32)
        norm_weight = (
            et["entry_gate.norm_weight"].to(torch.float32)
            if "entry_gate.norm_weight" in et
            else torch.ones_like(gamma_gate)
        )
        step_embs = (
            et["entry_gate.pass_step_embeddings"].to(torch.float32)
            if "entry_gate.pass_step_embeddings" in et
            else None
        )
        empty_ab = torch.empty((0, 0), dtype=torch.float32)
        for q in range(1, passes):
            se = (
                step_embs[min(q - 1, int(step_embs.shape[0]) - 1)]
                if step_embs is not None
                else None
            )
            is_zero = bool(
                torch.count_nonzero(gamma_gate) == 0
                and (se is None or torch.count_nonzero(se) == 0)
            )
            entries[q] = WorkspaceEntryWeights(
                gs=gamma_gate,
                gm=norm_weight,
                a=empty_ab,
                b=empty_ab,
                is_zero=is_zero,
                entry_gate_mode="gated_rmsnorm",
                entry_eps=entry_eps,
                step_embed=se,
            )
    else:
        for q in range(1, passes):
            gs = et[f"entry.p{q}.gs"].to(torch.float32)
            gm = et[f"entry.p{q}.gm"].to(torch.float32)
            a = et[f"entry.p{q}.a"].to(torch.float32)
            b = et[f"entry.p{q}.b"].to(torch.float32)
            is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
            entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)""",
            label="sushi_loader_entries",
        )

        math_src = _replace_any_once(
            math_src,
            [
                (
                    """        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(meta.get("delta_rms_match", False)),
    )""",
                    """        entry_rank=int(meta.get("entry_rank", 0)),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(meta.get("delta_rms_match", False)),
        entry_gate_mode=entry_gate_mode,
        entry_eps=entry_eps,
    )""",
                ),
                (
                    """        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )""",
                    """        entry_rank=int(meta.get("entry_rank", 0)),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        entry_gate_mode=entry_gate_mode,
        entry_eps=entry_eps,
    )""",
                ),
            ],
            label="sushi_loader_return",
        )

        ast.parse(math_src, filename=str(math_path))
        tmp_math = math_path.parent / ".math_ops.py.tmp"
        tmp_math.write_text(math_src, encoding="utf-8")
        tmp_math.replace(math_path)
        math_changed = True

    if PATCH_MARKER not in plugin_src:
        plugin_src = _replace_any_once(
            plugin_src,
            [
                (
                    """                    pass_in = entry_apply(
                        anchor_h,
                        s_curr,
                        ew.gs,
                        ew.gm,
                        ew.a,
                        ew.b,
                        zero_short_circuit=False,
                        delta_rms_match=bundle.delta_rms_match,
                    )""",
                    """                    # DS41_GATED_RMSNORM_PATCH_V1
                    pass_in = entry_apply(
                        anchor_h,
                        s_curr,
                        ew.gs,
                        ew.gm,
                        ew.a,
                        ew.b,
                        zero_short_circuit=False,
                        delta_rms_match=bundle.delta_rms_match,
                        entry_gate_mode=getattr(
                            ew, "entry_gate_mode", getattr(bundle, "entry_gate_mode", "sushi")
                        ),
                        entry_eps=getattr(ew, "entry_eps", getattr(bundle, "entry_eps", 1e-6)),
                        step_embed=getattr(ew, "step_embed", None),
                    )""",
                ),
                (
                    """                    pass_in = entry_apply(
                        anchor_h,
                        s_curr,
                        ew.gs,
                        ew.gm,
                        ew.a,
                        ew.b,
                        zero_short_circuit=False,
                    )""",
                    """                    # DS41_GATED_RMSNORM_PATCH_V1
                    pass_in = entry_apply(
                        anchor_h,
                        s_curr,
                        ew.gs,
                        ew.gm,
                        ew.a,
                        ew.b,
                        zero_short_circuit=False,
                        entry_gate_mode=getattr(
                            ew, "entry_gate_mode", getattr(bundle, "entry_gate_mode", "sushi")
                        ),
                        entry_eps=getattr(ew, "entry_eps", getattr(bundle, "entry_eps", 1e-6)),
                        step_embed=getattr(ew, "step_embed", None),
                    )""",
                ),
            ],
            label="plugin_entry_apply_call",
        )
        if "boundary_all_reduce_fn=dsv41_mod.boundary_all_reduce," in plugin_src:
            plugin_src = _replace_once(
                plugin_src,
                """                        boundary_all_reduce_fn=dsv41_mod.boundary_all_reduce,
                        mhc_post_fn=dsv41_mod.mhc_post_tilelang,""",
                """                        boundary_all_reduce_fn=(
                            getattr(dsv41_mod, "boundary_all_reduce", None)
                            or getattr(
                                __import__(
                                    "vllm.distributed",
                                    fromlist=["tensor_model_parallel_all_reduce"],
                                ),
                                "tensor_model_parallel_all_reduce",
                            )
                        ),
                        mhc_post_fn=(
                            getattr(dsv41_mod, "mhc_post_tilelang", None)
                            or (
                                lambda _hs, _res, _pm, _rm: (
                                    torch.einsum("tij,tjd->tid", _rm.float(), _res.float())
                                    + _pm.float().unsqueeze(-1) * _hs.float().unsqueeze(-2)
                                ).to(_res.dtype)
                            )
                        ),""",
                label="plugin_vllm_034_boundary_fallback",
            )
        ast.parse(plugin_src, filename=str(plugin_path))
        tmp_plugin = plugin_path.parent / ".plugin.py.tmp"
        tmp_plugin.write_text(plugin_src, encoding="utf-8")
        tmp_plugin.replace(plugin_path)
        plugin_changed = True

    return {
        "pkg_dir": str(pkg_dir),
        "math_ops_patched": math_changed,
        "plugin_patched": plugin_changed,
        "marker": PATCH_MARKER,
    }


def patch_installed_vllm_loop() -> dict:
    spec = importlib.util.find_spec("dsv41_loop")
    if spec is None or not spec.origin:
        raise RuntimeError("dsv41_loop package is not installed in this Python environment")
    return patch_vllm_loop_dir(Path(spec.origin).resolve().parent)
'''


def patch_vllm_loop_package(pkg_dir: Union[str, Path]) -> Dict[str, Any]:
    """Idempotently site-patch a ``dsv41_loop`` package directory for ``gated_rmsnorm`` EntryGate."""
    ns: Dict[str, Any] = {}
    exec(compile(_SITE_PATCH_SCRIPT, "<vllm_loop_site_patch>", "exec"), ns)
    return ns["patch_vllm_loop_dir"](Path(pkg_dir))


def build_vllm_loop_site_patch_cmd() -> str:
    """Return a self-contained shell command that site-patches the installed ``dsv41_loop`` package."""
    runner_src = (
        _SITE_PATCH_SCRIPT
        + "\nres = patch_installed_vllm_loop()\nprint('dsv41_loop site-patch:', res)\n"
    )
    compressed = zlib.compress(runner_src.encode("utf-8"), level=9)
    b64 = base64.b64encode(compressed).decode("ascii")
    return (
        "python3 -c \""
        "import base64, zlib; "
        f"exec(zlib.decompress(base64.b64decode('{b64}')).decode('utf-8'))"
        "\""
    )
