"""Per-pass 128-token SWA KV slot isolation and prefix-cache namespacing.

Key invariants for DeepSeek-V4.1-Flash-1017 on NVIDIA Flare:
1. L0-L20 shared-KV encoder cache is NEVER modified during L24-L35 recurrent passes.
2. L24-L35 allocate `T` independent 128-token SWA KV ring buffers (one per pass p in 0..T-1)
   so pass p=1 never overwrites or corrupts pass p=0 KV history across multi-turn decode.
3. Host/GPU prefix-cache keys share L0-L20 encoder blocks across T=1/T=2/T=3 while strictly
   namespacing L24-L35 SWA snapshots by `(depth_t, adapter_id, loopcd_omega)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import DS41ModelConfig


@dataclass(frozen=True)
class SwaSlotAllocation:
    """Memory accounting for isolated L24-L35 SWA KV slots."""

    core_layers: int
    max_depth: int
    swa_window: int
    max_concurrency: int
    num_kv_heads: int
    head_dim: int
    kv_bytes_per_elem: int  # 1 for FP8 KV cache on SM120 Flare, 2 for BF16

    @property
    def extra_passes(self) -> int:
        return max(0, self.max_depth - 1)

    @property
    def extra_kv_tokens_per_seq(self) -> int:
        return self.extra_passes * self.core_layers * self.swa_window

    @property
    def extra_bytes_total(self) -> int:
        # 2 tensors (K and V) per token per head
        return (
            self.max_concurrency
            * self.extra_kv_tokens_per_seq
            * 2
            * self.num_kv_heads
            * self.head_dim
            * self.kv_bytes_per_elem
        )

    @property
    def extra_mib_total(self) -> float:
        return self.extra_bytes_total / float(1024 * 1024)

    def fraction_of_gpu_pool(self, gpu_pool_gib: float = 54.2) -> float:
        return self.extra_bytes_total / (gpu_pool_gib * (1024 ** 3))


class SharedEncoderKVCache:
    """Unbounded causal KV cache for L0-L20 encoder layers (run once per token)."""

    def __init__(self, model_cfg: DS41ModelConfig, dtype: np.dtype = np.float32) -> None:
        self.model_cfg = model_cfg
        self.dtype = np.dtype(dtype)
        self._k: Dict[int, List[np.ndarray]] = {
            layer: [] for layer in model_cfg.encoder_layers
        }
        self._v: Dict[int, List[np.ndarray]] = {
            layer: [] for layer in model_cfg.encoder_layers
        }
        self._write_counts: Dict[int, int] = {
            layer: 0 for layer in model_cfg.encoder_layers
        }
        self._frozen = False

    def freeze_writes(self) -> None:
        """Guard that raises if recurrent core passes ever attempt to mutate L0-L20 KV."""
        self._frozen = True

    def unfreeze_writes(self) -> None:
        self._frozen = False

    def append(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._frozen:
            raise RuntimeError(
                f"Invariant violation: attempted to mutate shared encoder KV layer {layer_idx} while frozen"
            )
        if layer_idx not in self._k:
            raise KeyError(f"Layer {layer_idx} is not an L0-L20 shared encoder layer")
        # k, v shape: [seq_len, num_heads, head_dim]
        self._k[layer_idx].append(np.array(k, dtype=self.dtype, copy=True))
        self._v[layer_idx].append(np.array(v, dtype=self.dtype, copy=True))
        self._write_counts[layer_idx] += int(k.shape[0])
        return self.get_kv(layer_idx)

    def get_kv(self, layer_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if not self._k[layer_idx]:
            return (
                np.zeros((0, self.model_cfg.num_heads, self.model_cfg.head_dim), dtype=self.dtype),
                np.zeros((0, self.model_cfg.num_heads, self.model_cfg.head_dim), dtype=self.dtype),
            )
        return (
            np.concatenate(self._k[layer_idx], axis=0),
            np.concatenate(self._v[layer_idx], axis=0),
        )

    def seq_len(self, layer_idx: int = 0) -> int:
        return self._write_counts[layer_idx]

    def fingerprint(self) -> str:
        """SHA-256 digest of all L0-L20 KV tensors to prove zero mutation."""
        h = hashlib.sha256()
        for layer in self.model_cfg.encoder_layers:
            k, v = self.get_kv(layer)
            h.update(struct.pack("<II", layer, k.shape[0]))
            h.update(np.ascontiguousarray(k, dtype=np.float32).tobytes())
            h.update(np.ascontiguousarray(v, dtype=np.float32).tobytes())
        return h.hexdigest()


class SwaRingBuffer:
    """Single 128-token circular sliding-window KV buffer."""

    def __init__(
        self,
        window_size: int,
        num_heads: int,
        head_dim: int,
        dtype: np.dtype = np.float32,
    ) -> None:
        self.window_size = int(window_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.dtype = np.dtype(dtype)
        self._k = np.zeros((self.window_size, self.num_heads, self.head_dim), dtype=self.dtype)
        self._v = np.zeros((self.window_size, self.num_heads, self.head_dim), dtype=self.dtype)
        self._positions = np.full((self.window_size,), -1, dtype=np.int64)
        self.total_written: int = 0

    def append_and_read(
        self,
        k_new: np.ndarray,
        v_new: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Write `k_new, v_new` ([S, H, D]) into ring slots and return chronological window.

        Returns `(k_win, v_win, pos_win)` in ascending token position order.
        For prefill chunks larger than `window_size`, causal SWA per-query still attends only
        to `[pos - window_size + 1, pos]`; we retain the full chunk if `S > window_size`
        for exact prefill attention while keeping the ring populated with the latest `W` tokens.
        """
        seq_len = int(k_new.shape[0])
        start_pos = self.total_written

        # Gather prior active window in chronological order before overwriting ring slots
        prior_k, prior_v, prior_pos = self.read_window()

        for offset in range(seq_len):
            pos = start_pos + offset
            slot = pos % self.window_size
            self._k[slot] = k_new[offset]
            self._v[slot] = v_new[offset]
            self._positions[slot] = pos

        self.total_written += seq_len

        new_pos = np.arange(start_pos, start_pos + seq_len, dtype=np.int64)
        if prior_pos.size == 0:
            return (
                np.array(k_new, dtype=self.dtype, copy=False),
                np.array(v_new, dtype=self.dtype, copy=False),
                new_pos,
            )

        all_k = np.concatenate([prior_k, np.asarray(k_new, dtype=self.dtype)], axis=0)
        all_v = np.concatenate([prior_v, np.asarray(v_new, dtype=self.dtype)], axis=0)
        all_pos = np.concatenate([prior_pos, new_pos], axis=0)
        # Keep only positions reachable by at least the earliest new query (start_pos - W + 1)
        min_needed = start_pos - self.window_size + 1
        keep_mask = all_pos >= min_needed
        return all_k[keep_mask], all_v[keep_mask], all_pos[keep_mask]

    def read_window(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return currently retained ring entries sorted by ascending token position."""
        valid = np.where(self._positions >= 0)[0]
        if valid.size == 0:
            return (
                np.zeros((0, self.num_heads, self.head_dim), dtype=self.dtype),
                np.zeros((0, self.num_heads, self.head_dim), dtype=self.dtype),
                np.zeros((0,), dtype=np.int64),
            )
        order = valid[np.argsort(self._positions[valid])]
        return (
            self._k[order].copy(),
            self._v[order].copy(),
            self._positions[order].copy(),
        )


class IsolatedSwaKVPool:
    """Manages isolated 128-token SWA KV rings for consumer layers L21-L39.

    - Prelude layers L21-L23: 1 ring per layer (pass 0 only)
    - Core layers L24-L35: `max_depth` isolated rings per layer (pass 0, 1, ..., max_depth - 1)
    - Coda layers L36-L39: 1 ring per layer (runs once after loop exit)
    """

    def __init__(
        self,
        model_cfg: DS41ModelConfig,
        max_depth: int = 3,
        dtype: np.dtype = np.float32,
        disable_isolation_for_ablation: bool = False,
    ) -> None:
        self.model_cfg = model_cfg
        self.max_depth = int(max_depth)
        self.dtype = np.dtype(dtype)
        self.disable_isolation_for_ablation = bool(disable_isolation_for_ablation)
        self._rings: Dict[Tuple[int, int], SwaRingBuffer] = {}

        for layer in model_cfg.prelude_layers:
            self._rings[(layer, 0)] = SwaRingBuffer(
                model_cfg.swa_window, model_cfg.num_heads, model_cfg.head_dim, dtype=self.dtype
            )
        for layer in model_cfg.core_layers:
            n_slots = 1 if self.disable_isolation_for_ablation else self.max_depth
            for pass_idx in range(n_slots):
                self._rings[(layer, pass_idx)] = SwaRingBuffer(
                    model_cfg.swa_window, model_cfg.num_heads, model_cfg.head_dim, dtype=self.dtype
                )
        for layer in model_cfg.coda_layers:
            self._rings[(layer, 0)] = SwaRingBuffer(
                model_cfg.swa_window, model_cfg.num_heads, model_cfg.head_dim, dtype=self.dtype
            )

    def slot_key(self, layer_idx: int, pass_idx: int) -> Tuple[int, int]:
        if layer_idx in self.model_cfg.core_layers:
            if not (0 <= pass_idx < self.max_depth):
                raise ValueError(
                    f"Core layer {layer_idx} pass_idx={pass_idx} out of [0, {self.max_depth - 1}]"
                )
            effective_pass = 0 if self.disable_isolation_for_ablation else pass_idx
            return (layer_idx, effective_pass)
        if pass_idx != 0:
            raise ValueError(f"Non-core layer {layer_idx} only supports pass_idx=0, got {pass_idx}")
        return (layer_idx, 0)

    def ring(self, layer_idx: int, pass_idx: int = 0) -> SwaRingBuffer:
        return self._rings[self.slot_key(layer_idx, pass_idx)]

    def total_allocated_rings(self) -> int:
        return len(self._rings)

    def core_pass_ring_fingerprint(self, pass_idx: int) -> str:
        """Digest of all L24-L35 SWA ring buffers for a single pass index."""
        h = hashlib.sha256()
        for layer in self.model_cfg.core_layers:
            k, v, pos = self.ring(layer, pass_idx).read_window()
            h.update(struct.pack("<III", layer, pass_idx, int(pos.size)))
            h.update(pos.tobytes())
            h.update(np.ascontiguousarray(k, dtype=np.float32).tobytes())
            h.update(np.ascontiguousarray(v, dtype=np.float32).tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class PrefixCacheKey:
    """Typed prefix-cache block key distinguishing shared encoder vs namespaced core SWA."""

    scope: str  # "encoder_l0_l20" or "core_swa_l24_l35"
    block_index: int
    digest_hex: str
    depth_t: Optional[int] = None
    adapter_id: Optional[str] = None


class PrefixCacheNamespace:
    """Prefix-cache block hasher for Flare's 98.8 GiB host DRAM + GPU prefix cache.

    - `L0-L20` shared encoder blocks hash ONLY `(base_revision, token_prefix)` so a prompt
      cached at `T=1` gets an instant 100% L0-L20 prefix hit at `T=2` or `T=3`.
    - `L24-L35` SWA state blocks hash `(base_revision, depth_t, adapter_id, omega_bits, token_prefix)`
      so distinct depths or adapters NEVER collide or poison each other's SWA rings.
    """

    def __init__(self, base_flare_revision: str, block_size: int = 128) -> None:
        self.base_flare_revision = base_flare_revision
        self.block_size = int(block_size)

    def encoder_key(self, token_ids: Sequence[int], block_index: int = 0) -> PrefixCacheKey:
        h = hashlib.blake2b(digest_size=32)
        h.update(b"flare:v1:encoder_l0_l20\0")
        h.update(self.base_flare_revision.encode("utf-8") + b"\0")
        h.update(struct.pack("<I", block_index))
        h.update(struct.pack(f"<{len(token_ids)}I", *(int(t) & 0xFFFFFFFF for t in token_ids)))
        return PrefixCacheKey(
            scope="encoder_l0_l20",
            block_index=block_index,
            digest_hex=h.hexdigest(),
            depth_t=None,
            adapter_id=None,
        )

    def core_swa_key(
        self,
        token_ids: Sequence[int],
        depth_t: int,
        adapter_id: str,
        loopcd_omega: float = 0.0,
        block_index: int = 0,
    ) -> PrefixCacheKey:
        if depth_t < 1:
            raise ValueError(f"depth_t must be >= 1, got {depth_t}")
        # For T=1 stock mode, canonicalize adapter_id to "stock" so T=1 requests share
        # identical stock SWA snapshots regardless of which dual-mode adapter is loaded.
        effective_adapter = "stock" if depth_t == 1 else adapter_id
        effective_omega = 0.0 if depth_t == 1 else float(loopcd_omega)
        omega_bits = struct.pack("<f", effective_omega)

        h = hashlib.blake2b(digest_size=32)
        h.update(b"flare:v1:core_swa_l24_l35\0")
        h.update(self.base_flare_revision.encode("utf-8") + b"\0")
        h.update(struct.pack("<II", depth_t, block_index))
        h.update(effective_adapter.encode("utf-8") + b"\0")
        h.update(omega_bits)
        h.update(struct.pack(f"<{len(token_ids)}I", *(int(t) & 0xFFFFFFFF for t in token_ids)))
        return PrefixCacheKey(
            scope="core_swa_l24_l35",
            block_index=block_index,
            digest_hex=h.hexdigest(),
            depth_t=depth_t,
            adapter_id=effective_adapter,
        )

    def keys_for_request(
        self,
        token_ids: Sequence[int],
        depth_t: int,
        adapter_id: str,
        loopcd_omega: float = 0.0,
    ) -> Tuple[List[PrefixCacheKey], PrefixCacheKey]:
        """Compute L0-L20 block keys (every `block_size` tokens) + tail L24-L35 SWA key."""
        encoder_keys: List[PrefixCacheKey] = []
        n_tokens = len(token_ids)
        n_full_blocks = n_tokens // self.block_size
        for blk in range(n_full_blocks):
            end = (blk + 1) * self.block_size
            encoder_keys.append(self.encoder_key(token_ids[:end], block_index=blk))
        if n_tokens > 0 and (n_tokens % self.block_size != 0 or n_full_blocks == 0):
            encoder_keys.append(self.encoder_key(token_ids, block_index=n_full_blocks))

        swa_tail = token_ids[-self.block_size :] if n_tokens > self.block_size else token_ids
        swa_key = self.core_swa_key(
            swa_tail,
            depth_t=depth_t,
            adapter_id=adapter_id,
            loopcd_omega=loopcd_omega,
            block_index=max(0, (n_tokens - 1) // self.block_size),
        )
        return encoder_keys, swa_key
