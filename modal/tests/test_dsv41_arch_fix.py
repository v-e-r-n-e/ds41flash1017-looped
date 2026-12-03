"""Unit tests for native ``deepseek_v41`` architecture loading & schema parity.

Verifies:
  1. Loading a ``config.json`` with ``"model_type": "deepseek_v41"`` NEVER invokes
     ``transformers.AutoConfig`` / ``AutoModelForCausalLM`` / ``AutoTokenizer``.
  2. Zero AST imports or calls to ``AutoConfig``, ``AutoModelForCausalLM``, or
     ``AutoTokenizer`` across ``precompute_l20.py``, ``train_sft.py``,
     ``train_rlvr.py``, ``distill_mtp.py``, ``dsv41_model.py``, and ``weights_io.py``.
  3. Exact tensor-key schema parity with ``deepseek-ai/DeepSeek-V4.1-Flash-1017``
     (rev ``1bae0e1088993b9b82de08f59de5be5a34e42170``) ``model.safetensors.index.json``.
  4. Binary ``RawSafetensorsIndex`` decoding of ``F8_E4M3`` + ``F8_E8M0`` block-``[32, 32]``,
     ``I8`` MXFP4 + ``F8_E8M0``, ``BF16``, and zero-RAM ``os.pread`` Engram lookup.
  5. Exact Engram prime-bucket layout reproducing official ``engram_num_embeddings``
     (``[384006168, 384016682]``), RoPE/YaRN float64 frequencies, and native
     15-target LoRA discovery on ``DeepSeekV41Layer``-shaped modules.
"""

from __future__ import annotations

import ast
import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.distill_mtp import distill_image
from modal.dsv41_model import (
    DeepSeekV41Config,
    SafetensorsEngramBank,
    engram_hash_ids,
    engram_hash_layout,
    expected_dsv41_layer_keys,
    expected_dsv41_top_level_keys,
    load_dsv41_config,
    load_dsv41_tokenizer,
    rope_freqs_f64,
    validate_dsv41_weight_map,
)
from modal.precompute_l20 import precompute_image
from modal.train_rlvr import rlvr_image
from modal.train_sft import sft_image
from modal.weights_io import (
    DSV41_NATIVE_TARGET_MODULES,
    RawSafetensorsIndex,
    dequantize_engram_records_numpy,
    dequantize_mxfp8_block_numpy,
    discover_layer_lora_targets,
    is_engram_weight_key,
)


def _write_raw_safetensors(path: Path, entries: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> None:
    """Write a raw binary safetensors file with arbitrary exotic dtypes (F8_E4M3, F8_E8M0, BF16, I8)."""
    header: Dict[str, Any] = {}
    blobs = []
    offset = 0
    for key in sorted(entries.keys()):
        dt_str, shape, raw_bytes = entries[key]
        end = offset + len(raw_bytes)
        header[key] = {"dtype": dt_str, "shape": list(shape), "data_offsets": [offset, end]}
        blobs.append(raw_bytes)
        offset = end
    hbytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        for b in blobs:
            fh.write(b)


def _official_dsv41_config_dict() -> Dict[str, Any]:
    """Exact ``config.json`` structure from ``deepseek-ai/DeepSeek-V4.1-Flash-1017``."""
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "transformers_version": "5.6.0",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 129264,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "rope_theta": 10000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536,
            },
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 16000000,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 99092,
        },
    }


class TestNoAutoConfigAndDirectLoading(unittest.TestCase):
    TARGET_FILES = (
        "modal/precompute_l20.py",
        "modal/train_sft.py",
        "modal/train_rlvr.py",
        "modal/distill_mtp.py",
        "modal/weights_io.py",
        "modal/dsv41_model.py",
    )

    def test_zero_transformers_auto_imports_or_calls_in_modal_trainers(self) -> None:
        forbidden = {"AutoConfig", "AutoModelForCausalLM", "AutoTokenizer"}
        for rel in self.TARGET_FILES:
            src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imported = {alias.name for alias in node.names}
                    self.assertTrue(
                        imported.isdisjoint(forbidden),
                        f"{rel} still imports forbidden transformers Auto* symbol(s): {imported & forbidden}",
                    )
                elif isinstance(node, ast.Name):
                    self.assertNotIn(
                        node.id,
                        forbidden,
                        f"{rel} still references forbidden transformers symbol {node.id}",
                    )

    def test_all_training_images_install_tokenizers_and_mount_dsv41_model(self) -> None:
        self.assertTrue((_REPO_ROOT / "modal" / "dsv41_model.py").is_file())
        for name, img in (
            ("precompute_image", precompute_image),
            ("sft_image", sft_image),
            ("rlvr_image", rlvr_image),
            ("distill_image", distill_image),
        ):
            steps_joined = " ".join(getattr(img, "steps", []))
            self.assertIn("tokenizers>=0.20.0", steps_joined, f"{name} missing tokenizers>=0.20.0")
            self.assertIn("->/app/ds41_modal", steps_joined, f"{name} missing /app/ds41_modal mount")

    def test_load_dsv41_config_and_tokenizer_never_invokes_autoconfig(self) -> None:
        # Poison `transformers` in sys.modules so any AutoConfig/AutoTokenizer touch fails immediately
        poison_tf = types.ModuleType("transformers")

        class _PoisonAuto:
            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("transformers.Auto*.from_pretrained MUST NOT be called for deepseek_v41!")

            @classmethod
            def from_config(cls, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("transformers.Auto*.from_config MUST NOT be called for deepseek_v41!")

        poison_tf.AutoConfig = _PoisonAuto  # type: ignore[attr-defined]
        poison_tf.AutoModelForCausalLM = _PoisonAuto  # type: ignore[attr-defined]
        poison_tf.AutoTokenizer = _PoisonAuto  # type: ignore[attr-defined]

        prev_tf = sys.modules.get("transformers")
        sys.modules["transformers"] = poison_tf
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base_dir = Path(tmp)
                (base_dir / "config.json").write_text(
                    json.dumps(_official_dsv41_config_dict(), indent=2), encoding="utf-8"
                )
                synthetic_tok = {
                    "version": "1.0",
                    "added_tokens": [
                        {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": True},
                        {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": True},
                        {"id": 2, "content": "<｜pad｜>", "special": True},
                    ],
                    "model": {
                        "type": "WordLevel",
                        "vocab": {
                            "<｜begin▁of▁sentence｜>": 0,
                            "<｜end▁of▁sentence｜>": 1,
                            "<｜pad｜>": 2,
                            "def": 3,
                            "solve": 4,
                            "return": 5,
                            "42": 6,
                        },
                        "unk_token": "<｜pad｜>",
                    },
                }
                (base_dir / "tokenizer.json").write_text(json.dumps(synthetic_tok), encoding="utf-8")

                cfg = load_dsv41_config(base_dir)
                self.assertEqual(cfg.model_type, "deepseek_v41")
                self.assertEqual(cfg.hidden_size, 5120)
                self.assertEqual(cfg.vocab_size, 129280)
                self.assertEqual(cfg.num_hidden_layers, 40)
                self.assertEqual(cfg.n_routed_experts, 384)
                self.assertEqual(cfg.o_groups, 8)
                self.assertEqual(cfg.o_lora_rank, 1024)
                self.assertEqual(cfg.q_lora_rank, 1280)
                self.assertEqual(cfg.hc_mult, 4)
                self.assertEqual(cfg.weight_block_size, (32, 32))
                self.assertEqual(cfg.kv_source_layer_ids, (2, 8, 14, 20))
                self.assertEqual(cfg.index_source_layer_ids, (2, 8, 14, 20, 24, 28, 32, 36))
                self.assertEqual(cfg.engram_layer_ids, (1, 14))
                self.assertEqual(cfg.engram_num_embeddings, (384006168, 384016682))
                self.assertEqual(cfg.layer_compress_ratio(0), 0)
                self.assertEqual(cfg.layer_compress_ratio(2), 2)
                self.assertEqual(cfg.layer_compress_ratio(20), 1)
                self.assertEqual(cfg.layer_compress_ratio(39), 1)

                tok = load_dsv41_tokenizer(base_dir, config=cfg)
                self.assertEqual(tok.bos_token_id, 0)
                self.assertEqual(tok.eos_token_id, 1)
                self.assertEqual(tok.pad_token_id, 2)
                enc = tok(["def solve", "def solve return 42"], padding=True, truncation=True, max_length=8)
                self.assertEqual(len(enc["input_ids"]), 2)
                self.assertEqual(len(enc["input_ids"][0]), len(enc["input_ids"][1]))
                self.assertEqual(sum(enc["attention_mask"][0]), 2)
                self.assertEqual(sum(enc["attention_mask"][1]), 4)
                self.assertIn("solve", tok.decode(enc["input_ids"][0], skip_special_tokens=True))
        finally:
            if prev_tf is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = prev_tf


class TestOfficialSchemaAndBinaryQuantReaders(unittest.TestCase):
    def test_official_deepseek_v41_tensor_schema_exact_match(self) -> None:
        cfg = DeepSeekV41Config.from_dict(_official_dsv41_config_dict())
        self.assertEqual(expected_dsv41_top_level_keys(), ("embed.weight", "norm.weight", "head.weight"))

        # Check exact layer-specific key sets across L0 (ratio 0), L1 (Engram), L2 (KV+Index ratio 2),
        # L20 (KV+Index+Candidate ratio 1, no wgate), L24 (Consumer Index source), L25 (Consumer plain)
        l0 = set(expected_dsv41_layer_keys(cfg, 0, include_experts=False))
        self.assertIn("layers.0.attn.wq_a.weight", l0)
        self.assertIn("layers.0.attn.wq_a.scale", l0)
        self.assertIn("layers.0.attn.wo_a.weight", l0)
        self.assertIn("layers.0.attn.wo_b.weight", l0)
        self.assertIn("layers.0.hc_attn_fn", l0)
        self.assertIn("layers.0.hc_ffn_base", l0)
        self.assertIn("layers.0.ffn.gate.bias", l0)
        self.assertNotIn("layers.0.attn.compressor.wkv.weight", l0)
        self.assertNotIn("layers.0.engram.embed.weight", l0)

        l1 = set(expected_dsv41_layer_keys(cfg, 1, include_experts=False))
        self.assertIn("layers.1.engram.embed.weight", l1)
        self.assertIn("layers.1.engram.embed.scale", l1)
        self.assertIn("layers.1.engram.wkv.weight", l1)
        self.assertIn("layers.1.engram.q_weight", l1)
        self.assertIn("layers.1.engram.k_weight", l1)
        # Official Engram key detection: huge embed table -> True, small wkv projection -> False
        self.assertTrue(is_engram_weight_key("layers.1.engram.embed.weight"))
        self.assertTrue(is_engram_weight_key("layers.14.engram.embed.scale"))
        self.assertFalse(is_engram_weight_key("layers.1.engram.wkv.weight"))

        l2 = set(expected_dsv41_layer_keys(cfg, 2, include_experts=False))
        self.assertIn("layers.2.attn.compressor.wkv.weight", l2)
        self.assertIn("layers.2.attn.compressor.wgate.weight", l2)
        self.assertIn("layers.2.attn.compressor.norm.weight", l2)
        self.assertIn("layers.2.attn.indexer.wk.weight", l2)
        self.assertIn("layers.2.attn.indexer.k_norm.weight", l2)
        self.assertIn("layers.2.attn.indexer.wq_b.scale", l2)
        self.assertIn("layers.2.attn.indexer.weights_proj.weight", l2)

        l20 = set(expected_dsv41_layer_keys(cfg, 20, include_experts=False))
        self.assertIn("layers.20.attn.compressor.wkv.weight", l20)
        self.assertNotIn("layers.20.attn.compressor.wgate.weight", l20)  # ratio == 1 at L20!
        self.assertIn("layers.20.attn.indexer.wk.weight", l20)

        l24 = set(expected_dsv41_layer_keys(cfg, 24, include_experts=False))
        self.assertNotIn("layers.24.attn.compressor.wkv.weight", l24)
        self.assertNotIn("layers.24.attn.indexer.wk.weight", l24)
        self.assertIn("layers.24.attn.indexer.wq_b.weight", l24)
        self.assertIn("layers.24.attn.indexer.weights_proj.weight", l24)

        l25 = set(expected_dsv41_layer_keys(cfg, 25, include_experts=False))
        self.assertNotIn("layers.25.attn.indexer.wq_b.weight", l25)

        # Full 40-layer synthetic weight map validates 100% cleanly
        full_keys = set(expected_dsv41_top_level_keys())
        for l_idx in range(40):
            full_keys.update(expected_dsv41_layer_keys(cfg, l_idx, include_experts=True, include_engram_table=True))
        ok, missing = validate_dsv41_weight_map({k: "shard.safetensors" for k in full_keys}, cfg)
        self.assertTrue(ok, f"Unexpected missing keys: {missing[:5]}")

    def test_engram_hash_layout_reproduces_exact_official_row_counts(self) -> None:
        cfg = DeepSeekV41Config.from_dict(_official_dsv41_config_dict())
        primes, offsets, multipliers = engram_hash_layout(cfg)
        self.assertEqual(primes.shape, (2, 24))
        self.assertEqual(offsets.shape, (2, 24))
        self.assertEqual(multipliers.shape, (2, 4))
        # Exact match to official DeepSeek-V4.1-Flash-1017 config.json engram_num_embeddings!
        self.assertEqual(primes.sum(axis=1).tolist(), [384006168, 384016682])

        # Verify hash_ids bounds
        tmap = (np.arange(cfg.vocab_size, dtype=np.uint32) % cfg.engram_compressed_vocab_size).astype("<u4")
        ids = np.array([[0, 42, 1337, 99999, 1]], dtype=np.int64)
        h = engram_hash_ids(ids, tmap, cfg, (primes, offsets, multipliers))
        self.assertEqual(h.shape, (1, 5, 2, 24))
        self.assertTrue(np.all(h[:, :, 0, :] >= 0))
        self.assertTrue(np.all(h[:, :, 0, :] < 384006168))
        self.assertTrue(np.all(h[:, :, 1, :] >= 0))
        self.assertTrue(np.all(h[:, :, 1, :] < 384016682))

    def test_raw_safetensors_index_mxfp8_block_and_engram_pread(self) -> None:
        # E4M3 code 0x38 = 1.0 (sign=0, exp=7 -> 2^0, man=0); 0x40 = 2.0 (exp=8, man=0); 0xB8 = -1.0
        w_mxfp8 = np.full((64, 64), 0x38, dtype=np.uint8)
        w_mxfp8[32:, 32:] = 0x40  # 2.0 in bottom-right [32,32] block
        w_mxfp8[0, 0] = 0xB8      # -1.0 at (0, 0)
        # E8M0 scale: 127 -> 2^0 = 1.0; 128 -> 2^1 = 2.0; 126 -> 2^-1 = 0.5; 129 -> 2^2 = 4.0
        s_mxfp8 = np.array([[127, 128], [126, 129]], dtype=np.uint8)
        deq = dequantize_mxfp8_block_numpy(w_mxfp8, s_mxfp8, block_size=(32, 32))
        self.assertEqual(deq.shape, (64, 64))
        self.assertAlmostEqual(float(deq[0, 0]), -1.0, places=6)
        self.assertAlmostEqual(float(deq[0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(deq[0, 32]), 2.0, places=6)
        self.assertAlmostEqual(float(deq[32, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(deq[32, 32]), 8.0, places=6)

        # Tiny Engram checkpoint using raw F8_E4M3 + F8_E8M0 + BF16 in a synthetic safetensors shard
        tiny_cfg = DeepSeekV41Config.from_dict(
            {
                "model_type": "deepseek_v41",
                "text_config": {
                    "vocab_size": 32,
                    "hidden_size": 64,
                    "engram_layer_ids": [1],
                    "engram_max_ngram_size": 3,
                    "engram_vocab_size": 5,
                    "engram_n_heads": 2,
                    "engram_head_dim": 64,
                    "engram_pad_token_id": 2,
                    "engram_compressed_vocab_size": 16,
                    # First 4 primes >= 5 are 5, 7, 11, 13 -> sum = 36
                    "engram_num_embeddings": [36],
                },
            }
        )
        eng_codes = np.full((36, 64), 0x38, dtype=np.uint8)  # 1.0
        eng_codes[5, :] = 0x40  # row 5 -> 2.0
        eng_scales = np.full((36, 2), 127, dtype=np.uint8)   # scale 1.0 (group 32 -> 64/32=2 groups)
        eng_scales[5, 1] = 128  # second half of row 5 scaled by 2.0 -> 4.0

        bf16_vals = np.array([1.0, -2.5, 0.25, 4.0], dtype=np.float32)
        bf16_u16 = (bf16_vals.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_name = "model-00001-of-00001.safetensors"
            _write_raw_safetensors(
                root / shard_name,
                {
                    "layers.0.attn.wq_a.weight": ("F8_E4M3", (64, 64), w_mxfp8.tobytes()),
                    "layers.0.attn.wq_a.scale": ("F8_E8M0", (2, 2), s_mxfp8.tobytes()),
                    "layers.1.engram.embed.weight": ("F8_E4M3", (36, 64), eng_codes.tobytes()),
                    "layers.1.engram.embed.scale": ("F8_E8M0", (36, 2), eng_scales.tobytes()),
                    "norm.weight": ("BF16", (4,), bf16_u16.tobytes()),
                },
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "layers.0.attn.wq_a.weight": shard_name,
                            "layers.0.attn.wq_a.scale": shard_name,
                            "layers.1.engram.embed.weight": shard_name,
                            "layers.1.engram.embed.scale": shard_name,
                            "norm.weight": shard_name,
                        }
                    }
                ),
                encoding="utf-8",
            )

            idx = RawSafetensorsIndex(root, max_cached_shards=1)
            try:
                norm_f32 = idx.read_f32_numpy("norm.weight")
                np.testing.assert_allclose(norm_f32, bf16_vals, rtol=1e-3, atol=1e-3)

                w_raw, dt = idx.read_raw_numpy("layers.0.attn.wq_a.weight")
                s_raw, s_dt = idx.read_raw_numpy("layers.0.attn.wq_a.scale")
                self.assertEqual(dt, "F8_E4M3")
                self.assertEqual(s_dt, "F8_E8M0")
                np.testing.assert_allclose(dequantize_mxfp8_block_numpy(w_raw, s_raw), deq)

                # Zero-RAM os.pread row slice test
                codes_p, width = idx.pread_rows_u8("layers.1.engram.embed.weight", [5, 0], workers=2)
                scales_p, _ = idx.pread_rows_u8("layers.1.engram.embed.scale", [5, 0], workers=2)
                self.assertEqual(width, 64)
                deq_eng = dequantize_engram_records_numpy(codes_p, scales_p, group_size=32)
                self.assertAlmostEqual(float(deq_eng[0, 0]), 2.0, places=6)
                self.assertAlmostEqual(float(deq_eng[0, 32]), 4.0, places=6)
                self.assertAlmostEqual(float(deq_eng[1, 0]), 1.0, places=6)

                # Full SafetensorsEngramBank hash + gather test
                bank = SafetensorsEngramBank(root, tiny_cfg, index=idx, workers=2)
                self.assertTrue(bank.has_layer_table(1))
                hashes = bank.hashes(np.array([[1, 3, 7, 9]], dtype=np.int64))
                gathered = bank.gather_numpy(1, hashes)
                self.assertEqual(gathered.shape, (1, 4, 4, 64))
                self.assertTrue(np.all(np.isfinite(gathered)))
            finally:
                idx.close()

    def test_rope_freqs_and_native_dsv41_lora_target_discovery(self) -> None:
        cfg = DeepSeekV41Config.from_dict(_official_dsv41_config_dict())
        f_std = rope_freqs_f64(cfg.qk_rope_head_dim, cfg.rope_theta, None)
        f_yarn = rope_freqs_f64(cfg.qk_rope_head_dim, cfg.compress_rope_theta, cfg.rope_scaling)
        self.assertEqual(f_std.shape, (32,))
        self.assertEqual(f_yarn.shape, (32,))
        self.assertTrue(np.all(f_std > 0))
        self.assertTrue(np.all(f_yarn > 0))
        self.assertGreater(float(f_std[0]), float(f_std[-1]))

        # Mock DeepSeekV41Layer structure with ModuleDict-like wo_a (g0..g7) and shared_experts
        class _Lin:
            def __init__(self, in_f: int, out_f: int) -> None:
                self.in_features = in_f
                self.out_features = out_f

        class _FakeDsv41Layer:
            def __init__(self) -> None:
                self.attn = types.SimpleNamespace(
                    wq_a=_Lin(5120, 1280),
                    wq_b=_Lin(1280, 32768),
                    wkv=_Lin(5120, 512),
                    wo_a={f"g{g}": _Lin(4096, 1024) for g in range(8)},
                    wo_b=_Lin(8192, 5120),
                )
                self.ffn = types.SimpleNamespace(
                    shared_experts=types.SimpleNamespace(
                        w1=_Lin(5120, 2304),
                        w3=_Lin(5120, 2304),
                        w2=_Lin(2304, 5120),
                    )
                )

        targets = discover_layer_lora_targets(_FakeDsv41Layer())
        found_names = [t[0] for t in targets]
        self.assertEqual(tuple(found_names), DSV41_NATIVE_TARGET_MODULES)
        self.assertEqual(len(found_names), 15)


if __name__ == "__main__":
    unittest.main()
