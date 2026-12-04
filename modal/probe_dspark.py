"""Lightweight Modal diagnostic measuring real DSpark K=5/K=7 compatibility on R5-A@300 (T=2).

Measures exact hidden-state and next-token distribution shift between Stock (T=1) and
R5-A@300 (T=2) across cached L0-L20 sequences (coding, tool_use, json, prose) on the
EXACT DeepSeek-V4.1-Flash-1017 DSpark tap layers (`dspark_target_layer_ids = [37, 38, 39]`)
and real `mtp.0.main_proj` / `mtp.0.main_norm` weights from shard 44.

Used before spending budget on full 3-layer MoE `mtp.{0,1,2}` distillation so we know
empirically whether Stock DSpark retains high speculative acceptance under R5-A@300 (T=2)
or requires targeted `mtp.*` distillation.

Usage:
  python3 modal/probe_dspark.py --dry-run
  DS41_ALLOW_PAID_MODAL=1 modal run modal/probe_dspark.py --max-seqs 32 --prior-tier-spend-usd 216
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_MODAL_SRC_DIR = _THIS_DIR if (_THIS_DIR / "_sdk.py").exists() else Path("/app/ds41_modal")
_REPO_ROOT = str(_MODAL_SRC_DIR.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_local_modal_submodules() -> Tuple[Any, Any, Any, Any, Any]:
    if __package__ in ("modal", "ds41_modal"):
        pkg = __package__
    else:
        existing = sys.modules.get("modal")
        mfile = getattr(existing, "__file__", None) if existing is not None else None
        is_local = (
            existing is not None
            and mfile is not None
            and os.path.realpath(str(Path(mfile).resolve().parent)) == os.path.realpath(str(_MODAL_SRC_DIR))
        )
        if is_local:
            pkg = "modal"
        else:
            if "ds41_modal" not in sys.modules:
                mod = types.ModuleType("ds41_modal")
                mod.__path__ = [str(_MODAL_SRC_DIR)]
                mod.__file__ = str(_MODAL_SRC_DIR / "__init__.py")
                mod.__package__ = "ds41_modal"
                sys.modules["ds41_modal"] = mod
            pkg = "ds41_modal"
    return (
        importlib.import_module(f"{pkg}._sdk"),
        importlib.import_module(f"{pkg}.config"),
        importlib.import_module(f"{pkg}.cost"),
        importlib.import_module(f"{pkg}.weights_io"),
        importlib.import_module(f"{pkg}.dsv41_model"),
    )


_sdk_mod, _cfg_mod, _cost_mod, _weights_io_mod, _dsv41_mod = _import_local_modal_submodules()
HAS_REAL_MODAL_SDK = _sdk_mod.HAS_REAL_MODAL_SDK
is_remote_launch_allowed = _sdk_mod.is_remote_launch_allowed
modal_sdk = _sdk_mod.modal_sdk

BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
DEFAULT_ADAPTER_VARIANT = _cfg_mod.DEFAULT_ADAPTER_VARIANT
DS41_ARCH = _cfg_mod.DS41_ARCH
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
L20_CACHE_MOUNT_PATH = _cfg_mod.L20_CACHE_MOUNT_PATH
L20_CACHE_VOLUME_NAME = _cfg_mod.L20_CACHE_VOLUME_NAME
RESULTS_MOUNT_PATH = _cfg_mod.RESULTS_MOUNT_PATH
RESULTS_VOLUME_NAME = _cfg_mod.RESULTS_VOLUME_NAME
TRAINING_CUDA_BASE_IMAGE = _cfg_mod.TRAINING_CUDA_BASE_IMAGE
WEIGHTS_MOUNT_PATH = _cfg_mod.WEIGHTS_MOUNT_PATH
WEIGHTS_VOLUME_NAME = _cfg_mod.WEIGHTS_VOLUME_NAME
assert_no_secrets = _cfg_mod.assert_no_secrets

enforce_budget_guardrails = _cost_mod.enforce_budget_guardrails
estimate_job_cost = _cost_mod.estimate_job_cost

RawSafetensorsIndex = _weights_io_mod.RawSafetensorsIndex
apply_workspace_entry_gate_torch = _weights_io_mod.apply_workspace_entry_gate_torch
dequantize_mxfp8_block_numpy = _weights_io_mod.dequantize_mxfp8_block_numpy

attach_dsv41_lora_hooks = _dsv41_mod.attach_dsv41_lora_hooks
build_dsv41_head_norm_torch = _dsv41_mod.build_dsv41_head_norm_torch
dsv41_empty_kv_state_torch = _dsv41_mod.dsv41_empty_kv_state_torch
dsv41_final_collapse_torch = _dsv41_mod.dsv41_final_collapse_torch
load_dsv41_config = _dsv41_mod.load_dsv41_config
load_dsv41_layer_torch = _dsv41_mod.load_dsv41_layer_torch

app = modal_sdk.App("ds41-probe-dspark")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

# Byte-identical base image to modal/train_sft.py for instant layer-cache hit
probe_image = (
    modal_sdk.Image.from_registry(TRAINING_CUDA_BASE_IMAGE, add_python="3.11")
    .entrypoint([])
    .uv_pip_install(
        "torch>=2.6.0",
        "tokenizers>=0.20.0",
        "safetensors>=0.4.5",
        "datasets>=3.0.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "huggingface_hub[hf_xet]>=1.0.0",
        "einops>=0.8.0",
        "numpy>=1.26.0",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NCCL_DEBUG": "WARN",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
results_volume = modal_sdk.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


def _load_safetensors_dir(directory: Path) -> Dict[str, Any]:
    from safetensors.torch import load_file

    tensors: Dict[str, Any] = {}
    if not directory.exists():
        return tensors
    for sf in sorted(directory.rglob("*.safetensors")):
        tensors.update(load_file(str(sf), device="cpu"))
    return tensors


@app.function(
    image=probe_image,
    gpu="H200:2",
    cpu=16.0,
    memory=196608,
    timeout=3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        RESULTS_MOUNT_PATH: results_volume,
    },
    secrets=[hf_secret],
)
def run_dspark_probe_remote(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    adapter_path: str = "",
    loop_depth: int = 2,
    max_seqs: int = 32,
    max_tokens_per_seq: int = 512,
    shard_index: int = 0,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file as load_safetensors

    t0 = time.monotonic()
    base_dir = Path(WEIGHTS_MOUNT_PATH) / "base" / BASE_MODEL_REVISION
    ad_dir = Path(adapter_path) if adapter_path else Path(WEIGHTS_MOUNT_PATH) / "adapters" / adapter_variant
    l20_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    out_dir = Path(RESULTS_MOUNT_PATH) / "dspark_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load adapter config & weights
    loop_cfg = json.loads((ad_dir / "loop.json").read_text(encoding="utf-8"))
    lora_scale = float(loop_cfg.get("lora_scale", 2.0))
    delta_rms_match = bool(loop_cfg.get("delta_rms_match", False))
    entry_tensors = load_safetensors(str(ad_dir / "entry.safetensors"), device="cpu")
    core_lora_tensors = _load_safetensors_dir(ad_dir / "core")
    coda_lora_tensors = _load_safetensors_dir(ad_dir / "coda")
    print(
        f"[probe] Loaded adapter {ad_dir}: lora_scale={lora_scale}, "
        f"entry={len(entry_tensors)}, core={len(core_lora_tensors)}, coda={len(coda_lora_tensors)}",
        flush=True,
    )

    num_devices = max(1, torch.cuda.device_count())
    devices = [f"cuda:{i}" for i in range(num_devices)]
    compute_dtype = torch.bfloat16
    model_cfg = load_dsv41_config(base_dir)
    raw_index = RawSafetensorsIndex(base_dir, max_cached_shards=2)

    consumer_start = DS41_ARCH.consumer_start  # 21
    consumer_end = DS41_ARCH.consumer_end      # 39
    consumer_indices = list(range(consumer_start, consumer_end + 1))

    layers: Dict[int, Any] = {}
    layer_device: Dict[int, str] = {}
    head_device = devices[-1]
    try:
        for pos, layer_idx in enumerate(consumer_indices):
            dev = devices[(pos * len(devices)) // len(consumer_indices)]
            layer_device[layer_idx] = dev
            layer_mod, _ = load_dsv41_layer_torch(
                raw_index, layer_idx, model_cfg, device=dev, dtype=compute_dtype
            )
            layer_mod.eval()
            for p in layer_mod.parameters():
                p.requires_grad_(False)
            layers[layer_idx] = layer_mod

        final_norm_w, lm_head = build_dsv41_head_norm_torch(
            raw_index, device=head_device, dtype=compute_dtype
        )

        # Load real mtp.0.main_proj + mtp.0.main_norm from shard 44
        main_proj_w = raw_index.read_linear_dequant_torch(
            "mtp.0.main_proj", device=head_device, dtype=compute_dtype
        )
        main_norm_w = raw_index.read_tensor_torch(
            "mtp.0.main_norm.weight", device=head_device, dtype=torch.float32
        )
    finally:
        raw_index.close()

    t_loaded = time.monotonic() - t0
    print(
        f"[probe] Loaded L{consumer_start}-L{consumer_end} + head + mtp.0.main_proj "
        f"{tuple(main_proj_w.shape)} in {t_loaded:.1f}s",
        flush=True,
    )

    # Read L0-L20 cached shard
    l20_shards = sorted(p for p in l20_dir.iterdir() if p.suffix in (".safetensors", ".npz"))
    shard_path = l20_shards[shard_index % len(l20_shards)]
    if shard_path.suffix == ".safetensors":
        loaded = load_safetensors(str(shard_path), device="cpu")
        l20_states = loaded["l20_states"]
        input_ids = loaded["input_ids"]
        sample_offsets = loaded["sample_offsets"]
        l20_pre_all = loaded.get("l20_pre")
        l20_skv_all = loaded.get("l20_shared_kv")
        l20_ik_all = loaded.get("l20_index_keys")
        l20_sel_all = loaded.get("l20_selected")
        l20_cand_all = loaded.get("l20_candidates")
    else:
        npz = np.load(shard_path)
        l20_states = torch.from_numpy(npz["l20_states"])
        input_ids = torch.from_numpy(npz["input_ids"])
        sample_offsets = torch.from_numpy(npz["sample_offsets"])
        l20_pre_all = torch.from_numpy(npz["l20_pre"]) if "l20_pre" in npz.files else None
        l20_skv_all = torch.from_numpy(npz["l20_shared_kv"]) if "l20_shared_kv" in npz.files else None
        l20_ik_all = torch.from_numpy(npz["l20_index_keys"]) if "l20_index_keys" in npz.files else None
        l20_sel_all = torch.from_numpy(npz["l20_selected"]) if "l20_selected" in npz.files else None
        l20_cand_all = torch.from_numpy(npz["l20_candidates"]) if "l20_candidates" in npz.files else None

    target_layers = (37, 38, 39)

    def _run_range(h, pre, skv, ik, sel, cand, s_idx, e_idx, taps: Optional[Dict[int, Any]] = None):
        for l_idx in range(s_idx, e_idx + 1):
            dev = layer_device[l_idx]
            h = h.to(device=dev, dtype=compute_dtype, non_blocking=True)
            pre = pre.to(device=dev, dtype=torch.float32, non_blocking=True)
            skv = skv.to(device=dev, dtype=compute_dtype, non_blocking=True)
            ik = ik.to(device=dev, dtype=compute_dtype, non_blocking=True)
            sel = sel.to(device=dev, dtype=torch.int32, non_blocking=True)
            cand = cand.to(device=dev, dtype=torch.uint8, non_blocking=True)
            # Hyperflare PreparedFeedbackCapture taps incoming residual BEFORE layer index
            if taps is not None and l_idx in taps:
                taps[l_idx] = h[0].float().mean(dim=1).to(device=head_device)
            h, pre, skv, ik, sel, cand = layers[l_idx](
                h, pre, skv, ik, sel, cand, select_index=True
            )
        return h, pre, skv, ik, sel, cand

    def _project_dspark_ctx(taps_dict: Dict[int, Any]) -> Any:
        # Exact Hyperflare DSpark context: concat([L37, L38, L39]) -> main_proj -> main_norm
        cat = torch.cat([taps_dict[37], taps_dict[38], taps_dict[39]], dim=-1).to(dtype=compute_dtype)
        proj = F.linear(cat, main_proj_w)  # [S, 5120]
        pf = proj.float()
        rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + float(model_cfg.rms_norm_eps))
        return pf * rms * main_norm_w

    num_avail = int(sample_offsets.numel() - 1)
    # Sample evenly across the shard so all domains (coding, tool_use, json, prose) are covered
    step_stride = max(1, num_avail // max(1, max_seqs))
    chosen_seqs = list(range(0, num_avail, step_stride))[:max_seqs]

    accum = {
        "tokens": 0,
        "top1_match": 0.0,
        "top5_hit": 0.0,
        "tv_overlap": 0.0,
        "kl_loop_to_stock": 0.0,
        "ce_stock": 0.0,
        "ce_loop": 0.0,
        "ctx_cos": 0.0,
        "ctx_rel_l2": 0.0,
        "l39_cos": 0.0,
        "tap_cos": {37: 0.0, 38: 0.0, 39: 0.0},
        "tap_rel_l2": {37: 0.0, 38: 0.0, 39: 0.0},
    }

    dev0 = layer_device[consumer_start]
    with torch.inference_mode():
        for idx_i, s_i in enumerate(chosen_seqs):
            s0 = int(sample_offsets[s_i].item())
            s1 = min(int(sample_offsets[s_i + 1].item()), s0 + max_tokens_per_seq)
            if s1 - s0 < 8:
                continue
            seq_len = s1 - s0
            seq_l20 = l20_states[s0:s1]
            seq_ids = input_ids[s0:s1].to(device=head_device, dtype=torch.long)

            if seq_l20.ndim == 3:
                h0 = seq_l20.unsqueeze(0).to(device=dev0, dtype=compute_dtype)
            else:
                h0 = seq_l20.unsqueeze(0).unsqueeze(2).expand(1, seq_len, model_cfg.hc_mult, -1).contiguous().to(device=dev0, dtype=compute_dtype)
            pre0 = (
                l20_pre_all[s0:s1].unsqueeze(0).to(device=dev0, dtype=torch.float32)
                if l20_pre_all is not None
                else torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev0).view(1, 1, 4).expand(1, seq_len, 4).contiguous()
            )
            e_skv, e_ik, e_sel, e_cand = dsv41_empty_kv_state_torch(1, seq_len, model_cfg, device=dev0, dtype=compute_dtype)
            skv0 = l20_skv_all[s0:s1].unsqueeze(0).to(device=dev0, dtype=compute_dtype) if l20_skv_all is not None else e_skv
            ik0 = l20_ik_all[s0:s1].unsqueeze(0).to(device=dev0, dtype=compute_dtype) if l20_ik_all is not None else e_ik
            sel0 = l20_sel_all[s0:s1].unsqueeze(0).to(device=dev0, dtype=torch.int32) if l20_sel_all is not None else e_sel
            cand0 = l20_cand_all[s0:s1].unsqueeze(0).to(device=dev0, dtype=torch.uint8) if l20_cand_all is not None else e_cand

            # Shared L21..L23 anchor + Pass 0 through L24..L35 (base weights)
            anchor_h, anchor_pre, skv_a, ik_a, sel_a, cand_a = _run_range(
                h0, pre0, skv0, ik0, sel0, cand0, consumer_start, DS41_ARCH.loop_core_start - 1
            )
            h_p0, pre_p0, skv_p0, ik_p0, sel_p0, cand_p0 = _run_range(
                anchor_h.clone(), anchor_pre, skv_a, ik_a, sel_a, cand_a,
                DS41_ARCH.loop_core_start, DS41_ARCH.loop_core_end
            )

            # ---- Stock T=1 Coda (L36..L39, zero adapters) ----
            taps_stock: Dict[int, Any] = {37: None, 38: None, 39: None}
            h_st, pre_st, _, _, _, _ = _run_range(
                h_p0.clone(), pre_p0, skv_p0, ik_p0, sel_p0, cand_p0,
                DS41_ARCH.coda_start, consumer_end, taps=taps_stock
            )
            h_st_c = dsv41_final_collapse_torch(
                h_st.to(head_device, compute_dtype), pre_st.to(head_device, torch.float32),
                final_norm_w, eps=model_cfg.rms_norm_eps
            )[0]  # [S, 5120]
            logits_st = lm_head(h_st_c[:-1]).float()  # [S-1, V]
            ctx_st = _project_dspark_ctx(taps_stock)[:-1]

            # ---- R5-A@300 T=2 (Pass 1 with EntryGate + Core LoRA, then Coda LoRA) ----
            core_hooks: List[Any] = []
            coda_hooks: List[Any] = []
            try:
                for l_idx in range(DS41_ARCH.loop_core_start, DS41_ARCH.loop_core_end + 1):
                    core_hooks.extend(
                        attach_dsv41_lora_hooks(
                            layers[l_idx], l_idx, core_lora_tensors,
                            lora_scale=lora_scale, device=layer_device[l_idx], dtype=compute_dtype
                        )
                    )
                for l_idx in range(DS41_ARCH.coda_start, consumer_end + 1):
                    coda_hooks.extend(
                        attach_dsv41_lora_hooks(
                            layers[l_idx], l_idx, coda_lora_tensors,
                            lora_scale=lora_scale, device=layer_device[l_idx], dtype=compute_dtype
                        )
                    )
                h_lp = h_p0.clone()
                for p_idx in range(1, loop_depth):
                    h_lp = apply_workspace_entry_gate_torch(
                        anchor_h.to(h_lp.device), h_lp, entry_tensors,
                        pass_idx=p_idx, delta_rms_match=delta_rms_match
                    )
                    h_lp, pre_lp, skv_lp, ik_lp, sel_lp, cand_lp = _run_range(
                        h_lp, anchor_pre, skv_a, ik_a, sel_a, cand_a,
                        DS41_ARCH.loop_core_start, DS41_ARCH.loop_core_end
                    )
                taps_loop: Dict[int, Any] = {37: None, 38: None, 39: None}
                h_lp, pre_lp, _, _, _, _ = _run_range(
                    h_lp, pre_lp, skv_lp, ik_lp, sel_lp, cand_lp,
                    DS41_ARCH.coda_start, consumer_end, taps=taps_loop
                )
            finally:
                for hk in core_hooks:
                    hk.remove()
                for hk in coda_hooks:
                    hk.remove()

            h_lp_c = dsv41_final_collapse_torch(
                h_lp.to(head_device, compute_dtype), pre_lp.to(head_device, torch.float32),
                final_norm_w, eps=model_cfg.rms_norm_eps
            )[0]
            logits_lp = lm_head(h_lp_c[:-1]).float()
            ctx_lp = _project_dspark_ctx(taps_loop)[:-1]

            # Metrics over S-1 positions
            n_pos = int(logits_st.shape[0])
            tgt = seq_ids[1:]
            log_p_st = F.log_softmax(logits_st, dim=-1)
            log_p_lp = F.log_softmax(logits_lp, dim=-1)
            p_st = log_p_st.exp()
            p_lp = log_p_lp.exp()

            top1_st = logits_st.argmax(dim=-1)
            top1_lp = logits_lp.argmax(dim=-1)
            top5_st = logits_st.topk(5, dim=-1).indices

            top1_m = (top1_st == top1_lp).float().sum().item()
            top5_m = (top5_st == top1_lp.unsqueeze(-1)).any(dim=-1).float().sum().item()
            tv_ov = torch.minimum(p_st, p_lp).sum(dim=-1).sum().item()
            kl_val = (p_lp * (log_p_lp - log_p_st)).sum(dim=-1).clamp(min=0.0).sum().item()
            ce_st = F.cross_entropy(logits_st, tgt, reduction="sum").item()
            ce_lp = F.cross_entropy(logits_lp, tgt, reduction="sum").item()

            ctx_cos = F.cosine_similarity(ctx_st, ctx_lp, dim=-1).sum().item()
            ctx_rel = ((ctx_lp - ctx_st).norm(dim=-1) / (ctx_st.norm(dim=-1) + 1e-6)).sum().item()
            l39_cos = F.cosine_similarity(h_st_c[:-1].float(), h_lp_c[:-1].float(), dim=-1).sum().item()

            accum["tokens"] += n_pos
            accum["top1_match"] += top1_m
            accum["top5_hit"] += top5_m
            accum["tv_overlap"] += tv_ov
            accum["kl_loop_to_stock"] += kl_val
            accum["ce_stock"] += ce_st
            accum["ce_loop"] += ce_lp
            accum["ctx_cos"] += ctx_cos
            accum["ctx_rel_l2"] += ctx_rel
            accum["l39_cos"] += l39_cos
            for tl in target_layers:
                a_t = taps_stock[tl][:-1]
                b_t = taps_loop[tl][:-1]
                accum["tap_cos"][tl] += F.cosine_similarity(a_t, b_t, dim=-1).sum().item()
                accum["tap_rel_l2"][tl] += ((b_t - a_t).norm(dim=-1) / (a_t.norm(dim=-1) + 1e-6)).sum().item()

            if (idx_i + 1) % 4 == 0 or (idx_i + 1) == len(chosen_seqs):
                n = max(1, accum["tokens"])
                print(
                    f"[probe] seq {idx_i + 1}/{len(chosen_seqs)} ({n} tok) | "
                    f"top1={accum['top1_match']/n:.4f} tv_overlap={accum['tv_overlap']/n:.4f} "
                    f"ctx_cos={accum['ctx_cos']/n:.4f} l39_cos={accum['l39_cos']/n:.4f} "
                    f"ce_st={accum['ce_stock']/n:.4f} ce_lp={accum['ce_loop']/n:.4f}",
                    flush=True,
                )

    n = max(1, accum["tokens"])
    tv = accum["tv_overlap"] / n
    top1 = accum["top1_match"] / n
    ctx_cos_mean = accum["ctx_cos"] / n
    # Expected K=5 chain retention factor relative to Stock DSpark (upper bound from target overlap)
    est_k5_chain_retention = sum(tv**k for k in range(1, 6)) / 5.0
    needs_distill = (tv < 0.85) or (ctx_cos_mean < 0.94)

    summary = {
        "status": "ok",
        "adapter_variant": adapter_variant,
        "adapter_dir": str(ad_dir),
        "loop_depth": loop_depth,
        "shard_file": shard_path.name,
        "sequences_evaluated": len(chosen_seqs),
        "tokens_evaluated": n,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "next_token_metrics": {
            "top1_agreement_stock_vs_loop": round(top1, 4),
            "top5_hit_loop_in_stock": round(accum["top5_hit"] / n, 4),
            "tv_overlap_spec_accept_bound": round(tv, 4),
            "kl_loop_to_stock": round(accum["kl_loop_to_stock"] / n, 4),
            "ce_stock_t1": round(accum["ce_stock"] / n, 4),
            "ce_loop_t2": round(accum["ce_loop"] / n, 4),
            "ce_delta": round((accum["ce_loop"] - accum["ce_stock"]) / n, 4),
        },
        "dspark_hidden_metrics": {
            "dspark_main_proj_ctx_cosine": round(ctx_cos_mean, 4),
            "dspark_main_proj_ctx_rel_l2": round(accum["ctx_rel_l2"] / n, 4),
            "l39_collapsed_cosine": round(accum["l39_cos"] / n, 4),
            "tap_layer_cosine": {str(k): round(v / n, 4) for k, v in accum["tap_cos"].items()},
            "tap_layer_rel_l2": {str(k): round(v / n, 4) for k, v in accum["tap_rel_l2"].items()},
            "est_k5_stock_retention_factor": round(est_k5_chain_retention, 4),
        },
        "recommendation": (
            "DISTILL_REAL_MTP_NEEDED" if needs_distill else "STOCK_DSPARK_HIGH_COMPATIBILITY"
        ),
    }
    assert_no_secrets(summary, context="dspark_probe_summary")
    out_file = out_dir / f"{adapter_variant}_t{loop_depth}_dspark_probe.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    results_volume.commit()
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe real DSpark compatibility on R5-A@300 (T=2).")
    p.add_argument("--adapter-variant", default=DEFAULT_ADAPTER_VARIANT)
    p.add_argument("--adapter-path", default="")
    p.add_argument("--loop-depth", type=int, default=2, choices=(1, 2, 3))
    p.add_argument("--max-seqs", type=int, default=32)
    p.add_argument("--max-tokens-per-seq", type=int, default=512)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--prior-tier-spend-usd", type=float, default=216.0)
    p.add_argument("--max-budget-usd", type=float, default=15.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    est = estimate_job_cost(
        job_name=f"probe_dspark_{args.adapter_variant}",
        tier=1,
        gpu_type="H200",
        num_gpus=2,
        wall_hours=0.25,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(est, dry_run=args.dry_run)
    print(json.dumps({"dry_run": args.dry_run, "cost_estimate": est.to_dict(), "args": vars(args)}, indent=2))
    if args.dry_run:
        return 0
    if not is_remote_launch_allowed():
        raise RuntimeError("Set DS41_ALLOW_PAID_MODAL=1 to run remote DSpark probe.")
    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        res = run_dspark_probe_remote.remote(
            adapter_variant=args.adapter_variant,
            adapter_path=args.adapter_path,
            loop_depth=args.loop_depth,
            max_seqs=args.max_seqs,
            max_tokens_per_seq=args.max_tokens_per_seq,
            shard_index=args.shard_index,
        )
    print(json.dumps(res, indent=2))
    return 0


@app.local_entrypoint()
def modal_entrypoint(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    adapter_path: str = "",
    loop_depth: int = 2,
    max_seqs: int = 32,
    max_tokens_per_seq: int = 512,
    shard_index: int = 0,
    prior_tier_spend_usd: float = 216.0,
    max_budget_usd: float = 15.0,
    dry_run: bool = False,
) -> None:
    argv = [
        "--adapter-variant", adapter_variant,
        "--loop-depth", str(loop_depth),
        "--max-seqs", str(max_seqs),
        "--max-tokens-per-seq", str(max_tokens_per_seq),
        "--shard-index", str(shard_index),
        "--prior-tier-spend-usd", str(prior_tier_spend_usd),
        "--max-budget-usd", str(max_budget_usd),
    ]
    if adapter_path:
        argv.extend(["--adapter-path", adapter_path])
    if dry_run:
        argv.append("--dry-run")
    rc = main(argv, in_modal_run=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
