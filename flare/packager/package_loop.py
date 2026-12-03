"""Flare Kitchen Packager: validate, bundle, optionally merge Coda, and sign loop packages.

Produces a complete NVIDIA Flare runtime package directory:
    <output_dir>/
    ├── model.safetensors               # Metadata-only Flare manifest + Ed25519 signature group
    ├── loop.json                       # Canonical normalized loop adapter config
    ├── flare-publisher-local.json      # Public verification profile array (32 u8 ints)
    ├── trust.toml                      # Offline trust-store approval entry
    ├── weights/
    │   ├── entry.safetensors           # Zero-init workspace EntryGate
    │   ├── core.safetensors            # L24-L35 Core LoRA (+ optional Tier 2 router biases)
    │   ├── coda.safetensors            # (dual mode) L36-L39 Coda side-branch LoRA
    │   ├── coda_merged.safetensors     # (merge mode) L36-L39 base + folded Coda delta
    │   └── dspark_mtp.safetensors      # (optional) Distilled DSpark K=7 MTP draft head
    └── deployments/
        ├── graph_t1.json               # (dual mode only) 40-layer bit-exact stock CUDA graph
        ├── graph_t2.json               # 52-layer unrolled T=2 CUDA graph
        └── graph_t3.json               # 64-layer unrolled T=3 CUDA graph (Tier 2 ready)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..reference.config import DS41ModelConfig, LoopAdapterConfig
from ..reference.cuda_graph import DEFAULT_BATCH_LADDER, compile_unrolled_graph
from ..reference.loop_engine import DS41BaseWeights, LoopAdapterWeights
from .safetensors_io import (
    read_safetensors,
    read_safetensors_header,
    write_metadata_only_manifest,
    write_safetensors,
)
from .signing import (
    ed25519_sign,
    ed25519_verify,
    public_key_from_seed,
    validate_publisher_profiles,
    write_publisher_keys_json,
    write_trust_toml,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_adapter_directory(
    adapter_dir: Path,
    adapter: LoopAdapterWeights,
    bf16: bool = False,
) -> Path:
    """Export an in-memory `LoopAdapterWeights` into upstream `sliderforthewin` directory layout:
    `loop.json`, `entry.safetensors`, `core/adapter_model.safetensors`, `coda/adapter_model.safetensors`,
    and optional `dspark_mtp_distilled.safetensors`.
    """
    adapter_dir = Path(adapter_dir)
    (adapter_dir / adapter.config.core_dir).mkdir(parents=True, exist_ok=True)
    (adapter_dir / adapter.config.coda_dir).mkdir(parents=True, exist_ok=True)

    (adapter_dir / "loop.json").write_text(adapter.config.to_json(), encoding="utf-8")

    entry_tensors: Dict[str, np.ndarray] = {
        "entry_gate.gamma_gate": adapter.entry_gate.gamma_gate,
        "entry_gate.norm_weight": adapter.entry_gate.norm_weight,
    }
    if adapter.entry_gate.pass_step_embeddings is not None:
        entry_tensors["entry_gate.pass_step_embeddings"] = adapter.entry_gate.pass_step_embeddings
    write_safetensors(
        adapter_dir / adapter.config.entry_file,
        entry_tensors,
        metadata={"component": "entry_gate", "adapter_id": adapter.config.adapter_id},
        bf16_keys=set(entry_tensors.keys()) if bf16 else None,
    )

    core_tensors: Dict[str, np.ndarray] = {}
    for layer_idx, mods in sorted(adapter.core_loras.items()):
        for mod_name, pair in sorted(mods.items()):
            prefix = f"model.layers.{layer_idx}.{mod_name}"
            core_tensors[f"{prefix}.lora_A.weight"] = pair.a
            core_tensors[f"{prefix}.lora_B.weight"] = pair.b
    for (layer_idx, pass_idx), bias in sorted(adapter.router_biases.items()):
        core_tensors[f"model.layers.{layer_idx}.mlp.gate.pass_{pass_idx}_bias"] = bias
    write_safetensors(
        adapter_dir / adapter.config.core_dir / "adapter_model.safetensors",
        core_tensors,
        metadata={
            "component": "core",
            "rank": str(adapter.config.core_lora_rank),
            "alpha": str(adapter.config.core_lora_alpha),
        },
        bf16_keys=set(core_tensors.keys()) if bf16 else None,
    )

    coda_tensors: Dict[str, np.ndarray] = {}
    for layer_idx, mods in sorted(adapter.coda_loras.items()):
        for mod_name, pair in sorted(mods.items()):
            prefix = f"model.layers.{layer_idx}.{mod_name}"
            coda_tensors[f"{prefix}.lora_A.weight"] = pair.a
            coda_tensors[f"{prefix}.lora_B.weight"] = pair.b
    write_safetensors(
        adapter_dir / adapter.config.coda_dir / "adapter_model.safetensors",
        coda_tensors,
        metadata={
            "component": "coda",
            "rank": str(adapter.config.coda_lora_rank),
            "alpha": str(adapter.config.coda_lora_alpha),
        },
        bf16_keys=set(coda_tensors.keys()) if bf16 else None,
    )

    if adapter.distilled_dspark_proj is not None:
        mtp_file = adapter.config.dspark_mtp_weights_file or "dspark_mtp_distilled.safetensors"
        write_safetensors(
            adapter_dir / mtp_file,
            {"dspark_mtp.draft_proj.weight": adapter.distilled_dspark_proj},
            metadata={"component": "dspark_mtp_distilled"},
            bf16_keys={"dspark_mtp.draft_proj.weight"} if bf16 else None,
        )

    return adapter_dir


def _collect_safetensors_in_dir(directory: Path) -> Dict[str, np.ndarray]:
    merged: Dict[str, np.ndarray] = {}
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {directory}")
    for f in files:
        tensors, _ = read_safetensors(f)
        for k, v in tensors.items():
            if k in merged:
                raise ValueError(f"Duplicate tensor key {k!r} across {directory}")
            merged[k] = v
    return merged


def validate_adapter_directory(
    adapter_dir: Path,
    model_cfg: Optional[DS41ModelConfig] = None,
) -> Tuple[LoopAdapterConfig, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Validate an upstream loop adapter directory (`loop.json`, `entry.safetensors`, `core/`, `coda/`)."""
    adapter_dir = Path(adapter_dir)
    loop_json_path = adapter_dir / "loop.json"
    if not loop_json_path.is_file():
        raise FileNotFoundError(f"Missing loop.json in {adapter_dir}")
    adapter_cfg = LoopAdapterConfig.from_file(loop_json_path)

    entry_path = adapter_dir / adapter_cfg.entry_file
    if not entry_path.is_file():
        raise FileNotFoundError(f"Missing entry weights {entry_path}")
    entry_tensors, _ = read_safetensors(entry_path)
    if "entry_gate.gamma_gate" not in entry_tensors:
        raise ValueError("entry.safetensors missing required tensor 'entry_gate.gamma_gate'")
    gamma = entry_tensors["entry_gate.gamma_gate"]
    expected_shape = (adapter_cfg.n_streams, adapter_cfg.hidden_size)
    if tuple(gamma.shape) != expected_shape:
        raise ValueError(
            f"entry_gate.gamma_gate shape {tuple(gamma.shape)} != expected {expected_shape}"
        )

    core_tensors = _collect_safetensors_in_dir(adapter_dir / adapter_cfg.core_dir)
    coda_tensors = _collect_safetensors_in_dir(adapter_dir / adapter_cfg.coda_dir)

    # Validate layer ranges inside core/ and coda/
    for name in core_tensors:
        if name.startswith("model.layers."):
            layer_idx = int(name.split(".")[2])
            if not (adapter_cfg.core_start_layer <= layer_idx <= adapter_cfg.core_end_layer):
                raise ValueError(
                    f"Core tensor {name!r} targets layer {layer_idx}, outside L{adapter_cfg.core_start_layer}-L{adapter_cfg.core_end_layer}"
                )
    for name in coda_tensors:
        if name.startswith("model.layers."):
            layer_idx = int(name.split(".")[2])
            if not (adapter_cfg.coda_start_layer <= layer_idx <= adapter_cfg.coda_end_layer):
                raise ValueError(
                    f"Coda tensor {name!r} targets layer {layer_idx}, outside L{adapter_cfg.coda_start_layer}-L{adapter_cfg.coda_end_layer}"
                )

    mtp_tensors: Optional[Dict[str, np.ndarray]] = None
    if adapter_cfg.dspark_mtp_distilled:
        mtp_file = adapter_cfg.dspark_mtp_weights_file or "dspark_mtp_distilled.safetensors"
        mtp_path = adapter_dir / mtp_file
        if not mtp_path.is_file():
            raise FileNotFoundError(f"dspark_mtp_distilled=True but missing {mtp_path}")
        mtp_tensors, _ = read_safetensors(mtp_path)

    if model_cfg is not None:
        model_cfg.validate()
        if adapter_cfg.hidden_size != model_cfg.hidden_size:
            raise ValueError(
                f"Adapter hidden_size={adapter_cfg.hidden_size} != model hidden_size={model_cfg.hidden_size}"
            )
    return adapter_cfg, entry_tensors, core_tensors, coda_tensors, mtp_tensors


def merge_coda_lora_into_base_tensors(
    base_coda_tensors: Mapping[str, np.ndarray],
    coda_lora_tensors: Mapping[str, np.ndarray],
    scale: float,
) -> Dict[str, np.ndarray]:
    """Fold Coda LoRA (`L36-L39`) `ΔW = scale * (B @ A)` directly into base weight matrices."""
    merged: Dict[str, np.ndarray] = {
        k: np.array(v, dtype=np.float32, copy=True) for k, v in base_coda_tensors.items()
    }
    lora_prefixes = sorted(
        {
            k[: -len(".lora_A.weight")]
            for k in coda_lora_tensors
            if k.endswith(".lora_A.weight")
        }
    )
    for prefix in lora_prefixes:
        a = coda_lora_tensors[f"{prefix}.lora_A.weight"].astype(np.float32)
        b = coda_lora_tensors[f"{prefix}.lora_B.weight"].astype(np.float32)
        base_key = f"{prefix}.weight"
        if base_key not in merged:
            raise KeyError(
                f"Cannot merge Coda LoRA {prefix!r}: base tensor {base_key!r} not provided"
            )
        delta = (b @ a) * np.float32(scale)
        if merged[base_key].shape != delta.shape:
            raise ValueError(
                f"Shape mismatch merging {base_key}: base {merged[base_key].shape} vs delta {delta.shape}"
            )
        merged[base_key] = (merged[base_key] + delta).astype(np.float32)
    return merged


def extract_base_coda_tensors(base_weights: DS41BaseWeights) -> Dict[str, np.ndarray]:
    """Serialize `L36-L39` base projection weights for Kitchen Coda-merge packaging."""
    out: Dict[str, np.ndarray] = {}
    for layer_idx in base_weights.config.coda_layers:
        lw = base_weights.layers[layer_idx]
        prefix = f"model.layers.{layer_idx}"
        out[f"{prefix}.self_attn.q_proj.weight"] = lw.q_proj
        out[f"{prefix}.self_attn.k_proj.weight"] = lw.k_proj
        out[f"{prefix}.self_attn.v_proj.weight"] = lw.v_proj
        out[f"{prefix}.self_attn.o_proj.weight"] = lw.o_proj
        out[f"{prefix}.mlp.shared_experts.gate_proj.weight"] = lw.shared_gate
        out[f"{prefix}.mlp.shared_experts.up_proj.weight"] = lw.shared_up
        out[f"{prefix}.mlp.shared_experts.down_proj.weight"] = lw.shared_down
    return out


@dataclass(frozen=True)
class PackagedBundle:
    output_dir: Path
    manifest_path: Path
    publisher_keys_path: Path
    trust_store_path: Path
    coda_mode: str
    payload_files: List[str]
    signature_hex: str


def build_canonical_signing_payload(metadata: Mapping[str, str]) -> str:
    """Canonical sorted `key=value` string signed by Ed25519 (matches Rust `helios-loop`)."""
    lines = [
        f"{k}={v}"
        for k, v in sorted(metadata.items())
        if not k.startswith("flare.signature.")
    ]
    return "\n".join(lines)


def package_loop_runtime(
    adapter_dir: Path,
    output_dir: Path,
    signing_seed: bytes,
    publisher_name: str = "Local Looped Flare Publisher",
    publisher_namespace: str = "local-loop-dev",
    coda_mode: str = "dual",
    model_cfg: Optional[DS41ModelConfig] = None,
    base_coda_tensors: Optional[Mapping[str, np.ndarray]] = None,
    batch_ladder: Sequence[int] = DEFAULT_BATCH_LADDER,
    development: bool = True,
) -> PackagedBundle:
    """Validate, bundle, and Ed25519-sign a Flare looped runtime package."""
    if coda_mode not in ("dual", "merge"):
        raise ValueError(f"coda_mode must be 'dual' or 'merge', got {coda_mode!r}")

    adapter_cfg, entry_t, core_t, coda_t, mtp_t = validate_adapter_directory(
        adapter_dir, model_cfg=model_cfg
    )
    effective_model_cfg = model_cfg or DS41ModelConfig(
        hidden_size=adapter_cfg.hidden_size,
        num_heads=40 if adapter_cfg.hidden_size == 5120 else max(1, adapter_cfg.hidden_size // 4),
        head_dim=128 if adapter_cfg.hidden_size == 5120 else 4,
    )
    effective_adapter_cfg = LoopAdapterConfig.from_dict(
        {**adapter_cfg.to_dict(), "coda_mode": coda_mode}
    )

    output_dir = Path(output_dir)
    weights_dir = output_dir / "weights"
    deploy_dir = output_dir / "deployments"
    weights_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    payload_rel_paths: List[str] = []

    # 1. Write normalized loop.json
    loop_json_out = output_dir / "loop.json"
    loop_json_out.write_text(effective_adapter_cfg.to_json(), encoding="utf-8")
    payload_rel_paths.append("loop.json")

    # 2. Write weights/ payloads
    write_safetensors(weights_dir / "entry.safetensors", entry_t)
    payload_rel_paths.append("weights/entry.safetensors")

    write_safetensors(weights_dir / "core.safetensors", core_t)
    payload_rel_paths.append("weights/core.safetensors")

    if coda_mode == "dual":
        write_safetensors(weights_dir / "coda.safetensors", coda_t)
        payload_rel_paths.append("weights/coda.safetensors")
    else:
        if base_coda_tensors is None:
            raise ValueError(
                "coda_mode='merge' requires base_coda_tensors (L36-L39 base weights) to fold Coda LoRA"
            )
        merged_coda = merge_coda_lora_into_base_tensors(
            base_coda_tensors, coda_t, scale=effective_adapter_cfg.coda_lora_scale
        )
        write_safetensors(weights_dir / "coda_merged.safetensors", merged_coda)
        payload_rel_paths.append("weights/coda_merged.safetensors")

    if mtp_t is not None:
        write_safetensors(weights_dir / "dspark_mtp.safetensors", mtp_t)
        payload_rel_paths.append("weights/dspark_mtp.safetensors")

    # 3. Export static CUDA graph specs under deployments/
    depths = (
        list(range(1, effective_adapter_cfg.max_loop_depth + 1))
        if coda_mode == "dual"
        else list(range(2, effective_adapter_cfg.max_loop_depth + 1))
    )
    for depth_t in depths:
        spec = compile_unrolled_graph(
            effective_model_cfg,
            effective_adapter_cfg,
            loop_depth=depth_t,
            batch_ladder=batch_ladder,
        )
        rel = f"deployments/graph_t{depth_t}.json"
        (output_dir / rel).write_text(spec.to_json(), encoding="utf-8")
        payload_rel_paths.append(rel)

    # 4. Build metadata-only manifest + payload SHA-256 digests + Ed25519 signature
    metadata: Dict[str, str] = {
        "flare.format.version": "1",
        "flare.base.repo": effective_adapter_cfg.base_flare_repo,
        "flare.base.revision": effective_adapter_cfg.base_flare_revision,
        "flare.served_model": "DeepSeek-V4.1-Flash",
        "flare.publisher.name": publisher_name,
        "flare.publisher.namespace": publisher_namespace,
        "flare.loop.adapter_id": effective_adapter_cfg.adapter_id,
        "flare.loop.coda_mode": coda_mode,
        "flare.loop.default_depth": str(effective_adapter_cfg.default_loop_depth),
        "flare.loop.max_depth": str(effective_adapter_cfg.max_loop_depth),
        "flare.loop.swa_window": str(effective_adapter_cfg.swa_window),
        "flare.loop.core_layers": f"{effective_adapter_cfg.core_start_layer}-{effective_adapter_cfg.core_end_layer}",
        "flare.loop.coda_layers": f"{effective_adapter_cfg.coda_start_layer}-{effective_adapter_cfg.coda_end_layer}",
        "flare.loop.loopcd_omega": f"{effective_adapter_cfg.loopcd_omega:.6f}",
        "flare.loop.dspark_mtp_distilled": "true" if mtp_t is not None else "false",
    }
    for rel in sorted(payload_rel_paths):
        metadata[f"flare.payload.sha256.{rel}"] = _sha256_file(output_dir / rel)

    canonical_payload = build_canonical_signing_payload(metadata)
    sig_bytes = ed25519_sign(signing_seed, canonical_payload.encode("utf-8"))
    sig_hex = sig_bytes.hex()
    metadata["flare.signature.algorithm"] = "ed25519"
    metadata["flare.signature.canonical_payload"] = canonical_payload
    metadata["flare.signature.ed25519"] = sig_hex

    manifest_path = output_dir / "model.safetensors"
    write_metadata_only_manifest(manifest_path, metadata=metadata)

    # 5. Write public publisher profile (`flare-publisher-local.json`) and offline `trust.toml`
    pub_key = public_key_from_seed(signing_seed)
    pub_keys_path = write_publisher_keys_json(
        output_dir / "flare-publisher-local.json",
        name=publisher_name,
        namespace=publisher_namespace,
        public_key=pub_key,
        development=development,
    )
    trust_path = write_trust_toml(
        output_dir / "trust.toml",
        namespace=publisher_namespace,
        public_key=pub_key,
    )

    return PackagedBundle(
        output_dir=output_dir,
        manifest_path=manifest_path,
        publisher_keys_path=pub_keys_path,
        trust_store_path=trust_path,
        coda_mode=coda_mode,
        payload_files=sorted(payload_rel_paths),
        signature_hex=sig_hex,
    )


def verify_loop_runtime_package(
    manifest_path: Path,
    publisher_keys_path: Path,
    trust_store_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Verify a Flare looped runtime package manifest, Ed25519 signature, and payload hashes."""
    manifest_path = Path(manifest_path)
    pub_data = json.loads(Path(publisher_keys_path).read_text(encoding="utf-8"))
    publishers = validate_publisher_profiles(pub_data)

    _, meta, _ = read_safetensors_header(manifest_path)
    namespace = meta.get("flare.publisher.namespace")
    sig_hex = meta.get("flare.signature.ed25519")
    recorded_canonical = meta.get("flare.signature.canonical_payload")
    if not namespace or not sig_hex or not recorded_canonical:
        raise ValueError("Manifest missing required flare.publisher / flare.signature metadata")

    matched = [p for p in publishers if p["namespace"] == namespace]
    if not matched:
        raise ValueError(f"Publisher namespace {namespace!r} not present in {publisher_keys_path}")
    pub_key = bytes(matched[0]["public_key"])

    if trust_store_path is not None:
        trust_text = Path(trust_store_path).read_text(encoding="utf-8")
        if namespace not in trust_text or pub_key.hex() not in trust_text:
            raise ValueError(
                f"Publisher {namespace!r} ({pub_key.hex()}) not approved in {trust_store_path}"
            )

    expected_canonical = build_canonical_signing_payload(meta)
    if expected_canonical != recorded_canonical:
        raise ValueError("Manifest metadata tampered: canonical payload mismatch")

    sig_bytes = bytes.fromhex(sig_hex)
    if not ed25519_verify(pub_key, expected_canonical.encode("utf-8"), sig_bytes):
        raise ValueError("Ed25519 signature verification failed")

    pkg_dir = manifest_path.parent
    verified_payloads = 0
    for key, expected_hash in sorted(meta.items()):
        if key.startswith("flare.payload.sha256."):
            rel = key[len("flare.payload.sha256.") :]
            target = pkg_dir / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing referenced payload file: {target}")
            actual = _sha256_file(target)
            if actual != expected_hash:
                raise ValueError(
                    f"Payload digest mismatch for {rel}: expected {expected_hash}, got {actual}"
                )
            verified_payloads += 1

    return {
        "verified": True,
        "publisher_namespace": namespace,
        "adapter_id": meta.get("flare.loop.adapter_id"),
        "coda_mode": meta.get("flare.loop.coda_mode"),
        "verified_payloads": verified_payloads,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flare Kitchen Packager for Looped DeepSeek-V4.1-Flash-1017"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkg = sub.add_parser("package", help="Validate, bundle, and Ed25519-sign a loop adapter")
    p_pkg.add_argument("--adapter-dir", required=True, type=Path)
    p_pkg.add_argument("--output-dir", required=True, type=Path)
    p_pkg.add_argument(
        "--signing-key-hex-file",
        required=True,
        type=Path,
        help="Path OUTSIDE git containing 64 hex chars (32-byte Ed25519 private seed)",
    )
    p_pkg.add_argument("--publisher-name", default="Local Looped Flare Publisher")
    p_pkg.add_argument("--publisher-namespace", default="local-loop-dev")
    p_pkg.add_argument("--coda-mode", choices=("dual", "merge"), default="dual")
    p_pkg.add_argument(
        "--base-coda-safetensors",
        type=Path,
        default=None,
        help="Required for --coda-mode merge: L36-L39 base weight tensors",
    )

    p_ver = sub.add_parser("verify", help="Verify a signed Flare looped runtime package offline")
    p_ver.add_argument("--manifest", required=True, type=Path)
    p_ver.add_argument("--publisher-keys", required=True, type=Path)
    p_ver.add_argument("--trust-store", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "package":
        seed_hex = args.signing_key_hex_file.read_text(encoding="utf-8").strip()
        seed = bytes.fromhex(seed_hex)
        base_coda = None
        if args.base_coda_safetensors is not None:
            base_coda, _ = read_safetensors(args.base_coda_safetensors)
        bundle = package_loop_runtime(
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
            signing_seed=seed,
            publisher_name=args.publisher_name,
            publisher_namespace=args.publisher_namespace,
            coda_mode=args.coda_mode,
            base_coda_tensors=base_coda,
        )
        print(
            json.dumps(
                {
                    "manifest": str(bundle.manifest_path),
                    "publisher_keys": str(bundle.publisher_keys_path),
                    "trust_store": str(bundle.trust_store_path),
                    "coda_mode": bundle.coda_mode,
                    "payload_files": bundle.payload_files,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "verify":
        report = verify_loop_runtime_package(
            manifest_path=args.manifest,
            publisher_keys_path=args.publisher_keys,
            trust_store_path=args.trust_store,
        )
        print(json.dumps(report, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
