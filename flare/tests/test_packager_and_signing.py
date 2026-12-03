"""Tests for Kitchen Packager, Coda merge vs dual mode, RFC 8032 Ed25519 signing,
and cross-language Python-packager -> Rust-Helios offline verification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from flare.packager.package_loop import (
    export_adapter_directory,
    extract_base_coda_tensors,
    package_loop_runtime,
    verify_loop_runtime_package,
)
from flare.packager.safetensors_io import read_safetensors
from flare.packager.signing import (
    assert_safe_private_key_destination,
    ed25519_sign,
    ed25519_verify,
    public_key_from_seed,
    validate_publisher_profiles,
)
from flare.reference.config import DS41ModelConfig, LoopAdapterConfig
from flare.reference.loop_engine import DS41BaseWeights, LoopAdapterWeights


REPO_ROOT = Path(__file__).resolve().parents[2]
HELIOS_CARGO_TOML = REPO_ROOT / "flare" / "crates" / "helios-loop" / "Cargo.toml"


class TestPackagerAndSigning(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DS41ModelConfig.tiny(hidden_size=16, num_heads=4, vocab_size=32)
        self.base = DS41BaseWeights.random_init(self.cfg, seed=42)
        self.adapter_cfg = LoopAdapterConfig(
            adapter_id="r5a-000300",
            hidden_size=self.cfg.hidden_size,
            swa_window=self.cfg.swa_window,
            core_lora_rank=4,
            core_lora_alpha=4.0,
            coda_lora_rank=4,
            coda_lora_alpha=4.0,
            dspark_mtp_distilled=True,
            dspark_mtp_weights_file="dspark_mtp_distilled.safetensors",
        )
        self.adapter = LoopAdapterWeights.trained_synthetic(self.cfg, self.adapter_cfg, seed=300)
        # RFC 8032 Section 7.1 TEST 1 seed (deterministic public test vector, NOT a production secret)
        self.test_seed = bytes.fromhex(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
        )

    def test_rfc8032_ed25519_test_vectors(self) -> None:
        # RFC 8032 TEST 1 (empty message)
        pk1 = public_key_from_seed(self.test_seed)
        self.assertEqual(
            pk1.hex(),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        )
        sig1 = ed25519_sign(self.test_seed, b"")
        self.assertEqual(
            sig1.hex(),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        self.assertTrue(ed25519_verify(pk1, b"", sig1))
        self.assertFalse(ed25519_verify(pk1, b"tampered", sig1))

        # RFC 8032 TEST 2 (1-byte message 0x72)
        seed2 = bytes.fromhex(
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"
        )
        pk2 = public_key_from_seed(seed2)
        self.assertEqual(
            pk2.hex(),
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        )
        sig2 = ed25519_sign(seed2, b"\x72")
        self.assertEqual(
            sig2.hex(),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        self.assertTrue(ed25519_verify(pk2, b"\x72", sig2))

    def test_upstream_loop_json_alias_parsing(self) -> None:
        upstream_json = {
            "adapter_id": "r5a-000300",
            "loop_start": 24,
            "loop_end": 35,
            "coda_start": 36,
            "coda_end": 39,
            "loop_depth": 2,
            "omega": 0.3,
            "workspace_entry": "entry.safetensors",
            "hidden_size": 5120,
        }
        cfg = LoopAdapterConfig.from_dict(upstream_json)
        self.assertEqual(cfg.core_layer_range, (24, 35))
        self.assertEqual(cfg.coda_layer_range, (36, 39))
        self.assertEqual(cfg.default_loop_depth, 2)
        self.assertAlmostEqual(cfg.loopcd_omega, 0.3, places=6)
        self.assertEqual(cfg.entry_file, "entry.safetensors")

    def test_publisher_schema_and_private_key_guardrails(self) -> None:
        with self.assertRaises(ValueError):
            validate_publisher_profiles(
                [
                    {
                        "name": "Bad",
                        "namespace": "bad",
                        "public_key": [0] * 32,
                        "private_key": "never-allow",
                    }
                ]
            )
        with self.assertRaises(ValueError):
            assert_safe_private_key_destination(REPO_ROOT / "flare" / "secret.key", REPO_ROOT)

    def test_package_dual_and_merge_modes_with_tamper_and_rust_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            adapter_dir = export_adapter_directory(tmp_path / "adapter_src", self.adapter)

            # 1. Dual mode package (supports T=1 bit-exact stock + T=2 + T=3 + distilled DSpark)
            dual_out = tmp_path / "pkg_dual"
            dual_bundle = package_loop_runtime(
                adapter_dir=adapter_dir,
                output_dir=dual_out,
                signing_seed=self.test_seed,
                publisher_name="Local Looped Flare Publisher",
                publisher_namespace="local-loop-dev",
                coda_mode="dual",
                model_cfg=self.cfg,
            )
            self.assertIn("weights/coda.safetensors", dual_bundle.payload_files)
            self.assertIn("weights/dspark_mtp.safetensors", dual_bundle.payload_files)
            self.assertIn("deployments/graph_t1.json", dual_bundle.payload_files)
            self.assertIn("deployments/graph_t2.json", dual_bundle.payload_files)
            self.assertIn("deployments/graph_t3.json", dual_bundle.payload_files)

            # Validate publisher JSON schema matches NVIDIA Flare (array of 32 u8 ints)
            pub_json = json.loads(dual_bundle.publisher_keys_path.read_text(encoding="utf-8"))
            validated = validate_publisher_profiles(pub_json)
            self.assertEqual(len(validated[0]["public_key"]), 32)

            # Verify offline in Python
            report = verify_loop_runtime_package(
                dual_bundle.manifest_path,
                dual_bundle.publisher_keys_path,
                dual_bundle.trust_store_path,
            )
            self.assertTrue(report["verified"])
            self.assertEqual(report["coda_mode"], "dual")
            self.assertEqual(report["verified_payloads"], len(dual_bundle.payload_files))

            # Cross-language verification with compiled Rust Helios `flare-verify-pkg`!
            cargo_bin = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
            if Path(cargo_bin).exists():
                env = os.environ.copy()
                env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
                proc = subprocess.run(
                    [
                        cargo_bin,
                        "run",
                        "--quiet",
                        "--manifest-path",
                        str(HELIOS_CARGO_TOML),
                        "--bin",
                        "flare-verify-pkg",
                        "--",
                        "--manifest",
                        str(dual_bundle.manifest_path),
                        "--publisher-keys",
                        str(dual_bundle.publisher_keys_path),
                        "--trust-store",
                        str(dual_bundle.trust_store_path),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Rust flare-verify-pkg failed: stdout={proc.stdout} stderr={proc.stderr}",
                )
                self.assertIn("VERIFIED namespace=local-loop-dev adapter_id=r5a-000300 coda_mode=dual", proc.stdout)

            # 2. Merge mode package (folds Coda LoRA into L36-L39 base weights)
            merge_out = tmp_path / "pkg_merge"
            base_coda = extract_base_coda_tensors(self.base)
            merge_bundle = package_loop_runtime(
                adapter_dir=adapter_dir,
                output_dir=merge_out,
                signing_seed=self.test_seed,
                publisher_name="Local Looped Flare Publisher",
                publisher_namespace="local-loop-dev",
                coda_mode="merge",
                model_cfg=self.cfg,
                base_coda_tensors=base_coda,
            )
            self.assertIn("weights/coda_merged.safetensors", merge_bundle.payload_files)
            self.assertNotIn("deployments/graph_t1.json", merge_bundle.payload_files)
            merged_t, _ = read_safetensors(merge_out / "weights" / "coda_merged.safetensors")
            # Confirm folded weight equals base + scale * (B @ A)
            expected_q36 = (
                self.base.layers[36].q_proj
                + self.adapter.coda_loras[36]["self_attn.q_proj"].merged_delta()
            )
            np.testing.assert_allclose(
                merged_t["model.layers.36.self_attn.q_proj.weight"],
                expected_q36,
                atol=1e-6,
            )
            merge_report = verify_loop_runtime_package(
                merge_bundle.manifest_path,
                merge_bundle.publisher_keys_path,
                merge_bundle.trust_store_path,
            )
            self.assertTrue(merge_report["verified"])
            self.assertEqual(merge_report["coda_mode"], "merge")

            # 3. Tamper detection: flipping 1 byte of a payload MUST fail verification
            core_file = dual_out / "weights" / "core.safetensors"
            tampered = bytearray(core_file.read_bytes())
            tampered[-1] ^= 0x01
            core_file.write_bytes(bytes(tampered))

            with self.assertRaises(ValueError):
                verify_loop_runtime_package(
                    dual_bundle.manifest_path,
                    dual_bundle.publisher_keys_path,
                    dual_bundle.trust_store_path,
                )

            if Path(cargo_bin).exists():
                proc_bad = subprocess.run(
                    [
                        cargo_bin,
                        "run",
                        "--quiet",
                        "--manifest-path",
                        str(HELIOS_CARGO_TOML),
                        "--bin",
                        "flare-verify-pkg",
                        "--",
                        "--manifest",
                        str(dual_bundle.manifest_path),
                        "--publisher-keys",
                        str(dual_bundle.publisher_keys_path),
                        "--trust-store",
                        str(dual_bundle.trust_store_path),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertNotEqual(proc_bad.returncode, 0)
                self.assertIn("VERIFICATION_FAILED", proc_bad.stderr)

    def test_packager_cli_and_dockerfile_guardrails(self) -> None:
        from flare.packager.package_loop import main as packager_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            adapter_dir = export_adapter_directory(tmp_path / "adapter_src", self.adapter)
            seed_file = tmp_path / "local-signing.seed.hex"
            seed_file.write_text(self.test_seed.hex() + "\n", encoding="utf-8")
            out_dir = tmp_path / "cli_pkg"

            rc_pkg = packager_main(
                [
                    "package",
                    "--adapter-dir",
                    str(adapter_dir),
                    "--output-dir",
                    str(out_dir),
                    "--signing-key-hex-file",
                    str(seed_file),
                    "--coda-mode",
                    "dual",
                ]
            )
            self.assertEqual(rc_pkg, 0)
            rc_ver = packager_main(
                [
                    "verify",
                    "--manifest",
                    str(out_dir / "model.safetensors"),
                    "--publisher-keys",
                    str(out_dir / "flare-publisher-local.json"),
                    "--trust-store",
                    str(out_dir / "trust.toml"),
                ]
            )
            self.assertEqual(rc_ver, 0)

        dockerfile_text = (REPO_ROOT / "flare" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("DeepSeek-V4.1-Flash", dockerfile_text)
        self.assertIn("flare-verify-pkg", dockerfile_text)
        self.assertIn("ghcr.io/local-inference-lab/flare@sha256:", dockerfile_text)
        self.assertNotIn("PRIVATE KEY", dockerfile_text)
        self.assertNotIn("HF_TOKEN=", dockerfile_text)


if __name__ == "__main__":
    unittest.main()
