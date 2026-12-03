from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

RIG_DIR = Path(__file__).resolve().parent
FLARE_ENV_PATH = RIG_DIR / "flare-loop.env"
PUBLISHER_TMPL_PATH = RIG_DIR / "flare-publisher-local.json.tmpl"
FLARE_SCRIPT = RIG_DIR / "use-model-ds41-loop-flare.sh"
VLLM_SCRIPT = RIG_DIR / "use-model-ds41-loop-vllm.sh"
RUNBOOK_PATH = RIG_DIR / "CUTOVER_RUNBOOK.md"

PINNED_HF_REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, val = line.partition("=")
        if not sep:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key.strip()] = val
    return values


def write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def create_mock_probe_env(
    tmp: Path,
    *,
    mem_total_gib: int = 384,
    mem_avail_gib: int = 356,
    gpu_count: int = 4,
    p2p_ok: bool = True,
    force_p2p: bool = True,
    relaxed_ordering: bool = True,
    resizable_bar_gb: int = 128,
    publisher_json: object | None = None,
    raw_publisher_text: str | None = None,
) -> tuple[dict[str, str], Path]:
    bin_dir = tmp / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker_log = tmp / "docker-invocations.log"

    # Mock nvidia-smi
    gpu_rows = [
        f"NVIDIA RTX PRO 6000 Blackwell Max-Q, 97887 MiB, 00000000:0{i+1}:00.0"
        for i in range(gpu_count)
    ]
    p2p_val = "OK" if p2p_ok else "NS"
    topo_lines = ["\t" + "\t".join(f"GPU{i}" for i in range(gpu_count))]
    for r in range(gpu_count):
        cells = ["X" if r == c else p2p_val for c in range(gpu_count)]
        topo_lines.append(f"GPU{r}\t" + "\t".join(cells))

    nvidia_smi = write_executable(
        bin_dir / "nvidia-smi",
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"topo\" ]; then\n"
        "  cat <<'EOF'\n"
        + "\n".join(topo_lines)
        + "\nEOF\n"
        "  exit 0\n"
        "fi\n"
        "cat <<'EOF'\n"
        + "\n".join(gpu_rows)
        + "\nEOF\n",
    )

    # Mock lspci
    ro_flag = "RlxdOrd+" if relaxed_ordering else "RlxdOrd-"
    bar_str = (
        f"\tCapabilities: [bb0 v1] Physical Resizable BAR\n"
        f"\t\tBAR 1: current size: {resizable_bar_gb}GB, supported: 256MB 512MB 1GB 128GB\n"
        if resizable_bar_gb >= 64
        else "\tCapabilities: [bb0 v1] Physical Resizable BAR\n"
        "\t\tBAR 1: current size: 256MB, supported: 256MB\n"
    )
    lspci = write_executable(
        bin_dir / "lspci",
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "01:00.0 VGA compatible controller: NVIDIA Corporation GB202 [RTX PRO 6000]\n"
        f"\t\tDevCtl:\tCorrErr+ NonFatalErr+ FatalErr+ UnsupReq+ {ro_flag} ExtTag+ PhantFunc- AuxPwr- NoSnoop-\n"
        + bar_str
        + "EOF\n",
    )

    # Mock docker (records if accidentally invoked during --dry-run / --check-only)
    docker = write_executable(
        bin_dir / "docker",
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(docker_log)!r}\n"
        "exit 0\n",
    )

    # Mock curl (reports healthy co-resident services)
    curl = write_executable(
        bin_dir / "curl",
        "#!/usr/bin/env bash\n"
        "echo '{\"status\":\"ok\"}'\n"
        "exit 0\n",
    )

    # Mock /proc/meminfo
    meminfo = tmp / "meminfo"
    meminfo.write_text(
        f"MemTotal:       {mem_total_gib * 1048576} kB\n"
        f"MemFree:        {(mem_avail_gib - 10) * 1048576} kB\n"
        f"MemAvailable:   {mem_avail_gib * 1048576} kB\n",
        encoding="utf-8",
    )

    # Mock /proc/driver/nvidia/params
    nvidia_params = tmp / "nvidia-params"
    nvidia_params.write_text(
        "RegistryDwords: \"ForceP2P=0x11;EnableResizableBar=1\"\n"
        if force_p2p
        else "RegistryDwords: \"\"\n",
        encoding="utf-8",
    )

    # Mock isolated FLARE_HOME + publisher keys + trust store
    flare_home = tmp / "flare-loop"
    flare_home.mkdir(parents=True, exist_ok=True)
    pub_keys_path = flare_home / "flare-publisher-local.json"
    if raw_publisher_text is not None:
        pub_keys_path.write_text(raw_publisher_text, encoding="utf-8")
    else:
        payload = (
            publisher_json
            if publisher_json is not None
            else [
                {
                    "name": "llm-hub-local",
                    "namespace": "local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE-LOOP",
                    "public_key": list(range(32)),
                    "development": True,
                }
            ]
        )
        pub_keys_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    trust_store = flare_home / "trust.toml"
    trust_store.write_text("# Local Flare trust store\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "RIG_DOCKER_BIN": str(docker),
            "RIG_NVIDIA_SMI_BIN": str(nvidia_smi),
            "RIG_LSPCI_BIN": str(lspci),
            "RIG_CURL_BIN": str(curl),
            "RIG_MEMINFO_FILE": str(meminfo),
            "RIG_NVIDIA_PARAMS_FILE": str(nvidia_params),
            "RIG_MOCK_FLARE_HOME": str(flare_home),
            "RIG_MOCK_PUB_KEYS": str(pub_keys_path),
            "RIG_MOCK_TRUST_STORE": str(trust_store),
        }
    )
    return env, docker_log


def write_test_flare_env(tmp: Path, overrides: dict[str, str] | None = None) -> Path:
    base = parse_env_file(FLARE_ENV_PATH)
    base["FLARE_HOME"] = str(tmp / "flare-loop")
    base["FLARE_PUBLISHER_KEYS_HOST"] = str(tmp / "flare-loop" / "flare-publisher-local.json")
    base["FLARE_TRUST_STORE_HOST"] = str(tmp / "flare-loop" / "trust.toml")
    if overrides:
        base.update(overrides)
    out = tmp / "test-flare-loop.env"
    out.write_text(
        "\n".join(f"{k}={v}" for k, v in base.items()) + "\n",
        encoding="utf-8",
    )
    return out


class TestFlareLoopEnv(unittest.TestCase):
    def test_pinned_runtime_values_match_context(self) -> None:
        env = parse_env_file(FLARE_ENV_PATH)
        expected = {
            "FLARE_MODEL": "DeepSeek-V4.1-Flash",
            "FLARE_CONTEXT": "1048576",
            "FLARE_MAX_CONCURRENCY": "32",
            "FLARE_MTP_DRAFT_TOKENS": "7",
            "FLARE_MTP_BUDGET": "128",
            "FLARE_MTP_ALPHA": "0.6",
            "FLARE_SCHEDULER_POLICY": "throughput",
            "FLARE_MEMORY_LIMIT": "-1G",
            "FLARE_PREFIX_CACHE_MEMORY": "112G",
            "FLARE_HOME": "/mnt/models/flare-loop",
            "FLARE_PREFIX_CACHE_DISK": "0",
            "FLARE_LOSSLESS_KV_COMPRESSION": "0",
            "FLARE_LOOP_DEFAULT_DEPTH": "2",
            "FLARE_LOOP_CD_OMEGA": "0.0",
            "FLARE_LOOP_ADAPTER_ID": "R5-A@300",
            "FLARE_MIN_HOST_RAM_GIB": "291",
            "FLARE_MAX_TOTAL_HOST_RAM_GIB": "350",
            "FLARE_EXPECTED_GPU_COUNT": "4",
        }
        for key, want in expected.items():
            self.assertEqual(env.get(key), want, f"Mismatch for {key}")
        self.assertTrue(env.get("FLARE_PUBLISHER_KEYS_HOST", "").endswith("flare-publisher-local.json"))
        self.assertTrue(env.get("FLARE_TRUST_STORE_HOST", "").endswith("trust.toml"))
        self.assertTrue(env.get("FLARE_TRUST_STORE_CONTAINER", "").endswith("trust.toml"))

    def test_coexistence_with_stock_ds41_flare(self) -> None:
        env = parse_env_file(FLARE_ENV_PATH)
        self.assertNotEqual(env["FLARE_HOME"].rstrip("/"), "/mnt/models/flare")
        self.assertNotIn(env["FLARE_CONTAINER_NAME"], {"ds41-flare", "ds41-flash"})


class TestPublisherTemplate(unittest.TestCase):
    def test_valid_json_placeholder_and_warning(self) -> None:
        raw = PUBLISHER_TMPL_PATH.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 1)
        entry = data[0]
        self.assertIn("name", entry)
        self.assertIn("namespace", entry)
        self.assertIn("public_key", entry)
        self.assertIn("__REPLACE_WITH_", str(entry["public_key"]))
        self.assertIn("_warning", entry)
        self.assertIn("NEVER", entry["_warning"])
        self.assertNotIn("PRIVATE KEY", raw)


class TestScriptSyntaxAndPermissions(unittest.TestCase):
    def test_bash_syntax_valid(self) -> None:
        for script in (FLARE_SCRIPT, VLLM_SCRIPT):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {script}: {res.stderr}")

    def test_strict_mode_and_executable(self) -> None:
        for script in (FLARE_SCRIPT, VLLM_SCRIPT):
            text = script.read_text(encoding="utf-8")
            self.assertIn("set -euo pipefail", text)
            mode = script.stat().st_mode
            self.assertTrue(bool(mode & stat.S_IXUSR), f"{script.name} is not executable")


class TestFlareLoopSwitcher(unittest.TestCase):
    def test_dry_run_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, docker_log = create_mock_probe_env(tmp)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            out = res.stdout

            # Order invariant: stop previous Engram container BEFORE checking >=291 GiB RAM
            stop_idx = out.find("Step 1: Stopping previous Engram")
            ram_idx = out.find("Step 2: Checking host RAM headroom")
            self.assertNotEqual(stop_idx, -1)
            self.assertNotEqual(ram_idx, -1)
            self.assertLess(stop_idx, ram_idx)

            # Required Flare flags
            for token in (
                "--served-model-name DeepSeek-V4.1-Flash",
                "--context 1048576",
                "--max-concurrency 32",
                "--mtp-draft-tokens 7",
                "--mtp-budget 128",
                "--mtp-alpha 0.6",
                "--scheduler-policy throughput",
                "--memory-limit -1G",
                "--prefix-cache-memory 112G",
                "--publisher-keys /etc/flare/flare-publisher-local.json",
                "--trust-store /etc/flare/trust.toml",
                "--offline",
                "--loop-default-depth 2",
            ):
                self.assertIn(token, out, f"Missing expected flag {token!r}")

            # Forbidden / disabled-by-default flags
            self.assertNotIn("--prefix-cache-disk", out)
            self.assertNotIn("--lossless-kv-compression", out)

            # Coexistence: stock /mnt/models/flare not mounted, co-resident services never stopped
            self.assertNotIn("/mnt/models/flare:", out)
            for svc in ("qwen3-asr", "parakeet", "rig-public", "litellm"):
                self.assertNotIn(f"rm -f {svc}", out)

            # Dry-run must NOT actually invoke docker
            self.assertFalse(docker_log.exists(), "docker binary was invoked during --dry-run")

    def test_staged_life_os_ds41_env_fallback_without_env_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, docker_log = create_mock_probe_env(tmp)
            env.pop("FLARE_LOOP_ENV_FILE", None)

            # Mirror life-os staged layout: ops/rig/use-model-ds41-loop-flare.sh + ops/rig/ds41/flare-loop.env
            staged_rig = tmp / "ops" / "rig"
            staged_ds41 = staged_rig / "ds41"
            staged_ds41.mkdir(parents=True, exist_ok=True)

            staged_script = staged_rig / "use-model-ds41-loop-flare.sh"
            staged_script.write_text(FLARE_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            staged_script.chmod(0o755)

            generated_env = write_test_flare_env(tmp)
            (staged_ds41 / "flare-loop.env").write_text(
                generated_env.read_text(encoding="utf-8"), encoding="utf-8"
            )

            res = subprocess.run(
                [str(staged_script), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn(str(staged_ds41 / "flare-loop.env"), res.stdout)
            self.assertIn("--served-model-name DeepSeek-V4.1-Flash", res.stdout)
            self.assertFalse(docker_log.exists())

    def test_check_only_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, docker_log = create_mock_probe_env(tmp)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--check-only", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertNotIn("Planned docker run", res.stdout)
            self.assertFalse(docker_log.exists())

    def test_fails_when_available_ram_below_291_gib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, mem_total_gib=384, mem_avail_gib=250)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("291", res.stderr)

    def test_fails_when_projected_total_ram_exceeds_350_gib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 384 - 300 = 84 GiB used by OS/co-resident; 84 + 189 + 112 = 385 GiB >= 350 GiB
            env, _ = create_mock_probe_env(tmp, mem_total_gib=384, mem_avail_gib=300)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("350", res.stderr)

    def test_fails_when_pcie_p2p_not_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, p2p_ok=False)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("P2P", res.stderr)

    def test_fails_when_force_p2p_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, force_p2p=False)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("ForceP2P=0x11", res.stderr)

    def test_fails_when_relaxed_ordering_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, relaxed_ordering=False)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("RlxdOrd", res.stderr)

    def test_fails_when_resizable_bar_not_large(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, resizable_bar_gb=1)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Resizable BAR", res.stderr)

    def test_fails_when_gpu_count_wrong(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp, gpu_count=2)
            env_file = write_test_flare_env(tmp)
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Expected 4 GPUs", res.stderr)

    def test_blocks_prefix_cache_disk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp)
            env_file = write_test_flare_env(tmp, {"FLARE_PREFIX_CACHE_DISK": "1"})
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("io_uring_setup", res.stderr)

    def test_lossless_kv_requires_explicit_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp)
            env_file = write_test_flare_env(tmp, {"FLARE_LOSSLESS_KV_COMPRESSION": "1"})

            blocked = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("--allow-lossless-kv", blocked.stderr)

            allowed = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--allow-lossless-kv", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertIn("--lossless-kv-compression", allowed.stdout)

    def test_blocks_stock_flare_home_and_name_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp)

            env_stock_home = write_test_flare_env(tmp, {"FLARE_HOME": "/mnt/models/flare"})
            res1 = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_stock_home)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res1.returncode, 0)
            self.assertIn("/mnt/models/flare", res1.stderr)

            env_stock_name = write_test_flare_env(tmp, {"FLARE_CONTAINER_NAME": "ds41-flare"})
            res2 = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_stock_name)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("ds41-flare", res2.stderr)

    def test_blocks_non_canonical_served_model_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(tmp)
            env_file = write_test_flare_env(tmp, {"FLARE_MODEL": "Not-Canonical-Model"})
            res = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("DeepSeek-V4.1-Flash", res.stderr)

    def test_blocks_unreplaced_placeholder_and_private_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(
                tmp, raw_publisher_text=PUBLISHER_TMPL_PATH.read_text(encoding="utf-8")
            )
            env_file = write_test_flare_env(tmp)
            res1 = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res1.returncode, 0)
            self.assertIn("__REPLACE_WITH_", res1.stderr)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(
                tmp, raw_publisher_text='[{"name":"x","private_key":"secret"}]\n'
            )
            env_file = write_test_flare_env(tmp)
            res2 = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("private/secret key", res2.stderr)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = create_mock_probe_env(
                tmp,
                publisher_json=[
                    {
                        "name": "llm-hub-local",
                        "namespace": "local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE-LOOP",
                        "public_key": [True] * 32,
                    }
                ],
            )
            env_file = write_test_flare_env(tmp)
            res3 = subprocess.run(
                [str(FLARE_SCRIPT), "--dry-run", "--env-file", str(env_file)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res3.returncode, 0)
            self.assertIn("schema validation", res3.stderr)


class TestVllmLoopSwitcher(unittest.TestCase):
    def _prepare_vllm_mocks(
        self,
        tmp: Path,
        *,
        create_snapshot: bool = True,
        create_adapter: bool = True,
        mem_avail_gib: int = 356,
        p2p_ok: bool = True,
    ) -> tuple[dict[str, str], Path]:
        env, docker_log = create_mock_probe_env(
            tmp, mem_avail_gib=mem_avail_gib, p2p_ok=p2p_ok
        )
        hf_cache = tmp / "hf-cache"
        snap = (
            hf_cache
            / "hub"
            / "models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
            / "snapshots"
            / PINNED_HF_REV
        )
        if create_snapshot:
            snap.mkdir(parents=True, exist_ok=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")

        adapter = tmp / "loop-adapter"
        if create_adapter:
            adapter.mkdir(parents=True, exist_ok=True)
            (adapter / "loop.json").write_text('{"loop_start":24,"loop_end":35}', encoding="utf-8")
            (adapter / "entry.safetensors").write_bytes(b"placeholder-for-unit-test")

        plugin_dir = tmp / "vllm-loop-plugin"
        plugin_dir.mkdir(parents=True, exist_ok=True)

        env.update(
            {
                "DS41_HF_CACHE": str(hf_cache),
                "DS41_LOOP_ADAPTER_DIR": str(adapter),
                "DS41_LOOP_PLUGIN_DIR": str(plugin_dir),
            }
        )
        return env, docker_log

    def test_dry_run_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, docker_log = self._prepare_vllm_mocks(tmp)
            res = subprocess.run(
                [str(VLLM_SCRIPT), "--dry-run", "--loop-depth", "2"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            out = res.stdout
            for token in (
                "HF_HUB_OFFLINE=1",
                "TRANSFORMERS_OFFLINE=1",
                "VLLM_PLUGINS=dsv41_loop",
                "--served-model-name DeepSeek-V4.1-Flash",
                "--enforce-eager",
                "--no-swa-bounded-replay",
                "--tensor-parallel-size 4",
                "--max-model-len 131072",
                PINNED_HF_REV,
                ":/root/.cache/huggingface:ro",
            ):
                self.assertIn(token, out, f"Missing expected token {token!r}")
            self.assertNotIn("/mnt/models/flare:", out)
            self.assertFalse(docker_log.exists())

    def test_fails_when_hf_snapshot_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = self._prepare_vllm_mocks(tmp, create_snapshot=False)
            res = subprocess.run(
                [str(VLLM_SCRIPT), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("prevent re-download", res.stderr)

    def test_fails_when_adapter_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = self._prepare_vllm_mocks(tmp, create_adapter=False)
            res = subprocess.run(
                [str(VLLM_SCRIPT), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Loop adapter", res.stderr)

    def test_fails_on_low_ram_or_broken_p2p(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = self._prepare_vllm_mocks(tmp, mem_avail_gib=200)
            res = subprocess.run(
                [str(VLLM_SCRIPT), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("291", res.stderr)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _ = self._prepare_vllm_mocks(tmp, p2p_ok=False)
            res = subprocess.run(
                [str(VLLM_SCRIPT), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("P2P", res.stderr)


class TestRunbookAndSecurity(unittest.TestCase):
    def test_runbook_covers_mandatory_gates_and_rollback(self) -> None:
        text = RUNBOOK_PATH.read_text(encoding="utf-8")
        required_phrases = (
            "ops/deploy/sync-rig.sh",
            "watchdog",
            "ops/rig/ds41/verify.py",
            "rig-public.sh verify",
            ":8000",
            ":8002",
            ":8012",
            "chat_template_kwargs.enable_thinking",
            "ds41-flare",
            "ds41-flash",
            "docker rm -f ds41-flare-loop ds41-loop-vllm",
            "350 GiB",
        )
        for phrase in required_phrases:
            self.assertIn(phrase, text, f"Runbook missing required phrase: {phrase!r}")

    def test_zero_secrets_and_no_live_ssh_in_scripts(self) -> None:
        secret_patterns = [
            re.compile(r"hf_[A-Za-z0-9]{20,}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
            re.compile(r"ak-[A-Za-z0-9]{16,}"),
            re.compile(r"as-[A-Za-z0-9]{16,}"),
            re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        ]
        for path in RIG_DIR.iterdir():
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for pat in secret_patterns:
                self.assertIsNone(
                    pat.search(text),
                    f"Potential secret pattern {pat.pattern!r} found in {path.name}",
                )

        # Executable scripts must never SSH into llm-hub or modify life-os
        for script in (FLARE_SCRIPT, VLLM_SCRIPT):
            text = script.read_text(encoding="utf-8")
            self.assertNotIn("ssh ", text)
            self.assertNotIn("sync-rig.sh", text)
            self.assertNotIn("life-os", text)


if __name__ == "__main__":
    unittest.main()
