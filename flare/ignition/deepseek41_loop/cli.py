"""External Hyperflare Ignition CLI entrypoint for Looped DeepSeek-V4.1-Flash-1017.

Works in two modes:
  1. Offline planning & adapter verification (works on any Python 3.9+ / macOS host):
       python3 -m flare.ignition.deepseek41_loop.cli --plan --adapter-dir /path/to/R5-A@300
  2. Live Ignition export on SM120/SM121 (`NVIDIA/hyperflare-inference` + `hyperflare-recipes`):
       python3 -m flare.ignition.deepseek41_loop.cli export deepseek-v4.1-flash-loop --gpus 0,1,2,3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .adapter_fold import load_sushi_loop_adapter
from .recipe import build_hyperflare_recipe, build_loop_recipe_plan


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] in ("--plan", "--verify-adapter"):
        parser = argparse.ArgumentParser(description="Offline verifier & plan inspector for deepseek41-loop Ignition recipe.")
        parser.add_argument("--plan", action="store_true", help="Print static unrolled T=2 Flare memory & graph plan.")
        parser.add_argument("--verify-adapter", default="", help="Path to sushi-dsv41-loop-v1 adapter dir (e.g. R5-A@300).")
        parser.add_argument("--adapter-dir", default="", help="Alias for --verify-adapter.")
        parser.add_argument("--loop-depth", type=int, default=2, choices=(1, 2, 3))
        parser.add_argument("--mtp-override-dir", default="", help="Optional distilled mtp.* override directory.")
        args = parser.parse_args(raw)

        plan = build_loop_recipe_plan(
            loop_depth=args.loop_depth,
            mtp_override_dir=args.mtp_override_dir or None,
        )
        out = {"plan": plan.to_dict()}
        ad_path = args.verify_adapter or args.adapter_dir
        if ad_path:
            loaded = load_sushi_loop_adapter(Path(ad_path), verify_sha256=True)
            out["adapter_verified"] = {
                "adapter_dir": str(loaded.adapter_dir),
                "format": loaded.loop_config.get("format"),
                "lora_scale": loaded.lora_scale,
                "core_layers": list(loaded.core_layers),
                "coda_layers": list(loaded.coda_layers),
                "entry_tensor_count": len(loaded.entry_tensors),
                "core_tensor_count": len(loaded.core_tensors),
                "coda_tensor_count": len(loaded.coda_tensors),
                "sha256_verified": True,
            }
        print(json.dumps(out, indent=2))
        return 0

    from ignition.cli import main as ignition_main

    package_root = Path(__file__).resolve().parent
    recipe = build_hyperflare_recipe()
    return ignition_main(
        raw,
        recipes=(recipe,),
        prog="ignition-ds41-loop",
        source_roots=(("deepseek41_loop", package_root),),
    )


if __name__ == "__main__":
    raise SystemExit(main())
