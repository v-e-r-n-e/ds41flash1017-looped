# User Requests & Decisions Log

> Chronological record of every owner request, constraint, and go/no-go decision in this project. Updated continuously whenever a new request or decision is made.

[← Back to Home](Home.md)

---

## Standing Non-Negotiable Rules

1. **Zero live rig mutations without explicit approval:** Never modify or restart services on `llm-hub` (`ssh llm-hub@llm-hub`) without explicit owner sign-off. Read-only HTTP eval against `:8000` was approved for Stock baseline.
2. **Strict Modal budget caps:** Stay strictly within **Tier 1 (`≤ $300`)** until proof of value is demonstrated and Tier 2 (`$1,000–$2,500`) is explicitly approved.
3. **Public-repo cleanliness:** Zero personal/private/home-lab references anywhere in code, tests, CLI flags, wiki, or docs; never commit secrets, tokens, `.env` files, model weights, or private signing keys.
4. **API & rollback parity:** Preserve canonical `DeepSeek-V4.1-Flash` API compatibility (`chat_template_kwargs.enable_thinking`) and instant 1-command rollback to stock `ds41-flare`.
5. **Final production target is NVIDIA Flare + speed matters:** The shipped artifact must run natively on **NVIDIA Flare** (`SM120`, `llm-hub`) with fast serving speed (CUDA graphs + distilled DSpark K=7 MTP), not slow eager vLLM.
6. **Keep `wiki/` updated at all times:** Every user request, experiment, result, and technical conclusion must be maintained in `wiki/` so the owner never has to scroll up chat.

---

## Chronological Request History

| # | Date | User Request (Paraphrased / Exact Intent) | Decision / Action Taken |
|---|---|---|---|
| 1 | 2026-12-03 | **Kickoff & architecture build:** Build native recurrent-depth looping for `DeepSeek-V4.1-Flash-1017` targeting NVIDIA Flare (`llm-hub`) + Modal training/evals. | Built & unit-tested `flare/` (Rust + Python + Ed25519 packager), `rig/` (rollback-safe Flare profiles), `eval/` (stdlib harness), and `modal/` (pure-PyTorch `deepseek_v41` + fused Triton MXFP4 trainer & eval runner). |
| 2 | 2026-12-03 | **Urgent privacy scrub:** Repo is going public; remove all personal/private/non-public references completely. | Scrubbed all docs, scripts, tests, and CLI flags (`2aa5fa4a`); verified zero hits across repo. |
| 3 | 2026-12-03 | **Standard benchmark suite selection:** Pick classic public benchmarks alongside LiveCodeBench v6. | Integrated UK AISI `inspect_ai` + `inspect_evals` (`gpqa_diamond`, `aime2025`, `ifeval`, `bfcl`, `mmlu_pro`) as `--suite standard` / `--suite full`. |
| 4 | 2026-12-03 | **Questioned expensive cloud Stock eval:** *"why do we need to get a stock ref table? That's an expensive eval when it already exists, probably. is this a flare eval?"* | Confirmed NVIDIA Flare (`gb202`) targets `SM120` (`llm-hub`) and doesn't run on Modal `SM100`/`SM90`. Avoided paying Modal for Stock baseline. |
| 5 | 2026-12-03 | **Approved baseline + Tier 1 training plan:** *"lets run the eval against llm-hub and then train the looped model on modal."* | Ran read-only HTTP Stock Flare baseline on `llm-hub:8000` (`$0.00`); staged weights on Modal, precomputed `2.41M` `L0–L20` tokens, and trained `sft_tier1_pilot` (`500` steps, `r=32`, `62.82M` params). |
| 6 | 2026-12-03 | **Tier 1 proof gate before Tier 2:** *"I would need to see proof that this might be valuable before we go to tier two, but I do want to try tier one."* | Locked Tier 2 (`NO-GO` until proof); focused remaining Tier 1 budget strictly on evaluating our Tier 1 looped model vs locked Stock baseline. |
| 7 | 2026-12-03–04 | **Status check-ins:** *"status?"*, *"how is the eval going and what have we spent so far"*, *"where in the process are we? are we seeing improvement?"*, *"what are you working on now?"*, *"how is it going?"* | Provided live telemetry, exact dollar spend, and head-to-head LiveCodeBench progress; fixed B200 boot timeout, persisted SM100 JIT cache, and batched `all33` (`concurrency=33`, 7× speedup). |
| 8 | 2026-12-04 | **Speed & NVIDIA Flare requirement:** *"speed is also important and we also want the final version to be flash — i mean flare."* | Confirmed final target is **native NVIDIA Flare** on `llm-hub` with static CUDA graphs + distilled DSpark K=7 MTP head (`modal/distill_mtp.py`) + instant `T=1` non-thinking pass-through. Cloud `vllm_loop` is strictly for accuracy verification. |
| 9 | 2026-12-04 | **Approved Option 1 (`R5-A@300` reference check) + requested root-cause explanation:** *"let's give that a try for 1. can you explain what went wrong, and why we didn't get an immediate massive boost, again?"* | Launched Exp 4 (`r5a_300_t2` on Modal `4× B200`, `livecodebench,regression`, `~$50–$65`, inside Tier 1 cap) and wrote detailed 4-part root-cause analysis in **[Findings & Root-Cause Analysis](Findings-and-Root-Cause-Analysis.md)**. |
| 10 | 2026-12-04 | **LLM-Wiki mandate:** *"write it in a wiki format. all experiments here should go into an llm-wiki both my requests (all of them) and all your conclusions. and it should be kept updated at all times. i cant and dont want to read back up the chat."* | Created `wiki/` (`Home.md`, `User-Requests-and-Decisions.md`, `Experiments.md`, `Findings-and-Root-Cause-Analysis.md`, `Architecture-and-Flare-Roadmap.md`) and added the standing update rule to `AGENTS.md`. |
| 11 | 2026-12-04 | **Approved Option 1 (MTP + native NVIDIA Flare path on `R5-A@300`):** *"lets do option 1."* | Audited `modal/distill_mtp.py` + `DeepSeek-V4.1-Flash-1017` + NVIDIA's open-source `local-inference-lab/hyperflare-recipes` BEFORE spending compute. Caught that old `distill_mtp.py` trained a toy MLP incompatible with Flare's real 3-layer MoE DSpark (`mtp.{0,1,2}` tapping `[L37,L38,L39]` + `markov_head`), and discovered `hyperflare-recipes` supports external Python Ignition recipes running on the unmodified `flare run` Rust binary. Ran Exp 5 (`$0.52`), proving **`STOCK_DSPARK_HIGH_COMPATIBILITY`** (`94.8%` overlap, `0.9892` ctx cosine — zero MTP distillation needed!), and built `flare/ignition/deepseek41_loop/`. |
| 12 | 2026-12-04 | **Approved SM120 NVIDIA Flare export & benchmark on `llm-hub`:** *"do it"* | Owner explicitly approved staging/exporting the looped `R5-A@300` (`T=2`) NVIDIA Flare core on `llm-hub` while preserving stock `ds41-flare` and instant 1-command rollback. |
| 13 | 2026-12-04 | **Approved temporarily stopping `qwen4-flare` on GPU 0 to complete export & benchmark:** *"1."* | `qwen4-flare` had already exited on its own (`GPUs 0–3` free); relaunched `ignition export` (`R5-A@300`, `T=2`, `C=32`, `DSpark K=7`) with the patched `flashinfer` PCIe dependency fix on `llm-hub`. |
