# Agent Instructions

Read `wiki/Home.md`, `CONTEXT.md`, `PLAN.md`, and `SWARM_BRIEF.md` before making changes.

Non-negotiable rules:
- Never modify or restart live services on `llm-hub` (`ssh llm-hub@llm-hub`) without explicit owner approval.
- Keep Modal spend strictly within the currently approved tier (`Tier 1 ≤ $300` until Gate 1 passes and Tier 2 is approved).
- Never commit secrets, tokens, `.env` files, model weights, or private signing keys.
- Preserve `DeepSeek-V4.1-Flash` API compatibility (`chat_template_kwargs.enable_thinking`) and instant rollback to stock `ds41-flare`.
- Keep the project LLM-Wiki in `wiki/` (`Home.md`, `User-Requests-and-Decisions.md`, `Experiments.md`, `Findings-and-Root-Cause-Analysis.md`, `Architecture-and-Flare-Roadmap.md`) updated at all times with every user request, experiment, spend update, and technical conclusion.
