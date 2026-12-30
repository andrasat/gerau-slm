# OpenCode swarm setup

Project config lives in `opencode.jsonc`; agent prompts live in `.opencode/agents/`; slash command lives in `.opencode/commands/swarm.md`. Project-wide working rules are in `AGENTS.md`.

## Model and agent roles

| Agent | Mode | Model | Role |
| --- | --- | --- | --- |
| `orchestrator` | primary (default) | `google/gemini-helium#high` | Flagship-class reasoning planner, delegator, integrator, final reviewer |
| `implementer` | subagent | `opencode-go/deepseek-v4.1-flash#high` | Cheap scoped coding/implementation worker (flat Go quota) |
| `verifier` | subagent | `opencode-go/deepseek-v4.1-flash#low` | Cheap read-only test/check runner and falsifier (flat Go quota) |
| `reviewer` | subagent | `google/gemini-4-neon#high` | Frontier read-only review worker (user's Google key) |
| `explore` | built-in subagent | `opencode-go/deepseek-v4.1-flash#low` | Cheap read-only repo/web reconnaissance (flat Go quota) |
| `teacher` | primary (user-selected) | `google/gemini-4-neon#high` | Critical, factual, read-only educator for learning the project; not launchable by the orchestrator |

Only the orchestrator can launch subagents, and only the four agents listed above. Worker agents cannot spawn further subagents. `experimental.subagent_depth` is set to `1`.

## Usage

- New sessions default to `orchestrator` with the strong model.
- In the TUI, use `/swarm <task>` to explicitly select the orchestrator and strong reasoning model for a task.
- Use `/agents` and `/models` to inspect or switch; config changes reload automatically.
- To learn instead of build, switch to the `teacher` agent (`/agents`). It is read-only and answers project questions with grounded explanations; it is intentionally outside the orchestrator's subagent allowlist.
- **Model mix adopted 2026-12-27 (user decision):** hybrid escalation across two providers.
  - **Orchestrator default (updated 2026-12-30):** `google/gemini-helium#high` on the user's Google API key (tier 1) — same per-token pricing as `google/gemini-4-hydrogen` (`$1.50` input / `$7.50` output / `$0.075` cache read per M tokens), supports `minimal`/`low`/`medium`/`high`/`xhigh` (default `high`). Google's migration guide notes Helium at `high` matches Hydrogen's top score with >40% fewer output tokens. Directional third-party effort curve (unverified): `minimal` ~21, `low` ~25, `medium` ~40, `high` ~50 (~6.1 min/task), `xhigh` ~55 (~10.6 min/task) — making `#high` the sweet spot for orchestration since simple scoped work already runs on DeepSeek V4.1 Flash.
  - **Escalation ladder:** `google/gemini-helium#high` (default) → `google/gemini-helium#xhigh` (hard/stuck turns) → `google/gemini-4-neon#high` (hardest sessions; ~$0.45/turn; TB 4.1 ~65%, frontier class) — switch per session via `/models` or `/swarm`. Previously `google/gemini-4-hydrogen#high` (Step 1 trial, 2026-12-27); drop back to `opencode-go/glm-5.3#high` if Google-key headroom gets tight.
  - **Reviewer:** `google/gemini-4-neon#high` permanently — judgment-dense, low volume (~$0.17/review call, ~$15–40 over phase 1).
  - **Workers (implementer/verifier/explore) stay on opencode-go deepseek** — flat subscription quota, $0 incremental, quality adequate for scoped/falsifier/recon work. Keeps Google-key volume low and Go subscription useful.
  - **Caveats:** benchmark figures are third-party and cross-harness (directional, not verified); tier-1 RPD for Neon/Carbon unverified — check the AI Studio project rate-limit view before any high-volume Neon use (reviewer volume ~2–6 calls/day is safe under any plausible tier-1 limit). GLM-5.4 on Go was evaluated and rejected: mixed benchmarks (TB 4.1 46.5 per one table), unknown Go quota, no clear gain over 5.3.
- Historical note: the orchestrator model was changed from `opencode-go/kimi-k3.1-pro-fast#max` (only ~117 est. requests/5h on Go) to `opencode-go/glm-5.3#high` (~2,640 est. requests/5h, $1.40/$4.40 per M tokens, flagship tier) to balance reasoning quality and allowance. Older `deepseek-v4-pro` was avoided because the newer `deepseek-v4.1-flash` (1214) looks competitive at much lower price and far higher allowance.
- Effort level is **`high`**, not `max`, to avoid overthinking. Official Z.ai Code Bench v1.0 effort chart: Low ~25% at ~48K output tokens/task, High 31.4% at ~50K (~+6.6 pp for ~same tokens), Max 34.5% at ~75K (+3.1 pp for ~50% more tokens). High is the sweet spot; switch to `#max` manually only for a genuinely hard, blocked architecture/debugging decision. GLM-5.3 cannot disable reasoning; `low` loses too much accuracy for the token savings.
- If maximum Go headroom is more important than flagship-tier reasoning, change the orchestrator in `opencode.jsonc`, `.opencode/agents/orchestrator.md`, and `.opencode/commands/swarm.md` to `opencode-go/deepseek-v4.1-flash#high` or `#max` (~43,300 est. requests/5h, $0.15/$0.60). A middle option is `opencode-go/glm-5.3-flash#high` or `#max` (~6,320 est. requests/5h, $0.15/$0.50). The pre-Google fallback orchestrator remains `opencode-go/glm-5.3#high`.

## Permissions and guardrails

- Global config denies `rm -rf *` and asks before `git reset --hard *` and `git push *`.
- `implementer` may edit files but cannot spawn subagents or ask interactive questions.
- `verifier` and `reviewer` cannot edit files, spawn subagents, or ask interactive questions.
- `orchestrator` delegates code changes to `implementer`; it still verifies diffs and evidence before reporting done.
- Target benchmark machine remains the Ryzen 5 3600 PC; timings on the M4 Pro dev machine are dev-only. See `AGENTS.md`.

## Provenance

Model IDs, variants, and pricing were checked against the OpenCode Go catalog and docs on 2026-12-26; Google-key models (`gemini-4-hydrogen`/`neon`) checked on 2026-12-27 and `google/gemini-helium` checked against the live catalog + official Google docs on 2026-12-30. Benchmark comparisons are third-party and cross-harness — directional only.
