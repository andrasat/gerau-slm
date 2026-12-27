# OpenCode swarm setup

Project config lives in `opencode.jsonc`; agent prompts live in `.opencode/agents/`; slash command lives in `.opencode/commands/swarm.md`. Project-wide working rules are in `AGENTS.md`.

## Model and agent roles

| Agent | Mode | Model | Role |
| --- | --- | --- | --- |
| `orchestrator` | primary (default) | `opencode-go/kimi-k3.1-pro-fast#max` | Strong-reasoning planner, delegator, integrator, final reviewer |
| `implementer` | subagent | `opencode-go/deepseek-v4.1-flash#high` | Cheap scoped coding/implementation worker |
| `verifier` | subagent | `opencode-go/deepseek-v4.1-flash#low` | Cheap read-only test/check runner |
| `reviewer` | subagent | `opencode-go/deepseek-v4.1-flash#max` | Cheap read-only review worker |
| `explore` | built-in subagent | `opencode-go/deepseek-v4.1-flash#low` | Cheap read-only repo/web reconnaissance |

Only the orchestrator can launch subagents, and only the four agents listed above. Worker agents cannot spawn further subagents. `experimental.subagent_depth` is set to `1`.

## Usage

- New sessions default to `orchestrator` with the strong model.
- In the TUI, use `/swarm <task>` to explicitly select the orchestrator and strong reasoning model for a task.
- Use `/agents` and `/models` to inspect or switch; config changes reload automatically.
- If OpenCode Go allowance is tight, change the orchestrator model in `opencode.jsonc` and `.opencode/agents/orchestrator.md` (and the command model) to `opencode-go/deepseek-v4-pro#max`.

## Permissions and guardrails

- Global config denies `rm -rf *` and asks before `git reset --hard *` and `git push *`.
- `implementer` may edit files but cannot spawn subagents or ask interactive questions.
- `verifier` and `reviewer` cannot edit files, spawn subagents, or ask interactive questions.
- `orchestrator` delegates code changes to `implementer`; it still verifies diffs and evidence before reporting done.
- Target benchmark machine remains the Ryzen 5 3600 PC; timings on the M4 Pro dev machine are dev-only. See `AGENTS.md`.

## Provenance

Model IDs, variants, and pricing were checked against the OpenCode Go catalog and docs on 2026-12-26.
