# Nally LangGraphVersion — Agent Building Suite

AI agent that **plans, executes, and builds** websites/apps, calling the
right tool on its own (tool choice lives in the tools' descriptions, not
in a system-prompt routing table).

## Architecture

```
START -> planner (light model, structured output)
           |- simple  -> agent <-> tools        (ReAct fast path)
           '- planned -> executor -> replanner -> executor ... -> finalizer
```

- **Planner**: decides `needs_plan` + 2–5 outcome steps (structured output,
  JSON-parse fallback, safe default — planning never crashes the agent).
- **Executor**: runs ONE step per invocation in a bounded internal tool
  loop, seeing the original request + full plan + prior results.
- **Replanner**: deterministic on the happy path (continue/done, no LLM
  call); the light-model replanner only adapts after a *failed* step.
  Budget-capped (`max_replans`).
- **Finalizer**: grounded summary from step results only, deterministic
  fallback if the LLM call fails.
- Every node appends a latency/tool **trace** to state.

Adopted/adapted from LangGraph plan-and-execute, BFCL/Phoenix tool-selection
evals, and coding-agent conventions (Claude Code/Cline plan modes, shell +
file tools). See `evals/` for the routing-accuracy harness.

## Stack
- LangGraph (plan-and-execute + ReAct fast path)
- Wekoya (Nally Provider) LLM by default; OpenAI / NIM / Groq / Opencode Zen supported
- Planner/replanner run on a light model (`*_model_light`)
- Neon Postgres checkpoints + RAG (vector or keyword fallback); in-memory fallback for dev/eval
- Telegram bot (`main.py`), local CLI (`python -m agent.cli "..."`)

## Tools (agent picks by description)
| Tool | Purpose |
|------|---------|
| `file_io` | read/write/list/delete workspace files (html/css/js allowed) |
| `shell` | run installs/builds/tests in the workspace (secrets stripped from env) |
| `web` | web search, or scrape one known URL |
| `browse` | crawl one site, or drive a live browser |
| `rag` | user's private knowledge base: query/add/list/delete |
| `scaffold` | create a project from a starter template (`landing`, `flask_app`, `python_cli`) |

## Quick start
```bash
pip install -r requirements.txt
cp .env.example .env   # fill WEKOYA_API_KEY, TELEGRAM_BOT_TOKEN, NEON_DATABASE_URL
python -m agent.cli "build a landing page for a bakery"
python main.py          # Telegram bot
```

## Testing / evals
```bash
python -m pytest tests/ -q        # offline unit + fake-LLM graph tests
python -m evals.run_eval          # offline tool checks (no API cost)
python -m evals.run_eval --live   # live routing accuracy + latency cases
```

## Design notes
- Budgets: `AGENT_RECURSION_LIMIT`, `MAX_PLAN_STEPS`, `MAX_REPLANS`,
  `EXECUTOR_TOOL_ROUNDS` in config — cost/latency are bounded, not hoped.
- One shared sandboxed workspace (`agent/workspace.py`); `shell` +
  `file_io` + `scaffold` all resolve through it (exact containment check).
- Shell env is stripped of `*KEY*/*TOKEN*/*SECRET*` values before exec.
- RAG: embeddings when available; Postgres FTS keyword fallback otherwise.
