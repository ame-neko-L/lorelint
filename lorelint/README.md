# LoreLint

LoreLint is a small Agent Harness that audits an indie game repository for consistency bugs: skill numbers that disagree with dialogue, dangling item or skill ids, characters who died earlier and speak later, and design rules that contradict each other.

The point of the project is the harness, not a chat wrapper. The model never receives the whole repository by default. It has to list, search, and read through read-only tools. Every reported conflict must cite a path, a line range, and a verbatim quote. A code-level verifier then checks those citations against the files on disk.

## Why this exists

Game projects drift. A designer changes a cooldown in JSON and forgets the quest log. A quest reward points at an item id that was renamed. A character dies in the timeline and still talks in a later chapter. Stuffing every file into one prompt gets expensive, and a long prompt still drops the tail when it hits the budget. A tool loop can keep looking, but it can also loop, overflow context, or cite lines that do not exist.

LoreLint makes those failure modes explicit and measurable.

## Architecture

```mermaid
flowchart LR
  CLI[CLI check / eval] --> H[AgentHarness]
  CLI --> B[FullContextBaseline]
  H --> L[LLMClient]
  B --> L
  L --> M[MockRuleDrivenClient]
  L --> O[OpenAICompatibleClient]
  H --> T[RepoToolchain]
  T --> R[(game repo)]
  H --> V[EvidenceVerifier]
  V --> R
  H --> P[RunReport]
  B --> P
  P --> E[eval metrics]
```

```
repo ──► tools (list / search / read / parse)
              │
              ▼
        agent loop ── context budget ── duplicate-call breaker
              │
              ▼
        conflict JSON with citations
              │
              ▼
        EvidenceVerifier ──► kept conflicts + rejected citations
```

## Components

| Module | Role |
|---|---|
| `models.py` | `Evidence`, `Conflict`, `ToolCallRecord`, `HarnessConfig`, `RunReport` |
| `tools.py` | Read-only sandbox: path traversal blocked, per-call output truncated, telemetry recorded |
| `harness.py` | Tool loop, context compaction, duplicate-call circuit breaker, full-context baseline |
| `verifier.py` | Checks file existence, line bounds, and normalized quote match |
| `llm.py` | `LLMClient` protocol, urllib OpenAI-compatible client, deterministic offline mock |
| `evaluate.py` | Precision, recall, F1, citation hallucination rate |

## Design trade-offs

**Tools instead of one stuffed prompt.** `FullContextBaseline` concatenates files in sorted path order and cuts the dump at `max_context_chars` (default 24,000 characters). Files that sort late disappear. The harness pays for several smaller calls so later directories can still be opened.

**Character budget, not a tokenizer.** The budget is counted in characters so the project stays dependency-free. `estimated_tokens` is `ceil(prompt_chars / 4)`, a rough stand-in, not a model tokenizer. `prompt_chars` on a harness run is the sum of every request, so a multi-step loop can cost more characters than one baseline prompt while still seeing more of the repo. Peak context per call is stored separately as `peak_context_chars`.

**Compaction.** When history exceeds `max_context_chars`, older tool results are replaced with `[compacted tool output]`. The newest tool results are kept. If that is still too large, the oldest turns after the system and user messages are dropped.

**Duplicate-call breaker.** Identical `(tool, arguments)` calls are allowed `max_duplicate_calls` times (default 2). The next identical call is not executed; the model gets a nudge. Two blocked duplicates in a row abort the run with `duplicate_abort`.

**Verifier checks citations, not truth.** `EvidenceVerifier` confirms the cited file is inside the repo, the line range is in bounds, and the quote occurs in those lines after whitespace normalization. It does not decide whether two quotes actually contradict each other. A conflict is rejected if it has no evidence or any citation fails. Turning the verifier off keeps those citations in the output, which is how eval compares verifier ON vs OFF. The verification summary is still computed either way, so `hallucination_rate` is rejected citations divided by conflicts reported before filtering.

**Offline mock.** `MockRuleDrivenClient` walks a fixed tool script and then returns the 16 planted findings plus 3 bad citations. On the baseline path it only returns a planted finding when every cited quote is still inside the stuffed prompt. Mock scores show that the pipeline, truncation, and verifier work. They are not a benchmark of Grok, DeepSeek, or any other real model.

## Sample repository

`sample_game_repo/` is a paper-lantern dark-fantasy roguelike, 《纸灯折夜》, with 31 files under `lore/`, `dialogue/`, `data/skills/`, `data/items/`, `data/enemies/`, `quests/`, and `design_docs/`.

`eval/ground_truth.json` lists 16 planted bugs:

- `numeric_mismatch`: 5
- `dangling_reference`: 4
- `timeline_contradiction`: 3
- `rule_conflict`: 4

## Quickstart

Python 3.10+ . Runtime uses the standard library only. Tests need pytest.

```bash
cd lorelint
python3 -m venv .venv
.venv/bin/pip install pytest
PYTHONPATH=src python3 -m lorelint check sample_game_repo --mock
PYTHONPATH=src python3 eval/run_eval.py --mock
.venv/bin/python -m pytest -q
```

Real model, any OpenAI-compatible endpoint:

```bash
export LORELINT_BASE_URL=https://api.x.ai/v1
export LORELINT_API_KEY=...
export LORELINT_MODEL=grok-4
PYTHONPATH=src python3 -m lorelint check sample_game_repo --out report.json
PYTHONPATH=src python3 -m lorelint eval
```

`check` flags: `--mock`, `--no-verifier`, `--out report.json`, `--max-steps N`.

## Mock eval snapshot

From `PYTHONPATH=src python3 eval/run_eval.py --mock`:

| mode | precision | recall | f1 | hallucination_rate | steps | prompt_chars | est_tokens | kept/reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_context_baseline | 0.78 | 0.44 | 0.56 | 0.33 | 1 | 24534 | 6134 | 9/9 |
| harness_no_verifier | 0.84 | 1.00 | 0.91 | 0.16 | 14 | 106817 | 26705 | 19/19 |
| harness_with_verifier | 1.00 | 1.00 | 1.00 | 0.16 | 14 | 106817 | 26705 | 16/19 |

Read this as a wiring check. The baseline loses recall because the dump is truncated. The verifier removes the three citations that do not match disk, so precision goes to 1.00 while the pre-filter hallucination rate stays 0.16.

## Phase 2

See `HANDOFF.md` for the web demo, real-model eval, and GitHub polish.
