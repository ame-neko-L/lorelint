# LoreLint

LoreLint is a small Agent Harness that audits an indie game repository for consistency bugs: skill numbers that disagree with dialogue, dangling item or skill ids, characters who die early and speak later, and design rules that contradict each other.

The point of the project is the harness, not a chat wrapper. By default the model never receives the whole repository. It has to list, search, read, and parse through read-only tools. Every reported conflict must cite a path, a line range, and a verbatim quote. A code-level verifier then checks those citations against the files on disk before the report is accepted.

This is an engineering exercise in making agent failure modes explicit and measurable: truncation, context growth, repeated tool calls, and unsupported citations.

## Why this exists

Game projects drift. A designer changes a cooldown in JSON and forgets the quest log. A quest reward points at an item id that was renamed. A character dies in the timeline and still talks in a later chapter.

Stuffing every file into one prompt is simple, but it has two problems. It gets expensive as the repository grows, and it still loses the tail when it hits the context budget. A tool loop can keep looking, but it can also loop forever, overflow its context, or cite lines that do not exist. LoreLint turns those failure modes into observable fields in a run report.

## Architecture

```mermaid
flowchart LR
  CLI[CLI check / eval] --> H[AgentHarness]
  CLI --> B[FullContextBaseline]
  WEB[Web demo] --> H
  WEB --> B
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
| `tools.py` | Read-only sandbox: path traversal blocked, per-call output truncated, tolerant JSON parsing, telemetry recorded |
| `harness.py` | Tool loop, context compaction, duplicate-call circuit breaker, forced finalization, full-context baseline |
| `verifier.py` | Checks file existence, line bounds, and normalized quote match |
| `llm.py` | `LLMClient` protocol, urllib OpenAI-compatible client, deterministic offline mock |
| `evaluate.py` | Precision, recall, F1, citation hallucination rate |
| `web.py` | FastAPI demo API plus a FastAPI-hosted single-page HTML UI |

## Design decisions

### Tools instead of one stuffed prompt

`FullContextBaseline` concatenates files in sorted path order and cuts the dump at `max_context_chars` (default 24,000 characters). Files that sort late disappear, and the model has no way to ask for them. The harness instead pays for several smaller requests so later directories can still be opened. The cost is visible in the report: more steps and more total prompt characters, even though each individual context stays bounded.

### Character budget instead of tokenizer

The context budget is counted in characters so the audit core stays dependency-free. `estimated_tokens` is `ceil(prompt_chars / 4)`: a rough reporting convenience, not a real tokenizer. Chinese, code, and natural language do not share the same characters-per-token ratio, so this number should not be used for billing or hard limit enforcement.

`prompt_chars` on a harness run is the **sum of every request** in the loop. A multi-step run can therefore spend more total prompt characters than one baseline prompt while still seeing more of the repository. Peak context per call is stored separately as `peak_context_chars`.

### Compaction

When history exceeds `max_context_chars`, older tool results are replaced with `[compacted tool output]` and the newest tool results are kept. If that is still too large, the oldest turns after the system and user messages are dropped. Compaction keeps the loop inside its budget, but it also means an old clue can be forgotten; a production harness would add a durable notes or memory mechanism rather than relying only on truncation.

### Duplicate-call circuit breaker

Identical `(tool, arguments)` calls are allowed `max_duplicate_calls` times (default 2). The next identical call is not executed; the model receives a nudge containing the tool name and the repeated argument count. Two blocked duplicates in a row abort the run with `duplicate_abort`. Every blocked call is marked `duplicate` in the trace so a reviewer can distinguish “the model looked again” from “the harness stopped a loop”.

The breaker is deliberately simple. It can block a legitimate retry after the surrounding context has changed; the duplicate policy is configurable, and a stronger version would key on the current snapshot or give the model a structured “already tried” summary.

### Bounded loop and finalization

The tool loop has a hard `max_steps`. Reaching that limit is not treated as a final answer: after `max_steps` or `duplicate_abort`, the harness appends a “tools are disabled, return the final JSON now” instruction and makes one call with `tools=None`. If the reply is not parseable, it makes one repair attempt rather than silently returning an empty report. `stopped_reason` still records why the tool loop stopped, and `final_response` stores the raw final model reply.

Final report parsing extracts the first valid JSON value embedded in prose or a code fence, and accepts a `{"conflicts": [...]}` wrapper, a bare conflict array, or a single conflict object. A valid empty report is distinct from an unparseable one. This is deliberately tolerant on the outer envelope, but the verifier still checks every citation inside it.

### Verifier checks citations, not truth

`EvidenceVerifier` confirms three mechanical things:

1. The cited file is inside the repository.
2. The 1-indexed line range is valid for that file.
3. The quoted text occurs in those lines after whitespace normalization.

It does **not** decide whether two quotes actually contradict each other. A conflict is rejected if it has no evidence or if any citation fails. That makes `hallucination_rate` a citation-integrity rate (`rejected citations / conflicts reported before filtering`), not a semantic truth rate. A valid quote can still support a wrong summary, so the eval also uses a planted-bug ground truth and would need human review for open-ended use.

Turning the verifier off keeps the failing citations in the output. That is how the evaluation compares verifier ON vs OFF, and the verification summary is still computed in both branches.

### Deterministic offline mock

`MockRuleDrivenClient` recognizes the bundled sample fixtures, walks a fixed tool script, and then returns the 16 planted findings plus 3 bad citations. On the baseline path it only returns a planted finding when every cited quote is still present in the stuffed prompt, which is how truncation becomes observable.

The mock is a pipeline test: it makes the harness, truncation, compaction, and verifier behavior reproducible without an API key. It is **not** a benchmark of any real model. For arbitrary uploads without the fixture snippets, it lists the directory and reads the first few files, then runs a lightweight deterministic scan for obvious numeric conflicts on a shared entity/field and for literal relative paths that do not exist. Every reported conflict still cites real lines and verbatim quotes, and it returns `{"conflicts":[]}` when it finds nothing. This is a small structural check, not semantic analysis of new content.

## Web demo

The FastAPI app serves a single English product page from `/`. The page uses inline CSS and vanilla JavaScript; there is no front-end framework, no npm build, and no external asset. It is structured as a lightweight product surface for indie game studios: hero, three capability cards, an upload workbench, the original benchmark workbench, plans, and a footer.

After installing the optional web dependencies, the one-command start is:

```bash
pip install -e ".[web]"
python -m lorelint web
# open http://127.0.0.1:8000
```

`--host` and `--port` are optional. The benchmark tab defaults to `sample_game_repo`, the offline mock client, and the verifier enabled, so it runs without an API key. It lets you switch between mock and a real OpenAI-compatible model, toggle `EvidenceVerifier`, run the harness or baseline, and compare `FullContextBaseline` with `AgentHarness`.

The product workbench has two tabs:

- **Audit Your Game Repo** accepts one `.zip` or multiple `.md`, `.txt`, `.json`, `.csv`, and `.yaml` files. The request is limited to 2 MB total and 50 files. Zip entries are checked against absolute paths, drive/colon paths, `..` traversal, duplicate paths, and unsupported suffixes before extraction. Files are written under `tempfile.TemporaryDirectory` and removed when the request finishes. Free Mock Mode is the deterministic offline demo; BYOK runs send `base_url`, `api_key`, and `model` only with that request, are held in request memory, are never written to disk or logs, and are cleared from the browser field after the request. A custom `base_url` requires a matching `api_key` so server-side environment keys are not forwarded to arbitrary endpoints. Server errors redact the key before returning a response.
- **Benchmark Compare** preserves the original `sample_game_repo` experience: one run or a Baseline-vs-Harness comparison with the verifier toggle.

The report view shows:

- The trace: tool name, arguments, output size, truncation flag, and duplicate-call breaker flag.
- Kept conflicts: category, summary, evidence path, line range, verbatim quote, and repair suggestion.
- Conflicts rejected by the verifier, with the failed citation and the reason.

Benchmark real-model runs read `LORELINT_BASE_URL`, `LORELINT_API_KEY`, and `LORELINT_MODEL` on the server. Uploaded-file BYOK runs can also supply those values from the browser for that request only. The JSON endpoints are:

- `GET /api/config` — repositories, client availability, and defaults.
- `POST /api/run` — one `harness` or `baseline` run with `repo`, `client`, `verifier`, and optional `max_steps`.
- `POST /api/compare` — one `FullContextBaseline` and one `AgentHarness` run, plus eval scores when `eval/ground_truth.json` is available.
- `POST /api/upload-audit` — multipart upload of one `.zip` or multiple setting files, with `mode`, `verifier`, `client`, and optional BYOK `base_url`, `api_key`, and `model` fields.

## Quickstart

Python 3.10+. The audit core uses the standard library only. Tests need pytest; the web demo needs FastAPI, uvicorn, and python-multipart.

```bash
cd lorelint
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,web]"
.venv/bin/python -m lorelint check sample_game_repo --mock
.venv/bin/python -m lorelint eval --mock
.venv/bin/python -m pytest -q
```

Real model, any OpenAI-compatible endpoint:

```bash
export LORELINT_BASE_URL=https://api.x.ai/v1
export LORELINT_API_KEY=...
export LORELINT_MODEL=grok-4
python -m lorelint check sample_game_repo --out report.json
python -m lorelint eval --out eval/real_results.json
```

`check` flags: `--mock`, `--no-verifier`, `--out report.json`, `--max-steps N`.

`report.json` and `eval/real_results.json` are local run artifacts and are covered by `.gitignore`. Do not commit a report generated with a real API key or a `.env` file.

## Sample repository

`sample_game_repo/` is a paper-lantern dark-fantasy roguelike, 《纸灯折夜》, with 31 files under `lore/`, `dialogue/`, `data/skills/`, `data/items/`, `data/enemies/`, `quests/`, and `design_docs/`.

`eval/ground_truth.json` lists 16 planted bugs:

- `numeric_mismatch`: 5
- `dangling_reference`: 4
- `timeline_contradiction`: 3
- `rule_conflict`: 4

## Evaluation design

The three modes are run against the same repository and the same 16-bug ground truth:

| Mode | What it tests |
|---|---|
| `full_context_baseline` | One prompt, no tools; the repo dump is truncated at the character budget |
| `harness_no_verifier` | Tool loop, but failing citations stay in the output |
| `harness_with_verifier` | Tool loop plus hard citation checks |

Metrics are precision, recall, F1, citation hallucination rate, steps, prompt characters, estimated tokens, and kept/reported conflicts. The verifier ON/OFF pair isolates the effect of citation filtering; the baseline pair isolates the effect of a single truncated prompt versus tool use.

### Mock pipeline snapshot

From `python -m lorelint eval --mock`:

| mode | precision | recall | f1 | hallucination_rate | steps | prompt_chars | est_tokens | kept/reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_context_baseline | 0.78 | 0.44 | 0.56 | 0.33 | 1 | 24534 | 6134 | 9/9 |
| harness_no_verifier | 0.84 | 1.00 | 0.91 | 0.16 | 14 | 125203 | 31301 | 19/19 |
| harness_with_verifier | 1.00 | 1.00 | 1.00 | 0.16 | 14 | 125203 | 31301 | 16/19 |

Read this as a wiring check. The mock baseline loses recall because the dump is truncated. The verifier removes the three citations that do not match disk, so precision reaches 1.00 while the pre-filter hallucination rate stays 0.16. The harness also spends more total prompt characters than the baseline because it makes multiple calls; peak context is a separate field.

### Real-model results and the 0.00 fix

Both tables below used `deepseek-ai/DeepSeek-V3` through SiliconFlow on 2026-12-27, and both are kept separate from the deterministic mock table above. They are single runs, not paired averages. The baseline code path did not change between them.

#### Initial real run (before the harness fix)

The saved pre-fix report is now overwritten locally, but these were its rows:

| mode | precision | recall | f1 | hallucination_rate | steps | prompt_chars | est_tokens | kept/reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_context_baseline | 0.75 | 0.19 | 0.30 | 1.00 | 1 | 24534 | 6134 | 4/4 |
| harness_no_verifier | 0.00 | 0.00 | 0.00 | 0.00 | 28 | 166380 | 41595 | 0/0 |
| harness_with_verifier | 0.00 | 0.00 | 0.00 | 0.00 | 4 | 10799 | 2700 | 1/1 |

The two 0.00 rows had different causes. I inspected the saved trace, tool arguments, and counted conflict payloads; the old report did not store the raw final reply.

- `harness_no_verifier`: the trace ended at step 28 with `stopped_reason=max_steps`. The old loop executed the last tool calls and exited without asking the model for a final JSON report, so there was no final answer to score. This was the main mechanical cause of 0.00.
- `harness_with_verifier`: it stopped normally at step 4, not at `max_steps`. It reported one conflict that passed citation verification but matched none of the 16 planted bugs. The model stopped after inspecting only part of the repository; the prompt did not force systematic coverage and did not explicitly reject “a fact is mentioned in one place but omitted in another” as a conflict. This was an early semantic false positive, not a parser crash.
- Two latent defects made recovery and diagnosis harder. `parse_data_file` rejected `.json` files whose valid object was followed by trailing prose notes (`Extra data`), and the final-report parser silently returned `[]` on unparseable JSON with no repair turn. The old report also had no `final_response` field.

#### Harness changes

1. **Bounded finalization.** After `max_steps` or `duplicate_abort`, the harness appends a no-tools “return the final JSON now” instruction and makes a final summary call. If the JSON envelope is invalid, it uses a bounded repair retry. If the duplicate breaker aborts in the middle of a multi-call turn, remaining tool-call ids still receive tool responses.
2. **Tolerant report parsing.** The parser extracts JSON values embedded in prose or code fences and accepts a `{"conflicts": [...]}` wrapper, a bare conflict array, or a single conflict object. A valid empty report is distinct from an unparseable reply. `RunReport.final_response` now stores the raw final model reply.
3. **More systematic generic prompt.** The system prompt now tells the agent to inventory directories, cover all four categories, read beyond broad searches, compare both sides of a number or reference, try case-insensitive or synonym searches, and not stop after the first finding. It explicitly says that omission elsewhere is not by itself a conflict.
4. **Tolerant data-file parsing.** `parse_data_file` parses a leading JSON object even when prose follows it, and notes that the trailing text was ignored. Truly invalid JSON still raises an error.

#### Re-run after the fix

| mode | precision | recall | f1 | hallucination_rate | steps | prompt_chars | est_tokens | kept/reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_context_baseline | 1.00 | 0.19 | 0.32 | 0.00 | 1 | 24534 | 6134 | 3/3 |
| harness_no_verifier | 0.75 | 0.19 | 0.30 | 0.00 | 29 | 419030 | 104758 | 4/4 |
| harness_with_verifier | 1.00 | 0.06 | 0.12 | 0.50 | 4 | 49804 | 12451 | 1/2 |

What the rerun shows:

- `harness_no_verifier` now forces the final summary at step 29 and reports 4 conflicts instead of 0. Three match planted bugs, one is a false positive, and all four citations pass. F1 moves from 0.00 to 0.30. It still reaches `max_steps` because the model keeps calling tools, but the harness no longer discards the evidence at that boundary. `prompt_chars` is cumulative across 29 requests; the run had 7 compactions and a peak of 23,888 characters per request.
- `harness_with_verifier` still stops at step 4, but now finds one true bug (`BUG-04`), reports 2 conflicts, and the verifier filters the one with a bad citation. Precision becomes 1.00 and recall 0.06. The remaining low recall is a model-coverage problem, not a `max_steps` or JSON-parse failure; prompt compliance is not guaranteed, so a harness-level coverage gate is still future work.
- `full_context_baseline` moves from 0.75 to 1.00 precision while recall stays 0.19. The baseline path did not change; the difference is model variance between two single runs.
- These are two small single-run snapshots. They demonstrate the fix direction, not statistical significance.

## Limitations and next steps

- The verifier is intentionally narrow: it proves a quote exists, not that the conclusion follows.
- Character budgets approximate token budgets poorly across languages and code.
- Compaction can drop information that the model still needs.
- The duplicate breaker is a loop guard, not a full planning policy.
- The mock evaluation is small and deterministic; the real-model tables above are two single runs, not averages, so cost, latency, and variance remain unmeasured. The baseline score changed between the two runs without a code change.
- Prompt guidance did not stop the with-verifier run from returning at step 4. A generic harness-level coverage gate would be needed before treating its recall as stable.
- A useful next step is a real-model matrix with tokenizer-aware budgets, latency and cost columns, a coverage gate, and a semantic second-pass check that compares citation pairs without replacing the hard verifier.
