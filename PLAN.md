# EvoFlex-Mem implementation plan

[README](README.md) · [中文版](PLAN_zh.md)

Phases 1–5 passed development checks, including DeepSeek Flash intent classification and evidence fusion. Phases 6.1–6.4 cover the first conversation through configuration selection. The frozen EvoFlex-Mem run is complete (454/610). Other baselines, ablations and Phase 7 remain pending. Build and evaluate the engine before adding the browser interface. React, a research assistant scenario and the initial scoring rule are proposed design choices.

## 1. Establish a reproducible baseline

- [x] Pin [FlexA-Mem](https://github.com/WujiangXu/Flex-Amem/tree/37ba0ce) at `37ba0ce`. Keep the pinned LoCoMo dependencies in `src/flexamem/` with upstream notices and SHA-256 checks. Create a Python 3.11+ package under `src/evoflex_mem/` with `configs/`, `tests/` and `scripts/`. Lock dependencies and record the full revision.
- [x] Ignore local secrets, databases and run outputs before using an API. Use the project-local `.env` for API calls. Copy credentials from the workspace when available or configure from `.env.example`. Keep credentials out of logs, examples and commits.
- [x] Trace upstream `interface.py`, `methods/flow.py`, `memory/`, `render/` and `scripts/run_locomo.py`. Wrap the new method behind `MemoryMethod.write(units)` and `render(query, allowance, ref_allowance)`. Reuse token counting and the cost ledger.
- [x] Run both upstream recovery modes on a small sample from conversation 1. Save question IDs, evidence IDs, prompts, predictions, token counts, timings and configuration in a run directory.

**Acceptance** — A replay of cached fixtures reproduces the same selected evidence and token counts for each mode.

## 2. Build storage and input adapters

- [x] Define a validated `MemoryConfig` for gating, updates, decay, routing, forced modes, fusion, thresholds, window size and prompt budget. Save a versioned snapshot with every run.
- [x] Create SQLite migrations in WAL mode for users, sessions, messages, notes, pieces, edges and timeline dependencies. Scope every lookup, index and cache key by user. Preserve source turn IDs for evaluation.
- [x] Retain raw text, record, keywords, tags, description and the original metadata embedding. Store a second vector from raw text. Split long inputs to fit the encoder and pool chunk vectors. Add `importance` (1–5), `access_count`, `last_access_time`, `status` and `outdated_reason`.
- [x] Online, retain recent user and assistant messages verbatim. Flush evicted chunks and remaining messages on session switch, using source IDs to prevent duplicate writes. Offline, segment by session and user turns as upstream does, without a recent window.
- [x] Treat SQLite as authoritative. Rebuild vector and BM25 indexes at startup. After committed changes, refresh affected entries and invalidate stale caches before serving reads.

**Acceptance** — Test restarts, repeated flushes, concurrent writes and two users with identical query text. No duplicate notes or cross-user results.

## 3. Gate writes and preserve changes

- [x] Search active notes with BM25 and raw-vector cosine similarity. Merge the ranked lists, deduplicate and pass the best 3–5 candidates, or all available if fewer, with the incoming chunk to one LLM call.
- [x] Validate structured output containing note fields, importance, operation, target IDs and reason. Reject targets outside the supplied candidates. On malformed JSON, log the failure and use ADD with the original text and deterministic fallback fields.
- [x] ADD creates a note, pieces and up to three bidirectional similarity links. NOOP skips chatter or duplicates. UPDATE creates a new note and atomically marks old notes `outdated`, records reasons and adds directed old-to-new edges.

**Acceptance** — Test new facts, duplicates, chatter, successive corrections, malformed output and rollback. Include a note with two facts to measure loss of unrelated evidence when only one fact changes.

## 4. Implement decay and timeline maintenance

- [x] Start with the score below. Use days since last access or creation, a configurable half-life and a simulated clock. Count each note once per answer when its detail is actually shown. Exclude mere candidates and routine timeline inclusion.

- [x] Enable `adaptive_decay` by default. Compute `h_i = half_life_days × 2^(importance_sensitivity × (importance − 3))` with sensitivity 0.5. Disabling adaptation or setting sensitivity to zero restores a fixed half-life.
- [x] Compute `activity = w × (1 + log1p(access_count)) × 2^(-elapsed_days / h_i)`. Use `w = importance / 5` by default and 3/5 when `initial_importance_weighting=False`.

- [x] Archive active notes below threshold without deleting text. Keep outdated notes distinct for history queries. Use a fixed evaluation clock. Archive below 0.1 with a 30-day default base half-life, 90 days for LoCoMo development and the original 365-day/0.05 control for Phase 4. Reset mutable access state between independent questions.
- [x] Build the default timeline from active records in time order. Merge older groups of up to four under budget pressure. Track source IDs, versions and visibility policy for each cached merge. Invalidate affected ancestors on status changes, edits or deletion and recompute on demand.

**Acceptance** — Advance time by 7 and 30 days. Check score ordering, archive boundaries and equality between incremental and clean timeline builds with fixed model responses.

## 5. Route questions and combine evidence

- [x] Set cosine and BM25 cutoffs to 0.25 and 1.0, with up to 5 seeds. Configure `gate_rrf_k` and `retrieval_rrf_k` independently, starting at 60 each.
- [x] Configure a separate LLM classifier role, initially using DeepSeek Flash. In automatic mode, call it once before retrieval with the query and recent turns online or the question alone offline. Exclude dataset categories, gold answers and annotated evidence.
- [x] Validate the JSON fields `intent` and a brief `reason`. Map `chitchat` to skip, `current_state` to the active timeline, `history` to the timeline with relevant outdated versions and evolution edges, `exact_fact` to Piece Recovery and `multi_hop` to Unit + Piece Fusion. Use fusion for unresolved ambiguity. Enforce user isolation and status filters in the engine. Exclude archived notes by default.
- [x] On timeout, invalid JSON or an unknown label, fall back to active-only Piece Recovery. Bypass classification when routing is disabled or a mode is forced. Log model, prompt version, predicted intent, reason, executed route and fallback cause. Track routing tokens and latency separately in the ledger and include them in end-to-end totals.
- [x] For precise facts, rank original pieces by BM25. For multi-hop or unresolved ambiguous queries, rank notes by metadata-vector similarity, expand one graph hop and rank their pieces by parent rank with local BM25 tie-breaking. Apply visibility rules throughout.
- [x] Fuse this piece list with global BM25 by stable piece ID. Use RRF score `sum(1 / (k + rank))` over lists containing the piece, with ranks starting at 1. Tune relevance cutoffs on underlying retrieval scores, since ranks alone cannot detect uniformly poor matches.
- [x] Deduplicate overlapping source spans. Use the adapter's allowance once, accounting for fixed prompt, recent window and safety margin. Pack the timeline and eligible evidence, then recount the final prompt. Record selected IDs, scores and token use.

**Acceptance** — Measure classification accuracy and fallback rate on labeled queries covering all five intents and ambiguous follow-ups. Test malformed responses, timeouts, forced-mode bypass, conflicting versions, duplicate passages, no relevant results and near-full prompts. No stale facts in current-state evidence or prompt overflows.

## 6. Evaluate and freeze the engine

- [x] **6.1 Rebuild development memory.** Process all 419 turns of `conv-26` chronologically into 19 notes and 419 pieces. Four notes scored importance 3 and fifteen scored 4. All decisions were ADD with no archival or updates.
- [x] **6.2 Evaluate end to end.** Exclude 47 adversarial questions and run all 152 eligible questions with DeepSeek Flash under a 4,000-token reader budget. Audit all IDs, prompts and scores. The judge accepted 127 answers and 150 questions had evidence annotations. See the [development results](README.md).
- [x] **6.3 Pair results and calibrate retrieval offline.** Evaluate original FlexA-Mem Unit and Piece on the same 152 questions. Inspect discordant answers and distinguish missing candidates from prompt omissions. Vary one retrieval setting at a time on the frozen memory and model cache. Compare complete replays only.
- [x] **6.4 Validate and freeze.** Compare the two prompts at retrieval RRF 60 and 10 plus forced Fusion on a shared snapshot. Audit answers, judgments, latency and cost. Freeze [intent-v2 with RRF 60](configs/phase6_frozen.yaml) for held-out evaluation using judge accuracy first and F1 for ties (128/152).
- [x] **6.5 Held-out evaluation.** Evaluate frozen EvoFlex-Mem on conv-30, 41, 42 and 43. Audit 109 sessions, 2,341 turns, 610 questions and version links. Report by conversation and category, excluding invalid annotations from evidence metrics.
- [x] **6.6 Paired FlexA-Mem baselines.** Replay and verify Unit (423 correct), Piece (482) and EvoFlex (454) on the same 610 questions. See F-014 in FINDINGS.md.
- [ ] **Main comparison.** Select 3–5 LoCoMo conversations in advance. Tune only on the first, freeze code and configuration, then evaluate the remainder. Use only categories 1–4. Exclude category 5 (adversarial) before sampling, tuning, routing and scoring for every method and ablation. Count only eligible questions in metric denominators and preserve original IDs. Keep question IDs, model settings and scoring rules identical across methods.
- [ ] Compare full history, piece retrieval (BM25), unit retrieval (vector), A-Mem, FlexA-Mem Unit, FlexA-Mem Piece and EvoFlex-Mem. Use DeepSeek Flash and a 4,000-token budget for bounded methods. Report uncapped full history separately with its actual token use.
- [ ] **Ablations.** Disable one group at a time — gating and soft updates, decay, then routing and fusion. For the last group use fixed Piece Recovery without a classifier call. Rebuild stores for write-policy changes and use isolated snapshots for each run.
- [ ] **Half-life ablation.** Compare five arms on separate copies of the same pre-archival snapshot. A vs C isolates adaptive rates. B vs C isolates initial importance weighting.
  - A — Fixed decay with `adaptive_decay=False` and initial importance weighting enabled.
  - B — Adaptive rate only with `initial_importance_weighting=False` and constant initial weight 3/5.
  - C — Combined weighting with both switches enabled and sensitivity 0.5.
  - D — No forgetting with `decay=False`. E — MemoryBank-style decay with its parameters recorded.
- [ ] **Controls and measurements.** All 19 Phase 2 notes have importance 3. The Phase 6.1 rebuild covers only levels 3–4. Add independently labeled cases spanning levels 1–5. Freeze writes, access schedules, routes and budget. Match the base half-life (30 days for stress tests, 90 for LoCoMo) and threshold (0.1) across A–C. At days 0, 15, 30, 60, 90, 180 and 210, measure retention by level, low-value archival rate and active note count. Measure Recall@k, F1 and stale-fact errors on isolated question copies so evaluation cannot refresh access times.
- [ ] **Stress test.** Script 50 chatter turns plus 5–10 labeled preference or fact changes. Compare against MemoryBank-style Ebbinghaus decay. Plot active memory size over time and report chatter NOOP rate, correct update targets and retention of unchanged facts. Optionally test LongMemEval knowledge updates.
- [ ] **Quality.** Report F1, BLEU-1, DeepSeek binary judge accuracy and Recall@k on annotated source turns. Freeze the judge prompt and k before testing. Report missing evidence labels, failed calls and per-category sample sizes.
- [ ] **Cost and latency.** Use ledger token counts and dated pricing assumptions. Measure persistent bytes and index memory separately. Report p50/p95 for offline replay, retrieval, single online writes and end-to-end responses. Match build concurrency and separate serial from parallel runs. Record cache state and hardware.

**Acceptance** — Regenerate tables and plots from saved runs. Separate tuning and test results. Document regressions and inspect missed evidence, stale answers and unnecessary retrievals.

## 7. Build and test the web prototype

- [ ] Expose the evaluated engine through FastAPI. Build a React research assistant with user-scoped sessions, streaming chat and cross-session memory. Derive user identity on the server and test isolation on each endpoint.
- [ ] Add a searchable list and status-colored graph with one-hop views, version chains and manual create, edit and delete actions. Synchronize indexes and timeline caches. Add simulated +7/+30 day controls that trigger decay.
- [ ] Bind the settings panel to validated configuration. Apply retrieval and maintenance changes immediately and write settings to future writes only. Show predicted intent, executed route, evidence, routing, retrieval and generation latency, and tokens per turn.
- [ ] Test persistence after restart, editing and deletion, status transitions, policy switches and concurrent access. Benchmark non-LLM endpoints and plot retrieval latency at 100, 1,000 and 10,000 synthetic notes under documented loads.

**Acceptance** — Deliver setup instructions, example configuration without secrets, a repeatable demonstration of the move scenario, test reports and experiment reproduction commands.
