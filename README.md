# EvoFlex-Mem: Dynamic Memory Lifecycle Management and Query-Adaptive Retrieval for LLM Agents

[中文版](README_zh.md) · [Implementation plan](PLAN.md) · [Research findings (中文)](FINDINGS.md)

EvoFlex-Mem is a graduation research project built on [FlexA-Mem](https://github.com/WujiangXu/Flex-Amem). It investigates whether an agent can track changing facts and recover the right evidence for each question within a 4,000-token prompt budget.

**Status** — Baseline replay, storage, ingestion, write gating, soft updates, decay and timeline caching verified. Query-adaptive retrieval passed development checks. The first development comparison covers 152 questions across three methods. Piece led the three methods across 610 held-out questions. Other baselines and the web prototype are pending.

[Reproduce from a fresh clone](#reproduce-from-a-fresh-clone)

## From FlexA-Mem to EvoFlex-Mem

[FlexA-Mem](https://arxiv.org/abs/2610.33274v1) groups a span of history into a **unit**. Each note keeps the original text, a short record, retrieval fields and links to related notes. The records form a chronological timeline. When more detail is needed, Unit Recovery restores a whole unit or an excerpt. Piece Recovery searches shorter verbatim passages.

When a fact changes, the closest semantic match may be out of date. Deleting it would also erase evidence needed to explain the change. EvoFlex-Mem investigates two questions separately. **Which memories remain valid? Which evidence does this question need?**

| Mechanism | FlexA-Mem paper baseline | Proposed extension |
| --- | --- | --- |
| Writing | Create a note for each unit | Decide whether to add, update or skip the unit |
| Links | Connect similar notes using record and retrieval-field embeddings | Add raw-text embeddings for conflict detection and directed links between versions |
| Timeline | Merge consecutive records to fit the budget | Filter by status and rebuild affected summaries after changes |
| Detail recovery | Select Unit or Piece Recovery in advance | Use an LLM to classify each query and combine rankings for multi-hop reasoning |
| Forgetting | Retain historical notes | Archive low-activity notes using importance, access frequency and elapsed time |

## Memory architecture

The proposed engine implements the upstream `MemoryMethod` interface. The adapter controls the recent window and token allowance. The engine handles long-term storage through `write(units)` and assembles query-specific context through `render(query, allowance)`.

```mermaid
flowchart TD
    A["Window eviction or offline unit"] --> B["BM25 + raw-text embedding search"]
    B --> C{"LLM write gate"}
    C -->|NOOP| D["Skip write"]
    C -->|ADD / UPDATE| E[("Notes, pieces and edges")]
    E --> F["Refresh indexes and invalidate affected summaries"]
    Q["Query"] --> R{"LLM intent classifier · DeepSeek Flash"}
    R -->|Skip| P["Assemble prompt"]
    R -->|Retrieve| V["Apply note visibility policy"]
    E --> V
    V --> T["Chronological timeline"]
    V --> K["Piece recovery or rank fusion"]
    T --> M["Allocate memory tokens"]
    K --> M
    M --> P
```

### Write path and conflict resolution

Each note stores two embeddings with different retrieval roles.

| Representation | Encoder input | Purpose |
| --- | --- | --- |
| $e_i^{\text{raw}}$ | Original unit text $r_i$ | Find potential conflicts before the new unit has a summary |
| $e_i$ | Short record, keywords, tags and description | Find semantically related notes and build similarity links |

1. **Segment.** Online, flush units when they leave the recent window or the session changes. Offline, split each LoCoMo session at user-turn boundaries without a recent window.
2. **Retrieve candidates.** Combine BM25 matches with cosine similarity over raw-text embeddings. Deduplicate by note ID and retain the top 3–5 active candidates when available.
3. **Decide.** A single LLM call returns structured JSON with the note fields, importance (1–5), operation, target IDs and reason. Validate targets against the candidate set. Log malformed JSON and fall back to `ADD` with the original text.
4. **Commit.** `ADD` creates a note and up to three bidirectional similarity links. `UPDATE` atomically inserts the replacement, marks the superseded notes `outdated` and adds directed edges from old to new. `NOOP` skips duplicate or low-information input.

### Lifecycle and cache consistency

A conflict makes a note **outdated**. Low activity makes it **archived**. The distinction allows historical queries to recover superseded facts without reopening all inactive memory.

By default, importance $I_i$ (1–5) sets both the initial weight and the half-life of note $i$. The access count is $n_i$ and $\Delta t_i$ is the number of days since the last access or, for an unread note, creation.

$$
h_i = h_0 \cdot 2^{\alpha(I_i-3)}, \qquad
S_i = \frac{I_i}{5} \left(1 + \ln(1+n_i)\right) 2^{-\Delta t_i/h_i}
$$

With base half-life $h_0=30$ days and sensitivity $\alpha=0.5$ (`importance_sensitivity`), importance levels 1, 3 and 5 yield half-lives of 15, 30 and 60 days. Set `adaptive_decay=False` or sensitivity to zero for fixed decay. Set `initial_importance_weighting=False` to hold the initial weight at 3/5 and isolate the effect of decay speed. Version 1 and 2 snapshots retain fixed decay.

Archive an active note when $S_i$ falls below the configured threshold. Count at most one access per answer, only when the prompt includes detail from that note. Routine timeline inclusion would otherwise keep every visible note active.

Each cached timeline summary tracks its source note IDs, versions and visibility policy. A status change, edit or deletion invalidates dependent summaries, including higher-level merges. The next read rebuilds only the affected summaries.

## Query-adaptive retrieval

Phase 5 uses **DeepSeek Flash** for intent classification. In automatic mode, one LLM call precedes retrieval. Online, the classifier receives the query and recent turns to resolve follow-ups. Offline LoCoMo evaluation supplies only the question text. The model returns a JSON object with an `intent` label and a brief `reason`.

The engine validates the label and executes the corresponding workflow below. All paths are scoped to the current user and exclude archived notes by default. Only historical queries can access relevant outdated versions.

| Intent label | Information need | Retrieval workflow |
| --- | --- | --- |
| `chitchat` | Social or conversational input with no dependency on stored facts | Bypass timeline construction and long-term retrieval. Retain the recent window. |
| `current_state` | The answer depends on the latest valid value of a changing fact | Restrict the timeline and supporting pieces to active notes. Check the same filter on graph neighbors and cached summaries. |
| `history` | The query asks for a previous value, a transition or an ordered sequence | Include relevant outdated versions, follow evolution edges and order the records by time. |
| `exact_fact` | A localized fact can be matched by an entity, identifier or exact term | Rank visible verbatim pieces with BM25 and retain their source turn IDs for evidence tracking. |
| `multi_hop` | Evidence spans multiple units or the intent remains ambiguous | For Unit + Piece Fusion, expand semantic matches by one graph hop, then fuse the resulting piece ranking with global BM25 results. |

**Fallback and cost.** On timeout, invalid JSON or an unknown label, log the failure and use Piece Recovery over active notes. Forced modes bypass classification. In automatic mode, even chatter incurs a classification call. Report routing tokens and latency separately and include them in end-to-end totals. The reader retains its 4,000-token input budget.

### Ranking and context allocation

The fusion route produces two rankings over the **same piece IDs**. The semantic path ranks notes by cosine similarity between the query embedding and each note vector $e_i$, expands one hop and orders pieces by parent rank, using local BM25 to break ties. The lexical path ranks all visible pieces directly with BM25.

**Reciprocal Rank Fusion (RRF)** combines these lists without requiring cosine and BM25 scores to share a scale.

$$
\operatorname{RRF}(p) = \sum_{L\, :\, p \in L} \frac{1}{k + \operatorname{rank}_L(p)}
$$

Ranks start at 1. The constant $k$ controls how strongly top positions influence the result. A first-place match can still be weak, so the engine applies relevance thresholds to the underlying retrieval scores and deduplicates overlapping source spans before rendering.

**Token budget.** For a prompt budget $B$, the adapter reserves a 5% safety margin and subtracts the fixed prompt $P_t$ and recent window $W_t$ once.

$$
A_t = \lfloor 0.95 B \rfloor - |P_t| - |W_t|
$$

The renderer fits the timeline into this allowance by merging older groups of up to four records. The remaining tokens go to qualifying evidence. At $B=4000$, a 500-token fixed prompt and an 800-token window leave 2,500 tokens for the timeline and details combined.

## Evaluation design

All LoCoMo runs use categories 1–4 only. Category 5 (adversarial) is excluded before sampling, tuning, routing and scoring, including all baselines and ablations. This leaves 1,540 of 1,986 questions across ten conversations and 152 of 199 in `conv-26`. These counts describe the eligible pool. The original data and question IDs are unchanged.

| Experiment | Protocol | Main measures |
| --- | --- | --- |
| LoCoMo comparison | Select 3–5 conversations, tune on the first, freeze settings and test on the rest | F1, BLEU-1, binary DeepSeek judgments, evidence Recall@k |
| Ablations | Disable gating and updates, decay, or routing and fusion one group at a time | Change in quality, latency and cost |
| Half-life ablation | Compare fixed decay, adaptive rate alone, combined weighting, no decay and MemoryBank-style decay | Retention by importance, active note count, evidence recall and answer quality |
| Memory changes | Mix 50 chatter turns with 5–10 fact or preference changes and compare against MemoryBank-style decay | Chatter rejection, update accuracy, active memory size and retention of unchanged facts |

The planned comparison uses DeepSeek Flash and the upstream token counter and cost ledger. The six baselines are full history, BM25 piece retrieval, vector unit retrieval, A-Mem and both FlexA-Mem recovery modes. Full history is an uncapped reference with actual token use reported separately. The remaining methods share the 4,000-token budget. Cost accounting covers memory construction, routing and answering. Online writes, routing, retrieval and end-to-end responses each get separate p50 and p95 latency measurements.

**A failure case to test.** Note-level updates can hide unrelated facts when only one field changes. The stress test will measure recall for unchanged facts within superseded notes.

## Technology and prototype

- **Engine** — Python, SQLite in WAL mode, in-memory vector and BM25 indexes, and reciprocal rank fusion (RRF). A shared `MemoryConfig` will control policies and thresholds.
- **Web prototype** — FastAPI and React for a research assistant with cross-session chat, an editable memory graph, live policy controls and per-turn retrieval traces.

## Repository layout

Baseline evaluation, storage and input adapters are in place. The tree describes intended module responsibilities. The engine supports adaptive retrieval. Web services are pending.

```text
EvoFlex-Mem/
├── src/evoflex_mem/      # Python package
│   ├── memory/           # Notes, write gating and lifecycle management
│   ├── retrieval/        # Query routing, BM25, vector search and RRF
│   ├── render/           # Timeline summaries and token allocation
│   ├── storage/          # SQLite persistence, indexes and cache invalidation
│   ├── llm/              # Model clients, embeddings and cost accounting
│   ├── config.py         # MemoryConfig policies and thresholds
│   └── engine.py         # MemoryMethod integration and write/render entry points
├── src/flexamem/         # Upstream LoCoMo and memory code
├── third_party/flexamem/ # Licenses, provenance and checksums
├── data/                 # Local dataset (ignored)
├── configs/              # Experiment configurations
├── scripts/              # Benchmark and evaluation scripts
├── tests/                # Package smoke test and future engine tests
├── web/                  # Research assistant prototype
│   ├── backend/          # FastAPI service
│   └── frontend/         # React interface
├── artifacts/            # Local experiment outputs (ignored)
├── .env                  # Local API settings (ignored)
├── pyproject.toml        # Python packaging and build settings
├── README.md             # English overview
├── README_zh.md          # Chinese overview
├── PLAN.md               # English implementation plan
└── PLAN_zh.md            # Chinese implementation plan
```

## Reproduce from a fresh clone

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on macOS, Linux or WSL. Skip the first two commands if already in the repository root. Setup and preflight require no API key.

```bash
git clone https://github.com/Idknowq/EvoFlex-Mem.git
cd EvoFlex-Mem
uv venv --python 3.12
uv pip install -e ".[evaluation]" -c requirements-phase1.lock
.venv/bin/python scripts/setup_data.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/heldout.py --preflight
```

The [upstream code](src/flexamem/) is pinned to `37ba0ce` and kept separate from the [EvoFlex implementation](src/evoflex_mem/). See [provenance and licenses](third_party/flexamem/README.md). File checksums work without sibling repositories or Git history.

Initial setup needs internet access. The setup script downloads and verifies LoCoMo at `data/locomo10.json` and caches the pinned MiniLM encoder and o200k_base tokenizer. To reuse a local dataset, pass `--from-file /path/to/locomo10.json` to the setup script or set `LOCOMO_DATA` to the file path. Preflight checks all four held-out conversations without generating answers.

**Paid runs** require a local `.env`. If it does not exist, run `cp .env.example .env` and fill in `BASE_URL` and `DEEPSEEK_API_KEY` for an endpoint supporting `deepseek-flash`. Credentials, data, model weights and run outputs stay local. Follow the phases below in order, or jump directly to 6.5 for the held-out evaluation, running EvoFlex before the baselines. Replay uses caches created by your own live run. Fresh model responses can vary.

## Phase 1 · Reproduce the LoCoMo baseline

```bash
.venv/bin/python scripts/phase1.py
HF_HUB_OFFLINE=1 .venv/bin/python scripts/phase1.py --replay
.venv/bin/python scripts/summarize_phase1.py
```

The [runner](scripts/phase1.py) uses the [DeepSeek Flash configuration](configs/phase1.yaml) with JSON object mode for writing. Both modes share the full memory of `conv-26` and answer the first two questions in each of categories 1–4. The upstream loader excludes adversarial questions (category 5). The 4,000-token budget uses the upstream `o200k_base` counter with a 5% reserve, capping the full input at 3,800 tokens.

With a populated cache, run only the last two commands. Replay rebuilds notes via the [MemoryMethod adapter](src/evoflex_mem/baseline.py) and checks verbatim evidence IDs, prompts, token counts, predictions and judgments for every pair. Local outputs in `artifacts/phase1/` include `summary.md`, per-question `results.json` and the call ledger `ledger.jsonl`. Move the whole run directory aside before an independent live run.

### Initial run

| Recovery | Judge correct | Mean F1 | Annotated turn hit | Mean input tokens |
| --- | ---: | ---: | ---: | ---: |
| Unit | 6/8 | 0.466 | 5/8 | 3,586.9 |
| Piece | 7/8 | 0.636 | 5/8 | 3,781.6 |

A hit requires at least one annotated turn verbatim in the prompt. This can miss other valid evidence. For `conv-26_q1`, the annotation points to D1:12, while Piece retrieved D1:14, which gives the relative date explicitly. Eight development questions verify the pipeline but cannot establish a general performance advantage.

## Phase 2 · Storage and input adapters

[MemoryEngine](src/evoflex_mem/engine.py) saves a versioned [MemoryConfig](src/evoflex_mem/config.py) snapshot per run directory. Use a new directory when settings change. The engine accepts a writer callback. The storage check imports Phase 1 notes directly, bypassing the gate.

- **Online** — `append` retains recent messages within a token budget. `switch` flushes the previous session and `flush` triggers an explicit write. SQLite queues batches before calling the writer and encoder. Use `drain` to retry interrupted batches. User, session and source turn IDs prevent duplicate notes.
- **Offline** — The [LoCoMo adapter](src/evoflex_mem/memory/offline.py) reuses upstream segmentation and preserves source turn IDs and session timestamps without a recent window. Metadata vectors use the upstream encoder. Raw vectors use mean pooling over MiniLM windows followed by L2 normalization.
- **Indexes and caches** — The [SQLite store](src/evoflex_mem/storage/store.py) uses WAL. Startup rebuilds active indexes per user. After a commit, the next search checks the revision and rebuilds the affected user's vector and BM25 indexes. Timeline cache entries track the user, visibility policy and source note versions. Editing or deleting notes preserves the original chat messages.

Run in the Phase 1 environment with the tokenizer cached. The second command also needs the Phase 1 build, LoCoMo and local MiniLM weights. Neither check needs a paid API call.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/phase2.py
```

On `conv-26`, the check verified 19 notes, 419 source turns and both 384-dimensional embeddings. Reimport after restart added zero notes and preserved search results. Outputs are under `artifacts/phase2/`.

## Phase 3 · Write gating and soft updates

Pass `complete(messages)` to `MemoryEngine` to enable the [write gate](src/evoflex_mem/memory/gate.py). It combines BM25 and raw-text cosine rankings over the user's active notes using RRF. One model call receives the incoming chunk and up to 3–5 candidates and extracts a note, importance and operation. Set `gating=False` to force additions or disable only `soft_updates` to retain duplicate filtering while treating updates as additions.

- `ADD` stores a note and pieces and links up to three active neighbors bidirectionally by metadata-vector similarity.
- `UPDATE` accepts only supplied targets. The replacement, old statuses, evolution edges and cache invalidations commit together.
- `NOOP` completes the batch with a decision record and no long-term note. Malformed JSON or invalid targets trigger a logged fallback to `ADD`. Transport failures and concurrent edits leave the batch pending for `drain(user)`.

Run in the Phase 1 environment on macOS or Linux with POSIX file locks. This script makes paid API calls and writes results and a ledger under `artifacts/phase3/<run_id>/`.

```bash
.venv/bin/python scripts/phase3.py
```

In the first synthetic run, DeepSeek Flash returned the expected operations on all six inputs and selected both correct update targets. The run also confirmed a limitation of note-level updates. The first note contained a home city and a violin hobby. Updating the city preserved the hobby in the original text but removed it from active piece search. This small test checks behavior only.

## Phase 4 · Decay and timeline caching

The [activity scorer](src/evoflex_mem/memory/lifecycle.py) uses the half-life formula above. Run `engine.maintain(user)` explicitly or let maintenance run before write-gate retrieval and timeline construction. Only active notes strictly below the threshold are archived. Raw text and outdated versions remain available.

- **Access accounting** — Pass only note IDs whose details reached the final prompt to `store.record_details(user, answer_id, note_ids)`. Repeated delivery of the same answer counts once. Candidate search and timeline inclusion never increment counters automatically.
- **Timeline** — `engine.timeline(user, allowance)` shows active notes by default. Set `history=True` to include outdated versions. Chronological groups contain up to four records. Empty slots stabilize group boundaries after removal. Cached summaries track all leaf versions. Supply `merge=flex_merge(llm)` and a distinct `merge_namespace` for the [upstream merge prompt](src/evoflex_mem/render/timeline.py). The offline default takes the first 32 tokens per child for cache testing. Summary quality remains untested.
- **Evaluation isolation** — `independent_question()` creates a temporary database copy per question. The offline check anchors time at the last session, interprets timezone-free dates as UTC and uses a fixed 365-day half-life with a 0.05 archive threshold.

After the Phase 2 import, run the offline checks.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/phase4.py
```

All 19 imported notes have importance 3, so this fixture checks only the midpoint. Phase 6 will test adaptive decay on notes spanning importance levels 1–5.

On `conv-26`, all 19 notes stayed active at days 0, 7 and 30. With a 1,000-token timeline allowance, the cold build merged four groups and the warm build reused all four. Marking one note outdated rebuilt one group and reused three. The result matched a clean rebuild. Separate synthetic tests use a seven-day half-life to exercise archiving and threshold equality. See `artifacts/phase4/summary.json`.

## Phase 5 · Intent classification and evidence fusion

New runs use a 30-day base half-life and archive notes below 0.1 activity. The [LoCoMo profile](configs/phase5.yaml) extends the base half-life to 90 days to retain early evidence (see F-003 in [FINDINGS.md](FINDINGS.md)). Both use up to 5 semantic seeds, cosine ≥ 0.25 and BM25 ≥ 1.0. Write-time candidate fusion uses `gate_rrf_k=60` and read-time evidence fusion uses `retrieval_rrf_k=60`. Version 1 snapshots retain their original shared value for both fields. Offline sweeps write to `<run_id>/sweep-v3/`.

The [classifier](src/evoflex_mem/retrieval/router.py) uses a dedicated [DeepSeek Flash role](configs/phase5.yaml). Call `engine.retrieve(user, query, session=..., answer_id=...)` to obtain the route, final prompt, selected pieces and scores, timeline sources, evolution edges and token counts. Supplying an answer ID records access only for rendered details. Offline evaluation omits the session and uses the upstream reader template and remaining allowance.

Complete Phases 1 and 2 first. The live script calls the paid classifier API. The offline sweep reuses the saved decisions. Replace `<run_id>` with the printed directory name.

```bash
.venv/bin/python scripts/phase5.py
.venv/bin/python scripts/phase5.py --sweep "artifacts/phase5/<run_id>"
```

The first run classified all [12 labeled English and Chinese cases](configs/intent_cases.json) correctly across five intents and ambiguous follow-ups, with no fallbacks. Separately, on eight development questions from `conv-26`, six used Piece and two used fusion. Five retrieved at least one annotated turn verbatim. Classification added 1,486 input and 210 output tokens for those eight queries and averaged 0.885 seconds. The largest reader prompt used 3,798 tokens under the 3,800-token cap.

This check restored Phase 1 similarity links and used the deterministic Phase 4 summarizer. It built prompts without generating or judging answers. See [the threshold comparison](FINDINGS.md#f-002--收紧检索阈值可能漏掉排名靠后的证据).

## Phase 6.1–6.2 · First-conversation development evaluation

The [runner](scripts/phase6.py) processes the 419 turns of `conv-26` in original session order. Each offline unit passes through candidate retrieval, DeepSeek Flash write gating, importance scoring, soft updates and adaptive decay. Each question runs against a private database copy at the final session time. Only the question reaches the router. Timeline merges use the upstream prompt and reuse identical model requests within the run. The gold answer is read for scoring after generation.

The following run makes paid API calls. Use `--build-only` to stop after ingestion. Repeating the command resumes local checkpoints. The [offline report](scripts/summarize_phase6.py) audits IDs, prompts, budgets, evidence and scores.

```bash
.venv/bin/python scripts/phase6.py
.venv/bin/python scripts/summarize_phase6.py
```

Local outputs under `artifacts/phase6/conv-26/` include `summary.md`, per-question scores in `questions.csv`, retrieval traces in `retrieval/` and usage in `ledger.jsonl`.

**Development results.** DeepSeek Flash judged 127/152 answers correct (83.6%). Mean F1 was 0.535 and mean sentence BLEU-1 was 0.425. Full reader inputs averaged 3,778 tokens and peaked at 3,798 under the upstream counter. The provider maximum was 3,929. Routing, merges and grading are accounted for separately.

| Type | Correct | F1 | At least one evidence hit | Mean evidence recall |
| --- | ---: | ---: | ---: | ---: |
| Single-hop | 61/70 | 0.547 | 52/70 | 73.6% |
| Temporal | 33/37 | 0.684 | 32/37 | 86.5% |
| Multi-hop | 22/32 | 0.408 | 17/32 | 33.9% |
| Open-domain | 11/13 | 0.355 | 7/11 | 43.9% |
| Overall | 127/152 | 0.535 | 108/150 | 66.1% |

Evidence recall averages the fraction of annotated source turns present in rendered pieces per question. Two open-domain questions lacked annotations and still count toward answer scores. All 19 units produced ADD decisions and stayed active. This run cannot establish gains from updates, decay or comparisons with baselines.

## Phase 6.3 · Paired baselines and retrieval calibration

The two FlexA-Mem modes reuse the Phase 1 memory and timeline merge cache. We generated 304 fresh baseline answers and paired them with Phase 6.2 by ID, question, category, gold answer and evidence. All three use DeepSeek Flash, a 4,000-token reader budget and the same reader and judge templates.

| Method | Correct | Accuracy | F1 | BLEU-1 | Mean verbatim recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlexA-Mem Unit | 111/152 | 73.03% | 0.456 | 0.357 | 66.94% |
| FlexA-Mem Piece | 122/152 | 80.26% | 0.523 | 0.397 | 67.00% |
| EvoFlex-Mem | 127/152 | 83.55% | 0.535 | 0.425 | 66.11% |

Against Piece, EvoFlex-Mem alone answered 11 questions correctly and Piece alone answered six. EvoFlex-Mem gained four multi-hop answers and lost one temporal answer on net. Verbatim evidence recall was slightly lower. See section 6.5 for the separate held-out results.

Run after Phase 1 and Phase 6.2. The first command uses paid API calls. Add `--preflight` to check prompts only. The remaining commands run offline. Calibration reuses recorded intents except for forced modes and excludes incomplete replays from ranking.

```bash
.venv/bin/python scripts/phase63.py
.venv/bin/python scripts/calibrate_phase6.py
.venv/bin/python scripts/compare_phase6.py
```

Find the paired CSV and report in `artifacts/phase6/conv-26/baselines/`.

## Phase 6.4 · Selection and frozen settings

The [frozen profile](configs/phase6_frozen.yaml) uses automatic `intent-v2` routing with both RRF constants at 60. The revised prompt emphasizes lists, counts and comparisons that require multiple facts. New routers use this version by default. Earlier experiments explicitly retain `intent-v1`. The LoCoMo base half-life stays at 90 days and the online default stays at 30.

| Router | Retrieval RRF | Correct | Accuracy | F1 | Mean verbatim recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 60 | 127/152 | 83.55% | 0.5347 | 66.11% |
| Original | 10 | 123/152 | 80.92% | 0.5352 | 68.50% |
| Forced Fusion | 60 | 124/152 | 81.58% | 0.5295 | 69.78% |
| **Revised** | **60** | **128/152** | **84.21%** | 0.5348 | 67.78% |
| Revised | 10 | 126/152 | 82.89% | 0.5362 | 71.17% |

Selection prioritized judge accuracy with F1 as a tiebreaker. The selected profile fixed two answers and lost one on a single development conversation. Held-out performance remains unknown. All runs used the same write snapshot. Variants sharing a router reused its decisions, and identical model requests reused cached outputs. The local report describes cost and latency estimates.

Run after Phase 6.2. The first Python command makes paid API calls. The second audits saved results offline.

```bash
.venv/bin/python scripts/phase64.py
.venv/bin/python scripts/summarize_phase64.py
```

The report and paired results `summary.md` and `paired.csv` are under `artifacts/phase6/conv-26/selection/`.

## 6.5 · Held-out evaluation

Only conv-26 was used for tuning. Build separate chronological stores for conv-30, 41, 42 and 43 with frozen intent-v2, retrieval RRF 60 and DeepSeek Flash. Each question reads an isolated snapshot with a 5% reserve inside the 4,000-token reader budget. The first run covers EvoFlex-Mem alone.

```bash
.venv/bin/python scripts/heldout.py --preflight
.venv/bin/python scripts/heldout.py
.venv/bin/python scripts/summarize_heldout.py
```

The second command uses paid APIs. Add `--cid conv-42` to resume a single conversation. The final command audits checkpoints offline and exports `summary.md`, `summary.json` and `questions.csv` under `artifacts/heldout/`. Answer metrics include all 610 questions in categories 1–4. Three questions with invalid evidence IDs retain their original annotations in the manifests.

The judge accepted **454/610 answers (74.43%)**. Mean accuracy with equal conversation weights was 72.61%. F1 was 0.5191 and BLEU-1 was 0.3916. Mean verbatim evidence recall was 66.11% across 607 valid annotations. Peak provider reader input was 3,933 tokens.

### Paired held-out comparison

| Method | Correct | Accuracy | F1 | BLEU-1 | Mean evidence recall |
|---|---:|---:|---:|---:|---:|
| FlexA-Mem Unit | 423/610 | 69.34% | 0.4728 | 0.3563 | 59.07% |
| FlexA-Mem Piece | 482/610 | 79.02% | 0.5482 | 0.4142 | 70.88% |
| EvoFlex-Mem | 454/610 | 74.43% | 0.5191 | 0.3916 | 66.11% |

Both baselines share one upstream store per conversation. The second command uses paid APIs. The last command replays prompts offline and writes `comparison.md`, `comparison.json` and `paired.csv` under `artifacts/heldout/baselines/`.

```bash
.venv/bin/python scripts/heldout_baselines.py --preflight
.venv/bin/python scripts/heldout_baselines.py
.venv/bin/python scripts/compare_heldout.py
```

## Following the project

The [implementation plan](PLAN.md) tracks seven milestones with acceptance criteria. The first milestone verified both recovery modes on the same LoCoMo examples with matching evidence IDs and token counts on replay.

To run the original baseline, see the upstream [setup instructions](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/setup.md) and [reproduction guide](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/reproduce.md).
