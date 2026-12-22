# EvoFlex-Mem: Dynamic Memory Lifecycle Management and Query-Adaptive Retrieval for LLM Agents

[中文版](README_zh.md) · [Implementation plan](PLAN.md)

EvoFlex-Mem is a graduation research project built on [FlexA-Mem](https://github.com/WujiangXu/Flex-Amem). It investigates whether an agent can track changing facts and recover the right evidence for each question within a 4,000-token prompt budget.

**Status** — Design stage. The engine, experiments and web prototype described below are planned. No performance gains have been established.

## From FlexA-Mem to EvoFlex-Mem

[FlexA-Mem](https://arxiv.org/abs/2610.33274v1) groups a span of history into a **unit**. Each note keeps the original text, a short record, retrieval fields and links to related notes. The records form a chronological timeline. When more detail is needed, Unit Recovery restores a whole unit or an excerpt. Piece Recovery searches shorter verbatim passages.

When a fact changes, the closest semantic match may be out of date. Deleting it would also erase evidence needed to explain the change. EvoFlex-Mem investigates two questions separately. **Which memories remain valid? Which evidence does this question need?**

| Mechanism | FlexA-Mem paper baseline | Proposed extension |
| --- | --- | --- |
| Writing | Create a note for each unit | Decide whether to add, update or skip the unit |
| Links | Connect similar notes using record and retrieval-field embeddings | Add raw-text embeddings for conflict detection and directed links between versions |
| Timeline | Merge consecutive records to fit the budget | Filter by status and rebuild affected summaries after changes |
| Detail recovery | Select Unit or Piece Recovery in advance | Route each question and combine rankings for multi-hop reasoning |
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
    Q["Query"] --> R{"Intent router"}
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

The initial decay model combines importance $I$, access count $n$ and elapsed time $\Delta t$ since the last access or creation. The configurable half-life $h$ uses the same time unit as $\Delta t$.

$$
S_i = \frac{I_i}{5} \left(1 + \ln(1+n_i)\right) 2^{-\Delta t_i/h}
$$

Archive an active note when $S_i$ falls below the configured threshold. Count at most one access per answer, only when the prompt includes detail from that note. Routine timeline inclusion would otherwise keep every visible note active.

Each cached timeline summary tracks its source note IDs, versions and visibility policy. A status change, edit or deletion invalidates dependent summaries, including higher-level merges. The next read rebuilds only the affected summaries.

## Query-adaptive retrieval

The initial **rule-based router** selects a visibility policy and a recovery method for each query. It logs both decisions for evaluation. All retrieval paths are scoped to the current user and exclude archived notes by default.

| Route | Selection rule | Retrieval workflow |
| --- | --- | --- |
| **Skip** | Social or conversational input with no dependency on stored facts | Bypass timeline construction and long-term retrieval. Retain the recent window. |
| **Current state** | The answer depends on the latest valid value of a changing fact | Restrict the timeline and supporting pieces to active notes. Check the same filter on graph neighbors and cached summaries. |
| **History** | The query asks for a previous value, a transition or an ordered sequence | Include relevant outdated versions, follow evolution edges and order the records by time. |
| **Piece Recovery** | A localized fact can be matched by an entity, identifier or exact term | Rank visible verbatim pieces with BM25 and retain their source turn IDs for evidence tracking. |
| **Unit + Piece Fusion** | Evidence spans multiple units or the intent is ambiguous | Expand semantic matches by one graph hop, then fuse the resulting piece ranking with global BM25 results. |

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

| Experiment | Protocol | Main measures |
| --- | --- | --- |
| LoCoMo comparison | Select 3–5 conversations, tune on the first, freeze settings and test on the rest | F1, BLEU-1, binary DeepSeek judgments, evidence Recall@k |
| Ablations | Disable gating and updates, decay, or routing and fusion one group at a time | Change in quality, latency and cost |
| Memory changes | Mix 50 chatter turns with 5–10 fact or preference changes and compare against MemoryBank-style decay | Chatter rejection, update accuracy, active memory size and retention of unchanged facts |

The planned comparison uses DeepSeek Flash and the upstream token counter and cost ledger. The six baselines are full history, BM25 piece retrieval, vector unit retrieval, A-Mem and both FlexA-Mem recovery modes. Full history is an uncapped reference with actual token use reported separately. The remaining methods share the 4,000-token budget. Cost accounting covers both memory construction and answering. Online writes, retrieval and end-to-end responses each get separate p50 and p95 latency measurements.

**A failure case to test.** Note-level updates can hide unrelated facts when only one field changes. The stress test will measure recall for unchanged facts within superseded notes.

## Technology and prototype

- **Engine** — Python, SQLite in WAL mode, in-memory vector and BM25 indexes, and reciprocal rank fusion (RRF). A shared `MemoryConfig` will control policies and thresholds.
- **Web prototype** — FastAPI and React for a research assistant with cross-session chat, an editable memory graph, live policy controls and per-turn retrieval traces.

## Repository layout

The Python package scaffold and import smoke test are in place. The tree describes intended module responsibilities. The engine, benchmark scripts and web services are still pending.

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

## Following the project

The [implementation plan](PLAN.md) tracks seven milestones with acceptance criteria. The first is to replay both recovery modes on the same LoCoMo examples and verify evidence IDs and token counts.

To run the original baseline, see the upstream [setup instructions](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/setup.md) and [reproduction guide](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/reproduce.md).
