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

## How memory will work

Suppose a user says “I live in Shanghai” and later “I moved to Hangzhou.” A question about their current home should retrieve Hangzhou. A question about the move should recover both statements in order, with a link from the older note to the newer one.

| Stage | Planned behavior |
| --- | --- |
| Capture | Keep recent messages verbatim. When a chunk leaves the window or the session changes, look up 3–5 related notes using BM25 and raw-text embeddings. |
| Write | One LLM call extracts a note, scores importance and chooses ADD, UPDATE or NOOP. An update preserves the old text, marks it outdated and links it to its replacement. |
| Maintain | Archive low-activity notes using importance, elapsed time and access count. Refresh affected timeline summaries when notes change. |
| Retrieve | Skip small talk, favor the timeline for changes over time, use exact passages for facts and combine graph and keyword retrieval for multi-hop questions. |
| Render | Fit the timeline and deduplicated evidence into the space left after the prompt and recent messages. Leave unused space when evidence is weak. |

```mermaid
flowchart TD
    A["Recent window or offline chunks"] --> B{"Find candidates and decide"}
    B -->|NOOP| C["Skip write"]
    B -->|ADD / UPDATE| D[("Notes and version links")]
    E["Question"] --> F{"Route by intent"}
    D --> G["Select timeline and evidence by status"]
    F -->|Timeline / Piece / Fusion| G
    G --> H["Pack prompt"]
    F -->|Small talk| H
    H --> I["Answer"]
```

## How questions select evidence

| User input | Route | Expected evidence |
| --- | --- | --- |
| “Thanks!” | Skip | No long-term memory needed |
| “Where do I live now?” | Current state | Only the active Hangzhou record |
| “Where did I move from and to?” | History | Shanghai, Hangzhou and the link between them |
| “Which train did I take on moving day?” | Piece | A passage naming the train, or an explicit evidence gap |
| “Why did I switch to remote work after moving?” | Fusion | Combine relocation and commute records, then check whether the user actually gave a reason |

**Combining rankings.** One path finds similar notes by vector search, expands one graph hop and ranks pieces within those units. The other runs BM25 over all visible pieces. Reciprocal rank fusion (RRF) combines the two lists by piece ID. Status checks also apply to graph neighbors and cached summaries so an obsolete fact cannot slip back into a current-state answer.

**Budget example.** With the upstream 5% safety margin, a 4,000-token budget leaves 3,800 tokens. If instructions and the question take 500 and recent messages take 800, the timeline and details share 2,500 tokens. Offline LoCoMo replay omits the online window.

## Evaluation design

| Experiment | Protocol | Main measures |
| --- | --- | --- |
| LoCoMo comparison | Select 3–5 conversations, tune on the first, freeze settings and test on the rest | F1, BLEU-1, binary DeepSeek judgments, evidence Recall@k |
| Ablations | Disable gating and updates, decay, or routing and fusion one group at a time | Change in quality, latency and cost |
| Memory changes | Mix 50 chatter turns with 5–10 fact or preference changes and compare against MemoryBank-style decay | Chatter rejection, update accuracy, active memory size and retention of unchanged facts |

The six baselines are full history, BM25 piece retrieval, vector unit retrieval, A-Mem and both FlexA-Mem recovery modes. Full history is an uncapped reference with actual token use reported separately. The remaining methods share the 4,000-token budget. Cost accounting covers both memory construction and answering. Online writes, retrieval and end-to-end responses each get separate p50 and p95 latency measurements.

**A failure case to test.** A note might contain both a city and an occupation. Marking the entire note outdated after a move could hide the still-valid occupation. The stress test will check for this loss of evidence.

## Technology and prototype

- **Engine** — Python, SQLite in WAL mode, in-memory vector and BM25 indexes, and reciprocal rank fusion (RRF). A shared `MemoryConfig` will control policies and thresholds.
- **Web prototype** — FastAPI and React for a research assistant with cross-session chat, an editable memory graph, live policy controls and per-turn retrieval traces.

## Following the project

The [implementation plan](PLAN.md) tracks seven milestones with acceptance criteria. The first is to replay both recovery modes on the same LoCoMo examples and verify evidence IDs and token counts.

This repository currently contains design documents only. To run the original baseline, see the upstream [setup instructions](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/setup.md) and [reproduction guide](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/reproduce.md).
