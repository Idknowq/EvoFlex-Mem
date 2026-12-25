# EvoFlex-Mem

**基于 FlexA-Mem 的智能体记忆生命周期管理与自适应检索研究**

[English](README.md) · [实施计划](PLAN_zh.md) · [研究发现与已知问题](FINDINGS.md)

本毕业设计基于 [FlexA-Mem](https://github.com/WujiangXu/Flex-Amem)，研究智能体能否在 4,000 Token 的提示词预算内，跟踪事实变化，并根据问题选择合适的检索方式，找回回答所需的证据。

**项目状态**　已验证基线回放、存储、输入适配、写入门控、冲突软更新、动态遗忘和时间线缓存。自适应检索已通过开发测试。已完成首个对话的 152 题三组配对开发评测，另在 610 道留出题上完成三组对比，Piece 准确率最高。其余基线与 Web 原型待实施。

[从零复现](#从零复现)

## 从 FlexA-Mem 到 EvoFlex-Mem

[FlexA-Mem 原论文](https://arxiv.org/abs/2610.33274v1) 将一段历史组织为一个单元（Unit）。每个单元保存原文、摘要、检索字段和关联边。摘要按时间排列，构成时间线。需要细节时，系统可以恢复整个单元或节选，也可以直接检索更短的原文片段（Piece）。

当同一件事有多个版本时，语义最相近的记录可能已经过时。但如果直接删除旧记录，智能体又会失去解释变化过程所需的证据。EvoFlex-Mem 将分别研究**哪些记忆仍然有效**和**当前问题需要哪些证据**。

| 机制 | FlexA-Mem 论文基线 | EvoFlex-Mem 拟议改动 |
| --- | --- | --- |
| 写入 | 每个单元生成一条笔记 | 判断应新增、更新还是跳过 |
| 关联 | 根据摘要和检索字段的向量相似度连边 | 另存原文向量用于发现冲突，用有向边记录版本演化 |
| 时间线 | 按预算合并连续摘要 | 按状态筛选笔记，失效后重算受影响的合并摘要 |
| 细节恢复 | 预先指定 Unit 或 Piece 模式 | 由 LLM 识别查询意图并选择检索策略，多跳问题融合两路结果 |
| 遗忘 | 保留历史笔记 | 结合重要度、访问次数和时间衰减归档低活跃笔记 |

## 记忆架构

引擎计划沿用上游的 `MemoryMethod` 接口。适配层管理近期窗口并计算可用的 Token 预算。记忆引擎通过 `write(units)` 写入长期记忆，通过 `render(query, allowance)` 为当前查询组装记忆上下文。

```mermaid
flowchart TD
    A["滑出近期窗口的单元或离线单元"] --> B["BM25 与原文向量联合检索"]
    B --> C{"LLM 写入门控"}
    C -->|NOOP| D["跳过写入"]
    C -->|ADD / UPDATE| E[("笔记、片段与关联边")]
    E --> F["刷新索引并使相关摘要缓存失效"]
    Q["查询"] --> R{"LLM 意图识别 · DeepSeek Flash"}
    R -->|跳过检索| P["组装提示词"]
    R -->|检索| V["按可见性策略筛选笔记"]
    E --> V
    V --> T["按时间排列摘要"]
    V --> K["片段检索或排名融合"]
    T --> M["分配记忆的 Token 预算"]
    K --> M
    M --> P
```

### 写入流程与冲突处理

每条笔记保存两种向量，分别用于写入前的冲突检测和查询时的语义检索。

| 向量 | 编码器输入 | 用途 |
| --- | --- | --- |
| $e_i^{\text{raw}}$ | 单元原文 $r_i$ | 在新单元生成摘要前，召回可能与其冲突的旧笔记 |
| $e_i$ | 简短摘要、关键词、标签和描述 | 检索语义相关的笔记并建立相似关系边 |

1. **切分单元**　在线对话中，单元滑出近期窗口时触发写入，切换会话时处理窗口内剩余内容。离线评测不使用近期窗口，按用户发言的轮次边界切分每个 LoCoMo 会话。
2. **召回候选**　合并 BM25 关键词检索和原文向量余弦相似度检索的结果，按笔记 ID 去重，保留排名靠前的 3～5 条活跃笔记。候选不足时保留全部。
3. **写入决策**　一次 LLM 调用返回结构化 JSON，包含笔记字段、重要度（1～5 分）、操作类型、目标笔记 ID 和决策理由。目标 ID 必须属于候选集。若 JSON 解析失败，记录日志并按 `ADD` 保存原文。
4. **提交变更**　`ADD` 新建笔记，并与最多三条已有笔记建立双向相似关系。`UPDATE` 在同一事务中插入新笔记，将被替代的旧笔记标为 `outdated`，再添加从旧版本指向新版本的演化边。`NOOP` 跳过重复或信息量低的输入。

### 记忆生命周期与缓存一致性

旧事实被新事实替代时，笔记进入**过时（outdated）**状态。笔记活跃度过低时，进入**归档（archived）**状态。区分这两种状态后，历史查询可以找回旧版本，同时排除已归档的笔记。

默认情况下，笔记重要度 $I_i$（1～5）同时决定初始权重和半衰期。$n_i$ 为访问次数，$\Delta t_i$ 为距上次访问的天数，未访问时从创建时刻算起。

$$
h_i = h_0 \cdot 2^{\alpha(I_i-3)}, \qquad
S_i = \frac{I_i}{5} \left(1 + \ln(1+n_i)\right) 2^{-\Delta t_i/h_i}
$$

默认基础半衰期 $h_0$ 为 30 天，敏感度 $\alpha$（`importance_sensitivity`）为 0.5。重要度 1、3、5 的半衰期分别为 15、30、60 天。设置 `adaptive_decay=False` 或将敏感度设为 0 可恢复固定半衰期。设置 `initial_importance_weighting=False` 可将初始权重统一为 3/5，单独检验衰减速度的影响。版本 1、2 的快照沿用固定半衰期。

当活跃度 $S_i$ 低于设定阈值时，系统将活跃笔记归档。只有笔记的详细内容进入最终提示词时才计为一次访问，每轮回答每条笔记最多计一次。常规时间线中的摘要展示不计入访问次数，以免所有可见笔记都因反复展示而长期保持活跃。

每条时间线摘要缓存记录来源笔记的 ID、版本和可见性策略。笔记状态变化、编辑或删除时，依赖它的摘要缓存逐级失效，包括由这些摘要再合并而成的上层缓存。下次读取时只重算受影响的摘要。

## 查询自适应检索

第五阶段使用 **DeepSeek Flash** 进行意图分类。自动模式下，检索前调用一次模型。在线输入包括当前查询和用于理解追问的近期对话，离线 LoCoMo 评测只提供问题文本。模型返回包含 `intent` 和简短 `reason` 的 JSON 对象。

引擎校验意图标签后执行下表中的检索流程。所有路径都限定在当前用户范围内，默认排除已归档笔记。只有历史查询可以读取相关的过时版本。

| 意图标签 | 模型识别的需求 | 引擎执行流程 |
| --- | --- | --- |
| `chitchat` | 闲聊或社交性输入，无需依赖长期记忆中的事实 | 保留近期窗口，跳过时间线构建和长期记忆检索。 |
| `current_state` | 回答依赖某项可变事实的最新有效值 | 时间线和原文片段只取自活跃笔记。对图邻居和缓存摘要执行相同的状态过滤。 |
| `history` | 查询涉及旧值、状态变化或事件先后顺序 | 纳入相关的过时版本，沿演化边追踪变更，按时间顺序排列记录。 |
| `exact_fact` | 可通过实体、标识符或精确术语定位单个事实 | 用 BM25 对可见原文片段排序，保留来源轮次 ID，便于追溯证据。 |
| `multi_hop` | 需要跨单元推理，或结合上下文后意图仍不明确 | 采用 Unit + Piece 融合，从语义匹配的笔记出发扩展一跳图邻居，将得到的片段排名与全局 BM25 排名融合。 |

**异常处理与成本**　若请求超时、JSON 无效或标签未知，记录原因并回退到仅检索活跃笔记的 Piece 模式。强制指定检索模式时跳过分类调用。自动模式下，闲聊仍有分类开销。路由 Token 和延迟单独统计并计入端到端总量，回答模型的 4,000 Token 输入预算保持不变。

### 排名融合与上下文预算分配

融合路由以**片段 ID** 对齐两路检索结果。语义检索先按查询向量与笔记向量 $e_i$ 的余弦相似度对笔记排序，再扩展一跳图邻居。片段按所属笔记的排名排列，同一排名下再按局部 BM25 得分排序。关键词检索则直接用 BM25 对所有可见片段排序。

**倒数排名融合（Reciprocal Rank Fusion，RRF）** 依据名次合并两路结果，无需将余弦相似度与 BM25 得分归一化到同一尺度。

$$
\operatorname{RRF}(p) = \sum_{L\, :\, p \in L} \frac{1}{k + \operatorname{rank}_L(p)}
$$

对片段 $p$，只在包含它的排名列表 $L$ 中累加得分。名次从 1 开始，常数 $k$ 控制靠前名次对融合得分的影响。即使排名第一，片段也可能与查询关联很弱。因此，引擎还会根据原始检索得分设置相关性阈值，并在组装上下文前对原文范围重叠的片段去重。

**Token 预算**　设提示词总预算为 $B$，适配层预留 5% 的安全余量，再扣除固定提示词 $P_t$ 和近期窗口 $W_t$ 的 Token 数，得到长期记忆可用预算 $A_t$。这两项开销只扣除一次。

$$
A_t = \lfloor 0.95 B \rfloor - |P_t| - |W_t|
$$

预算不足时，渲染器从最早的记录开始，每次合并最多四条连续摘要。时间线占用预算后，剩余空间用于放入达到相关性阈值的证据。当 $B=4000$、固定提示词占 500 Token、近期窗口占 800 Token 时，时间线与详细证据合计可用 2,500 Token。

## 实验设计

所有 LoCoMo 实验仅使用类别 1～4。主实验、各基线和消融实验均在抽样前排除类别 5（对抗题），不参与调参、路由、评分或指标分母计算。十个对话共 1,986 题，保留 1,540 题，其中 `conv-26` 从 199 题保留 152 题。这是可用题量，实际评测规模按各阶段说明确定。原始数据和题目编号保持不变。

| 实验 | 方法 | 主要观察指标 |
| --- | --- | --- |
| LoCoMo 主对比 | 选取 3～5 个对话，仅在第一个上调参，冻结配置后测试其余对话 | F1、BLEU-1、DeepSeek 二元判分、证据 Recall@k |
| 消融 | 分别关闭门控与软更新、动态遗忘、路由与融合 | 各组机制对质量、延迟和成本的影响 |
| 半衰期消融 | 对照固定衰减、仅调节半衰期、联合加权、不遗忘和 MemoryBank 式衰减 | 分重要度统计保留率、活跃笔记数、证据召回和答案质量 |
| 记忆变更压测 | 50 轮闲聊加 5～10 次事实或偏好变更，对照 MemoryBank 式衰减 | 闲聊过滤率、更新准确率、活跃记忆体积、未变事实保留率 |

实验计划使用 DeepSeek Flash，复用上游的 Token 计数器和成本账本。六种基线包括完整历史、BM25 片段检索、向量单元检索、A-Mem 和 FlexA-Mem 的 Unit、Piece 两种模式。完整历史不设预算上限，单列实际用量，其余方法使用统一的 4,000 Token 预算。成本统计覆盖记忆构建、意图分类与回答，分别报告在线写入、路由、检索和端到端耗时的 p50 与 p95。

**需要验证的风险**　当一条笔记中仅有部分事实发生变化时，按整条笔记更新可能隐藏其他仍有效的事实。专项压测将统计被替代笔记中未变事实的召回率。

## 技术栈与原型

- **记忆引擎**　使用 Python、SQLite WAL 模式、内存向量与 BM25 索引，以倒数排名融合（RRF）合并检索结果。通过统一的 `MemoryConfig` 管理策略和阈值。
- **Web 原型**　使用 FastAPI 和 React 构建科研助手，支持跨会话对话、记忆图谱编辑、策略热更新和单轮检索追踪。

## 项目目录

目前已实现基线评测、持久化存储与输入适配。下图标注各模块的预期职责，引擎已支持自适应检索，Web 服务待实施。

```text
EvoFlex-Mem/
├── src/evoflex_mem/      # Python 核心包
│   ├── memory/           # 笔记、写入门控与生命周期管理
│   ├── retrieval/        # 查询路由、BM25、向量检索与排名融合
│   ├── render/           # 时间线摘要与 Token 预算分配
│   ├── storage/          # SQLite 持久化、索引与缓存失效
│   ├── llm/              # 模型调用、向量编码与成本统计
│   ├── config.py         # MemoryConfig 策略与阈值
│   └── engine.py         # MemoryMethod 适配与写入、渲染入口
├── src/flexamem/         # 原版 LoCoMo 与记忆引擎
├── third_party/flexamem/ # 许可、来源及文件校验值
├── data/                 # 本地数据（Git 忽略）
├── configs/              # 实验配置
├── scripts/              # 基准测试与评估脚本
├── tests/                # 包导入测试与后续引擎测试
├── web/                  # 科研助手原型
│   ├── backend/          # FastAPI 后端
│   └── frontend/         # React 前端
├── artifacts/            # 本地实验产物（Git 忽略）
├── .env                  # 本地 API 配置（Git 忽略）
├── pyproject.toml        # Python 包与构建配置
├── README.md             # 英文项目说明
├── README_zh.md          # 中文项目说明
├── PLAN.md               # 英文实施计划
└── PLAN_zh.md            # 中文实施计划
```

## 从零复现

在 macOS、Linux 或 WSL 下使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。命令从克隆仓库开始。若已在项目根目录，可跳过前两行。前期检查无需 API 密钥。

```bash
git clone https://github.com/Idknowq/EvoFlex-Mem.git
cd EvoFlex-Mem
uv venv --python 3.12
uv pip install -e ".[evaluation]" -c requirements-phase1.lock
.venv/bin/python scripts/setup_data.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/heldout.py --preflight
```

[原版代码](src/flexamem/)固定在 `37ba0ce`，[EvoFlex 实现](src/evoflex_mem/)单独维护。[来源与许可](third_party/flexamem/README.md)列出迁移范围。校验使用文件哈希，无需相邻仓库或完整 Git 历史。

首次安装需要联网。准备脚本下载并校验 LoCoMo，保存至 `data/locomo10.json`，同时缓存指定版本的 MiniLM 与 o200k_base。已有数据可使用 `scripts/setup_data.py --from-file /path/to/locomo10.json`，或设置 `LOCOMO_DATA` 指向文件。预检核对四个留出对话，不会生成回答。

**付费步骤**　若尚无本地配置，执行 `cp .env.example .env`，填写支持 `deepseek-flash` 的 `BASE_URL` 和 `DEEPSEEK_API_KEY`。密钥、数据、模型和运行产物不随仓库发布。下文各阶段按顺序执行。只复现留出集时可直接跳至 6.5，先运行 EvoFlex，再运行两组基线。回放依赖本地首次运行的缓存。重新调用模型时结果可能变化。

## Phase 1 · LoCoMo 基线复现

```bash
.venv/bin/python scripts/phase1.py
HF_HUB_OFFLINE=1 .venv/bin/python scripts/phase1.py --replay
.venv/bin/python scripts/summarize_phase1.py
```

[评测脚本](scripts/phase1.py) 使用 [DeepSeek Flash 配置](configs/phase1.yaml)，写入时使用 JSON 对象模式。两种模式共享 `conv-26` 的完整记忆，各评测类别 1～4 的前两题。沿用上游加载器排除对抗题（类别 5）。4,000 Token 预算按上游 `o200k_base` 计数，预留 5% 后，完整输入上限为 3,800 Token。

已有缓存时只需执行最后两行。回放通过 [MemoryMethod 适配器](src/evoflex_mem/baseline.py) 从缓存重建笔记，逐题核对原文证据 ID、提示词、Token 数、回答和判分。结果保存在 `artifacts/phase1/`，其中 `summary.md` 为汇总，`results.json` 为逐题记录，`ledger.jsonl` 为调用账本。开始独立实验前先移走整个运行目录。

### 首次运行结果

| 恢复模式 | 判对题数 | 平均 F1 | 标注原文命中 | 平均输入 Token |
| --- | ---: | ---: | ---: | ---: |
| Unit | 6/8 | 0.466 | 5/8 | 3,586.9 |
| Piece | 7/8 | 0.636 | 5/8 | 3,781.6 |

命中要求至少一条标注轮次的原文进入提示词。该指标会漏计其他有效证据。例如 `conv-26_q1` 标注的是 D1:12，但 Piece 找回的 D1:14 才明确给出了相对时间。8 道开发集样题仅用于验证流程，无法据此判断哪种模式总体更优。

## Phase 2 · 存储与输入适配

[MemoryEngine](src/evoflex_mem/engine.py) 为每个运行目录保存带版本的 [MemoryConfig](src/evoflex_mem/config.py) 快照。配置不一致时需使用新的运行目录。引擎接收外部提供的笔记生成函数。存储测试直接导入第一阶段的笔记，跳过门控。

- **在线对话**　`append` 按 Token 预算保留近期消息，`switch` 写出旧会话的剩余内容，`flush` 可显式触发写出。SQLite 先持久化待处理批次，再调用生成函数和编码器。中断后可调用 `drain` 重试。用户、会话和来源轮次 ID 共同标识消息，重复提交不会新增笔记。
- **离线回放**　[LoCoMo 适配器](src/evoflex_mem/memory/offline.py) 复用上游分段逻辑，保留原始轮次 ID 和会话时间，跳过近期窗口。摘要向量沿用原版编码方式，原文按 MiniLM 输入长度分块，对向量取均值并做 L2 归一化。
- **索引与缓存**　[SQLite 存储层](src/evoflex_mem/storage/store.py) 启用 WAL。启动时重建各用户的活跃笔记索引。变更提交后，下一次检索按版本号重建受影响用户的向量和 BM25 索引。时间线缓存按用户、策略和来源笔记版本隔离。编辑或删除笔记保留原始消息，删除笔记不等同于清除聊天记录。

在第一阶段环境中执行下列命令。单元测试需要本地分词表，第二条命令还需要第一阶段的笔记缓存、LoCoMo 和本地 MiniLM 模型，无需调用付费 API。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/phase2.py
```

在 `conv-26` 上验证了 19 条笔记、419 个来源轮次和两组 384 维向量。重启后重复导入新增 0 条笔记，检索结果一致。运行产物位于 `artifacts/phase2/`。

## Phase 3 · 写入门控和冲突软更新

向 `MemoryEngine` 传入 `complete(messages)` 启用[写入门控](src/evoflex_mem/memory/gate.py)。引擎按用户筛选活跃笔记，使用 RRF 合并 BM25 和原文向量余弦排名，将最多 3～5 条候选与新对话块一起交给模型。单次请求完成笔记提取、重要度评分和操作决策。设置 `gating=False` 强制新增，单独设置 `soft_updates=False` 保留去重并将更新改为新增。

- `ADD` 新建笔记和片段，按摘要向量相似度与最多三条活跃笔记建立双向连接。
- `UPDATE` 只允许替代候选集内的笔记。新笔记、旧版本状态、演化边和缓存失效在同一事务内提交。
- `NOOP` 记录决策并完成批次，不生成长期笔记。无效 JSON 或越界目标会触发警告并回退到 `ADD`。网络错误或并发修改会保留待处理批次，之后可调用 `drain(user)` 重试。

在第一阶段环境中执行以下命令。门控使用 POSIX 文件锁，支持 macOS 和 Linux。脚本会调用付费 API，结果与调用账本保存在 `artifacts/phase3/<run_id>/`。

```bash
.venv/bin/python scripts/phase3.py
```

首次合成测试中，DeepSeek Flash 对 6 条输入均给出了预期操作，两次住址变更也都指向正确的旧笔记。测试同时确认了笔记级更新的局限。首条笔记同时包含住址与小提琴爱好，更新住址后，爱好仍保存在原文中，但活跃片段检索无法找回它。该小样本仅验证流程。

## Phase 4 · 动态遗忘与时间线缓存

[活跃度计算](src/evoflex_mem/memory/lifecycle.py) 使用上文的半衰期公式。调用 `engine.maintain(user)`，或在门控召回、构建时间线前执行维护。仅当活跃度严格低于阈值时归档活跃笔记。原文和过时版本保留。

- **访问计数**　调用方将最终提示词中实际展示细节的笔记 ID 传给 `store.record_details(user, answer_id, note_ids)`。同一回答重复提交不会重复计数。候选召回和时间线摘要不会自动增加访问次数。
- **时间线**　`engine.timeline(user, allowance)` 默认只显示活跃笔记，`history=True` 额外包含过时版本。按时间顺序每组最多合并四条，保留删除或失效记录的位置以稳定分组。缓存跟踪所有底层笔记版本。配置 `merge=flex_merge(llm)` 和独立的 `merge_namespace` 可使用[上游合并提示词](src/evoflex_mem/render/timeline.py)。默认离线规则截取各子记录前 32 个 Token，适合验证缓存，摘要质量需另测。
- **评测隔离**　`independent_question()` 为每道题创建临时数据库副本。离线检查用最后一个会话的时间作为基准，无时区的日期按 UTC 解释。本阶段缓存对照实验使用固定半衰期 365 天、归档阈值 0.05。

先完成第二阶段的数据导入，再运行以下离线检查。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/phase4.py
```

第二阶段导入的 19 条笔记重要度均为 3，因此该样本只能验证中点行为。第六阶段将用重要度覆盖 1～5 的笔记检验自适应衰减。

在 `conv-26` 上，第 0、7、30 天均保留 19 条活跃笔记。时间线预算为 1,000 Token，首次构建合并 4 组，重复构建全部命中缓存。模拟一条笔记过时后，仅重算 1 组，复用 3 组，输出与完整重建一致。另用 7 天半衰期的合成测试覆盖实际归档和阈值边界。汇总见 `artifacts/phase4/summary.json`。

## Phase 5 · 意图分类与证据融合

新运行默认使用 30 天基础半衰期，活跃度低于 0.1 时归档。[LoCoMo 配置](configs/phase5.yaml) 将基础半衰期延长至 90 天，保留早期证据，详见 [FINDINGS.md](FINDINGS.md) 的 F-003。两者均取最多 5 个语义种子，余弦阈值为 0.25，BM25 阈值为 1.0。写入候选融合使用 `gate_rrf_k=60`，读取证据融合使用 `retrieval_rrf_k=60`。读取版本 1 快照时，两者沿用原有共享值。离线扫描结果写入 `<run_id>/sweep-v3/`。

[分类器](src/evoflex_mem/retrieval/router.py) 通过独立的 [DeepSeek Flash 角色](configs/phase5.yaml) 获取意图。调用 `engine.retrieve(user, query, session=..., answer_id=...)` 返回路由、最终提示词、选中片段及分数、时间线来源、演化边和 Token 统计。传入 `answer_id` 时只对最终展示的细节计访问。离线评测不传会话，使用上游的提示词模板和剩余预算。

先完成第一、二阶段。在项目根目录运行以下命令。首次运行调用付费分类 API，离线扫描复用该次路由结果。将 `<run_id>` 替换为脚本打印的目录名。

```bash
.venv/bin/python scripts/phase5.py
.venv/bin/python scripts/phase5.py --sweep "artifacts/phase5/<run_id>"
```

首次运行的 [12 条中英文标注样例](configs/intent_cases.json) 覆盖五种意图和含糊追问，全部分类正确，无回退。另在 `conv-26` 的 8 道开发题上，6 道使用 Piece，2 道使用融合。5 道找回至少一条标注原文。分类额外使用 1,486 个输入和 210 个输出 Token，平均耗时 0.885 秒。最长回答提示词为 3,798 Token，低于预留安全余量后的 3,800 Token 上限。

本次测试恢复了第一阶段的相似边，使用第四阶段的固定摘要规则。仅构建提示词，未生成或判分答案。详见 [阈值对比记录](FINDINGS.md#f-002--收紧检索阈值可能漏掉排名靠后的证据)。

## Phase 6.1–6.2 · 首个对话的端到端开发评测

[评测脚本](scripts/phase6.py) 按原始会话时间顺序处理 `conv-26` 的 419 轮对话。每个离线单元经过候选召回、DeepSeek Flash 写入门控、重要度评分、软更新和自适应衰减。评测使用独立数据库副本，固定时钟为最后一次会话的时间。意图分类器只接收问题。时间线合并使用上游提示词，相同合并请求复用本次运行的模型缓存。回答生成后才读取标准答案用于判分。

以下命令会产生 API 费用。添加 `--build-only` 可仅构建记忆。重复运行会从本地检查点继续。[汇总脚本](scripts/summarize_phase6.py) 离线核验题号、提示词、预算、证据与评分。

```bash
.venv/bin/python scripts/phase6.py
.venv/bin/python scripts/summarize_phase6.py
```

本地结果位于 `artifacts/phase6/conv-26/`，包括 `summary.md`、逐题记录 `questions.csv`、检索详情 `retrieval/` 和用量账本 `ledger.jsonl`。

**开发结果**　DeepSeek Flash 判对 127/152 题（83.6%）。平均 F1 为 0.535，逐题 BLEU-1 均值为 0.425。按上游计数器，完整回答输入平均为 3,778 Token，最大为 3,798。服务端计数最大为 3,929。路由、合并和判分单独计费。

| 题型 | 判对数 | F1 | 至少命中一轮标注原文 | 平均证据召回率 |
| --- | ---: | ---: | ---: | ---: |
| 单跳 | 61/70 | 0.547 | 52/70 | 73.6% |
| 时间 | 33/37 | 0.684 | 32/37 | 86.5% |
| 多跳 | 22/32 | 0.408 | 17/32 | 33.9% |
| 开放域 | 11/13 | 0.355 | 7/11 | 43.9% |
| 总体 | 127/152 | 0.535 | 108/150 | 66.1% |

证据指标只计算最终提示词中原文片段的轮次编号，按每题找回的标注轮次比例取平均。两道开放域题缺少证据标注，仍计入回答评分。19 个单元全部判为 ADD，均保持活跃。本次结果无法确定软更新、衰减的收益或相对基线的改进。

## Phase 6.3 · 配对基线与检索调参

在同一个开发对话上，使用第一阶段的 FlexA-Mem 记忆与合并缓存，重新生成两种恢复模式的 304 个回答。与 6.2 阶段按题号、问题、类别、答案和标注证据逐题对齐。三组共享 DeepSeek Flash、4,000 Token 预算、回答模板与判分规则。

| 方法 | 判对数 | 准确率 | F1 | BLEU-1 | 平均原文证据召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlexA-Mem Unit | 111/152 | 73.03% | 0.456 | 0.357 | 66.94% |
| FlexA-Mem Piece | 122/152 | 80.26% | 0.523 | 0.397 | 67.00% |
| EvoFlex-Mem | 127/152 | 83.55% | 0.535 | 0.425 | 66.11% |

相较 Piece，EvoFlex-Mem 独自答对 11 题，独自答错 6 题。多跳题净增 4 题，时间题净减 1 题。原文证据召回率略低。以上结果仅用于开发调参，留出集结果见 6.5 节。

完成第一阶段和 6.2 后，运行以下命令。首条命令会调用付费 API。加 `--preflight` 仅验证提示词。后两条命令离线运行，调参时保留原始路由（强制模式除外），无法从缓存还原所有题目的配置不参与排名。

```bash
.venv/bin/python scripts/phase63.py
.venv/bin/python scripts/calibrate_phase6.py
.venv/bin/python scripts/compare_phase6.py
```

逐题对比与报告保存在 `artifacts/phase6/conv-26/baselines/`。

## Phase 6.4 · 配置选择与冻结

[冻结配置](configs/phase6_frozen.yaml) 使用 `intent-v2` 自动路由，写入和检索 RRF 常数均为 60。新版分类提示词强调需要多条证据的列举、计数与比较。新建路由器默认采用该版本，早期实验脚本显式保留 `intent-v1`。LoCoMo 的基础半衰期为 90 天，在线默认值仍为 30 天。

| 路由 | 检索 RRF | 判对数 | 准确率 | F1 | 平均原文召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 | 60 | 127/152 | 83.55% | 0.5347 | 66.11% |
| 原版 | 10 | 123/152 | 80.92% | 0.5352 | 68.50% |
| 强制融合 | 60 | 124/152 | 81.58% | 0.5295 | 69.78% |
| **新版** | **60** | **128/152** | **84.21%** | 0.5348 | 67.78% |
| 新版 | 10 | 126/152 | 82.89% | 0.5362 | 71.17% |

以判分准确率优先，持平时比较 F1。新版搭配 60 时修复两题，新增一题错误。所有数据来自首个开发对话，不能据此推断留出集收益。保持写入快照不变，同版路由共享意图，相同模型请求复用结果。用量与耗时估算见本地报告。

完成阶段 6.2 后运行。首条 Python 命令会调用付费 API，汇总命令只读已有评测数据。

```bash
.venv/bin/python scripts/phase64.py
.venv/bin/python scripts/summarize_phase64.py
```

报告与逐题对比文件 `summary.md` 和 `paired.csv` 位于 `artifacts/phase6/conv-26/selection/`。

## 6.5 · 留出集评测

仅在 conv-26 调参。对 conv-30、41、42、43 分别按时间顺序构建记忆，使用冻结的 intent-v2、检索 RRF 60 和 DeepSeek Flash。每道题从独立快照读取，4,000 Token 的读入预算预留 5%。首次运行只评测 EvoFlex-Mem。

```bash
.venv/bin/python scripts/heldout.py --preflight
.venv/bin/python scripts/heldout.py
.venv/bin/python scripts/summarize_heldout.py
```

第二条命令会调用付费 API，可用 `--cid conv-42` 等参数单独续跑。最后一条命令离线核验并在 `artifacts/heldout/` 导出 `summary.md`、`summary.json` 和 `questions.csv`。回答指标覆盖类别 1～4 共 610 题。3 题的证据编号无效，原始标注保留在清单里。

按题加权判对 **454/610（74.43%）**，四个对话的准确率等权平均为 72.61%。F1 为 0.5191，BLEU-1 为 0.3916。607 道有效标注题的平均原文证据召回率为 66.11%。服务端记录的最大读入长度为 3,933 Token。

### 留出集配对对比

| 方法 | 判对 | 准确率 | F1 | BLEU-1 | 平均证据召回率 |
|---|---:|---:|---:|---:|---:|
| FlexA-Mem Unit | 423/610 | 69.34% | 0.4728 | 0.3563 | 59.07% |
| FlexA-Mem Piece | 482/610 | 79.02% | 0.5482 | 0.4142 | 70.88% |
| EvoFlex-Mem | 454/610 | 74.43% | 0.5191 | 0.3916 | 66.11% |

两种基线共用每个对话的原版记忆。第二条命令调用付费 API，最后一条离线回放并在 `artifacts/heldout/baselines/` 输出 `comparison.md`、`comparison.json` 和 `paired.csv`。

```bash
.venv/bin/python scripts/heldout_baselines.py --preflight
.venv/bin/python scripts/heldout_baselines.py
.venv/bin/python scripts/compare_heldout.py
```

## 如何查看项目进度

[中文实施计划](PLAN_zh.md) 按七个阶段列出任务与验收条件。第一阶段已在相同的 LoCoMo 样例上复现两种恢复模式，回放时证据编号和 Token 用量均与首次运行一致。

运行原版基线可参考 [FlexA-Mem 安装说明](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/setup.md) 和 [复现实验指南](https://github.com/WujiangXu/Flex-Amem/blob/37ba0ce/docs/reproduce.md)。
