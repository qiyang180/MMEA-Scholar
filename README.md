# MMEA Scholar：多模态实体对齐文献知识库与智能问答助手

面向多模态知识图谱实体对齐（MMEA）研究的轻量级 Agentic RAG：解析本地英文论文，构建论文画像与证据块索引，由单个受约束 Research Coordinator 选择只读检索工具，并通过 Multi-Query + Reciprocal Rank Fusion（RRF）生成带页码引用的回答。

## 解决的问题

MMEA 研究经常需要回答三类问题：一篇新论文与哪些旧论文相关、某个方法或损失函数如何实现、不同论文如何处理缺失模态等共同问题。单次向量查询容易受提问措辞影响，也无法根据问题类型调整检索策略。

本项目保留原始问题，同时生成互补检索 query；每一路独立检索后使用 RRF 按排名融合。Research Coordinator 只负责意图识别、工具选择和一次受控补检，不能直接生成论文事实。最终回答始终经过统一的 evidence-grounded QA chain。

## 架构

```mermaid
flowchart TD
    PDF["English PDF"] --> Parse["PyMuPDF: pages + sections + metadata"]
    Parse --> Parent["Parent structure: section / subsection"]
    Parent --> Chunk["Child evidence chunks: 500-800 tokens"]
    Parse --> Card["Editable paper_card"]
    Card --> Papers["Chroma: papers collection"]
    Chunk --> Chunks["Chroma: chunks collection"]

    Q["Question + recent session history"] --> Agent["Research Coordinator Agent"]
    Agent --> Tool["Constrained read-only retrieval tool"]
    Tool --> MQ["Original question + Multi-Query"]
    MQ --> Chunks
    Chunks --> RRF["RRF by stable chunk_id"]
    RRF --> Review["Evidence review; at most one retry"]
    Review --> Context["Grouped context + character budget"]
    Context --> QA["Evidence-grounded LCEL answer chain"]
    QA --> Answer["Answer with [chunk_id | section | p.page]"]
    Answer --> Session["Local JSON session"]
```

## 核心技术栈

- Python、Pydantic、PyMuPDF
- LangChain、LCEL、LangChain OpenAI
- DeepSeek Chat LLM（OpenAI-compatible）
- Qwen/DashScope Embedding（OpenAI-compatible）
- Chroma 本地持久化向量库
- LangSmith tracing

## 项目结构

```text
myrag_paper/
├── rag_lit/                  # 解析、切块、索引、检索、Agent 与 QA 主代码
├── scripts/                  # 入库、问答、检索、自检和 LangSmith 检查入口
├── data/
│   ├── papers/               # 本地 PDF；仅提交 .gitkeep
│   ├── parsed/               # 解析产物；不提交
│   ├── paper_cards/          # 论文画像；不提交
│   ├── chroma/               # 本地向量库；不提交
│   └── sessions/             # 本地会话；不提交
├── docs/                     # 实现阶段的设计说明
├── .env.example              # 无密钥的配置模板
├── requirements.txt
└── README.md
```

`rag_lit/` 是唯一业务实现包；`scripts/` 只保留薄 CLI 入口和离线自检，因此无需从多个旧版根目录脚本中判断真实实现。

## 两层索引与父子结构

- `papers` collection：每篇论文一条向量，内容是 title、abstract、task、problem、method summary、datasets、contribution 和 limitations 等研究画像。用于发现相关论文。
- `chunks` collection：section-aware 子级证据块，用于方法、实验、消融和最终回答引用。
- `section/subsection`：chunk 的父级论文结构。每个 `PaperChunk` 都保存稳定 `parent_id`，无需额外创建无实际检索用途的 collection。

每个 chunk 保存 `paper_id`、`parent_id`、`chunk_id`、title、section、subsection、page、chunk index 和原文。页码通过 chunk 起始文本与原始页面匹配定位。

## 安装

建议使用 Python 3.10 或 3.11，并在独立虚拟环境中安装依赖：

```powershell
conda activate myrag
python -m pip install -r requirements.txt
```

## 配置

复制 `.env.example` 为 `.env`，填写 OpenAI-compatible 服务：

```dotenv
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=...
EMBEDDING_MODEL=text-embedding-v4

LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=...
LLM_MODEL=deepseek-chat
```

已有的 `QWEN_*`、`DASHSCOPE_API_KEY` 和 `DEEPSEEK_*` 变量也兼容。

### LangSmith tracing

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=myrag-paper
```

项目会自动兼容当前和旧版 LangSmith/LangChain 环境变量。启用后，主要 trace 包括：

- `research_qa_workflow`：完整 Agentic RAG 问答；
- `research_coordinator_decision`：Agent 意图和工具选择；
- `research_coordinator_evidence_review`：证据充分性检查；
- `research_retrieval_tool`：受约束只读工具及其检索结果；
- `translate_question_to_english`：中文问题结合最近会话改写为独立英文检索问题；
- `multi_query_generation`：查询扩展；
- `multi_query_vector_search`：每个 query 的原始 top-k 命中、rank 和 similarity；
- `multi_query_rrf_fusion`：全部候选的 RRF 分数、各路排名和最终选择；
- `evidence_grounded_answer`：最终证据约束回答；
- `paper_card_extraction`：入库时的结构化论文卡片抽取。

Trace metadata 记录 intent、selected tool、direct/session 状态等调试字段，不把 API Key、embedding 或整篇 PDF 写入本地 session。LangSmith 未配置时，本地功能仍可运行。

如果论文内容或研究问题不能发送到第三方服务，请同时关闭 LangSmith，并避免调用远程 LLM/Embedding API。`.env`、PDF、解析结果、向量库和会话均由 `.gitignore` 排除，但这不等于远程 API 调用是本地处理。

发送一条不含论文内容的最小 trace 来检查连接：

```powershell
python scripts/check_langsmith.py
```

## PDF 入库

```powershell
python scripts/ingest_pdf.py --pdf data/papers/example.pdf
```

入库流程：

1. 解析每页文本、论文元数据和常见英文章节；
2. 通过 PDF 内容 SHA-256 生成稳定 `paper_id`；
3. 生成或复用可编辑 `data/paper_cards/{paper_id}.json`；
4. 建立 section/subsection 父结构与带 `parent_id` 的子级 chunks；
5. 保存 `data/parsed/{paper_id}.json`；
6. 幂等写入 `papers` 和 `chunks`。

没有 LLM 时可先生成可编辑卡片：

```powershell
python scripts/ingest_pdf.py --pdf data/papers/example.pdf --no-llm --card-only
python scripts/ingest_pdf.py --pdf data/papers/example.pdf --paper-card data/paper_cards/<paper_id>.json
```

## 单轮问答

Agent 模式：

```powershell
python scripts/ask_question.py `
  --question "How does ranking distillation address missing visual modality?" `
  --query-count 3 `
  --per-query-k 5 `
  --top-k 6
```

限定某篇论文：

```powershell
python scripts/ask_question.py `
  --question "What is the training objective?" `
  --paper-id <paper_id>
```

正常模式只输出最终回答。

### 中文问答

当原始问题包含中文时，系统先结合最近会话将其改写为一个独立英文检索问题；Agent 路由、Multi-Query 和向量检索均使用英文。最终 QA 仍接收原始中文问题，并被明确要求用中文回答。论文标题、模型名、数据集、缩写、公式和 ID 会在翻译中保留。

```powershell
python scripts/ask_question.py `
  --question "比较 MEAformer 和 MM-ChatAlign 处理视觉信息的方式。" `
  --debug
```

`--debug` 会同时显示 `input_language`、`retrieval_question`、生成的英文 queries 和最终证据。

## 多轮问答

```powershell
python scripts/ask_question.py `
  --question "Which papers address missing visual modality?" `
  --session-id mmea-demo

python scripts/ask_question.py `
  --question "How does the second method train its student model?" `
  --session-id mmea-demo
```

会话保存到 `data/sessions/{session_id}.json`。只读取最近 3 轮来理解追问中的指代；历史回答不能作为论文事实证据。session ID 仅允许 1–64 位字母、数字、下划线和连字符，避免路径穿越。

## Debug 与可解释输出

```powershell
python scripts/ask_question.py `
  --question "How does ranking distillation address missing visual modality?" `
  --session-id mmea-demo `
  --query-count 3 `
  --per-query-k 5 `
  --top-k 6 `
  --debug
```

`--debug` 输出：

- 原始问题；
- 检测到的输入语言及实际使用的英文检索问题；
- LangSmith 是否启用及 project；
- Agent intent、selected tool、简短 reason 和工具调用次数；
- 原始问题及生成的 queries；
- 最终 chunk 的 RRF score、query 命中数、各路 rank/similarity；
- chunk 的论文、章节和页码。

它不会输出隐藏 chain-of-thought。

## Agent 与 `--direct`

Research Coordinator 只能使用以下只读内部工具：

- `search_related_papers`
- `search_method_details`
- `search_survey_evidence`
- `rag_fusion_search`
- `get_paper_card`

Agent 不能访问 shell、互联网、任意代码执行或写入/删除论文。它不能直接给出最终论文事实。决策解析失败时回退到确定性路由；证据明显不足时最多补检一次，总检索工具调用不超过 2 次。

固定基线：

```powershell
python scripts/ask_question.py `
  --question "How does ranking distillation address missing visual modality?" `
  --direct `
  --debug
```

`--direct` 绕过 Agent 决策和证据复查，直接执行 Multi-Query → RRF → QA，便于故障排查和面试演示对比。

## Multi-Query 与 RRF

默认由 LLM 生成 3 个英文互补查询，并始终保留检索问题，因此共 4 路检索。中文输入会先翻译成英文，所以这 4 路检索均使用英文。输出格式异常或模型失败时至少使用英文检索问题，不中断问答。

每个 query 独立检索 `chunks`。RRF 不混合不同 query 下不可直接比较的 cosine similarity，而只融合名次：

```text
RRF_score(d) = Σ 1 / (60 + rank_i(d))
```

rank 从 1 开始，以稳定 `chunk_id` 去重。同一 chunk 被多路命中时累计得分；原始 rank、similarity 和 query 命中数仅作为可解释信息保留。

LangSmith 中每个 query 对应一个 `multi_query_vector_search` retriever run；它只记录 query、chunk 元数据、rank 和 similarity，不上传 chunk 正文。`multi_query_rrf_fusion` 记录融合前候选、RRF 分数和最终 top-n。

## 其他检索命令

```powershell
python scripts/search_related.py --query "missing visual modality in MMEA"
python scripts/search_detail.py --query "ranking-based distillation"
python scripts/search_survey.py --query "visual missing modality"
python -m rag_lit.cli ask --question "Compare modality fusion methods" --debug
```

## 上下文与引用

最终上下文只使用 RRF top-n chunks，按论文和章节组织，并按 RRF 排名在字符预算内接纳证据。相同 `chunk_id` 不重复。引用格式统一为：

```text
[<chunk_id> | <section> | p.<page>]
```

回答 Prompt 要求每个可验证事实尽量紧邻引用；证据不足时明确说明。

## 离线自检

```powershell
python scripts/self_check.py
python -m compileall rag_lit scripts
```

自检使用临时 PDF、fake embedding 和 fake Runnable，不访问真实模型 API，并显式关闭 LangSmith 网络 tracing。覆盖 PDF 入库、父子 ID、原有三种检索、查询解析/回退、RRF、Agent 路由/补检上限、direct 模式、上下文预算、引用、paper filter 和本地 session。


## 项目边界

- 不包含多 Agent、GraphRAG/citation graph、Web 前端或 Cross-Encoder/Cohere reranker。
- paper card 自动抽取和回答质量依赖所配置的 LLM。
- 更换 embedding 模型或维度后需要重建 `data/chroma/`。
- 会话只用于轻量本地演示，不是并发数据库。
