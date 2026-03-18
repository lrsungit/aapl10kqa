# AAPL 10-K 智能问答系统

## 最小运行流程

### 1. 构建 narrative 索引

```bash
pip install -r requirements-build.txt
python build_index.py --data-path aapl_10k.json --output-dir data/index
```

### 2. 启动前端页面

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### 3. 页面使用方式

- 不填写 `LLM URL`：系统使用纯工程化模式回答
- 填写 `LLM URL`、模型名和 API Key：系统尝试使用 LLM 增强回答
- 如果 LLM 服务不可用：系统会在超时后自动回退到纯工程化模式
- 可勾选 `显示调试信息` 查看 `query_spec`、`route`、`fallback_reason` 等内部信息

## 项目目标

基于 Apple 2020-2025 年 10-K 数据，构建一个面向财报问答的智能检索与回答系统。项目重点不在于做一个通用聊天机器人，而在于针对 10-K 的章节结构设计更合适的检索与问答策略。

## 数据观察

原始数据来自 `aapl_10k.json`，内容已经按年份和 section 切分。清洗后得到一个 `164 x 6` 的 CSV，字段为：

- `symbol`
- `file_fiscal_year`
- `form_type`
- `section_title`
- `section_id`
- `section_text`

从数据内容来看，不同 `section_title` 的信息密度差异很大。

高价值章节主要集中在：

- `Item 1 Business`
- `Item 1A Risk Factors`
- `Item 3 Legal Proceedings`
- `Item 7 Management’s Discussion and Analysis of Financial Condition and Results of Operations (MD&A)`
- `Item 8 Financial Statements and Supplementary Data`
- `Balance Sheet Balance Sheet`
- `Income Statement Income Statement`
- `Cash Flow Statement Cash Flow Statement`

低价值或不适合作为主检索语料的章节主要包括：

- `Item 10-14`
- `Item 1B`
- `Item 4`
- `Item 6`
- `Signature`

排除原因主要有三类：

- 文本过短，例如 `None.`、`Reserved.`、`Not applicable.`
- 仅保留形式性披露，对问答帮助有限
- 某些章节只是引用其他文件，例如 `Item 10-14` 常见 `incorporated by reference`，真实信息通常在 proxy statement 中，而不在当前 10-K 数据里

## 数据清洗

本项目在数据预处理阶段主要做了以下工作：

1. 将原始 JSON 整理为结构化表格数据，保留年份、章节、正文内容等核心字段。
2. 对 `section_title` 去重，识别哪些章节适合纳入主问答范围。
3. 将章节分为两类语料：
   - 叙述型语料：`Item 1`、`Item 1A`、`Item 3`、`Item 7`、`Item 8`
   - 财务表格语料：`Balance Sheet`、`Income Statement`、`Cash Flow Statement`
4. 将低价值或引用型章节排除出主检索范围，减少召回噪声。

## 为什么不用统一的 RAG

虽然这些数据都来自 10-K，但不同章节的结构完全不同：

- `Item 1`、`Item 1A`、`Item 7` 更像长篇叙述文本
- 三张财务主表是半结构化表格文本
- `Item 10-14` 很多时候只是引用其他文件

如果把所有内容统一切块、统一做向量检索，会有两个问题：

- 高价值章节容易被低价值章节干扰
- 财务数值问题不需要全库检索，直接定位更准确

因此本项目采用了**分章节、分类型的 RAG 策略**。

## RAG 策略设计

### 1. 财务表格：定向路由，不走全库检索

适用章节：

- `Income Statement Income Statement`
- `Balance Sheet Balance Sheet`
- `Cash Flow Statement Cash Flow Statement`

适用问题：

- 2025 年净利润是多少？
- 2024 年总资产是多少？
- 2025 年经营活动现金流是多少？

策略：

- 先识别用户问题中的 `year`
- 再识别问题对应的 `statement_type`
- 直接定位到对应年份的对应报表
- 在纯工程化模式下做规则抽取与模板回答，在 LLM 模式下可将证据交给模型增强表达

这样做的原因是：财务问题通常目标明确，直接按“年份 + 报表类型”定位，比全库混合检索更简单、更稳。

### 2. 叙述型章节：混合检索 RAG

适用章节：

- `Item 1 Business`
- `Item 1A Risk Factors`
- `Item 3 Legal Proceedings`
- `Item 7 MD&A`
- `Item 8 Financial Statements and Supplementary Data`

适用问题：

- Apple 的核心业务是什么？
- 2025 年主要风险有哪些？
- Apple 面临哪些法律诉讼？
- 管理层如何解释经营变化？

策略：

- 先做意图识别与概念提取
- 根据问题路由到对应章节
- 在候选章节内做 `metadata filter + keyword scoring + dense retrieval`
- 对召回片段进行过滤、去重和合并
- 最后输出纯工程化归纳结果，或在可选模式下交给 LLM 基于证据生成答案

这种方式更适合处理长文本总结、风险归纳、管理层解释等问题。

### 2.1 Chunk 与检索粒度

本项目不会对所有 section 统一切块，而是按数据类型采用不同粒度：

- 财务主表不做切块，保留 section 级文本，直接按 `year + statement_type` 定位
- 叙述型章节做 chunk，只对 `Item 1`、`Item 1A`、`Item 3`、`Item 7`、`Item 8` 进行切块

这样设计的原因是：

- 财务表问题通常目标明确，整张表一起保留更利于数值读取
- 叙述型章节文本较长、主题较多，如果不切块会导致检索粒度过粗

第一版 chunk 策略采用简化方案：

- 优先按段落切分
- 段落结构不稳定时按固定字符窗口切分
- 每个 chunk 保留原始年份、章节等 metadata

### 2.2 混合检索逻辑

叙述型章节采用混合检索，而不是只依赖关键词或只依赖向量：

1. 先根据 `router` 输出做年份和 section 过滤
2. 在候选 chunk 上同时执行关键词/BM25 检索与向量检索
3. 合并两路召回结果
4. 去重、重排后输出最终证据

这样做的原因是：

- 关键词检索更适合命中明确术语，如 `risk`、`supply chain`、`litigation`
- 向量检索更适合处理同义表达和口语化问题
- 两者结合能提高 narrative 场景下的召回稳定性

### 2.3 离线索引与在线检索

为了避免在每次问答时重复做 chunk 和 embedding，本项目将 narrative 语料的处理拆成两个阶段：

#### 离线阶段

- 从原始 `Document` 中筛选 narrative core
- 对 narrative 文本做 chunk
- 对 chunk 做向量化并保存索引
- 保存 chunk 的 metadata，供检索和引用使用

#### 在线阶段

- 财务类问题直接按 `year + statement_type` 查询原始文档
- narrative 类问题从已构建好的 chunk 和向量索引中检索
- 将关键词召回与向量召回结果融合，输出最终证据

这样设计的好处是：

- 运行时更快，不需要重复做 embedding
- narrative 检索与财务直达检索的职责更清晰
- 更符合真实 RAG 系统的离线构建 / 在线查询结构

### 3. 低价值章节：不纳入主混合检索

对于 `Item 10-14`、`Item 1B`、`Item 4`、`Item 6`、`Signature`，本项目默认不将其纳入主检索流程。

这样做的目的不是忽略数据，而是避免低信息密度文本污染召回结果，提高整体问答质量。

## 当前版本的核心路由

当前系统优先支持以下几类问题：

- `financial_numeric`：财务数值查询
- `financial_trend`：财务趋势对比
- `business_overview`：公司业务描述
- `risk_analysis`：风险因素分析
- `management_explanation`：管理层经营解释
- `legal_proceedings`：法律诉讼与监管问题

对应策略如下：

- 财务数值类问题：直接路由到三张财务表
- 业务、风险、MD&A、法律类问题：进入叙述型混合检索
- 低价值章节：默认排除

## 双模式设计

为了兼顾项目完整性、可运行性和后续扩展性，系统采用双模式设计：

### 1. 纯工程化模式（默认）

- 不依赖任何 LLM
- 使用规则解析查询、章节路由、检索和模板化回答
- 保证项目在最小环境下也可以直接运行

该模式是本项目的主交付模式，重点体现数据理解、检索设计和工程实现能力。

### 2. LLM 增强模式（可选）

- 当前端配置了可用的 LLM Endpoint 后启用
- 复用同一套检索链路
- 将召回证据交给 LLM 做总结和生成回答

该模式不是系统运行的前置依赖，而是作为增强能力存在，用于在具备模型条件时提供更自然的回答效果。

## 纯工程化回答策略

纯工程化模式不追求统一生成，而是按场景组织答案，以保证稳定性和可解释性：

- 财务数值类：从对应年份报表中抽取指标值，使用固定模板回答
- 财务趋势类：按年份汇总数值，并输出上升、下降或波动等规则化结论
- 业务、风险、法律类：基于召回证据做去重和要点归纳
- 趋势 + 原因类：先给财务变化，再附上 MD&A 中的解释性证据

如果证据不足，则明确返回“未检索到足够证据”或“无法稳定抽取结果”，而不是强行生成答案。

## QuerySpec 字段说明

系统会先将用户问题解析为结构化的 `QuerySpec`，再进入路由和检索阶段。

| 字段 | 含义 | 示例 | 主要用途 |
|---|---|---|---|
| `year` | 单个年份 | `2025` | 用于单年查询定位 |
| `year_range` | 年份范围 | `[2023, 2024, 2025]` | 用于趋势和对比查询 |
| `statement_type` | 报表类型 | `income_statement` | 直接路由到利润表/资产负债表/现金流量表 |
| `metric` | 财务指标 | `net_income` | 识别用户具体问的数值对象 |
| `needs_comparison` | 是否需要比较/趋势分析 | `true` | 判断是否按多年份处理 |
| `needs_explanation` | 是否需要解释原因 | `true` | 判断是否需要引入 MD&A/附注内容 |
| `matched_topics` | 命中的主题标签 | `risk`、`business` | 用于 narrative 问题路由 |
| `intent` | 最终问题类型 | `financial_numeric` | 决定采用哪种检索与回答策略 |

## 模型与索引说明

本项目将 embedding 模型与项目源码解耦处理：

- narrative 向量化默认使用开源 embedding 模型 `bge-m3`
- 模型权重通过 Hugging Face 在本地环境自动下载与缓存
- 模型本体不包含在项目源码或压缩包中

为了提升 reviewer 的运行体验，项目可以保留预构建的 narrative 索引产物，例如：

- `narrative_chunks.jsonl`
- `narrative_embeddings.npy`
- `narrative_meta.json`

这样做的原因是：

- 模型权重体积较大，不适合直接提交进项目
- 索引产物是本项目离线构建流程的结果，可以作为可运行资产保留
- 如需重建索引，可通过 `build_index.py` 在本地重新生成

## 项目整体流程

当前项目分为离线构建和在线问答两条主流程。

### 1. 离线索引构建

离线阶段由 `build_index.py` 驱动，主要流程如下：

1. `DataLoader` 读取 `aapl_10k.json` 或 `aapl_10k.csv`
2. `NarrativeIndexer` 筛选 narrative core sections
3. 对 narrative 文本做 chunk
4. 可选生成 chunk embeddings
5. 将结果保存到 `data/index/`

离线产物主要包括：

- `narrative_chunks.jsonl`
- `narrative_embeddings.npy`
- `narrative_meta.json`

### 2. 在线问答流程

在线阶段由 `streamlit_app.py` 调用 `QAEngine`，主链路如下：

1. 前端接收用户问题
2. `QueryParser` 将问题解析为 `QuerySpec`
3. `QueryRouter` 生成 `RouteDecision`
4. `EvidenceRetriever` 根据 route 检索财务表或 narrative 证据
5. 根据回答模式进入不同 answerer
6. 返回 `AnswerResult`，并在前端展示答案、引用证据和调试信息

### 3. 双模式回答切换

- 未配置 `LLM URL`：默认走纯工程化模式
- 配置了 `LLM URL`：走 LLM 增强模式
- 如果 LLM 请求失败、超时或返回异常：自动回退到纯工程化模式

因此，LLM 不是系统运行前提，而是建立在同一套检索链路上的可选增强层。

## Docker 运行方式

如果本地已安装 Docker，也可以直接通过容器运行项目。

### 1. 构建镜像并启动容器

```bash
docker compose -p aapl10kqa up --build
```

启动完成后，可在浏览器访问：

```text
http://localhost:8501
```

### 2. 后台运行

```bash
docker compose -p aapl10kqa up --build -d
```

### 3. 停止容器

```bash
docker compose -p aapl10kqa down
```

### 4. 说明

- `Dockerfile` 会基于 `python:3.11-slim` 构建运行环境
- `docker-compose.yml` 默认将容器内的 `8501` 端口映射到本地 `8501`
- 容器启动后默认执行 `streamlit run streamlit_app.py`
- 若项目目录中已包含 `data/index` 索引文件，容器内可直接加载使用
- 若项目目录名包含中文，建议显式通过 `-p` 指定英文 project name

## 项目结构

当前项目主要由以下模块组成：

- `build_index.py`：离线构建 narrative chunks 与 embeddings
- `streamlit_app.py`：项目演示入口，负责页面交互与模式切换
- `app/data_loader.py`：读取原始 10-K 数据并转为 `Document`
- `app/parser.py`：将用户问题解析为 `QuerySpec`
- `app/router.py`：根据意图生成 `RouteDecision`
- `app/retriever.py`：执行财务直达检索与 narrative 混合检索
- `app/answerer.py`：纯工程化回答器
- `app/llm_client.py`：OpenAI-compatible LLM 调用封装
- `app/llm_answerer.py`：基于证据的 LLM 增强回答器
- `app/qa_engine.py`：统一串联 parser、router、retriever 与 answerer

## 运行依赖说明

项目当前将依赖拆分为两类：

### 1. 运行时依赖

用于启动 `streamlit_app.py` 与在线问答流程：

- `streamlit`：前端演示界面
- `numpy`：读取或保存 embedding 文件

### 2. 离线构建依赖

用于执行 `build_index.py` 或数据清洗脚本：

- `sentence-transformers`：构建 narrative embedding
- `pandas`：数据清洗脚本使用

其中：

- 若仅运行问答页面，且本地已存在 `data/index` 索引文件，则只需安装 `requirements.txt`
- 若需要重新执行 `build_index.py` 并生成 embeddings，则额外安装 `requirements-build.txt`
- LLM 增强模式不强依赖特定厂商 SDK，只要求提供 OpenAI-compatible HTTP Endpoint

## 当前交付状态

当前版本已经完成：

- 离线索引构建
- 纯工程化问答链路
- 可选 LLM 增强链路
- Streamlit 演示页面

当前版本已补齐基础交付包装，包括：

- `requirements.txt`
- `Dockerfile`
- `docker-compose.yml`

剩余收尾工作主要包括：

- 如有需要，补充 git 提交历史与最终交付整理

## 设计总结

本项目的核心不是“搭一个通用向量库”，而是利用 10-K 天然的章节结构做差异化检索设计：

- 对财务主表，采用按年份和报表类型直接路由
- 对高价值叙述型章节，采用混合检索 RAG
- 对低价值或引用型章节，直接排除出主检索范围

这样可以减少噪声、提高检索精度，并增强回答的可解释性。
