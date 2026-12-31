<div align="center">

<h1>AlgoYu-RAG</h1>

<p>面向私有教学文档与音视频的离线多模态解析与可验证引用检索引擎（可作为 OJ 可选插件或 Agent 检索工具层）。</p>

<p>可按需接入 <a href="https://github.com/heqiuyu209/heqiuyu-oj">CDUTETC Online Judge (heqiuyu-oj)</a> 作为私有资料解析与溯源插件，同时提供基于整洁架构的独立本地知识库 CLI。</p>

<p>
  <a href="https://github.com/heqiuyu209/AlgoYu-RAG/actions/workflows/ci.yml"><img src="https://github.com/heqiuyu209/AlgoYu-RAG/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 | 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Embedding-BGE--M3-4B5563" alt="BGE-M3" />
  <img src="https://img.shields.io/badge/Reranker-mMARCO%20ONNX-0F766E" alt="mMARCO MiniLM ONNX" />
  <img src="https://img.shields.io/badge/ASR-Faster--Whisper-1D4ED8" alt="Faster-Whisper" />
  <img src="https://img.shields.io/badge/VectorDB-Qdrant-DC244C" alt="Qdrant" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License MIT" /></a>
</p>

<p>
  <a href="#架构设计">架构设计</a> ·
  <a href="#核心技术特性">核心特性</a> ·
  <a href="#hoj-内部-http-契约-v1">内部契约</a> ·
  <a href="#评测与性能基准">评测基准</a> ·
  <a href="#服务器配置与资源基线">配置要求</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#项目结构与开发指南">开发指南</a>
</p>

<p>
  专题文档：<a href="./docs/hoj-integration.md">HOJ 内部适配器说明</a> ·
  <a href="./docs/hoj-evaluation.md">检索与评估检查点</a> ·
  <a href="./docs/adr/README.md">架构决策记录</a>
</p>

</div>

---

## 架构设计

`AlgoYu-RAG` 定位为独立、零信任、高内聚低耦合的离线知识检索中台，与同系规划中台 `AlgoYu-Judge`（Go 评测与沙箱中台）、`AlgoYu-Guard`（Go 实时风控中台）、`AlgoYu-Data`（Python 分层数据中台）共同构成可插拔底座。`learning_os.hoj` 仅通过签名 HTTP 契约向 `heqiuyu-oj`、`CDUTETC_ACM_BOT` 或其他教学平台提供检索、OCR 与视频转写能力，不共享业务数据库，也不加载个人 `.env` 或大模型密钥；`learning_os.cli` 与 `web/app.py` 作为独立本地知识库入口运行。

<p align="center">
  <img src="./img/architecture.svg" width="840" alt="AlgoYu-RAG 独立检索中台与双入口架构图" />
</p>

### 适用边界（什么时候不需要本项目）

随着长上下文大模型普及，通用算法知识与常规题解已不再适合用传统问答型 RAG 包装：

- **不需要本项目**：若业务仅需解答公开通用知识（如二分、DP、图论模板），直接调用长上下文大模型即可，无需额外维护向量库与本地模型权重。
- **推荐使用本项目**：当业务需要处理**私有/校内资料、长篇 PDF 与录屏视频**，且要求以下工程能力时：
  1. **离线多模态解析管线**：PDF 版面提取、隔离进程 OCR 与 `faster-whisper` 抗幻觉时间轴转写；
  2. **严格权限与并发一致性**：仅在调用方签发的 `allowedVersions` 范围内检索，删除墓碑拦截迟到请求；
  3. **可验证溯源与按需上下文工具（Context Tool）**：作为 Agent 检索工具返回精确定位的页码、行号或视频时间轴，在资料依据不足时强制拒答，避免整本资料直塞上下文。

---

## 核心技术特性

- **零外网依赖与模型完整性校验**：`Dockerfile.hoj` 默认启用 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。服务启动时按代码内置清单校验 `BGE-M3` 与 `mmarco-mMiniLMv2-L12-H384-v1`（含 `model_O2.onnx` 图文件）的文件尺寸与 SHA-256 摘要，校验失败立即拒绝启动。
- **双索引上下文投影与 CPU 预算重排**：`hoj_knowledge_v1`（raw）是版本可见性的唯一权威，`hoj_knowledge_context_r1` 作为辅助投影对未变更切片直接复用 raw 向量。ONNX 交叉编码器保持首两条与主文档槽位稳定，仅在已授权候选内优选同源次要片段，`topK=5` 时最多执行 6 对前向计算。
- **PDF 版面提取、OCR 与抗幻觉视频转写**：PDF 提取保留物理页边界与大纲结构，扫描页按需交由隔离工作进程调用中英双语 `tesseract-ocr`。视频转写基于 `av` 与 `faster-whisper` 生成带时间轴的字幕，结合静音概率与重复压缩比阈值抑制热词循环幻觉。
- **零信任内部边界与并发一致性**：服务仅监听容器内部 `8097` 端口，不向浏览器开放，不持有聊天模型 API Key，也不接受客户端传入的 UID、Cookie 或任意文件路径。检索只在调用方签发的 `allowedVersions` 三元组（`documentId`、`version`、`contentHash`）内执行。删除先写 SQLite `DELETED` 墓碑再物理清理点位，并拦截删除期间迟到的并发检索结果（返回 `409`）。
- **SHA-256 幂等与懒加载**：`Document.id` 由归一化换行后的文件字节 SHA-256 生成，并映射为标准 UUID 作为 Qdrant 点位 ID，重复入库自动覆盖而非重复插入。CLI 侧 `BGEM3Embedder` 延迟到首次编码时加载约 2 GB 模型权重。

---

## HOJ 内部 HTTP 契约 v1

`src/learning_os/hoj/service.py` 暴露以下 9 个 `POST` 路由，禁止查询参数。`extract-pdf` 与 `extract-pdf-ocr` 接收 `application/pdf`，其余接口接收 `application/json`。单次请求体上限为普通 JSON `1 MiB`、`ingest` `12 MiB`。

| 路由 | 用途 | 核心输入 |
| --- | --- | --- |
| `/internal/v1/ingest` | 同步执行切片、向量化、双索引写入 | `documentId`、`version`、`contentHash`、`title`、`format`、`content` |
| `/internal/v1/ingest-progress` | 查询当前活跃入库任务进度 | `documentId`、`version`、`contentHash` |
| `/internal/v1/retrieve` | 在授权版本范围内执行检索与可选重排 | `query`、`allowedVersions`、`topK` |
| `/internal/v1/delete` | 写入 `DELETED` 墓碑并清理对应版本向量 | `documentId`、`version`、`contentHash` |
| `/internal/v1/documents/{documentId}/status` | 查询指定文档的索引状态记录 | JSON 请求体（路径 `documentId` 为 32 位小写 hex） |
| `/internal/v1/extract-pdf` | 执行 PDF 原生文字与版面提取 | 原始 `application/pdf` |
| `/internal/v1/extract-pdf-ocr` | 对扫描页执行中英双语 OCR 提取 | 原始 `application/pdf` |
| `/internal/v1/probe-video` | 探测受控资产目录中的视频元信息 | 服务端视频资产标识 |
| `/internal/v1/transcribe-video` | 执行本地 `faster-whisper` 时间轴转写 | 服务端视频资产标识与转写参数 |

每次请求必须携带 `X-HOJ-Request-Id`（32 位随机小写 hex）、`X-HOJ-Deadline`（13 位 UTC 毫秒时间戳，最长 120 秒）和 `X-HOJ-Signature`（32 字节共享密钥的 `HMAC-SHA256` 小写 hex）。签名原文由以下 6 行用 `\n` 连接，无末尾换行。

```text
v1
POST
/internal/v1/<endpoint>
<X-HOJ-Request-Id>
<X-HOJ-Deadline>
<sha256_hex(raw_http_body)>
```

---

## 评测与性能基准

### 1. HOJ 在线检索基准

以下数据来自 [heqiuyu-oj](https://github.com/heqiuyu209/heqiuyu-oj) 的 `HOJ-master/scripts/eval/reports/live_baseline.json`（66 例离线 CPU 实测：48 例正向包含常规、改写、代码片段与跨文档四类切片，18 例负向包含 8 例域外与 10 例边界查询）。

| 指标 | 实测结果 |
| --- | --- |
| `Hit@1`（正向 48 例） | `100%`（48/48） |
| `Recall@5`（正向 48 例） | `100%`（48/48） |
| `MRR`（正向 48 例） | `1.00` |
| 域外负样本误召回率 | `0.0%`（0/8） |
| 边界负样本误召回率 | `10.0%`（1/10） |
| 单次检索耗时（CPU） | 平均 `1,100 ms`，`P95 = 1,745 ms` |

### 2. 核心管线微基准

以下数据来自 `tests/benchmarks/run.py` 的本地组件级压测（不包含模型权重加载时间）。

| 组件操作 | 实测值 |
| --- | --- |
| Markdown 解析（100 段文档） | `3,615 KB/s` |
| 递归切片（`chunk_size=1000`） | `200` 片约 `1 ms` |
| Qdrant 写入（`500` 片） | `0.44 ms/chunk` |
| Qdrant 向量检索 | `2.71 ms/query` |
| 端到端检索（不含嵌入编码） | `2.97 ms/query` |
| 内存占用（`10K` 片） | 约 `0.5 MB` Python 开销 |

---

## 服务器配置与资源基线

以下配置与主站仓库 [heqiuyu-oj 云端部署操作手册](https://github.com/heqiuyu209/heqiuyu-oj/blob/master/HOJ-master/docs/cloud-deploy-runbook.md) 保持同步（基于真实 `2 核 8 GB` 云端运行观测：`hoj-rag` 稳态约 **`827 MiB`**，百页级 PDF 建索引高水位约 **`1.51 GiB`**）。

| 部署模式 | 最低配置 | 推荐配置 | 说明 |
| --- | --- | --- | --- |
| 独立运行 `AlgoYu-RAG`（仅检索与 ONNX 重排） | `2 核 4 GB`（配 `2~4 GB Swap`） | `4 核 8 GB` | 单 worker 持有数据目录，仅对内网开放 `:8097` |
| 与 `heqiuyu-oj` 同机部署（完整学习站） | `2 核 8 GB`（必配 `>= 4 GB Swap`） | `4 核 16 GB` | 8 容器稳态合计约 `2.93 GiB`；大 PDF 建索引与镜像构建建议错峰或离线完成 |
| 叠加 `faster-whisper-small` 在线视频转写 | `4 核 16 GB` | `8 核 16 GB` | 低配服务器建议在本地转写向量化后导包上云 |

> 若 `heqiuyu-oj` 仅使用 **`2 核 4 GB`** 服务器，请只运行纯 OJ 核心版，不要与本地 `AlgoYu-RAG` 同机部署；如需开启知识检索，可将 `AlgoYu-RAG` 独立部署至另一台节点并配置 `HOJ_RAG_URL` 与共享密钥文件。

---

## 快速开始

### 模式 A：启动 HOJ 内部离线索引服务（Python >= 3.12）

部署前请在宿主机预先准备好 `BAAI/bge-m3` 离线模型目录，并生成 32 字节小写 hex 随机共享密钥文件。

```powershell
python -m pip install -e ".[hoj]"
$env:HOJ_RAG_MODEL_PATH = "D:\models\bge-m3"
$env:HOJ_RAG_DATA = "D:\data\hoj-rag"
$env:HOJ_RAG_DEVICE = "cpu"
$env:HOJ_RAG_SHARED_KEY_FILE = "D:\secrets\service.key"
python -m uvicorn learning_os.hoj.service:from_env --factory --host 127.0.0.1 --port 8097 --workers 1
```

生产容器化部署使用根目录 `Dockerfile.hoj`（基于 `python:3.12-slim-bookworm`，内置 CPU PyTorch `2.13.0`、`tesseract-ocr-chi-sim` 与 `ffmpeg`，以 UID `10001` 运行）。每个数据目录仅允许单个 worker 持有。启用可选 `mMARCO MiniLM` ONNX 重排与 `context_r1` 双索引的参数见 [docs/hoj-integration.md](./docs/hoj-integration.md)。

### 模式 B：使用独立 `los` CLI（Python >= 3.11）

```bash
pip install -e ".[dev]"
cp config.yaml.example config.yaml

los ingest ./notes/ --subject AI --topic Transformer
los search "attention mechanism" --top-k 5 --subject AI
los ask "How does multi-head attention work?" --subject AI
los stats
```

<p align="center">
  <img src="./img/img.png" alt="los CLI 离线加载 BGE-M3 并完成单篇 Markdown 讲义切片入库示例" width="820" />
</p>

`los` 通过 `config.yaml` 中的 `llm.type: "openai-compatible"` 兼容 DeepSeek、OpenRouter、SiliconFlow、Ollama、vLLM 与 LM Studio 等上游，也可切换为 `anthropic`。

---

## 项目结构与开发指南

```text
AlgoYu-RAG/
├── Dockerfile.hoj               # 离线 CPU 服务镜像（Python 3.12 + Tesseract + FFmpeg）
├── pyproject.toml               # 包配置与 [hoj] / [dev] 可选依赖
├── requirements-hoj.txt         # 容器固定依赖锁定
├── .github/workflows/ci.yml     # Ubuntu 与 Windows 双平台 Python 3.11/3.12 CI
├── docs/
│   ├── hoj-integration.md       # HOJ 内部适配器部署与契约详解
│   ├── hoj-evaluation.md        # 检索质量评估历史与检查点
│   └── adr/README.md            # 架构决策记录
├── src/learning_os/
│   ├── hoj/                     # HOJ 内部服务、双索引、ONNX 重排、PDF/OCR 与视频转写
│   ├── domain/                  # Document / Chunk / SearchResult 与 ABC 接口
│   ├── application/             # IngestPipeline、SearchService、AskService
│   ├── infrastructure/          # 可插拔 Parser / Cleaner / Chunker / Embedder / Store / LLM
│   └── cli/                     # Typer CLI 入口 (los)
├── web/app.py                   # Streamlit 本地演示入口
├── scripts/                     # 凭据初始化、健康检查、桥接联调与评测脚本
└── tests/                       # 38 个测试文件（hoj / domain / infrastructure / e2e / benchmarks）
```

### 插件注册表（CLI / 核心库）

新增组件只需继承 `learning_os.domain.interfaces` 中的对应 ABC，在注册表登记并在 `config.yaml` 指定 `type`。

| 注册表 | 抽象基类 | 默认实现 | 配置键 |
| --- | --- | --- | --- |
| `PARSER_REGISTRY` | `Parser` | `markdown` | `parser.type` |
| `CHUNKER_REGISTRY` | `Chunker` | `recursive` | `chunker.type` |
| `EMBEDDER_REGISTRY` | `Embedder` | `bge-m3` | `embedder.type` |
| `VECTOR_STORE_REGISTRY` | `VectorStore` | `qdrant` | `vector_store.type` |
| `RETRIEVER_REGISTRY` | `Retriever` | `vector` | `retriever.type` |
| `LLM_REGISTRY` | `LLM` | `openai-compatible` | `llm.type` |

### 运行测试

```powershell
# 全量测试
pytest

# Windows 受限临时目录环境下使用专用运行器
.\scripts\run_tests.ps1

# 真实 BGE-M3 + Java 客户端联调校验
python scripts/verify_hoj_bridge.py --model "D:\models\bge-m3" --hoj-root "D:\IDEA\HOJ-master" --log "D:\tmp\java-bridge.log"
```

---

## 许可证

本项目基于 [MIT License](./LICENSE) 开源。
