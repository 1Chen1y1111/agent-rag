# Agent RAG

一个小步迭代的 RAG 知识库练习项目。

当前进度：第 9 步 ChatGPT 风格前端会话布局。

## 本地启动

准备配置：

```bash
cp .env.example .env
cp frontend/.env.example frontend/.env
```

编辑仓库根目录 `.env`，至少填入 `OPENAI_API_KEY`。如果使用非 OpenAI 官方服务，同时修改：

- `OPENAI_BASE_URL`
- `CHAT_MODEL`
- `EMBEDDING_MODEL`

前端配置在 `frontend/.env`，默认连接 `http://127.0.0.1:8000`。

启动 PostgreSQL 和 Milvus：

```bash
docker compose up -d
```

启动后端：

```bash
cd backend
uv sync
uv run python -m app.config
uv run fastapi dev app/main.py
```

启动前端：

```bash
cd frontend
npm install
npm run dev
```

验收地址：

- 后端健康检查：http://127.0.0.1:8000/api/health
- 后端配置状态：http://127.0.0.1:8000/api/config/status
- 前端页面：http://127.0.0.1:5173
- PostgreSQL：http://localhost:5432
- Milvus gRPC：http://localhost:19530
- Milvus 健康检查：http://localhost:9091/healthz

## 配置说明

后端配置从仓库根目录 `.env` 读取，也可以用同名环境变量覆盖。

关键配置：

- `OPENAI_API_KEY`：OpenAI 兼容 API Key。
- `OPENAI_BASE_URL`：OpenAI 兼容 API 地址。
- `CHAT_MODEL`：聊天模型名。
- `EMBEDDING_MODEL`：Embedding 模型名。
- `MILVUS_URI`：Milvus 连接地址。
- `MILVUS_COLLECTION`：Milvus collection 名称。
- `DATABASE_URL`：上传文档元数据 PostgreSQL 连接串，默认连接本地 Docker Compose 中的 `agent_rag` 数据库。
- `RAG_TOP_K`：检索返回片段数。
- `RAG_SCORE_THRESHOLD`：检索分数阈值。
- `CHUNK_SIZE`：文档切块大小。
- `CHUNK_OVERLAP`：切块重叠大小，必须小于 `CHUNK_SIZE`。

检查配置：

```bash
cd backend
uv run python -m app.config
```

如果缺少关键配置，命令会输出清晰错误，例如：

```text
Config validation failed: Missing required RAG configuration: OPENAI_API_KEY
```

## 文档解析

当前支持：

- Markdown：`.md`、`.markdown`
- 纯文本：`.txt`
- PDF：`.pdf`，仅支持可提取文本的 PDF，暂不支持扫描版 OCR

查看样例文档切块：

```bash
cd backend
uv run python -m app.document_processing ../samples/knowledge/handbook.md
uv run python -m app.document_processing ../samples/knowledge/faq.txt
uv run python -m app.document_processing ../samples/knowledge/sdk-guide.pdf
```

运行后端测试：

```bash
cd backend
uv run pytest -q
```

## 向量入库与检索

真实 OpenAI-compatible embedding 路径需要先在 `.env` 中填入有效 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `EMBEDDING_MODEL`。
后端会直接向兼容 API 发送原始文本数组，避免部分兼容服务不接受 token 数组输入。

索引样例文档：

```bash
cd backend
uv run python -m app.vector_store index \
  ../samples/knowledge/handbook.md \
  ../samples/knowledge/faq.txt \
  ../samples/knowledge/sdk-guide.pdf \
  --reset
```

检索样例问题：

```bash
cd backend
uv run python -m app.vector_store search "Which Python version does the SDK require?" --top-k 1
```

如果只是本地验收 Milvus 集成，不想消耗真实 embedding API，可以运行确定性 embedding 集成测试：

```bash
cd backend
RUN_MILVUS_TESTS=1 uv run pytest tests/test_vector_store.py -q
```

如果要验证 PostgreSQL 文档元数据 repository，需要先启动 `docker compose up -d postgres`，再运行：

```bash
cd backend
RUN_POSTGRES_TESTS=1 uv run pytest tests/test_document_repository.py -q
```

## 文档上传 API

上传 API 会同步完成解析、切块、embedding 和 Milvus 入库，并把文档状态写入 PostgreSQL。
当前只保存文档元数据，不保存上传原文。

上传样例文档：

```bash
curl -X POST http://127.0.0.1:8000/api/documents \
  -F "file=@samples/knowledge/faq.txt"
```

查看上传记录：

```bash
curl http://127.0.0.1:8000/api/documents
```

上传成功后，可以继续用已有检索命令验收入库结果：

```bash
cd backend
uv run python -m app.vector_store search "How does streaming improve the chat experience?" --top-k 1
```

## RAG 问答 API

问答 API 会先从 Milvus 检索相关 chunk，再把检索片段拼入 prompt 调用 OpenAI-compatible 聊天模型。
当前是单轮接口；多轮上下文记忆放到后续步骤。

非流式提问样例：

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"Which Python version does the SDK require?"}'
```

响应会包含答案和来源片段：

```json
{
  "answer": "The SDK requires Python 3.13 or later.",
  "sources": [
    {
      "document_name": "sdk-guide.pdf",
      "page_number": 1,
      "chunk_index": 0
    }
  ]
}
```

SSE 流式提问样例：

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"Which Python version does the SDK require?"}'
```

流式响应会先输出答案片段，再输出来源和结束事件：

```text
event: token
data: {"content":"The SDK "}

event: token
data: {"content":"requires Python 3.13 or later."}

event: sources
data: {"sources":[{"document_name":"sdk-guide.pdf","page_number":1,"chunk_index":0}]}

event: done
data: {}
```

## 前端聊天页面

前端页面会保留后端健康检查状态，并提供左侧历史记录和右侧对话内容。发送问题时，页面调用 `POST /api/chat/stream`，逐段追加助手回答，并在结束时展示来源。

当前历史记录保存在浏览器 `localStorage`，刷新页面后仍会恢复；后端仍然只接收当前问题，不保存会话历史，也不做多轮上下文记忆。

验收前先确认后端已经启动，并上传或索引过样例知识：

```bash
curl -X POST http://127.0.0.1:8000/api/documents \
  -F "file=@samples/knowledge/sdk-guide.pdf"
```

启动前端后打开 http://127.0.0.1:5173，在输入框提问：

```text
Which Python version does the SDK require?
```

预期结果：

- 助手回答会逐段出现在页面上。
- 回答结束后，来源列表能看到 `sdk-guide.pdf`。
- 左侧会出现当前对话标题，刷新页面后仍能看到历史记录。
- 点击“新对话”可以创建另一段本地会话，左右切换时消息互不串。
- 点击历史项右侧的删除按钮只会删除浏览器本地会话，不会删除后端文档或 Milvus 数据。
- 页面外层不滚动；左侧历史记录和右侧聊天内容各自独立滚动，流式输出时右侧聊天内容会自动滚到底部。

## 当前能力

- FastAPI 最小后端。
- React/Vite 最小前端。
- 前端读取后端健康检查并展示连接状态，提供左侧本地历史记录和右侧 SSE 流式问答。
- Docker Compose 启动 PostgreSQL 和 Milvus standalone。
- 后端读取 `.env` 并暴露非敏感配置状态。
- Markdown/TXT/PDF 文档解析与稳定切块。
- Milvus 向量入库与 top-k 相似度检索。
- 后端文档上传 API，支持上传后同步入库并记录 PostgreSQL 元数据。
- 后端 RAG 问答 API，支持基于知识库片段生成单轮非流式答案或 SSE 流式答案，并返回来源。
