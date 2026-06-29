# Agent RAG 协作说明

本文件约束本仓库后续开发方式、代码注释标准和当前文件职责。后续修改代码时，应优先保持小步快跑、职责清晰、可验收。

## 协作节奏

- 始终使用中文沟通，并称呼用户为“靓仔”。
- 按小任务开发：完成一个、验收一个、提交一个。
- 未经用户验收，不继续叠加后续任务，不提前提交。
- 每个提交只对应一个清晰增量，优先使用 Conventional Commits。
- UI/UX 改动必须用 ASCII 图辅助说明界面结构或交互变化。

## 代码注释与文件职责

适用于 `.ts`、`.tsx`、`.js`、`.jsx`、`.mjs`、`.cjs` 源码文件。测试文件、配置文件、类型声明文件、生成文件可以按实际复杂度处理；除非文件内有非显然流程，否则不强制补齐每个辅助函数。

- 每个源码文件顶部必须有一段文件级 JSDoc，1-2 句中文说明这个文件的主要职责和边界。
- 文件级 JSDoc 放在 imports 之前；如果文件有 shebang，放在 shebang 之后；如果文件需要 `'use client'` 或 `'use strict'` 指令，指令必须保持在最顶部，文件级 JSDoc 放在指令之后。
- 修改文件职责时，必须同步更新文件顶部职责说明。
- 每个导出的函数、类、类方法、React 组件、hook、store action、事件处理函数，以及非显然的私有辅助函数，都必须写简短中文 JSDoc。
- 函数和方法的 JSDoc 重点说明它在流程中的职责、调用边界、输入输出语义、状态变化，或容易误解的副作用。
- 简单 getter 也要用一句话说明它对外暴露的业务含义。
- 注释统一使用中文；英文只用于协议字段名、库名、类型名、错误码、命令或外部 API 原文。
- 注释重点解释设计意图、边界条件、协议差异、异步流程、状态机、取消/重试语义、Electron 进程边界、终端兼容、IME/光标等容易踩坑的地方。
- 不要给显而易见的赋值、普通导入、简单 JSX 结构、无分支透传逻辑写注释。
- 不写作者、日期、变更记录、版权头，避免过期维护成本。
- IPC、SDK adapter、subprocess protocol、持久化迁移、跨进程 bridge 相关代码，必须在拥有协议边界的函数或类型附近说明 wire contract 和生命周期假设。

示例：

```ts
/**
 * 负责注册设置相关 IPC handler，边界止于请求分发和事件广播。
 * 具体业务校验和持久化由 settings service/repository 承担。
 */
```

## Python 注释补充

适用于 `.py` 源码文件。测试文件和脚本可以按实际复杂度处理；除非流程不显然，否则不强制给每个测试函数补长注释。

- 每个 Python 源码文件顶部必须有一段中文模块 docstring，1-2 句说明文件主要职责和边界。
- 模块 docstring 放在文件最顶部；如果文件需要 `from __future__`，模块 docstring 必须放在 `from __future__` 之前。
- 修改文件职责时，必须同步更新模块 docstring。
- 每个导出的函数、类、类方法、CLI 入口，以及非显然的私有辅助函数，必须写简短中文 docstring。
- docstring 重点说明职责、调用边界、输入输出语义、状态变化、外部副作用和容易误解的边界条件。
- 不给显而易见的赋值、普通导入、无分支透传逻辑写注释。

## 当前文件职责

- `backend/app/main.py`：FastAPI 应用入口，负责应用实例、CORS、健康检查和非敏感配置状态接口。不要在这里堆业务逻辑。
- `backend/app/config.py`：读取仓库根目录 `.env` 和环境变量，提供配置默认值、配置校验和 RAG 配置就绪判断。不得从状态接口暴露 API Key 等敏感值。
- `backend/app/document_processing.py`：负责文档类型识别、Markdown/TXT/PDF 文本提取、稳定切块和 CLI JSON 输出。边界止于解析与 chunk 生成，不做 embedding、向量入库或问答。
- `backend/app/document_repository.py`：负责上传文档 PostgreSQL 元数据表的初始化、查询和状态更新。只保存文件名、状态、chunk 数和错误摘要，不保存上传原文。
- `backend/app/document_ingestion.py`：负责上传文件的导入编排，把临时文件解析、chunk metadata 改写、embedding 入库和 PostgreSQL 状态更新串起来。边界止于导入流程，不处理 HTTP 响应。
- `backend/app/documents_api.py`：负责文档上传和列表查询的 FastAPI 路由、依赖注入和错误码映射。不要把解析、入库或持久化细节堆在路由函数里。
- `backend/app/rag_service.py`：负责单轮 RAG 问答编排，包括向量检索、prompt 组装、聊天模型调用、SSE 事件编码和来源结果转换。当前不保存会话历史。
- `backend/app/chat_api.py`：负责单轮问答 FastAPI 路由、请求/响应模型、SSE StreamingResponse、依赖注入和错误码映射。不要把检索和模型调用细节堆在路由函数里。
- `backend/app/vector_store.py`：负责 OpenAI-compatible embedding 客户端创建、chunk 到 LangChain Document 的转换、Milvus 入库和相似度检索。边界止于向量检索，不做聊天生成。
- `backend/tests/test_chat_api.py`：验证单轮问答 API 的请求语义、非流式响应、SSE 响应和缺少字段错误。
- `backend/tests/test_document_processing.py`：验证文档解析、metadata、切块边界和不支持格式错误。
- `backend/tests/test_document_repository.py`：验证上传文档 PostgreSQL 元数据的 processing/indexed/failed 状态流；默认跳过真实数据库连接，显式开启时才跑集成测试。
- `backend/tests/test_documents_api.py`：验证文档上传 API 的请求语义、格式校验和最小导入闭环，测试中替换 embedding 与 Milvus 入库。
- `backend/tests/test_rag_service.py`：验证 RAG prompt 组装、无检索命中兜底、SSE 事件顺序、来源转换和 fake 模型调用。
- `backend/tests/test_vector_store.py`：验证向量库适配层，并在显式开启时连接 Milvus 做集成检索。
- `frontend/src/App.tsx`：当前最小前端入口，负责后端健康检查、浏览器 localStorage 会话历史、SSE 流式消费和来源展示。不要在这里加入文档上传 UI、后端会话持久化或多轮上下文编排。
- `frontend/src/styles.css`：当前页面样式，负责左侧历史栏、右侧对话区、消息气泡、来源列表、输入栏、左右独立滚动和移动端适配。
- `docker-compose.yml`：定义本地 PostgreSQL、Milvus standalone 及其 etcd、minio 依赖服务。
- `samples/knowledge/`：本地验收用样例知识库，覆盖 Markdown、TXT、PDF 三种输入。

## 当前边界

- 第一阶段不做登录、多租户、权限、云部署。
- 第一阶段不做网页抓取。
- 当前 PDF 解析只支持可提取文本的 PDF，不做扫描版 OCR。
- 当前文档上传 API 是同步导入，不做后台任务队列。
- 当前问答 API 是单轮接口，已支持非流式和 SSE 流式输出，但不做多轮上下文记忆。
- 当前前端暂不提供上传页面，先通过 HTTP API 上传文档。
- 当前前端聊天历史只保存在浏览器 localStorage，刷新页面可恢复，但换浏览器、清缓存或后端重启都不会同步这些历史。
- 当前前端历史记录只是 UI 层会话切换，不会把历史消息发送给后端，也不代表后端具备多轮记忆。
- 当前前端删除对话只删除 localStorage 中的会话记录，不删除 PostgreSQL 文档元数据、Milvus 向量或上传源文档。
