# Agent RAG

一个小步迭代的 RAG 知识库练习项目。

当前进度：第 1 步项目骨架。

## 本地启动

启动 Milvus：

```bash
docker compose up -d
```

启动后端：

```bash
cd backend
uv sync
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
- 前端页面：http://127.0.0.1:5173
- Milvus gRPC：http://localhost:19530
- Milvus 健康检查：http://localhost:9091/healthz

## 当前能力

- FastAPI 最小后端。
- React/Vite 最小前端。
- 前端读取后端健康检查并展示连接状态。
- Docker Compose 启动 Milvus standalone。

