import { useEffect, useState } from "react";

type HealthState =
  | { status: "checking" }
  | { status: "ok"; service: string }
  | { status: "error"; message: string };

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export function App() {
  const [health, setHealth] = useState<HealthState>({ status: "checking" });

  useEffect(() => {
    const controller = new AbortController();

    fetch(`${apiBaseUrl}/api/health`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        return response.json() as Promise<{ status: string; service: string }>;
      })
      .then((data) => {
        setHealth({ status: "ok", service: data.service });
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        const message = error instanceof Error ? error.message : "unknown error";
        setHealth({ status: "error", message });
      });

    return () => controller.abort();
  }, []);

  return (
    <main className="app-shell">
      <section className="panel">
        <div>
          <p className="eyebrow">Agent RAG</p>
          <h1>知识库练习项目</h1>
          <p className="description">
            当前是项目骨架阶段，只验证前端、后端和 Milvus 的本地运行链路。
          </p>
        </div>

        <div className={`status status-${health.status}`}>
          <span className="status-dot" />
          <div>
            <p className="status-label">后端连接</p>
            <p className="status-value">
              {health.status === "checking" && "检查中"}
              {health.status === "ok" && `${health.service} 正常`}
              {health.status === "error" && `连接失败：${health.message}`}
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}

