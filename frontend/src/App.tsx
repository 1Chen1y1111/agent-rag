/**
 * 负责前端单页 RAG 聊天体验，边界止于健康检查、本地会话历史和 SSE 流式消费。
 * 会话只保存在浏览器 localStorage，不代表后端具备多轮上下文记忆。
 */

import { type FormEvent, useEffect, useRef, useState } from "react";

type HealthState =
  | { status: "checking" }
  | { status: "ok"; service: string }
  | { status: "error"; message: string };

type ChatRole = "user" | "assistant";

type RagSource = {
  content: string;
  score: number;
  document_name: string | null;
  source_path: string | null;
  page_number: number | null;
  paragraph_index: number | null;
  chunk_index: number | null;
  metadata: Record<string, unknown>;
};

type ChatMessage = {
  id: string;
  role: ChatRole;
  content: string;
  sources?: RagSource[];
};

type Conversation = {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: string;
  updatedAt: string;
};

type ConversationState = {
  conversations: Conversation[];
  activeConversationId: string;
};

type SseEvent = {
  event: string;
  data: string;
};

type TokenPayload = {
  content?: string;
};

type SourcesPayload = {
  sources?: RagSource[];
};

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const conversationsStorageKey = "agent-rag.conversations";
const activeConversationStorageKey = "agent-rag.activeConversationId";
const defaultConversationTitle = "新对话";
const conversationTitleLimit = 24;

/**
 * 渲染 ChatGPT 风格 RAG 聊天页，并把会话历史保存到浏览器本地。
 */
export function App() {
  const [health, setHealth] = useState<HealthState>({ status: "checking" });
  const [conversationState, setConversationState] =
    useState<ConversationState>(loadConversationState);
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const chatPanelRef = useRef<HTMLElement | null>(null);

  const activeConversation = getActiveConversation(conversationState);
  const sortedConversations = sortConversationsByUpdatedAt(
    conversationState.conversations,
  );
  const canSend = draft.trim().length > 0 && !isStreaming;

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

  useEffect(() => {
    persistConversationState(conversationState);
  }, [conversationState]);

  useEffect(() => {
    scrollChatPanelToBottom(chatPanelRef.current);
  }, [activeConversation.id, activeConversation.messages]);

  /**
   * 创建一个新的空会话并切换过去；流式回答期间禁用，避免 token 写入时用户误切上下文。
   */
  function handleCreateConversation() {
    if (isStreaming) {
      return;
    }

    const conversation = createEmptyConversation();
    setConversationState((current) => ({
      conversations: [conversation, ...current.conversations],
      activeConversationId: conversation.id,
    }));
    setDraft("");
    setChatError(null);
  }

  /**
   * 切换左侧历史会话；当前步骤只切换浏览器本地消息，不通知后端。
   */
  function handleSelectConversation(conversationId: string) {
    if (isStreaming) {
      return;
    }

    setConversationState((current) => ({
      ...current,
      activeConversationId: conversationId,
    }));
    setDraft("");
    setChatError(null);
  }

  /**
   * 删除浏览器本地会话；删除当前会话后切到最近会话，没有剩余会话时创建空会话。
   */
  function handleDeleteConversation(conversationId: string) {
    if (isStreaming) {
      return;
    }

    setConversationState((current) =>
      deleteConversationFromState(current, conversationId),
    );
    setDraft("");
    setChatError(null);
  }

  /**
   * 提交当前问题并消费后端 SSE 响应；请求仍只发送当前 question，不发送历史消息。
   */
  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = draft.trim();
    if (!question || isStreaming) {
      return;
    }

    const conversationId = activeConversation.id;
    const assistantId = createMessageId();
    const now = createTimestamp();

    setConversationState((current) =>
      updateConversation(current, conversationId, (conversation) => ({
        ...conversation,
        title:
          conversation.messages.length === 0
            ? buildConversationTitle(question)
            : conversation.title,
        messages: [
          ...conversation.messages,
          { id: createMessageId(), role: "user", content: question },
          { id: assistantId, role: "assistant", content: "", sources: [] },
        ],
        updatedAt: now,
      })),
    );
    setDraft("");
    setChatError(null);
    setIsStreaming(true);

    try {
      const response = await fetch(`${apiBaseUrl}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      if (!response.body) {
        throw new Error("stream body is empty");
      }

      await readSseStream(response.body, (sseEvent) =>
        handleChatStreamEvent(sseEvent, conversationId, assistantId),
      );
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : "unknown error";
      setChatError(`回答生成失败：${message}`);
      appendAssistantContent(
        conversationId,
        assistantId,
        "回答生成失败，请检查后端服务、模型配置或稍后重试。",
      );
    } finally {
      setIsStreaming(false);
    }
  }

  /**
   * 处理单个 SSE 事件：token 追加文本，sources 更新引用，done 停止读取。
   */
  function handleChatStreamEvent(
    sseEvent: SseEvent,
    conversationId: string,
    assistantId: string,
  ) {
    if (sseEvent.event === "token") {
      const payload = parseJsonPayload<TokenPayload>(sseEvent.data);
      appendAssistantContent(conversationId, assistantId, payload.content ?? "");
      return true;
    }

    if (sseEvent.event === "sources") {
      const payload = parseJsonPayload<SourcesPayload>(sseEvent.data);
      setAssistantSources(conversationId, assistantId, payload.sources ?? []);
      return true;
    }

    if (sseEvent.event === "done") {
      return false;
    }

    return true;
  }

  /**
   * 将指定助手消息追加一段文本，用于逐 token 呈现模型回答。
   */
  function appendAssistantContent(
    conversationId: string,
    messageId: string,
    content: string,
  ) {
    if (!content) {
      return;
    }

    setConversationState((current) =>
      updateConversation(current, conversationId, (conversation) => ({
        ...conversation,
        messages: updateMessageContent(conversation.messages, messageId, content),
        updatedAt: createTimestamp(),
      })),
    );
  }

  /**
   * 将最终来源写回对应助手消息，来源只在流式回答结束前后更新一次。
   */
  function setAssistantSources(
    conversationId: string,
    messageId: string,
    sources: RagSource[],
  ) {
    setConversationState((current) =>
      updateConversation(current, conversationId, (conversation) => ({
        ...conversation,
        messages: updateMessageSources(conversation.messages, messageId, sources),
        updatedAt: createTimestamp(),
      })),
    );
  }

  return (
    <main className="app-shell">
      <div className="chat-layout">
        <aside className="sidebar" aria-label="会话历史">
          <div className="sidebar-header">
            <p className="eyebrow">Agent RAG</p>
            <h1>知识库问答</h1>
          </div>

          <button
            className="new-chat-button"
            disabled={isStreaming}
            onClick={handleCreateConversation}
            type="button"
          >
            + 新对话
          </button>

          <nav className="history-section" aria-label="历史记录">
            <p className="history-label">历史记录</p>
            <div className="history-list">
              {sortedConversations.map((conversation) => (
                <div
                  className={`history-item${
                    conversation.id === activeConversation.id
                      ? " history-item-active"
                      : ""
                  }`}
                  key={conversation.id}
                >
                  <button
                    aria-current={
                      conversation.id === activeConversation.id
                        ? "page"
                        : undefined
                    }
                    className="history-select-button"
                    disabled={isStreaming}
                    onClick={() => handleSelectConversation(conversation.id)}
                    type="button"
                  >
                    <span className="history-title">{conversation.title}</span>
                    <span className="history-meta">
                      {conversation.messages.length || "空"} 条消息
                    </span>
                  </button>
                  <button
                    aria-label={`删除对话：${conversation.title}`}
                    className="history-delete-button"
                    disabled={isStreaming}
                    onClick={() => handleDeleteConversation(conversation.id)}
                    title="删除对话"
                    type="button"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          </nav>
        </aside>

        <section className="conversation-pane" aria-label="当前对话">
          <header className="conversation-header">
            <div>
              <p className="pane-label">当前对话</p>
              <h2>{activeConversation.title}</h2>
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
          </header>

          <section
            className="chat-panel"
            aria-label="聊天记录"
            ref={chatPanelRef}
          >
            {activeConversation.messages.length === 0 ? (
              <div className="empty-state">
                <p>输入一个知识库问题开始问答。</p>
              </div>
            ) : (
              <div className="message-list">
                {activeConversation.messages.map((message) => (
                  <article
                    className={`message message-${message.role}`}
                    key={message.id}
                  >
                    <p className="message-role">
                      {message.role === "user" ? "用户" : "助手"}
                    </p>
                    <p className="message-content">
                      {message.content ||
                        (message.role === "assistant"
                          ? "正在检索知识库..."
                          : "")}
                    </p>
                    {message.role === "assistant" &&
                      message.sources &&
                      message.sources.length > 0 && (
                        <div className="source-list" aria-label="来源">
                          {message.sources.map((source, index) => (
                            <div
                              className="source-item"
                              key={`${message.id}-${index}`}
                            >
                              <span>{formatSourceTitle(source)}</span>
                              <span>{formatSourceMeta(source)}</span>
                            </div>
                          ))}
                        </div>
                      )}
                  </article>
                ))}
              </div>
            )}
          </section>

          {chatError && <p className="chat-error">{chatError}</p>}

          <form className="composer" onSubmit={handleSubmit}>
            <input
              aria-label="输入问题"
              disabled={isStreaming}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="输入知识库问题"
              type="text"
              value={draft}
            />
            <button disabled={!canSend} type="submit">
              {isStreaming ? "生成中" : "发送"}
            </button>
          </form>
        </section>
      </div>
    </main>
  );
}

/**
 * 读取浏览器 ReadableStream，并按 SSE 空行分隔规则逐个交给回调处理。
 */
async function readSseStream(
  stream: ReadableStream<Uint8Array>,
  onEvent: (event: SseEvent) => boolean,
) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const sseEvent = parseSseEvent(part);
      if (sseEvent && onEvent(sseEvent) === false) {
        reader.cancel();
        return;
      }
    }
  }

  buffer += decoder.decode();
  const tailEvent = parseSseEvent(buffer);
  if (tailEvent) {
    onEvent(tailEvent);
  }
}

/**
 * 将一个 SSE 文本块解析成事件名和 data 文本。
 */
function parseSseEvent(block: string): SseEvent | null {
  const lines = block.split(/\r?\n/);
  let event = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (line.startsWith("event:")) {
      event = stripSseFieldValue(line.slice("event:".length));
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(stripSseFieldValue(line.slice("data:".length)));
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  return { event, data: dataLines.join("\n") };
}

/**
 * 解析 SSE data 中的 JSON；失败时抛出带上下文的错误，方便页面展示。
 */
function parseJsonPayload<T>(data: string): T {
  try {
    return JSON.parse(data) as T;
  } catch (error) {
    throw new Error(`invalid stream payload: ${String(error)}`);
  }
}

/**
 * 按 SSE 规范去掉字段值前的一个可选空格。
 */
function stripSseFieldValue(value: string) {
  return value.startsWith(" ") ? value.slice(1) : value;
}

/**
 * 从 localStorage 读取会话状态；缺失或损坏时创建一个空会话兜底。
 */
function loadConversationState(): ConversationState {
  const fallback = createInitialConversationState();
  if (typeof window === "undefined") {
    return fallback;
  }

  try {
    const rawConversations = window.localStorage.getItem(conversationsStorageKey);
    if (!rawConversations) {
      return fallback;
    }

    const conversations = parseStoredConversations(JSON.parse(rawConversations));
    if (conversations.length === 0) {
      return fallback;
    }

    const storedActiveId = window.localStorage.getItem(
      activeConversationStorageKey,
    );
    const activeConversationId =
      storedActiveId &&
      conversations.some((conversation) => conversation.id === storedActiveId)
        ? storedActiveId
        : sortConversationsByUpdatedAt(conversations)[0].id;

    return { conversations, activeConversationId };
  } catch {
    return fallback;
  }
}

/**
 * 把本地会话状态写入 localStorage；写入失败不影响当前页面继续聊天。
 */
function persistConversationState(state: ConversationState) {
  if (typeof window === "undefined") {
    return;
  }

  try {
    window.localStorage.setItem(
      conversationsStorageKey,
      JSON.stringify(state.conversations),
    );
    window.localStorage.setItem(
      activeConversationStorageKey,
      state.activeConversationId,
    );
  } catch {
    // localStorage 可能被浏览器策略禁用，这里保持页面内存状态可用。
  }
}

/**
 * 创建初始会话状态，保证页面始终有一个可输入的当前会话。
 */
function createInitialConversationState(): ConversationState {
  const conversation = createEmptyConversation();
  return {
    conversations: [conversation],
    activeConversationId: conversation.id,
  };
}

/**
 * 创建一个空会话对象，后续第一条用户消息会把标题改成问题摘要。
 */
function createEmptyConversation(): Conversation {
  const now = createTimestamp();
  return {
    id: createMessageId(),
    title: defaultConversationTitle,
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

/**
 * 将用户第一条问题压缩为左侧历史标题。
 */
function buildConversationTitle(question: string) {
  const characters = Array.from(question.trim());
  if (characters.length <= conversationTitleLimit) {
    return question.trim();
  }
  return `${characters.slice(0, conversationTitleLimit).join("")}...`;
}

/**
 * 按更新时间倒序返回新数组，避免排序时直接修改 React state。
 */
function sortConversationsByUpdatedAt(conversations: Conversation[]) {
  return [...conversations].sort((left, right) =>
    right.updatedAt.localeCompare(left.updatedAt),
  );
}

/**
 * 在会话列表中更新指定会话；找不到会话时保持原状态。
 */
function updateConversation(
  state: ConversationState,
  conversationId: string,
  updater: (conversation: Conversation) => Conversation,
): ConversationState {
  let changed = false;
  const conversations = state.conversations.map((conversation) => {
    if (conversation.id !== conversationId) {
      return conversation;
    }
    changed = true;
    return updater(conversation);
  });

  if (!changed) {
    return state;
  }
  return { ...state, conversations };
}

/**
 * 从本地状态中删除会话，并保证删除后仍有一个可用的 activeConversationId。
 */
function deleteConversationFromState(
  state: ConversationState,
  conversationId: string,
): ConversationState {
  const remainingConversations = state.conversations.filter(
    (conversation) => conversation.id !== conversationId,
  );
  if (remainingConversations.length === 0) {
    return createInitialConversationState();
  }

  const activeConversationId =
    state.activeConversationId === conversationId
      ? sortConversationsByUpdatedAt(remainingConversations)[0].id
      : state.activeConversationId;

  return {
    conversations: remainingConversations,
    activeConversationId,
  };
}

/**
 * 把流式 token 追加到指定消息内容中。
 */
function updateMessageContent(
  messages: ChatMessage[],
  messageId: string,
  content: string,
) {
  return messages.map((message) =>
    message.id === messageId
      ? { ...message, content: message.content + content }
      : message,
  );
}

/**
 * 把最终来源写入指定助手消息。
 */
function updateMessageSources(
  messages: ChatMessage[],
  messageId: string,
  sources: RagSource[],
) {
  return messages.map((message) =>
    message.id === messageId ? { ...message, sources } : message,
  );
}

/**
 * 将右侧聊天滚动容器推到底部，保证流式输出时最新内容始终可见。
 */
function scrollChatPanelToBottom(panel: HTMLElement | null) {
  if (!panel) {
    return;
  }
  panel.scrollTop = panel.scrollHeight;
}

/**
 * 解析 localStorage 中的会话数组，只保留满足当前 UI 最小字段的记录。
 */
function parseStoredConversations(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .map((item) => parseStoredConversation(item))
    .filter((conversation): conversation is Conversation => conversation !== null);
}

/**
 * 解析单个本地会话，避免坏数据破坏页面渲染。
 */
function parseStoredConversation(value: unknown): Conversation | null {
  if (!isRecord(value)) {
    return null;
  }

  const id = getString(value, "id");
  const title = getString(value, "title");
  const createdAt = getString(value, "createdAt");
  const updatedAt = getString(value, "updatedAt");
  const rawMessages = value.messages;

  if (!id || !title || !createdAt || !updatedAt || !Array.isArray(rawMessages)) {
    return null;
  }

  return {
    id,
    title,
    messages: rawMessages
      .map((message) => parseStoredMessage(message))
      .filter((message): message is ChatMessage => message !== null),
    createdAt,
    updatedAt,
  };
}

/**
 * 解析本地消息记录；来源字段来自后端响应，保持宽松透传。
 */
function parseStoredMessage(value: unknown): ChatMessage | null {
  if (!isRecord(value)) {
    return null;
  }

  const id = getString(value, "id");
  const role = value.role;
  const content = getString(value, "content");
  const sources = Array.isArray(value.sources)
    ? (value.sources as RagSource[])
    : undefined;

  if (!id || (role !== "user" && role !== "assistant") || content === null) {
    return null;
  }

  return { id, role, content, sources };
}

/**
 * 判断未知值是否是可按键读取的普通对象。
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * 从未知对象中读取字符串字段；缺失时返回 null。
 */
function getString(record: Record<string, unknown>, key: string) {
  const value = record[key];
  return typeof value === "string" ? value : null;
}

/**
 * 读取当前会话；理论上 state 始终非空，兜底只用于防止坏数据导致白屏。
 */
function getActiveConversation(state: ConversationState) {
  return (
    state.conversations.find(
      (conversation) => conversation.id === state.activeConversationId,
    ) ??
    state.conversations[0] ??
    createEmptyConversation()
  );
}

/**
 * 生成当前时间戳，用作会话创建和排序字段。
 */
function createTimestamp() {
  return new Date().toISOString();
}

/**
 * 生成前端临时 id；刷新页面后依赖 localStorage 恢复。
 */
function createMessageId() {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/**
 * 生成来源主标题，优先展示文档名。
 */
function formatSourceTitle(source: RagSource) {
  return source.document_name || "未知来源";
}

/**
 * 生成来源位置摘要，便于用户判断答案来自哪个片段。
 */
function formatSourceMeta(source: RagSource) {
  const parts: string[] = [];
  if (source.page_number !== null) {
    parts.push(`page ${source.page_number}`);
  }
  if (source.paragraph_index !== null) {
    parts.push(`paragraph ${source.paragraph_index}`);
  }
  if (source.chunk_index !== null) {
    parts.push(`chunk ${source.chunk_index}`);
  }
  return parts.join(" · ") || "chunk";
}
