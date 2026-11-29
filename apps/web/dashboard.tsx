import { FormEvent, Fragment, KeyboardEvent, useEffect, useRef, useState } from "react";
import "./styles.css";

type Health = {
  status: string;
  trained_intents?: number;
  model_configured?: boolean;
  model_enabled?: boolean;
  web_search_configured?: boolean;
};

type Source = {
  title: string;
  url: string;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

type Conversation = {
  id: string;
  title: string;
  messages: Message[];
  userName: string | null;
  updatedAt: number;
};

type ConversationState = {
  conversations: Conversation[];
  activeConversationId: string | null;
  storageWarning: string | null;
};

const CONVERSATIONS_STORAGE_KEY = "doggo-conversations-v1";
const ACTIVE_CONVERSATION_SESSION_KEY = "doggo-active-conversation-v1";

function isSource(value: unknown): value is Source {
  return (
    typeof value === "object" &&
    value !== null &&
    "title" in value &&
    typeof value.title === "string" &&
    "url" in value &&
    typeof value.url === "string"
  );
}

function isMessage(value: unknown): value is Message {
  return (
    typeof value === "object" &&
    value !== null &&
    "role" in value &&
    (value.role === "user" || value.role === "assistant") &&
    "content" in value &&
    typeof value.content === "string" &&
    (!("sources" in value) ||
      value.sources === undefined ||
      (Array.isArray(value.sources) && value.sources.every(isSource)))
  );
}

function isConversation(value: unknown): value is Conversation {
  return (
    typeof value === "object" &&
    value !== null &&
    "id" in value &&
    typeof value.id === "string" &&
    "title" in value &&
    typeof value.title === "string" &&
    "messages" in value &&
    Array.isArray(value.messages) &&
    value.messages.every(isMessage) &&
    "userName" in value &&
    (typeof value.userName === "string" || value.userName === null) &&
    "updatedAt" in value &&
    typeof value.updatedAt === "number"
  );
}

function loadConversationState(): ConversationState {
  try {
    const stored = window.localStorage.getItem(CONVERSATIONS_STORAGE_KEY);
    if (!stored) {
      return { conversations: [], activeConversationId: null, storageWarning: null };
    }

    const parsed: unknown = JSON.parse(stored);
    if (!Array.isArray(parsed)) {
      throw new Error("Saved conversations are not in the expected format.");
    }
    const conversations = parsed.filter(isConversation).sort(
      (left, right) => right.updatedAt - left.updatedAt,
    );
    const storageWarning =
      conversations.length === parsed.length
        ? null
        : "Some saved conversations could not be loaded.";
    let activeConversationId: string | null = null;
    try {
      const tabConversationId = window.sessionStorage.getItem(
        ACTIVE_CONVERSATION_SESSION_KEY,
      );
      if (conversations.some((conversation) => conversation.id === tabConversationId)) {
        activeConversationId = tabConversationId;
      }
    } catch (error) {
      console.warn("Could not restore this tab's active conversation.", error);
    }
    return {
      conversations,
      activeConversationId,
      storageWarning,
    };
  } catch {
    return {
      conversations: [],
      activeConversationId: null,
      storageWarning: "Saved conversations could not be loaded from this browser.",
    };
  }
}

function createConversationId() {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function renderInline(text: string) {
  const tokens = text.split(
    /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*]+\*|_[^_]+_|\[[^\]]+\]\(https?:\/\/[^)\s]+\))/g,
  );
  return tokens.map((token, index) => {
    if (token.startsWith("**") && token.endsWith("**")) {
      return <strong key={index}>{token.slice(2, -2)}</strong>;
    }
    if (token.startsWith("__") && token.endsWith("__")) {
      return <strong key={index}>{token.slice(2, -2)}</strong>;
    }
    if (token.startsWith("`") && token.endsWith("`")) {
      return <code key={index}>{token.slice(1, -1)}</code>;
    }
    if (token.startsWith("*") && token.endsWith("*")) {
      return <em key={index}>{token.slice(1, -1)}</em>;
    }
    if (token.startsWith("_") && token.endsWith("_")) {
      return <em key={index}>{token.slice(1, -1)}</em>;
    }
    const link = token.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
    if (link) {
      return (
        <a key={index} href={link[2]} target="_blank" rel="noreferrer">
          {link[1]}
        </a>
      );
    }
    return token;
  });
}

function FormattedMessage({ content }: { content: string }) {
  const blocks = content.trim().split(/\n\s*\n/).filter(Boolean);

  return (
    <>
      {blocks.map((block, blockIndex) => {
        const code = block.match(/^```[^\n]*\n?([\s\S]*?)```$/);
        if (code) {
          return (
            <pre key={blockIndex}>
              <code>{code[1]}</code>
            </pre>
          );
        }

        const lines = block.split("\n");
        const heading = lines[0].match(/^(#{1,3})\s+(.+)$/);
        if (heading) {
          return (
            <Fragment key={blockIndex}>
              <h3>{renderInline(heading[2])}</h3>
              {lines.length > 1 && (
                <FormattedMessage content={lines.slice(1).join("\n")} />
              )}
            </Fragment>
          );
        }

        const unorderedItems = lines.map((line) => line.match(/^\s*[-*+]\s+(.+)$/));
        if (unorderedItems.every(Boolean)) {
          return (
            <ul key={blockIndex}>
              {unorderedItems.map((item, index) => (
                <li key={index}>{renderInline(item![1])}</li>
              ))}
            </ul>
          );
        }

        const orderedItems = lines.map((line) => line.match(/^\s*\d+[.)]\s+(.+)$/));
        if (orderedItems.every(Boolean)) {
          return (
            <ol key={blockIndex}>
              {orderedItems.map((item, index) => (
                <li key={index}>{renderInline(item![1])}</li>
              ))}
            </ol>
          );
        }

        const quoteLines = lines.map((line) => line.match(/^\s*>\s?(.*)$/));
        if (quoteLines.every(Boolean)) {
          return (
            <blockquote key={blockIndex}>
              {quoteLines.map((line, index) => (
                <span key={index}>
                  {renderInline(line![1])}
                  {index < quoteLines.length - 1 && <br />}
                </span>
              ))}
            </blockquote>
          );
        }

        if (lines.length === 1) {
          const paragraphs = block.split(/(?<=[.!?])\s+/);
          if (paragraphs.length > 2) {
            const groups = [];
            for (let index = 0; index < paragraphs.length; index += 2) {
              groups.push(paragraphs.slice(index, index + 2).join(" "));
            }
            return groups.map((paragraph, index) => (
              <p key={`${blockIndex}-${index}`}>{renderInline(paragraph)}</p>
            ));
          }
        }

        return (
          <p key={blockIndex}>
            {lines.map((line, index) => (
              <span key={index}>
                {renderInline(line)}
                {index < lines.length - 1 && <br />}
              </span>
            ))}
          </p>
        );
      })}
    </>
  );
}

const suggestions = [
  "What can you do?",
  "What time is it?",
  "Convert 10 km to miles",
  "Give me productivity tips",
];

export default function Dashboard() {
  const [health, setHealth] = useState<Health | null>(null);
  const [prompt, setPrompt] = useState("");
  const [chatState, setChatState] = useState<ConversationState>(loadConversationState);
  const [busy, setBusy] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [selectedModel, setSelectedModel] = useState("Doggo");
  const storageChanged = useRef(false);
  const endRef = useRef<HTMLDivElement>(null);
  const conversations = chatState.conversations;
  const activeConversation = conversations.find(
    (conversation) => conversation.id === chatState.activeConversationId,
  );
  const messages = activeConversation?.messages ?? [];

  useEffect(() => {
    if (!storageChanged.current) return;
    try {
      window.localStorage.setItem(
        CONVERSATIONS_STORAGE_KEY,
        JSON.stringify(conversations),
      );
      if (chatState.storageWarning) {
        setChatState((current) => ({ ...current, storageWarning: null }));
      }
    } catch {
      setChatState((current) => ({
        ...current,
        storageWarning: "Conversations could not be saved in this browser.",
      }));
    }
  }, [chatState.storageWarning, conversations]);

  useEffect(() => {
    try {
      if (chatState.activeConversationId) {
        window.sessionStorage.setItem(
          ACTIVE_CONVERSATION_SESSION_KEY,
          chatState.activeConversationId,
        );
      } else {
        window.sessionStorage.removeItem(ACTIVE_CONVERSATION_SESSION_KEY);
      }
    } catch (error) {
      console.warn("Could not save this tab's active conversation.", error);
    }
  }, [chatState.activeConversationId]);

  useEffect(() => {
    fetch("/api/health")
      .then((result) => {
        if (!result.ok) throw new Error(`Health check failed (${result.status})`);
        return result.json();
      })
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConversation?.id, messages, busy]);

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const text = prompt.trim();
    if (!text || busy) return;

    setPrompt("");
    const conversationId = activeConversation?.id ?? createConversationId();
    const now = Date.now();
    storageChanged.current = true;
    setChatState((current) => {
      const conversation = current.conversations.find(
        (item) => item.id === conversationId,
      ) ?? {
        id: conversationId,
        title: text.slice(0, 48),
        messages: [],
        userName: null,
        updatedAt: now,
      };
      const updatedConversation = {
        ...conversation,
        title: conversation.messages.length === 0 ? text.slice(0, 48) : conversation.title,
        messages: [...conversation.messages, { role: "user" as const, content: text }],
        updatedAt: now,
      };
      return {
        ...current,
        activeConversationId: current.activeConversationId ?? conversationId,
        conversations: [
          updatedConversation,
          ...current.conversations.filter((item) => item.id !== conversationId),
        ],
      };
    });
    setBusy(true);

    try {
      const result = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: text,
          user_name: activeConversation?.userName ?? null,
          avoid_responses: messages
            .filter((message) => message.role === "assistant")
            .slice(-8)
            .map((message) => message.content),
          conversation_history: messages.slice(-40).map(({ role, content }) => ({
            role,
            content: content.slice(-4000),
          })),
        }),
      });
      const data: {
        response?: unknown;
        detail?: unknown;
        sources?: unknown;
        user_name?: unknown;
      } = await result.json();
      if (!result.ok) {
        throw new Error(
          typeof data.response === "string"
            ? data.response
            : typeof data.detail === "string"
              ? data.detail
              : `Doggo's server returned an error (${result.status}).`,
        );
      }
      if (typeof data.response !== "string") {
        throw new Error("Doggo's server returned an invalid response.");
      }
      const sources = Array.isArray(data.sources)
        ? data.sources.filter(
            (source): source is Source =>
              typeof source === "object" &&
              source !== null &&
              "title" in source &&
              typeof source.title === "string" &&
              "url" in source &&
              typeof source.url === "string" &&
              /^https?:\/\//.test(source.url),
          )
        : [];
      const responseText = data.response;
      const updatedAt = Date.now();
      storageChanged.current = true;
      setChatState((current) => ({
        ...current,
        conversations: current.conversations.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                userName:
                  typeof data.user_name === "string"
                    ? data.user_name
                    : conversation.userName,
                messages: [
                  ...conversation.messages,
                  { role: "assistant" as const, content: responseText, sources },
                ],
                updatedAt,
              }
            : conversation,
        ).sort((left, right) => right.updatedAt - left.updatedAt),
      }));
    } catch (error) {
      const updatedAt = Date.now();
      storageChanged.current = true;
      setChatState((current) => ({
        ...current,
        conversations: current.conversations.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                messages: [
                  ...conversation.messages,
                  {
                    role: "assistant" as const,
                    content:
                      error instanceof Error && error.name !== "TypeError"
                        ? error.message
                        : "I couldn't reach Doggo's server. Check that the backend is deployed, then try again.",
                  },
                ],
                updatedAt,
              }
            : conversation,
        ).sort((left, right) => right.updatedAt - left.updatedAt),
      }));
    } finally {
      setBusy(false);
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  function startNewChat() {
    const conversation: Conversation = {
      id: createConversationId(),
      title: "New chat",
      messages: [],
      userName: null,
      updatedAt: Date.now(),
    };
    storageChanged.current = true;
    setChatState((current) => ({
      ...current,
      activeConversationId: conversation.id,
      conversations: [conversation, ...current.conversations],
    }));
    setPrompt("");
    setModelMenuOpen(false);
  }

  function openConversation(conversationId: string) {
    const updatedAt = Date.now();
    storageChanged.current = true;
    setChatState((current) => ({
      ...current,
      activeConversationId: conversationId,
      conversations: current.conversations
        .map((conversation) =>
          conversation.id === conversationId
            ? { ...conversation, updatedAt }
            : conversation,
        )
        .sort((left, right) => right.updatedAt - left.updatedAt),
    }));
    setSidebarOpen(false);
  }

  function deleteConversation(conversationId: string) {
    const conversation = conversations.find((item) => item.id === conversationId);
    if (!conversation || !window.confirm(`Delete "${conversation.title || "New chat"}"?`)) {
      return;
    }

    storageChanged.current = true;
    setChatState((current) => {
      const remaining = current.conversations.filter(
        (item) => item.id !== conversationId,
      );
      return {
        ...current,
        conversations: remaining,
        activeConversationId:
          current.activeConversationId === conversationId
            ? remaining[0]?.id ?? null
            : current.activeConversationId,
      };
    });
  }

  async function copyMessage(content: string) {
    await navigator.clipboard?.writeText(content);
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-top">
          <button className="brand" onClick={startNewChat} aria-label="Start new chat">
            <img className="brand-mark" src="/doggo-logo.png" alt="" />
            <span>Doggo AI</span>
          </button>
          <button className="icon-button sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Close menu">
            ×
          </button>
        </div>

        <button className="new-chat" onClick={startNewChat}>
          <span className="plus">+</span>
          <span>New chat</span>
        </button>

        <nav className="chat-history" aria-label="Chat history">
          {conversations.length > 0 && (
            <>
              <p className="history-label">Your chats</p>
              {conversations.map((conversation) => (
                <div
                  className={`history-entry ${conversation.id === activeConversation?.id ? "active" : ""}`}
                  key={conversation.id}
                >
                  <button
                    type="button"
                    className="history-item"
                    onClick={() => openConversation(conversation.id)}
                    title={conversation.title}
                  >
                    <span className="history-dot"></span>
                    <span>{conversation.title || "New chat"}</span>
                  </button>
                  <button
                    type="button"
                    className="history-delete"
                    onClick={() => deleteConversation(conversation.id)}
                    aria-label={`Delete chat: ${conversation.title || "New chat"}`}
                    title="Delete chat"
                  >
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                      <path d="M4 7h16M10 11v6m4-6v6M5 7l1 14h12l1-14M9 7V4h6v3" />
                    </svg>
                  </button>
                </div>
              ))}
            </>
          )}
        </nav>

        <div className="sidebar-footer">
          <span className={`status-dot ${!chatState.storageWarning && health?.status === "online" ? "online" : ""}`}></span>
          <span>
            {chatState.storageWarning ??
              (health === null
                ? "Checking server..."
                : health.status === "online"
                  ? "Doggo is online"
                  : "Backend unavailable — check /api/health")}
          </span>
        </div>
      </aside>

      {sidebarOpen && <button className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} aria-label="Close menu" />}

      <main className="chat-page">
        <header className="chat-header">
          <button className="icon-button menu-button" onClick={() => setSidebarOpen(true)} aria-label="Open menu">
            ☰
          </button>
          <button
            className="model-picker"
            onClick={() => setModelMenuOpen((open) => !open)}
            aria-expanded={modelMenuOpen}
            aria-haspopup="menu"
          >
            <span>{selectedModel}</span>
            <span className="model-chevron">⌄</span>
          </button>
          {modelMenuOpen && (
            <div className="model-menu" role="menu">
              {["Doggo", "Doggo Fast"].map((model) => (
                <button
                  type="button"
                  role="menuitem"
                  className={selectedModel === model ? "selected" : ""}
                  key={model}
                  onClick={() => {
                    setSelectedModel(model);
                    setModelMenuOpen(false);
                  }}
                >
                  <span>{model}</span>
                  {selectedModel === model && <span aria-hidden="true">✓</span>}
                </button>
              ))}
            </div>
          )}
          <div className="header-actions">
            <span className="training-count">
              {health === null
                ? "Connecting..."
                : health.status !== "online"
                  ? "Backend unavailable"
                : health.model_enabled === false
                  ? "AI model disabled"
                  : health.model_configured
                    ? health.web_search_configured
                      ? "ready"
                      : "Gemini configured · Add Tavily key"
                    : "Add GEMINI_API_KEY"}
            </span>
          </div>
        </header>

        <section className="conversation" aria-live="polite">
          {messages.length === 0 && !busy && (
            <div className="empty-state">
              <img className="empty-mark" src="/doggo-logo.png" alt="" />
              <h1>What can I help with?</h1>
              <div className="suggestions" aria-label="Suggested questions">
                {suggestions.map((suggestion) => (
                  <button
                    type="button"
                    key={suggestion}
                    onClick={() => setPrompt(suggestion)}
                  >
                    <span className="suggestion-icon" aria-hidden="true">
                      {suggestion === "What can you do?"
                        ? "✦"
                        : suggestion === "What time is it?"
                          ? "◷"
                          : suggestion === "Convert 10 km to miles"
                            ? "↗"
                            : "◇"}
                    </span>
                    <span>{suggestion}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((message, index) => (
            <article className={`message-row ${message.role}`} key={`${message.role}-${index}`}>
              <div className="avatar" aria-hidden="true">
                {message.role === "assistant" ? (
                  <img src="/doggo-logo.png" alt="" />
                ) : "Y"}
              </div>
              <div className="message-content">
                <div className="message-author">{message.role === "assistant" ? "Doggo" : "You"}</div>
                <div className="message-text">
                  {message.role === "assistant" ? (
                    <FormattedMessage content={message.content} />
                  ) : (
                    message.content
                  )}
                </div>
                {message.role === "assistant" && (
                  <button
                    type="button"
                    className="copy-message"
                    onClick={() => void copyMessage(message.content)}
                    aria-label="Copy message"
                    title="Copy"
                  >
                    ⧉
                  </button>
                )}
              </div>
            </article>
          ))}

          {busy && (
            <article className="message-row assistant">
              <div className="avatar" aria-hidden="true">
                <img src="/doggo-thinking.jpg" alt="" />
              </div>
              <div className="message-content">
                <div className="message-author">Doggo</div>
                <div className="typing" aria-label="Doggo is thinking">
                  <span></span><span></span><span></span>
                </div>
              </div>
            </article>
          )}
          <div ref={endRef}></div>
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={submit}>
            <button className="attach-button" type="button" aria-label="Attach file" title="Attach file">
              +
            </button>
            <textarea
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Message Doggo..."
              rows={1}
              aria-label="Message Doggo"
            />
            <button
              className="send-button"
              type="submit"
              disabled={busy || !prompt.trim()}
              aria-label="Send message"
            >
              ↑
            </button>
          </form>
          <p className="disclaimer">Doggo can make mistakes. Check important information. Powered by <a target="_blank" id="jj" href='https://wa.me/254740246377'>jj developers</a></p>
        </footer>
      </main>
    </div>
  );
}
