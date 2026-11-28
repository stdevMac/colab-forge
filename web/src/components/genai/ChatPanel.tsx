import { memo, useEffect, useRef, useState } from "react";
import {
  type ActiveLoraAdapter,
  type ChatBackendEngine,
  type ChatMessage,
  type ChatReasoningEffort,
  type SessionRecord,
  streamChatCompletion,
} from "../../api";
import { ColdStartProgress } from "../ColdStartProgress";
import { ErrorBanner } from "../ErrorBanner";
import { ForgeSelect, type ForgeSelectOption } from "../ForgeSelect";
import { CheckIcon, CopyIcon, FlameIcon, MessageIcon, StopIcon, XIcon } from "../Icons";
import { MarkdownText } from "../MarkdownText";
import {
  ALL_CHAT_MODELS,
  CHAT_BACKEND_OPTIONS,
  CHAT_REASONING_OPTIONS,
  CUSTOM_CHAT_FORMULA,
  CUSTOM_MODEL_SENTINEL,
  LLM_MODELS,
  modelToSelectOption,
  sessionStatusLabel,
} from "./ModelCatalog";
import { ModelFormulaStrip } from "./ModelFormulaStrip";

const CHAT_SELECT_OPTIONS: readonly ForgeSelectOption[] = [
  ...LLM_MODELS.map((m) => modelToSelectOption(m, "Live-Verified LLMs")),
  {
    value: CUSTOM_MODEL_SENTINEL,
    label: "Custom HF model…",
    description: "Enter any Hugging Face org/repo-name (untested)",
    group: "Custom / Untested",
    badge: "Auto GPU",
    tag: "Custom / Untested",
    tagTone: "warn",
    keywords: "custom huggingface repo untested",
  },
];

interface ChatThreadMessage extends ChatMessage {
  id: string;
  model?: string;
  reasoning?: string;
}

interface ChatPanelProps {
  session: SessionRecord | undefined;
  activeLora?: ActiveLoraAdapter | null;
  onClearLora?: () => void;
  onRefresh: () => Promise<void>;
  onLoadingChange: (loading: boolean) => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const ChatPanel = memo(function ChatPanel({
  session,
  activeLora,
  onClearLora,
  onRefresh,
  onLoadingChange,
  copiedKey,
  onCopy,
}: ChatPanelProps) {
  const [modelSelect, setModelSelect] = useState<string>(LLM_MODELS[0].id);
  const [customModel, setCustomModel] = useState("");
  const [reasoningSetting, setReasoningSetting] = useState<string>("auto");
  const [backendSetting, setBackendSetting] = useState<ChatBackendEngine>("auto");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatThreadMessage[]>([]);

  const bottomRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const tokenBufferRef = useRef("");
  const reasoningBufferRef = useRef("");
  const tokenRafRef = useRef<number | null>(null);
  const msgSeqRef = useRef(0);

  const effectiveModel =
    modelSelect === CUSTOM_MODEL_SENTINEL ? customModel.trim() || LLM_MODELS[0].id : modelSelect;

  const selectedFormula =
    modelSelect === CUSTOM_MODEL_SENTINEL
      ? CUSTOM_CHAT_FORMULA
      : (ALL_CHAT_MODELS.find((m) => m.id === modelSelect) ?? LLM_MODELS[0]);

  const openaiBaseUrl =
    typeof window !== "undefined" && window.location.origin.startsWith("http")
      ? `${window.location.origin.replace(/\/$/, "")}/v1`
      : "http://127.0.0.1:7860/v1";

  // Sync model dropdown when user clicks "Test LoRA in Chat" with a base model
  const activeLoraBase = activeLora?.baseModel;
  useEffect(() => {
    if (!activeLoraBase) return;
    const curated = ALL_CHAT_MODELS.find((m) => m.id === activeLoraBase);
    if (curated) {
      setModelSelect(curated.id);
    } else {
      setModelSelect(CUSTOM_MODEL_SENTINEL);
      setCustomModel(activeLoraBase);
    }
  }, [activeLoraBase]);

  useEffect(() => {
    if (messages.length > 0) {
      bottomRef.current?.scrollIntoView?.({ behavior: "smooth" });
    }
  }, [messages.length]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (tokenRafRef.current !== null) {
        window.cancelAnimationFrame(tokenRafRef.current);
      }
    };
  }, []);

  // Auto-grow composer textarea cleanly
  function syncTextareaHeight(el: HTMLTextAreaElement | null) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  async function sendCurrentMessage() {
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    const runModel = effectiveModel;
    const userMsg: ChatThreadMessage = {
      id: `u-${++msgSeqRef.current}`,
      role: "user",
      content: trimmed,
    };
    const assistantMsgId = `a-${++msgSeqRef.current}`;
    const historyForApi: ChatMessage[] = [
      ...messages.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: trimmed },
    ];

    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: assistantMsgId, role: "assistant", content: "", model: runModel },
    ]);
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    setLoading(true);
    onLoadingChange(true);
    setError(null);

    const controller = new AbortController();
    abortRef.current = controller;
    let streamedAny = false;
    tokenBufferRef.current = "";
    reasoningBufferRef.current = "";

    const flushTokens = () => {
      tokenRafRef.current = null;
      const chunk = tokenBufferRef.current;
      const reasoningChunk = reasoningBufferRef.current;
      if (!chunk && !reasoningChunk) return;
      tokenBufferRef.current = "";
      reasoningBufferRef.current = "";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? {
                ...m,
                content: m.content + chunk,
                reasoning: (m.reasoning ?? "") + reasoningChunk,
              }
            : m,
        ),
      );
    };

    const scheduleFlush = () => {
      if (tokenRafRef.current === null) {
        if (typeof window.requestAnimationFrame === "function") {
          tokenRafRef.current = window.requestAnimationFrame(flushTokens);
        } else {
          flushTokens();
        }
      }
    };

    try {
      const reasoningEffort: ChatReasoningEffort | undefined =
        reasoningSetting === "auto" ? undefined : (reasoningSetting as ChatReasoningEffort);
      const finalReply = await streamChatCompletion({
        model: runModel,
        messages: historyForApi,
        loraPath: activeLora?.loraPath,
        loraName: activeLora?.loraName,
        reasoningEffort,
        backend: backendSetting !== "auto" ? backendSetting : undefined,
        signal: controller.signal,
        onReasoningToken: (delta) => {
          streamedAny = true;
          reasoningBufferRef.current += delta;
          scheduleFlush();
        },
        onToken: (delta) => {
          streamedAny = true;
          tokenBufferRef.current += delta;
          scheduleFlush();
        },
      });

      if (tokenRafRef.current !== null) {
        window.cancelAnimationFrame(tokenRafRef.current);
        tokenRafRef.current = null;
      }
      flushTokens();

      if (!streamedAny) {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantMsgId ? { ...m, content: finalReply } : m)),
        );
      }
    } catch (err: unknown) {
      if (tokenRafRef.current !== null) {
        window.cancelAnimationFrame(tokenRafRef.current);
        tokenRafRef.current = null;
      }
      flushTokens();

      const isAbort =
        controller.signal.aborted || (err instanceof Error && err.name === "AbortError");
      if (!isAbort) {
        setError(err instanceof Error ? err.message : String(err));
      }
      if (!streamedAny) {
        setMessages((prev) => prev.filter((m) => m.id !== assistantMsgId));
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setLoading(false);
      onLoadingChange(false);
      void onRefresh();
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void sendCurrentMessage();
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  return (
    <section className="card chat-workspace-card">
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div className="card-header-text">
          <h2 className="card-title">Open LLM Chat</h2>
          <p className="card-sub">
            Live streaming chat over open-weight, reasoning, or abliterated LLMs.
          </p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
          <span className={`badge ${session ? "ok" : "accent"}`}>
            {sessionStatusLabel(session)}
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setMessages([])}
            disabled={messages.length === 0 || loading}
          >
            Clear Thread
          </button>
        </div>
      </div>

      <div className="chat-model-panel">
        <div className="chat-model-bar">
          <label htmlFor="chat-model-select" className="chat-model-label">
            Model
          </label>
          <ForgeSelect
            id="chat-model-select"
            compact
            searchable
            className="chat-model-select"
            popoverMinWidth={420}
            value={modelSelect}
            onChange={setModelSelect}
            options={CHAT_SELECT_OPTIONS}
            ariaLabel="Chat model"
            searchPlaceholder="Search LLMs by name, GPU, or Hugging Face repo…"
          />

          {modelSelect === CUSTOM_MODEL_SENTINEL && (
            <input
              id="chat-model-input"
              className="input input-compact"
              style={{ maxWidth: 320 }}
              value={customModel}
              onChange={(e) => setCustomModel(e.target.value)}
              placeholder="org/repo-name (e.g. mistralai/Mistral-7B-Instruct-v0.3)"
              aria-label="Custom Hugging Face model ID"
            />
          )}

          <div className="chat-controls-inline">
            <ForgeSelect
              id="chat-reasoning-select"
              compact
              className="chat-control-select"
              popoverMinWidth={260}
              value={reasoningSetting}
              onChange={setReasoningSetting}
              options={CHAT_REASONING_OPTIONS}
              ariaLabel="Reasoning effort"
            />
            <ForgeSelect
              id="chat-backend-select"
              compact
              className="chat-control-select"
              popoverMinWidth={280}
              value={backendSetting}
              onChange={(next) => setBackendSetting(next as ChatBackendEngine)}
              options={CHAT_BACKEND_OPTIONS}
              ariaLabel="Serving engine"
            />
          </div>
        </div>
        <ModelFormulaStrip
          model={selectedFormula}
          customRepoId={modelSelect === CUSTOM_MODEL_SENTINEL ? effectiveModel : undefined}
        />

        {activeLora && (
          <div className="lora-active-bar" data-testid="active-lora-bar">
            <div className="lora-active-info">
              <span className="badge accent">
                <FlameIcon size={11} />
                <span>LoRA Adapter</span>
              </span>
              <strong>{activeLora.loraName}</strong>
              <code className="mono-ellipsis" title={activeLora.loraPath}>
                {activeLora.loraPath}
              </code>
              {activeLora.baseModel && (
                <span className="card-sub">Base: {activeLora.baseModel}</span>
              )}
            </div>
            {onClearLora && (
              <button
                type="button"
                className="btn btn-xs"
                onClick={onClearLora}
                aria-label="Clear LoRA adapter"
              >
                <XIcon size={12} />
                <span>Clear Adapter</span>
              </button>
            )}
          </div>
        )}
      </div>

      <ErrorBanner error={error} />

      <ColdStartProgress recipeId="llm-serve" session={session} isRequestActive={loading} />

      <div className="chat-thread-full">
        {messages.length === 0 ? (
          <div className="empty-canvas">
            <MessageIcon size={28} />
            <strong>Start a streaming conversation on Colab GPU</strong>
            <span className="card-sub">
              Pick any standard, abliterated, or custom Hugging Face model — tokens stream live from{" "}
              <code>{openaiBaseUrl}</code>.
            </span>
          </div>
        ) : (
          messages.map((m, idx) => {
            const isLast = idx === messages.length - 1;
            const assistantLabel = (m.model ?? effectiveModel).split("/").pop();
            const copyId = `chat-msg-${m.id}`;
            return (
              <div key={m.id} className={`chat-bubble-wrap ${m.role}`}>
                <div className={`chat-msg ${m.role}`}>
                  <div className="chat-msg-head">
                    <span className="chat-msg-role">
                      {m.role === "user" ? "You" : assistantLabel}
                    </span>
                    {m.role === "assistant" && m.content && (
                      <button
                        type="button"
                        className="chat-copy-btn"
                        aria-label="Copy assistant response"
                        onClick={() => onCopy(copyId, m.content)}
                      >
                        {copiedKey === copyId ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
                        <span>{copiedKey === copyId ? "Copied" : "Copy"}</span>
                      </button>
                    )}
                  </div>
                  <div className="chat-msg-content">
                    {m.role === "assistant" && m.reasoning && (
                      <details className="chat-reasoning-details">
                        <summary>Thought process</summary>
                        <div className="chat-reasoning-body">
                          <MarkdownText text={m.reasoning} />
                        </div>
                      </details>
                    )}
                    {m.content ? (
                      m.role === "assistant" ? (
                        <MarkdownText text={m.content} />
                      ) : (
                        m.content
                      )
                    ) : loading && isLast ? (
                      <span className="chat-streaming-label">Streaming…</span>
                    ) : (
                      ""
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <textarea
          ref={textareaRef}
          rows={1}
          className="input chat-composer-textarea"
          value={input}
          onChange={(e) => {
            setInput(e.target.value);
            syncTextareaHeight(e.target);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void sendCurrentMessage();
            }
          }}
          placeholder="Ask the GPU-hosted model anything… (Enter to send, Shift+Enter for newline)"
          aria-label="Chat message"
        />
        {loading ? (
          <button type="button" className="btn btn-danger" onClick={handleStop}>
            <StopIcon size={12} />
            <span>Stop</span>
          </button>
        ) : (
          <button type="submit" className="btn btn-primary" disabled={!input.trim()}>
            Send
          </button>
        )}
      </form>
    </section>
  );
});
