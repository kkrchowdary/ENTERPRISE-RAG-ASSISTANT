import { useEffect, useRef, useState } from "react";
import type {
  ChangeEvent,
  DragEvent,
  FormEvent,
  KeyboardEvent,
} from "react";
import {
  checkApiHealth,
  streamChat,
  uploadDocument,
} from "../api";
import type { ChatStreamEvent, Source, UploadedDocument } from "../api";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: Source[];
  activity: string[];
  reasoning?: { agent: string; answer: string };
  error?: string;
};

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_EXTENSIONS = new Set([
  "pdf",
  "txt",
  "md",
  "csv",
  "pptx",
  "xlsx",
  "xls",
  "docx",
]);
const SUGGESTIONS = [
  "What are the main ideas in my documents?",
  "Compare the recommendations across my files.",
  "Find the key dates and decisions.",
];

function getToolLabel(tool: string): string {
  if (tool === "search_documents") return "Searching your documents";
  if (tool === "get_weather") return "Checking the weather";
  if (tool === "current_time") return "Checking the current time";
  return "Gathering information";
}

function getToolCompleteLabel(tool: string): string {
  if (tool === "search_documents") return "Document search complete";
  if (tool === "get_weather") return "Weather check complete";
  if (tool === "current_time") return "Time check complete";
  return "Information gathered";
}

function displaySource(source: string): string {
  return source.split(/[\\/]/).at(-1) || source;
}

function validateFile(file: File): string | null {
  const extension = file.name.split(".").at(-1)?.toLowerCase();
  if (!extension || !ALLOWED_EXTENSIONS.has(extension)) {
    return "Choose a PDF, TXT, Markdown, CSV, PowerPoint, Excel, or Word file.";
  }
  if (file.size === 0) return "This file is empty.";
  if (file.size > MAX_FILE_BYTES) return "Files must be 10 MiB or smaller.";
  return null;
}

export default function Workspace() {
  const [documents, setDocuments] = useState<UploadedDocument[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [threadId] = useState(() => crypto.randomUUID());
  const [draft, setDraft] = useState("");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [activeTool, setActiveTool] = useState("");
  const [uploadNotice, setUploadNotice] = useState("");
  const [uploadError, setUploadError] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const failedUpload = useRef<{ file: File; key: string } | null>(null);

  useEffect(() => {
    let active = true;
    checkApiHealth()
      .then(() => {
        if (active) setApiOnline(true);
      })
      .catch(() => {
        if (active) setApiOnline(false);
      });
    return () => {
      active = false;
    };
  }, []);

  async function addDocument(file: File, key: string = crypto.randomUUID()) {
    setUploadNotice("");
    setUploadError("");
    failedUpload.current = null;

    const validationError = validateFile(file);
    if (validationError) {
      setUploadError(validationError);
      return;
    }

    setIsUploading(true);
    try {
      const uploaded = await uploadDocument(file, key);
      setDocuments((current) => [uploaded, ...current]);
      setUploadNotice(`${uploaded.filename} is ready · ${uploaded.chunks} chunks indexed`);
    } catch (error) {
      failedUpload.current = { file, key };
      setUploadError(
        error instanceof Error ? error.message : "The file could not be uploaded.",
      );
    } finally {
      setIsUploading(false);
    }
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (file) void addDocument(file);
  }

  function onDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) void addDocument(file);
  }

  function updateAssistant(id: string, update: (message: Message) => Message) {
    setMessages((current) =>
      current.map((message) =>
        message.id === id ? update(message) : message,
      ),
    );
  }

  function recordActivity(id: string, label: string) {
    updateAssistant(id, (message) => ({
      ...message,
      activity: [...(message.activity ?? []), label],
    }));
  }

  async function submitQuestion(question = draft) {
    const text = question.trim();
    if (!text || isStreaming) return;

    const assistantId = crypto.randomUUID();
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: text,
        sources: [],
        activity: [],
      },
      {
        id: assistantId,
        role: "assistant",
        content: "",
        sources: [],
        activity: [],
      },
    ]);
    setDraft("");
    setActiveTool("Preparing your answer");
    setIsStreaming(true);

    try {
      await streamChat(text, threadId, (event: ChatStreamEvent) => {
        if (event.type === "token") {
          updateAssistant(assistantId, (message) => ({
            ...message,
            content: message.content + event.text,
          }));
        } else if (event.type === "reasoning") {
          updateAssistant(assistantId, (message) => {
            const reasoning = message.reasoning ?? { agent: "", answer: "" };
            return {
              ...message,
              reasoning: { ...reasoning, [event.stage]: reasoning[event.stage] + event.text },
            };
          });
        } else if (event.type === "sources") {
          updateAssistant(assistantId, (message) => ({
            ...message,
            sources: event.sources,
          }));
          recordActivity(
            assistantId,
            event.sources.length > 0
              ? `${event.sources.length} document ${
                  event.sources.length === 1 ? "source" : "sources"
                } cited`
              : "No document sources returned",
          );
        } else if (event.type === "tool_start") {
          setActiveTool(getToolLabel(event.tool));
          recordActivity(assistantId, getToolLabel(event.tool));
        } else if (event.type === "tool_end") {
          setActiveTool("Writing your answer");
          recordActivity(assistantId, getToolCompleteLabel(event.tool));
        } else if (event.type === "done") {
          setActiveTool("");
          recordActivity(assistantId, "Answer complete");
        }
      });
      setApiOnline(true);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "The chat request failed.";
      updateAssistant(assistantId, (current) => ({
        ...current,
        error: message,
      }));
      checkApiHealth()
        .then(() => setApiOnline(true))
        .catch(() => setApiOnline(false));
    } finally {
      setActiveTool("");
      setIsStreaming(false);
      composer.current?.focus();
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion();
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  }

  const connectionLabel =
    apiOnline === null ? "Checking connection" : apiOnline ? "API connected" : "API unavailable";

  return (
    <div className="workspace">
      <aside
        className={`source-shelf${isDragging ? " source-shelf--dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={(event) => {
          const nextTarget = event.relatedTarget;
          if (!(nextTarget instanceof Node) || !event.currentTarget.contains(nextTarget)) {
            setIsDragging(false);
          }
        }}
        onDrop={onDrop}
        aria-label="Document sources"
      >
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" fill="none">
              <path d="M7 8.5h11.5a6.5 6.5 0 0 1 0 13H7v-13Z" />
              <path d="M12 13h8m-8 4h5" />
              <circle cx="23.5" cy="21.5" r="2.5" />
            </svg>
          </div>
          <span>RAG Assistant</span>
        </div>

        <div className="shelf-heading">
          <div>
            <h1>Your sources</h1>
            <p>Upload files to search across them.</p>
          </div>
          {documents.length > 0 && (
            <span className="source-count" aria-label={`${documents.length} files in this session`}>
              {documents.length}
            </span>
          )}
        </div>

        <input
          ref={fileInput}
          className="visually-hidden"
          type="file"
          accept=".pdf,.txt,.md,.csv,.pptx,.xlsx,.xls,.docx"
          onChange={onFileChange}
          aria-label="Choose a document to upload"
        />
        <button
          className="upload-button"
          type="button"
          onClick={() => fileInput.current?.click()}
          disabled={isUploading}
        >
          {isUploading ? (
            <span className="button-spinner" aria-hidden="true" />
          ) : (
            <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path d="M10 13V3m0 0L6.5 6.5M10 3l3.5 3.5M4 12.5v3h12v-3" />
            </svg>
          )}
          {isUploading ? "Indexing file…" : "Add a document"}
        </button>
        <p className="file-hint">PDF, TXT, Markdown, CSV, PPTX, XLSX, XLS, DOCX · 10 MiB max</p>

        {(uploadNotice || uploadError) && (
          <p
            className={`upload-feedback${uploadError ? " upload-feedback--error" : ""}`}
            role={uploadError ? "alert" : "status"}
          >
            {uploadError || uploadNotice}
          </p>
        )}
        {uploadError && failedUpload.current && (
          <button
            className="upload-button"
            type="button"
            disabled={isUploading}
            onClick={() => {
              const retry = failedUpload.current;
              if (retry) void addDocument(retry.file, retry.key);
            }}
          >
            Retry upload
          </button>
        )}

        <div className="shelf-divider" />
        <div className="shelf-list-heading">
          <h2>In this session</h2>
          <span>{documents.length === 0 ? "No files yet" : "Recently added"}</span>
        </div>

        {documents.length > 0 ? (
          <ul className="document-list">
            {documents.map((document) => {
              const extension = document.filename.split(".").at(-1)?.toUpperCase() ?? "FILE";
              return (
                <li className="document-item" key={document.document_id}>
                  <span className="file-type" aria-hidden="true">
                    {extension.slice(0, 4)}
                  </span>
                  <span className="document-copy">
                    <span className="document-name" title={document.filename}>
                      {document.filename}
                    </span>
                    <span className="document-detail">
                      {document.chunks} {document.chunks === 1 ? "section" : "sections"}
                    </span>
                  </span>
                  <span className="indexed-dot" title="Indexed" />
                </li>
              );
            })}
          </ul>
        ) : (
          <div className="empty-shelf">
            <div className="empty-file-icon" aria-hidden="true">
              <svg viewBox="0 0 32 32" fill="none">
                <path d="M9 4.5h9l6 6V27H9V4.5Z" />
                <path d="M18 4.5v6h6M13 16h7m-7 4h7" />
              </svg>
            </div>
            <p>Your files will appear here after indexing.</p>
          </div>
        )}

        <p className="session-note">
          This list lasts for this browser session. The API does not provide a saved file library.
        </p>
      </aside>

      <main className="conversation">
        <header className="topbar">
          <div className="mobile-brand">
            <span className="brand-mark brand-mark--small" aria-hidden="true">
              <svg viewBox="0 0 32 32" fill="none">
                <path d="M7 8.5h11.5a6.5 6.5 0 0 1 0 13H7v-13Z" />
                <path d="M12 13h8m-8 4h5" />
                <circle cx="23.5" cy="21.5" r="2.5" />
              </svg>
            </span>
            <span>RAG Assistant</span>
          </div>
          <p className="workspace-title">Research desk</p>
          <div className={`connection-status${apiOnline === false ? " is-offline" : ""}`}>
            <span className="connection-dot" />
            <span>{connectionLabel}</span>
          </div>
        </header>

        <section className="conversation-body" aria-label="Conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-emblem" aria-hidden="true">
                <span />
                <span />
                <span />
              </div>
              <h2>What would you like to find?</h2>
              <p>
                Ask a question across your documents. Answers include source details so you can
                check the original.
              </p>
              <div className="suggestion-list" aria-label="Example questions">
                {SUGGESTIONS.map((suggestion) => (
                  <button
                    className="suggestion"
                    key={suggestion}
                    type="button"
                    onClick={() => void submitQuestion(suggestion)}
                    disabled={isStreaming}
                  >
                    <span>{suggestion}</span>
                    <span className="suggestion-plus" aria-hidden="true">
                      +
                    </span>
                  </button>
                ))}
              </div>
              {documents.length === 0 && (
                <p className="welcome-note">Add a document above to get started.</p>
              )}
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => (
                <article
                  className={`message message--${message.role}`}
                  key={message.id}
                >
                  {message.role === "assistant" && (
                    <div className="assistant-mark" aria-hidden="true">
                      <svg viewBox="0 0 32 32" fill="none">
                        <path d="M7 8.5h11.5a6.5 6.5 0 0 1 0 13H7v-13Z" />
                        <path d="M12 13h8m-8 4h5" />
                        <circle cx="23.5" cy="21.5" r="2.5" />
                      </svg>
                    </div>
                  )}
                  <div className="message-content">
                    {message.role === "user" ? (
                      <p className="user-bubble">{message.content}</p>
                    ) : (
                      <>
                        {(message.reasoning?.agent || message.reasoning?.answer) && (
                          <details className="activity-trail" open>
                            <summary>Model reasoning</summary>
                            {message.reasoning.agent && (
                              <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
                                Agent: {message.reasoning.agent}
                              </p>
                            )}
                            {message.reasoning.answer && (
                              <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
                                Answer: {message.reasoning.answer}
                              </p>
                            )}
                          </details>
                        )}
                        <div className="answer-text">
                          {message.content || (isStreaming && !message.error ? (
                            <span className="thinking-indicator">
                              <span />
                              <span />
                              <span />
                            </span>
                          ) : null)}
                        </div>
                        {(message.activity ?? []).length > 0 && (
                          <div className="activity-trail" aria-label="Tool activity">
                          <p>Tool activity</p>
                          <ol>
                            {(message.activity ?? []).map((activity, index) => (
                              <li key={`${activity}-${index}`}>{activity}</li>
                            ))}
                          </ol>
                          </div>
                        )}
                        {message.error && (
                          <p className="message-error" role="alert">
                            {message.content
                              ? `The response stopped: ${message.error}`
                              : message.error}
                          </p>
                        )}
                        {message.sources.length > 0 && (
                          <div className="source-citations">
                            <p>Sources</p>
                            <ul>
                              {message.sources.map((source, index) => (
                                <li key={`${source.source}-${source.page}-${index}`}>
                                  <span className="citation-file">
                                    {displaySource(source.source)}
                                  </span>
                                  {source.document_id && (
                                    <span className="citation-id">ID {source.document_id}</span>
                                  )}
                                  {source.page !== null && (
                                    <span className="citation-page">Page {source.page}</span>
                                  )}
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>

        <div className="composer-wrap">
          {activeTool && (
            <p className="stream-status" role="status" aria-live="polite">
              <span className="status-pulse" aria-hidden="true" />
              {activeTool}
            </p>
          )}
          <form className="composer" onSubmit={onSubmit}>
            <label className="visually-hidden" htmlFor="question">
              Ask a question
            </label>
            <textarea
              ref={composer}
              id="question"
              value={draft}
              onChange={(event) => setDraft(event.currentTarget.value)}
              onKeyDown={onComposerKeyDown}
              placeholder="Ask a question about your sources…"
              rows={1}
              maxLength={4000}
              disabled={isStreaming}
            />
            <button
              className="send-button"
              type="submit"
              disabled={!draft.trim() || isStreaming}
              aria-label={isStreaming ? "Answer in progress" : "Send question"}
            >
              {isStreaming ? (
                <span className="button-spinner button-spinner--light" aria-hidden="true" />
              ) : (
                <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <path d="M3 10h13m-5-5 5 5-5 5" />
                </svg>
              )}
            </button>
          </form>
          <p className="composer-hint">Enter to send · Shift + Enter for a new line</p>
        </div>
      </main>
    </div>
  );
}
