export type Source = {
  source: string;
  page: number | null;
  document_id?: string | null;
};

export type UploadedDocument = {
  document_id: string;
  filename: string;
  chunks: number;
};

export type ChatStreamEvent =
  | { type: "token"; text: string }
  | { type: "reasoning"; stage: "agent" | "answer"; text: string }
  | { type: "sources"; sources: Source[] }
  | { type: "tool_start" | "tool_end"; tool: string }
  | { type: "done" }
  | { type: "error"; message: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function parseSseBlock(block: string): ChatStreamEvent | null {
  const data = block
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trimStart())
    .join("\n");

  if (!data) return null;

  const payload: unknown = JSON.parse(data);
  if (!isRecord(payload) || typeof payload.type !== "string") {
    throw new Error("The chat service returned an invalid event.");
  }

  switch (payload.type) {
    case "token":
      if (typeof payload.text !== "string") break;
      return { type: "token", text: payload.text };
    case "reasoning":
      if ((payload.stage !== "agent" && payload.stage !== "answer") ||
          typeof payload.text !== "string") break;
      return { type: "reasoning", stage: payload.stage, text: payload.text };
    case "sources":
      if (!Array.isArray(payload.sources)) break;
      return {
        type: "sources",
        sources: payload.sources.map((source): Source => {
          if (
            !isRecord(source) ||
            typeof source.source !== "string" ||
            (source.page !== null && typeof source.page !== "number") ||
            (source.document_id !== undefined &&
              source.document_id !== null && typeof source.document_id !== "string")
          ) {
            throw new Error("The chat service returned invalid source details.");
          }
          return {
            source: source.source,
            page: source.page,
            ...(source.document_id !== undefined ? { document_id: source.document_id } : {}),
          };
        }),
      };
    case "tool_start":
    case "tool_end":
      if (typeof payload.tool !== "string") break;
      return { type: payload.type, tool: payload.tool };
    case "done":
      return { type: "done" };
    case "error":
      if (typeof payload.message !== "string") break;
      return { type: "error", message: payload.message };
  }

  throw new Error(`The chat service returned an unsupported "${payload.type}" event.`);
}

async function request(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch (error) {
    throw new Error("Cannot reach the RAG API. Check that the backend is running.", {
      cause: error,
    });
  }
}

async function responseError(response: Response): Promise<Error> {
  const text = await response.text();
  let detail = text;

  try {
    const body: unknown = JSON.parse(text);
    if (isRecord(body) && typeof body.detail === "string") {
      detail = body.detail;
    }
  } catch {
    // Keep the response text when the server does not return JSON.
  }

  return new Error(detail || `Request failed with status ${response.status}.`);
}

export async function checkApiHealth(): Promise<void> {
  const response = await request("/api/health");
  if (!response.ok) throw await responseError(response);
}

export async function uploadDocument(
  file: File,
  idempotencyKey: string = crypto.randomUUID(),
): Promise<UploadedDocument> {
  const form = new FormData();
  form.append("file", file);

  const init: RequestInit = {
    method: "POST",
    headers: { "Idempotency-Key": idempotencyKey },
    body: form,
  };
  let response: Response;
  try {
    response = await request("/api/documents", init);
  } catch {
    response = await request("/api/documents", init);
  }
  if (!response.ok) throw await responseError(response);

  const uploaded: unknown = await response.json();
  if (
    !isRecord(uploaded) ||
    typeof uploaded.document_id !== "string" ||
    typeof uploaded.filename !== "string" ||
    typeof uploaded.chunks !== "number" ||
    !Number.isInteger(uploaded.chunks) ||
    uploaded.chunks < 0
  ) {
    throw new Error("The upload service returned invalid document details.");
  }

  return {
    document_id: uploaded.document_id,
    filename: uploaded.filename,
    chunks: uploaded.chunks,
  };
}

export async function streamChat(
  question: string,
  threadId: string,
  onEvent: (event: ChatStreamEvent) => void,
): Promise<void> {
  const response = await request("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, thread_id: threadId }),
  });
  if (!response.ok) throw await responseError(response);
  if (!response.body) throw new Error("The chat response did not include a stream.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = false;

  const dispatch = (block: string) => {
    const event = parseSseBlock(block);
    if (!event) return;
    if (event.type === "error") throw new Error(event.message);
    if (event.type === "done") completed = true;
    onEvent(event);
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      for (const block of blocks) dispatch(block);
    }

    buffer += decoder.decode();
    if (buffer.trim()) dispatch(buffer);
    if (!completed) throw new Error("The chat stream ended before the answer completed.");
  } catch (error) {
    try {
      await reader.cancel();
    } catch (cancelError) {
      throw new AggregateError([error, cancelError], "Chat stream failed and could not be cancelled.");
    }
    throw error;
  } finally {
    reader.releaseLock();
  }
}
