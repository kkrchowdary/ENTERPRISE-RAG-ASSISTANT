import { afterEach, describe, expect, it, vi } from "vitest";
import { parseSseBlock, streamChat, uploadDocument } from "./api";

afterEach(() => vi.unstubAllGlobals());

describe("parseSseBlock", () => {
  it("reads token events emitted by the backend", () => {
    expect(parseSseBlock('event: token\ndata: {"type":"token","text":"Hello"}')).toEqual({
      type: "token",
      text: "Hello",
    });

  });

  it("reads and validates separate reasoning events", () => {
    expect(parseSseBlock(
      'event: reasoning\ndata: {"type":"reasoning","stage":"agent","text":"Thinking"}',
    )).toEqual({ type: "reasoning", stage: "agent", text: "Thinking" });
    expect(() => parseSseBlock(
      'data: {"type":"reasoning","stage":"unknown","text":"Thinking"}',
    )).toThrow();
  });

  it("preserves zero-based source page numbers", () => {
    expect(
      parseSseBlock('data: {"type":"sources","sources":[{"source":"guide.pdf","page":0}]}'),
    ).toEqual({
      type: "sources",
      sources: [{ source: "guide.pdf", page: 0 }],
    });
  });

  it("rejects malformed source payloads", () => {
    expect(() =>
      parseSseBlock('data: {"type":"sources","sources":[{"source":3,"page":0}]}'),
    ).toThrow("invalid source details");
  });

  it("preserves document IDs for same-name sources", () => {
    expect(parseSseBlock(
      'data: {"type":"sources","sources":[{"source":"same.pdf","page":0,"document_id":"first"}]}',
    )).toEqual({
      type: "sources", sources: [{ source: "same.pdf", page: 0, document_id: "first" }],
    });
  });
});

it("retries a network failure with the same idempotency key", async () => {
  const fetchMock = vi.fn()
    .mockRejectedValueOnce(new TypeError("network"))
    .mockResolvedValueOnce(new Response(JSON.stringify({
      document_id: "id", filename: "file.txt", chunks: 1,
    }), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  await uploadDocument(new File(["content"], "file.txt"), "existing-retry-key");
  expect(fetchMock).toHaveBeenCalledTimes(2);
  const first = fetchMock.mock.calls[0][1] as RequestInit;
  const second = fetchMock.mock.calls[1][1] as RequestInit;
  expect(first.headers).toEqual(second.headers);
  expect((first.headers as Record<string, string>)["Idempotency-Key"]).toBe("existing-retry-key");
});

it("surfaces an upload conflict without retrying", async () => {
  const fetchMock = vi.fn().mockResolvedValue(new Response(
    JSON.stringify({ detail: "key already used" }), { status: 409 },
  ));
  vi.stubGlobal("fetch", fetchMock);
  await expect(uploadDocument(new File(["content"], "file.txt"))).rejects.toThrow("key already used");
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("rejects a chat stream that ends without a done event", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(
    'data: {"type":"token","text":"Partial"}\n\n',
  )));
  await expect(streamChat("Question", crypto.randomUUID(), () => {}))
    .rejects.toThrow("ended before the answer completed");
});

it("accepts a chat stream with a done event", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(
    'data: {"type":"token","text":"Answer"}\n\ndata: {"type":"done"}\n\n',
  )));
  const events: string[] = [];
  await streamChat("Question", crypto.randomUUID(), (event) => events.push(event.type));
  expect(events).toEqual(["token", "done"]);
});
