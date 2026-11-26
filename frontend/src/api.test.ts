import { describe, expect, it } from "vitest";
import { parseSseBlock } from "./api";

describe("parseSseBlock", () => {
  it("reads token events emitted by the backend", () => {
    expect(parseSseBlock('event: token\ndata: {"type":"token","text":"Hello"}')).toEqual({
      type: "token",
      text: "Hello",
    });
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
});
