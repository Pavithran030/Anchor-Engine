import test from "node:test";
import assert from "node:assert/strict";
import { AnchorClient } from "./index.mjs";

test("AnchorClient attaches auth header and parses JSON responses", async () => {
  const calls = [];
  const mockFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(
      JSON.stringify({ trace_id: "tr_1", lane: "simple", index_generation: "gen_1", answer: "ok", citations: [] }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };
  const client = new AnchorClient({ baseUrl: "http://127.0.0.1:8000/", apiKey: "k-123", fetchImpl: mockFetch });
  const res = await client.answer({ query: "hello?", collection_id: "kb" });
  assert.equal(res.trace_id, "tr_1");
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/answer");
  assert.equal(calls[0].init.headers["X-API-Key"], "k-123");
});

test("AnchorClient parses SSE step, token, and done events", async () => {
  const sseText =
    'event: step\ndata: {"node":"route"}\n\n' +
    'event: token\ndata: {"text":"Hello "}\n\n' +
    'event: done\ndata: {"trace_id":"tr_2","answer":"Hello"}\n\n';
  const stream = new ReadableStream({
    start(ctrl) {
      ctrl.enqueue(new TextEncoder().encode(sseText));
      ctrl.close();
    },
  });
  const mockFetch = async () => new Response(stream, { status: 200 });
  const client = new AnchorClient({ fetchImpl: mockFetch });
  const events = [];
  for await (const ev of client.streamAnswer({ query: "hi" })) {
    events.push(ev);
  }
  assert.deepEqual(
    events.map((e) => e.event),
    ["step", "token", "done"]
  );
  assert.equal(events[2].data.trace_id, "tr_2");
});
