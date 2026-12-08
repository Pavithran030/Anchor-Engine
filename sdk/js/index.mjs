/**
 * Zero-dependency JavaScript client for Anchor RAG Engine.
 */
export class AnchorClient {
  /**
   * @param {{ baseUrl?: string, apiKey?: string, adminKey?: string, fetchImpl?: typeof fetch }} [options]
   */
  constructor(options = {}) {
    this.baseUrl = (options.baseUrl || "http://127.0.0.1:8000").replace(/\/+$/, "");
    this.apiKey = options.apiKey || "";
    this.adminKey = options.adminKey || "";
    this.fetchImpl = options.fetchImpl || globalThis.fetch;
  }

  _headers(admin = false) {
    const h = { "Content-Type": "application/json" };
    if (this.apiKey) h["X-API-Key"] = this.apiKey;
    if (admin && this.adminKey) h["X-Admin-Key"] = this.adminKey;
    return h;
  }

  async _request(method, path, body = undefined, admin = false) {
    const resp = await this.fetchImpl(`${this.baseUrl}${path}`, {
      method,
      headers: this._headers(admin),
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    if (!resp.ok) {
      const detail = await resp.text();
      throw new Error(`Anchor HTTP ${resp.status}: ${detail}`);
    }
    return resp.json();
  }

  ingestDocument(payload) {
    return this._request("POST", "/v1/documents", payload);
  }

  search(payload) {
    return this._request("POST", "/v1/search", payload);
  }

  answer(payload) {
    return this._request("POST", "/v1/answer", payload);
  }

  listCollections() {
    return this._request("GET", "/v1/collections");
  }

  rollback(collectionId, targetGenerationId = null) {
    return this._request(
      "POST",
      `/v1/collections/${encodeURIComponent(collectionId)}/rollback`,
      { target_generation_id: targetGenerationId }
    );
  }

  async *streamAnswer(payload) {
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/answer/stream`, {
      method: "POST",
      headers: this._headers(false),
      body: JSON.stringify(payload),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`Anchor SSE HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const raw = line.slice(5).trim();
          if (raw) yield { event: currentEvent, data: JSON.parse(raw) };
        }
      }
    }
  }
}
