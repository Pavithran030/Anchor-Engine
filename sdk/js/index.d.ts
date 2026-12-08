export interface AnchorClientOptions {
  baseUrl?: string;
  apiKey?: string;
  adminKey?: string;
  fetchImpl?: typeof fetch;
}

export class AnchorClient {
  constructor(options?: AnchorClientOptions);
  ingestDocument(payload: Record<string, unknown>): Promise<Record<string, unknown>>;
  search(payload: { query: string; collection_id?: string; top_k?: number; metadata_filter?: Record<string, unknown> }): Promise<Record<string, unknown>>;
  answer(payload: { query: string; collection_id?: string; metadata_filter?: Record<string, unknown> }): Promise<Record<string, unknown>>;
  listCollections(): Promise<{ collections: Array<Record<string, unknown>> }>;
  rollback(collectionId: string, targetGenerationId?: string | null): Promise<Record<string, unknown>>;
  streamAnswer(payload: { query: string; collection_id?: string }): AsyncGenerator<{ event: string; data: Record<string, unknown> }>;
}
