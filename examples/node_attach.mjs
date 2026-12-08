import { AnchorClient } from "../sdk/js/index.mjs";

const client = new AnchorClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.ANCHOR_API_KEY || "",
});

async function main() {
  await client.ingestDocument({
    collection_id: "default",
    display_name: "Quickstart.md",
    source_uri: "node://quickstart.md",
    content: "Anchor attaches to Node apps over REST, SSE, or OpenAI-compatible endpoints.",
    acl: { visibility: "public" },
  });

  for await (const event of client.streamAnswer({
    query: "How does Anchor attach to Node apps?",
    collection_id: "default",
  })) {
    if (event.event === "token") process.stdout.write(event.data.text);
    if (event.event === "done") {
      console.log("\nTrace:", event.data.trace_id, "Lane:", event.data.lane);
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
