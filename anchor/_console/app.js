const $ = (id) => document.getElementById(id);

function callerHeaders(useAdminKey = false) {
  const headers = { "Content-Type": "application/json" };
  const apiKey = $("apiKeyInput").value.trim();
  const adminKey = $("adminKeyInput").value.trim();
  const tenant = $("tenantInput").value.trim();
  const user = $("userInput").value.trim();
  const roles = $("rolesInput").value.trim();
  if (apiKey) headers["X-API-Key"] = apiKey;
  if (useAdminKey && adminKey) headers["X-Admin-Key"] = adminKey;
  if (tenant) headers["X-Tenant-Id"] = tenant;
  if (user) headers["X-User-Id"] = user;
  if (roles) headers["X-Roles"] = roles;
  return headers;
}

function clearEl(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
}

function makeTextNode(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.textContent = text;
  return el;
}

let refreshId = 0;
let detailsId = 0;
let identityId = 0;

function onCredentialChange() {
  ++identityId;
  for (const key of ["answerOutput", "citationsOutput", "stepsTimeline", "whyInspector",
                     "auditOutput", "evalOutput", "ingestStatus"]) clearEl($(key));
  for (const key of ["metaLane", "metaGen", "metaProvider", "metaLatency"]) {
    $(key).textContent = "—";
  }
  $("traceIdLabel").textContent = "trace: —";
  return refreshStatusAndCollections();
}

async function refreshStatusAndCollections() {
  const id = ++refreshId;
  ++detailsId;
  const current = $("collectionSelect").value || "default";
  const headers = callerHeaders();
  const adminHeaders = callerHeaders(true);
  for (const key of ["collectionSelect", "documentsTable", "collectionsMeta"]) clearEl($(key));
  $("cacheStatsBadge").textContent = "Cache: unavailable";
  try {
    const hz = await fetch("/readyz");
    const badge = $("healthBadge");
    if (hz.ok) {
      badge.textContent = "Ready";
      badge.className = "badge badge-ok";
    } else {
      badge.textContent = "Warming";
      badge.className = "badge badge-warn";
    }
  } catch {
    $("healthBadge").textContent = "Offline";
  }

  try {
    const m = await fetch("/v1/metrics", { headers: adminHeaders });
    if (m.ok && id === refreshId) {
      const data = await m.json();
      if (id !== refreshId) return;
      $("cacheStatsBadge").textContent = `Cache: ${data.cache?.entries ?? 0} (${Math.round((data.cache?.hit_rate ?? 0) * 100)}%)`;
    }
  } catch {}

  try {
    if (id !== refreshId) return;
    const c = await fetch("/v1/collections", { headers });
    if (c.ok) {
      const data = await c.json();
      const sel = $("collectionSelect");
      if (id !== refreshId) return;
      clearEl(sel);
      const cols = data.collections || [];
      if (cols.length === 0) {
        const opt = document.createElement("option");
        opt.value = "default";
        opt.textContent = "default";
        sel.appendChild(opt);
      } else {
        for (const col of cols) {
          const opt = document.createElement("option");
          opt.value = col.collection_id;
          opt.textContent = `${col.collection_id} (${col.chunk_count} chunks)`;
          sel.appendChild(opt);
        }
      }
      if ([...sel.options].some((o) => o.value === current)) sel.value = current;
      await loadCollectionDetails();
    } else if (id === refreshId) {
      $("collectionsMeta").textContent = `Unable to load collections (HTTP ${c.status}).`;
    }
  } catch {
    if (id === refreshId) $("collectionsMeta").textContent = "Unable to load collections.";
  }
}

async function loadCollectionDetails() {
  const id = ++detailsId;
  const colId = $("collectionSelect").value || "default";
  const metaBox = $("collectionsMeta");
  const docsWrap = $("documentsTable");
  clearEl(metaBox);
  clearEl(docsWrap);
  try {
    const [colRes, docsRes] = await Promise.all([
      fetch(`/v1/collections/${encodeURIComponent(colId)}`, { headers: callerHeaders() }),
      fetch(`/v1/documents?collection_id=${encodeURIComponent(colId)}`, { headers: callerHeaders() }),
    ]);
    if (id !== detailsId) return;
    if (colRes.ok) {
      const colData = await colRes.json();
      if (id !== detailsId) return;
      metaBox.textContent = JSON.stringify(colData.collection, null, 2);
    } else {
      metaBox.textContent = `Unable to load collection (HTTP ${colRes.status}).`;
    }
    clearEl(docsWrap);
    if (docsRes.ok) {
      const docs = (await docsRes.json()).documents || [];
      if (id !== detailsId) return;
      if (!docs.length) {
        docsWrap.appendChild(makeTextNode("div", "empty-hint", "No documents in this collection."));
        return;
      }
      const tbl = document.createElement("table");
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      for (const h of ["Document", "Visibility", "Chunks", "Roles"]) {
        hr.appendChild(makeTextNode("th", "", h));
      }
      thead.appendChild(hr);
      tbl.appendChild(thead);
      const tbody = document.createElement("tbody");
      for (const doc of docs) {
        const tr = document.createElement("tr");
        tr.appendChild(makeTextNode("td", "", doc.display_name));
        tr.appendChild(makeTextNode("td", "", doc.acl?.visibility || "restricted"));
        tr.appendChild(makeTextNode("td", "", String(doc.chunk_count)));
        tr.appendChild(makeTextNode("td", "", (doc.acl?.allowed_roles || []).join(", ") || "—"));
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody);
      docsWrap.appendChild(tbl);
    }
  } catch (err) {
    if (id === detailsId) metaBox.textContent = String(err);
  }
}

function renderCitations(citations) {
  const box = $("citationsOutput");
  clearEl(box);
  for (const cit of citations || []) {
    const card = document.createElement("div");
    card.className = "cit-card";
    const title = makeTextNode(
      "div",
      "",
      `[${cit.ref_id}] ${cit.display_name}${cit.section_path ? " — " + cit.section_path : ""} (score: ${cit.calibrated_score?.toFixed(3) ?? "n/a"})`
    );
    title.style.fontWeight = "600";
    const excerpt = makeTextNode("div", "empty-hint", cit.excerpt || "");
    card.appendChild(title);
    card.appendChild(excerpt);
    box.appendChild(card);
  }
}

function appendStep(step) {
  const timeline = $("stepsTimeline");
  if (timeline.querySelector(".empty-hint")) clearEl(timeline);
  const row = document.createElement("div");
  row.className = "step-row";
  row.appendChild(makeTextNode("span", "", `${step.node} (${step.status})`));
  row.appendChild(makeTextNode("span", "mono-dim", `${Number(step.duration_ms || 0).toFixed(2)} ms`));
  timeline.appendChild(row);
}

async function runStreamQuery(ev) {
  ev.preventDefault();
  const query = $("queryInput").value.trim();
  if (!query) return;
  const identity = identityId;
  const collection_id = $("collectionSelect").value || "default";

  const ansBox = $("answerOutput");
  ansBox.textContent = "";
  clearEl($("citationsOutput"));
  clearEl($("stepsTimeline"));

  const resp = await fetch("/v1/answer/stream", {
    method: "POST",
    headers: callerHeaders(),
    body: JSON.stringify({ query, collection_id }),
  });
  if (identity !== identityId) {
    await resp.body?.cancel();
    return;
  }
  if (!resp.ok || !resp.body) {
    ansBox.textContent = `Request error: HTTP ${resp.status}`;
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let currentEvent = "message";

  while (true) {
    const { done, value } = await reader.read();
    if (identity !== identityId) {
      await reader.cancel();
      return;
    }
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split(/\r?\n/);
    buf = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const raw = line.slice(5).trim();
        if (!raw) continue;
        const data = JSON.parse(raw);
        if (currentEvent === "step") {
          appendStep(data);
        } else if (currentEvent === "token") {
          ansBox.textContent += data.text || "";
        } else if (currentEvent === "done") {
          ansBox.textContent = data.answer || ansBox.textContent;
          $("metaLane").textContent = data.lane || "—";
          $("metaGen").textContent = data.index_generation || "—";
          $("metaProvider").textContent = data.provider_used || "—";
          $("metaLatency").textContent = `${data.timings_ms?.total_ms ?? "—"} ms`;
          $("traceIdLabel").textContent = `trace: ${data.trace_id || "—"}`;
          renderCitations(data.citations || []);
        }
      }
    }
  }
  await refreshStatusAndCollections();
}

async function inspectRetrievalOnly() {
  const query = $("queryInput").value.trim();
  if (!query) return;
  const identity = identityId;
  const collection_id = $("collectionSelect").value || "default";
  const whyBox = $("whyInspector");
  whyBox.textContent = "Searching…";

  const resp = await fetch("/v1/search", {
    method: "POST",
    headers: callerHeaders(),
    body: JSON.stringify({ query, collection_id, top_k: 5 }),
  });
  if (identity !== identityId) return;
  clearEl(whyBox);
  if (!resp.ok) {
    whyBox.appendChild(makeTextNode("div", "empty-hint", `Search failed: HTTP ${resp.status}`));
    return;
  }
  const data = await resp.json();
  if (identity !== identityId) return;
  $("metaLane").textContent = data.lane;
  $("metaGen").textContent = data.index_generation;
  $("traceIdLabel").textContent = `trace: ${data.trace_id}`;

  for (const r of data.results || []) {
    const card = document.createElement("div");
    card.className = "why-card";
    card.appendChild(
      makeTextNode(
        "div",
        "",
        `${r.chunk.display_name} — calibrated=${(r.calibrated_score ?? 0).toFixed(3)} | rrf=${r.rrf_score.toFixed(4)}`
      )
    );
    card.appendChild(
      makeTextNode(
        "div",
        "mono-dim",
        `dense_rank=${r.dense_rank ?? "—"} (${(r.dense_score ?? 0).toFixed(3)}) | sparse_rank=${r.sparse_rank ?? "—"} (${(r.sparse_score ?? 0).toFixed(3)})`
      )
    );
    card.appendChild(makeTextNode("div", "empty-hint", r.chunk.text.slice(0, 200)));
    whyBox.appendChild(card);
  }
}

async function ingestDocument(ev) {
  ev.preventDefault();
  const identity = identityId;
  const payload = {
    collection_id: $("ingCollection").value.trim() || "default",
    display_name: $("ingDisplayName").value.trim() || "note.md",
    source_uri: `console://${$("ingDisplayName").value.trim() || "note.md"}`,
    content: $("ingContent").value,
    acl: {
      visibility: $("ingVisibility").value,
      allowed_roles: $("ingRoles").value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    },
  };
  const resp = await fetch("/v1/documents", {
    method: "POST",
    headers: callerHeaders(),
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (identity !== identityId) return;
  $("ingestStatus").textContent = resp.ok
    ? `Indexed ${data.document_id} (${data.chunks_written} written, ${data.chunks_skipped} skipped)`
    : `Error: ${data.detail || resp.status}`;
  await refreshStatusAndCollections();
}

async function rollbackCollection() {
  const identity = identityId;
  const colId = $("collectionSelect").value || "default";
  const resp = await fetch(`/v1/collections/${encodeURIComponent(colId)}/rollback`, {
    method: "POST",
    headers: callerHeaders(true),
    body: JSON.stringify({}),
  });
  const data = await resp.json();
  if (identity !== identityId) return;
  alert(resp.ok ? `Rolled back to ${data.collection.active_generation_id}` : `Rollback error: ${data.detail}`);
  await refreshStatusAndCollections();
}

async function runSynthEval() {
  const identity = identityId;
  const colId = $("collectionSelect").value || "default";
  const out = $("evalOutput");
  out.textContent = "Generating synthetic questions and evaluating…";
  const sRes = await fetch(`/v1/eval/synthetic?collection_id=${encodeURIComponent(colId)}&max_questions=8`, {
    method: "POST",
    headers: callerHeaders(),
  });
  if (identity !== identityId) return;
  if (!sRes.ok) {
    out.textContent = `Synthetic generation failed: HTTP ${sRes.status}`;
    return;
  }
  const sData = await sRes.json();
  if (identity !== identityId) return;
  const runRes = await fetch("/v1/eval/runs", {
    method: "POST",
    headers: callerHeaders(),
    body: JSON.stringify({ collection_id: colId, items: sData.items || [] }),
  });
  const runData = await runRes.json();
  if (identity !== identityId) return;
  out.textContent = JSON.stringify({ cost_estimate: sData.cost_estimate, eval_report: runData }, null, 2);
}

async function loadAudit() {
  const identity = identityId;
  const out = $("auditOutput");
  out.textContent = "Loading audit events…";
  try {
    const resp = await fetch("/v1/admin/audit?limit=50", { headers: callerHeaders(true) });
    if (identity !== identityId) return;
    if (!resp.ok) {
      out.textContent = `Unable to load audit events (HTTP ${resp.status}).`;
      return;
    }
    const data = await resp.json();
    if (identity !== identityId) return;
    clearEl(out);
    out.appendChild(makeTextNode("pre", "mono-box", JSON.stringify(data.events, null, 2)));
  } catch {
    if (identity === identityId) out.textContent = "Unable to load audit events.";
  }
}

for (const btn of document.querySelectorAll(".nav-btn")) {
  btn.addEventListener("click", () => {
    for (const b of document.querySelectorAll(".nav-btn")) b.classList.remove("active");
    for (const v of document.querySelectorAll(".view")) v.classList.remove("active");
    btn.classList.add("active");
    const viewId = `view-${btn.dataset.view}`;
    $(viewId).classList.add("active");
    $("viewTitle").textContent = btn.textContent;
  });
}

$("queryForm").addEventListener("submit", runStreamQuery);
$("searchOnlyBtn").addEventListener("click", inspectRetrievalOnly);
$("ingestForm").addEventListener("submit", ingestDocument);
$("rollbackBtn").addEventListener("click", rollbackCollection);
$("runSynthEvalBtn").addEventListener("click", runSynthEval);
$("loadAuditBtn").addEventListener("click", loadAudit);
for (const key of ["apiKeyInput", "adminKeyInput", "userInput", "tenantInput", "rolesInput"]) {
  $(key)?.addEventListener("change", onCredentialChange);
}
$("refreshBtn").addEventListener("click", refreshStatusAndCollections);
$("collectionSelect").addEventListener("change", loadCollectionDetails);

refreshStatusAndCollections();
