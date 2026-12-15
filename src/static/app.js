"use strict";

const API = "";

const $ = (id) => document.getElementById(id);
const els = 
{
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  documents: $("documents"),
  empty: $("documents-empty"),
  count: $("doc-count"),
  clearAll: $("clear-all"),
  messages: $("messages"),
  welcome: $("welcome"),
  composer: $("composer"),
  question: $("question"),
  send: $("send"),
  toast: $("toast")
};

const FILE_ICON = '<svg class="document-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>';
const TRASH_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M10 11v6m4-6v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>';

/* ---------- Helpers ---------- */

async function request(path, options = {}) 
{
  const response = await fetch(API + path, options);
  let body = null;
  try { body = await response.json(); } catch { /* empty */ }

  if (!response.ok) 
    {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join(", ");
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

let toastTimer;
function toast(message, isError = false) 
{
  els.toast.textContent = message;
  els.toast.classList.toggle("error", isError);
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { els.toast.hidden = true; }, isError ? 6000 : 3000);
}

function formatSize(bytes) 
{
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function plural(n, word) 
{
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/* ---------- Documents ---------- */

function documentItem(doc) 
{
  const li = document.createElement("li");
  li.className = "document";
  li.innerHTML = `${FILE_ICON}<div class="document-body"><div class="document-name"></div><div class="document-meta"></div></div>`;

  li.querySelector(".document-name").textContent = doc.filename;
  li.querySelector(".document-name").title = doc.filename;

  const meta = li.querySelector(".document-meta");
  if (doc.pending) 
  {
    meta.textContent = "Indexing…";
    li.classList.add("pending");
  }
  else if (doc.size_bytes == null) 
  {
    meta.textContent = `${plural(doc.chunks, "chunk")} · file missing`;
    meta.classList.add("warn");
  } 
  else if (doc.chunks === 0) 
  {
    meta.textContent = `${formatSize(doc.size_bytes)} · not indexed`;
    meta.classList.add("warn");
  } 
  else 
  {
    meta.textContent = `${formatSize(doc.size_bytes)} · ${plural(doc.chunks, "chunk")}`;
  }

  if (!doc.pending) 
  {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "icon-button";
    button.title = `Delete ${doc.filename}`;
    button.setAttribute("aria-label", `Delete ${doc.filename}`);
    button.innerHTML = TRASH_ICON;
    button.addEventListener("click", () => deleteDocument(doc.filename));
    li.appendChild(button);
  }
  return li;
}

let pendingUploads = [];

async function loadDocuments() 
{
  try 
  {
    const docs = await request("/documents");
    renderDocuments(docs);
  } 
  catch (error) 
  {
    toast(`Could not load documents: ${error.message}`, true);
  }
}

function renderDocuments(docs) 
{
  const names = new Set(docs.map((d) => d.filename));
  const pending = pendingUploads
    .filter((name) => !names.has(name))
    .map((filename) => ({ filename, pending: true }));
  const all = [...pending, ...docs];

  els.documents.replaceChildren(...all.map(documentItem));
  els.count.textContent = docs.length;
  els.empty.hidden = all.length > 0;
  els.clearAll.disabled = docs.length === 0;
}

async function uploadFiles(fileList) 
{
  const files = [...fileList].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
  if (files.length === 0) 
  {
    toast("Only PDF files are supported.", true);
    return;
  }
  const skipped = fileList.length - files.length;

  els.dropzone.classList.add("busy");
  pendingUploads = files.map((f) => f.name);
  await loadDocuments();

  let ok = 0;
  for (const file of files) 
  {
    const form = new FormData();
    form.append("file", file);
    try 
    {
      const result = await request("/upload", { method: "POST", body: form });
      ok += 1;
      toast(`Indexed ${result.filename} (${plural(result.chunks, "chunk")})`);
    } 
    catch (error) 
    {
      toast(`${file.name}: ${error.message}`, true);
    }
    pendingUploads = pendingUploads.filter((name) => name !== file.name);
    await loadDocuments();
  }

  els.dropzone.classList.remove("busy");
  // Summaries are shown at the end, or each upload's toast would replace them.
  // If an upload failed, the summary is skipped so it doesn't hide an error.
  if (ok !== files.length) return;
  if (skipped > 0) toast(`Indexed ${plural(ok, "document")}; skipped ${plural(skipped, "file")} that ${skipped === 1 ? "is" : "are"} not a PDF.`, true);
  else if (files.length > 1) toast(`Indexed ${plural(ok, "document")}`);
}

async function deleteDocument(filename) 
{
  if (!confirm(`Delete "${filename}" from the uploads folder and the vector database?`)) return;
  try 
  {
    await request(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
    toast(`Deleted ${filename}`);
  } 
  catch (error) 
  {
    toast(`Could not delete ${filename}: ${error.message}`, true);
  }
  loadDocuments();
}

async function clearAll() 
{
  if (!confirm("Delete ALL documents from the uploads folder and the vector database?")) return;
  try 
  {
    const result = await request("/documents", { method: "DELETE" });
    toast(`Deleted ${plural(result.files_deleted, "file")} and ${plural(result.chunks_deleted, "chunk")}`);
  } 
  catch (error) 
  {
    toast(`Could not clear documents: ${error.message}`, true);
  }
  loadDocuments();
}

/* ---------- Chat ---------- */

function addMessage(role, text, { sources = [], error = false } = {}) {
  els.welcome.hidden = true;

  const div = document.createElement("div");
  div.className = `message ${role}${error ? " error" : ""}`;
  div.textContent = text;

  if (sources.length) 
  {
    const list = document.createElement("div");
    list.className = "sources";
    for (const source of sources) 
    {
      const chip = document.createElement("span");
      chip.className = "source";
      chip.textContent = source.page ? `${source.filename} · p. ${source.page}` : source.filename;
      list.appendChild(chip);
    }
    div.appendChild(list);
  }

  els.messages.appendChild(div);
  els.messages.scrollTop = els.messages.scrollHeight;
  return div;
}

function addTyping() 
{
  const div = document.createElement("div");
  div.className = "message assistant";
  div.innerHTML = '<span class="typing" aria-label="Thinking"><span></span><span></span><span></span></span>';
  els.messages.appendChild(div);
  els.messages.scrollTop = els.messages.scrollHeight;
  return div;
}

async function ask(event) 
{
  event.preventDefault();
  const question = els.question.value.trim();
  // requestSubmit() (used by the Enter key) ignores the disabled send button.
  if (!question || els.send.disabled) return;

  addMessage("user", question);
  els.question.value = "";
  autosize();
  els.send.disabled = true;

  const typing = addTyping();
  try 
  {
    const result = await request("/chat", 
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    typing.remove();
    addMessage("assistant", result.answer, { sources: result.sources || [] });
  } 
  catch (error) 
  {
    typing.remove();
    addMessage("assistant", error.message, { error: true });
  }
  finally 
  {
    els.send.disabled = false;
    els.question.focus();
  }
}

function autosize() 
{
  els.question.style.height = "auto";
  els.question.style.height = `${els.question.scrollHeight}px`;
}

/* ---------- Events ---------- */

els.fileInput.addEventListener("change", () => 
{
  if (els.fileInput.files.length) uploadFiles(els.fileInput.files);
  els.fileInput.value = "";
});

["dragenter", "dragover"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => { e.preventDefault(); els.dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => { e.preventDefault(); els.dropzone.classList.remove("dragover"); }));
els.dropzone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));

// A file dropped outside the drop zone would otherwise be opened by the
// browser, leaving the page and losing the conversation.
["dragover", "drop"].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));

els.clearAll.addEventListener("click", clearAll);
els.composer.addEventListener("submit", ask);
els.question.addEventListener("input", autosize);
els.question.addEventListener("keydown", (e) => 
{
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) 
  {
    e.preventDefault();
    els.composer.requestSubmit();
  }
});

loadDocuments();
