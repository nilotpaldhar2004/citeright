"""CiteRight - FastAPI backend with a built-in dark-mode chat + PDF upload UI."""
from __future__ import annotations

import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src import config
from src.graph import CiteRightAgent
from src.ingest import ChunkStore, ingest_directory, ingest_pdf
from src.retriever import HybridRetriever

logger = logging.getLogger("citeright")


class AppState:
    """Process-wide singletons created at startup."""

    store: Optional[ChunkStore] = None
    retriever: Optional[HybridRetriever] = None
    agent: Optional[CiteRightAgent] = None
    ingest_lock = threading.Lock()


state = AppState()


def get_session_id(x_session_id: Optional[str] = Header(default="default")) -> str:
    """Sanitize per-browser session UUID so documents and queries stay isolated."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", x_session_id or "")
    return cleaned[:64] or "default"


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.store = ChunkStore()
    state.retriever = HybridRetriever(state.store)
    if os.getenv("WARMUP", "1") == "1":
        state.retriever.warmup()
    state.agent = CiteRightAgent(state.retriever)
    logger.info("CiteRight ready: %s", state.retriever.stats())
    yield
    state.retriever.close()


app = FastAPI(title="CiteRight", version="1.0.0",
              description="Hybrid agentic RAG with cross-encoder reranking and citation guardrails.",
              lifespan=lifespan, docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["dense", "hybrid_rrf", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(config.FINAL_TOP_K, ge=1, le=10)


def _doc_summary(session_id: str) -> Dict[str, Any]:
    docs = state.store.list_documents(session_id=session_id)
    return {"documents": docs, "total_documents": len(docs),
            "total_pages": sum(int(d["pages"]) for d in docs),
            "total_chunks": sum(int(d["n_chunks"]) for d in docs)}


@app.get("/health")
def health() -> Dict[str, Any]:
    """Liveness + configuration summary."""
    ready = state.agent is not None
    return {"status": "ok" if ready else "starting", "device": config.get_device(),
            "generator": state.agent.generator.describe() if ready else None,
            "embed_model": config.EMBED_MODEL, "rerank_model": config.RERANK_MODEL,
            "thresholds": config.GRADE_THRESHOLDS, **(state.retriever.stats() if ready else {})}


@app.get("/api/documents")
def list_documents(session_id: str = Depends(get_session_id)) -> Dict[str, Any]:
    """List indexed documents for the current browser session."""
    return _doc_summary(session_id)


@app.delete("/api/documents")
def clear_documents(session_id: str = Depends(get_session_id)) -> Dict[str, Any]:
    """Remove every indexed document for the current browser session."""
    with state.ingest_lock:
        state.retriever.reset(session_id=session_id)
    return _doc_summary(session_id)


@app.post("/api/load-samples")
def load_samples(session_id: str = Depends(get_session_id)) -> Dict[str, Any]:
    """Index the bundled sample_docs/ PDFs into the current browser session."""
    sample_dir = config.BASE_DIR / "sample_docs"
    if not sample_dir.exists():
        raise HTTPException(status_code=404, detail="sample_docs directory not found.")
    with state.ingest_lock:
        results = []
        for res in ingest_directory(sample_dir, state.store, session_id=session_id):
            if res.new_chunks:
                state.retriever.index_chunks(res.new_chunks, session_id=session_id)
            results.append(res.to_dict())
    return {"results": results, **_doc_summary(session_id)}


@app.post("/api/upload")
def upload(
    files: List[UploadFile] = File(...),
    session_id: str = Depends(get_session_id),
) -> Dict[str, Any]:
    """Upload and index one or more PDFs isolated to the current browser session."""
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    results: List[Dict[str, Any]] = []
    for f in files:
        name = f.filename or "uploaded.pdf"
        data = f.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            results.append({"filename": name, "status": "error", "pages": 0, "chunks": 0,
                            "message": f"File exceeds {config.MAX_UPLOAD_MB} MB."})
            continue
        if not data.startswith(b"%PDF") and data:
            results.append({"filename": name, "status": "error", "pages": 0, "chunks": 0,
                            "message": "Only PDF files are supported."})
            continue
        with state.ingest_lock:
            res = ingest_pdf(data, state.store, name, session_id=session_id)
            if res.new_chunks:
                state.retriever.index_chunks(res.new_chunks, session_id=session_id)
        results.append(res.to_dict())
    return {"results": results, **_doc_summary(session_id)}


@app.post("/api/chat")
def chat(req: ChatRequest, session_id: str = Depends(get_session_id)) -> Dict[str, Any]:
    """Ask a question scoped strictly to the current browser session's documents."""
    try:
        out = state.agent.ask(req.question, req.mode, req.top_k, session_id=session_id)
    except Exception as exc:  # pragma: no cover
        logger.exception("chat failed")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {type(exc).__name__}: {exc}")
    return {k: out[k] for k in ["answer", "refused", "reason", "confidence", "threshold", "mode",
                                "citations", "latency_ms", "retrieval_ms", "generation_ms"]}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return INDEX_HTML


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>CiteRight</title>
<style>
:root{--bg:#0b0f17;--panel:#121826;--panel2:#182033;--border:#243049;--text:#e6ebf5;--muted:#8b97b1;
--accent:#6c8cff;--accent2:#35d0a0;--warn:#ffb454;--danger:#ff6b81}
*{box-sizing:border-box}
html,body{min-height:100%;height:100dvh}
body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);display:flex;flex-direction:column;overflow-x:hidden}
header{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 18px;border-bottom:1px solid var(--border);background:var(--panel);flex-shrink:0}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:17px;min-width:0}
.logo{width:30px;height:30px;border-radius:9px;background:linear-gradient(135deg,var(--accent),var(--accent2));display:grid;place-items:center;color:#06101f;font-weight:800;flex-shrink:0}
.brand small{color:var(--muted);font-weight:500;font-size:12px;margin-left:4px}
.hdr-right{display:flex;align-items:center;gap:8px;flex-shrink:0}
.pill{font-size:11.5px;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:4px 10px;background:var(--panel2);white-space:nowrap}
.sidebar-toggle{display:none;background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:6px 10px;font-size:12.5px;cursor:pointer;color:var(--text);font-weight:600}
.layout{flex:1;min-height:0;display:grid;grid-template-columns:330px 1fr}
aside{border-right:1px solid var(--border);background:var(--panel);padding:16px;overflow-y:auto;display:flex;flex-direction:column;gap:14px}
h3{margin:0 0 8px;font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.drop{border:2px dashed var(--border);border-radius:14px;padding:18px 14px;text-align:center;color:var(--muted);cursor:pointer;transition:.15s;background:var(--panel2)}
.drop.over,.drop:hover{border-color:var(--accent);color:var(--text);background:#1b2540}
.drop b{color:var(--text)}
select,textarea,button{font:inherit;color:var(--text)}
select{width:100%;padding:10px;border-radius:10px;border:1px solid var(--border);background:var(--panel2);font-size:16px}
.badges{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.badge{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid var(--border);background:var(--panel2);color:var(--muted)}
.badge.good{color:var(--accent2);border-color:#1e5a49}.badge.warn{color:var(--warn);border-color:#6b4d1f}.badge.bad{color:var(--danger);border-color:#6b2433}.badge.acc{color:var(--accent);border-color:#2c3f7a}
.doc{padding:10px 12px;border:1px solid var(--border);border-radius:10px;background:var(--panel2);display:flex;flex-direction:column;gap:6px}
.doc .n{font-size:13px;word-break:break-word}
.btn-row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.ghost{background:transparent;border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:13px;cursor:pointer;color:var(--muted);transition:.15s;min-height:36px}
.ghost:hover{border-color:var(--danger);color:var(--danger)}
.ghost.neutral:hover{border-color:var(--accent);color:var(--text)}
.copy-btn{margin-left:auto;background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:4px 10px;font-size:12px;cursor:pointer;color:var(--muted)}
.copy-btn:hover{border-color:var(--accent);color:var(--text)}
.toast{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:4px;margin-top:6px}
main{display:flex;flex-direction:column;min-height:0;min-width:0}
#chat{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px;-webkit-overflow-scrolling:touch}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:500px;padding:8px}
.empty h2{color:var(--text);margin:0 0 6px;font-size:20px}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:14px}
.chip{border:1px solid var(--border);background:var(--panel2);padding:8px 13px;border-radius:999px;font-size:13px;cursor:pointer;color:var(--text);text-align:left}
.chip:hover{border-color:var(--accent)}
.msg{max-width:860px;padding:13px 16px;border-radius:14px;line-height:1.6;font-size:15px;word-wrap:break-word;overflow-wrap:anywhere}
.msg.user{align-self:flex-end;background:#243a7a;border-bottom-right-radius:4px;max-width:88%}
.msg.bot{align-self:flex-start;background:var(--panel);border:1px solid var(--border);border-bottom-left-radius:4px;width:100%}
.msg.refuse{border-color:#6b4d1f}
.ans-body ul{margin:6px 0 6px 20px;padding:0;display:flex;flex-direction:column;gap:6px}
.ans-body li{padding-left:2px}
.ans-body strong{color:#ffffff;font-weight:600}
.cite{display:inline-block;font-size:12px;background:#1b2a52;color:#a9bcff;border:1px solid #2c3f7a;border-radius:6px;padding:0 6px;margin:0 2px}
.meta{margin-top:12px}
.cards{margin-top:12px;display:flex;flex-direction:column;gap:8px}
details.card{border:1px solid var(--border);border-radius:10px;background:var(--panel2)}
details.card summary{cursor:pointer;padding:10px 12px;display:flex;align-items:center;gap:8px;font-size:13px;list-style:none;flex-wrap:wrap}
details.card summary::-webkit-details-marker{display:none}
.pg{background:#1b2a52;color:#a9bcff;border-radius:6px;padding:1px 7px;font-size:12px}
.cf{margin-left:auto;color:var(--muted);font-size:12px}
.snip{padding:4px 14px 14px;font-size:13.5px;color:#c8d1e6;line-height:1.6}
mark{background:#6b5a14;color:#fff3c4;border-radius:3px;padding:0 2px}
.typing{color:var(--muted);animation:pulse 1.2s infinite}
@keyframes pulse{50%{opacity:.4}}
.err{color:var(--danger)}
form{display:flex;gap:8px;padding:10px 14px calc(10px + env(safe-area-inset-bottom));border-top:1px solid var(--border);background:var(--panel);flex-shrink:0}
textarea{flex:1;resize:none;height:48px;min-height:48px;padding:12px;border-radius:12px;border:1px solid var(--border);background:var(--panel2);font-size:16px}
textarea:focus,select:focus{outline:none;border-color:var(--accent)}
#send{padding:0 18px;border:0;border-radius:12px;background:linear-gradient(135deg,var(--accent),#8a6cff);color:#fff;font-weight:600;cursor:pointer;flex-shrink:0;min-height:48px}
#send:disabled{opacity:.5;cursor:not-allowed}

@media(max-width:860px){
  header{padding:10px 12px}
  .brand small{display:none}
  .sidebar-toggle{display:inline-flex;align-items:center;gap:5px}
  .layout{display:flex;flex-direction:column;flex:1;min-height:0}
  aside{border-right:0;border-bottom:1px solid var(--border);padding:12px;gap:12px;max-height:48dvh;flex-shrink:0}
  aside.collapsed{display:none}
  .drop{padding:14px 10px}
  #chat{padding:12px;gap:12px}
  .msg{padding:11px 13px;font-size:14.5px}
  .empty h2{font-size:18px}
  .chip{font-size:12.5px;padding:7px 11px}
}
</style>
</head>
<body>
<header>
  <div class="brand"><div class="logo">C</div>CiteRight<small>Hybrid PDF Q&amp;A &amp; Citation Engine</small></div>
  <div class="hdr-right">
    <button class="sidebar-toggle" id="toggle-docs" type="button">Docs (<span id="doc-count">0</span>)</button>
    <button class="ghost neutral" id="clear-chat" type="button" title="Reset chat messages">Clear</button>
    <div class="pill" id="health">connecting…</div>
  </div>
</header>
<div class="layout">
  <aside id="sidebar">
    <section>
      <h3>Upload PDFs</h3>
      <div class="drop" id="drop"><b>Tap or drag &amp; drop PDFs here</b><br>Supports native &amp; scanned PDFs<input type="file" id="file" accept=".pdf,application/pdf" multiple hidden></div>
      <div class="toast" id="toast"></div>
    </section>
    <section>
      <h3>Retrieval mode</h3>
      <select id="mode">
        <option value="hybrid_rerank">Hybrid + Reranker</option>
        <option value="hybrid_rrf">Hybrid RRF</option>
        <option value="dense">Dense Only</option>
      </select>
    </section>
    <section>
      <h3>Indexed documents</h3>
      <div class="badges" id="totals" style="margin-bottom:10px"></div>
      <div id="docs" style="display:flex;flex-direction:column;gap:8px"></div>
      <div class="btn-row">
        <button class="ghost neutral" id="load-samples" type="button">Load sample docs</button>
        <button class="ghost" id="clear" type="button">Clear all</button>
      </div>
    </section>
  </aside>
  <main>
    <div id="chat"></div>
    <form id="form">
      <textarea id="q" placeholder="Ask a question about your documents…"></textarea>
      <button id="send" type="submit">Send</button>
    </form>
  </main>
</div>
<script>
const $ = s => document.querySelector(s);
const chat = $('#chat'), input = $('#q'), sendBtn = $('#send'), modeSel = $('#mode'), sidebar = $('#sidebar');
let busy = false;
const STOP = new Set(['the','and','for','are','what','how','does','with','that','this','from','when','who','which','many','much','within','must','can','their']);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// Works both at root (/) and behind subpath (/citeright/)
const BASE = location.pathname.replace(/\/+$/, '');
const apiUrl = path => `${BASE}${path}`;

function getSessionId(){
  let sid = localStorage.getItem('citeright_session_id');
  if(!sid){
    sid = (crypto && crypto.randomUUID) ? crypto.randomUUID() : 'sess_' + Math.random().toString(36).slice(2) + Date.now();
    localStorage.setItem('citeright_session_id', sid);
  }
  return sid;
}
const SESSION_HEADERS = () => ({'X-Session-ID': getSessionId()});

$('#toggle-docs').onclick = () => {
  sidebar.classList.toggle('collapsed');
};

function highlight(text, q){
  const terms = [...new Set((q.toLowerCase().match(/[a-z0-9.]+/g) || []).filter(t => t.length > 2 && !STOP.has(t)))]
    .map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if(!terms.length) return esc(text);
  return text.split(new RegExp('(' + terms.join('|') + ')', 'gi')).map((p, i) => i % 2 ? '<mark>' + esc(p) + '</mark>' : esc(p)).join('');
}
function fmtInline(s){
  return esc(s)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\[([^\[\]]+?),\s*p\.?\s*(\d+)\]/g, '<span class="cite">$1 · p.$2</span>');
}
function fmtAnswer(t){
  const lines = String(t).split('\n');
  let out = [], inList = false;
  for(const raw of lines){
    const m = raw.match(/^\s*[-*•]\s+(.*)$/);
    if(m){
      if(!inList){ out.push('<ul>'); inList = true; }
      out.push('<li>' + fmtInline(m[1]) + '</li>');
    } else {
      if(inList){ out.push('</ul>'); inList = false; }
      if(raw.trim()) out.push('<div>' + fmtInline(raw) + '</div>');
    }
  }
  if(inList) out.push('</ul>');
  return '<div class="ans-body">' + out.join('') + '</div>';
}
function addMsg(role, html, extra){
  const d = document.createElement('div');
  d.className = 'msg ' + role + (extra ? ' ' + extra : '');
  d.innerHTML = html; chat.appendChild(d); chat.scrollTop = chat.scrollHeight; return d;
}
function emptyState(){
  chat.innerHTML = '<div class="empty"><h2>Ask your documents anything</h2><div>Upload PDFs above (or tap <b>Load sample docs</b>), then ask a question. Answers are grounded with page-level citations, and unsupported questions are refused.</div><div class="chips"></div></div>';
  const samples = ['What is the one-time home office stipend?', 'How long are CloudTrail logs retained?', 'What is the rate limit for the Standard plan?', 'What is the parental leave policy?'];
  const box = chat.querySelector('.chips');
  samples.forEach(s => { const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = s; b.onclick = () => { input.value = s; send(); }; box.appendChild(b); });
}
function renderBot(d, q){
  const conf = (d.confidence * 100).toFixed(1) + '%';
  const badges = '<div class="badges meta">' +
    '<span class="badge acc">' + esc(d.mode) + '</span>' +
    '<span class="badge">⏱ ' + Math.round(d.latency_ms) + ' ms</span>' +
    '<span class="badge ' + (d.refused ? 'warn' : 'good') + '">confidence ' + conf + '</span>' +
    (d.refused ? '<span class="badge warn">refused: ' + esc(d.reason || 'low_evidence') + '</span>' : '<span class="badge good">grounded</span>') +
    '<button type="button" class="copy-btn" data-copy>Copy</button></div>';
  const cards = (d.citations || []).map(c =>
    '<details class="card"><summary><b>' + esc(c.filename) + '</b><span class="pg">p.' + c.page_num + '</span><span class="cf">' + (c.confidence * 100).toFixed(1) + '% match</span></summary><div class="snip">' + highlight(c.snippet, q) + '</div></details>').join('');
  return fmtAnswer(d.answer) + badges + (cards ? '<div class="cards">' + cards + '</div>' : '');
}
async function send(){
  const q = input.value.trim();
  if(!q || busy) return;
  if(window.innerWidth <= 860) sidebar.classList.add('collapsed');
  if(chat.querySelector('.empty')) chat.innerHTML = '';
  busy = true; sendBtn.disabled = true; input.value = '';
  addMsg('user', esc(q));
  const pending = addMsg('bot', '<span class="typing">Retrieving evidence and drafting an answer…</span>');
  try{
    const r = await fetch(apiUrl('/api/chat'), {
      method:'POST',
      headers:{'Content-Type':'application/json', ...SESSION_HEADERS()},
      body: JSON.stringify({question:q, mode:modeSel.value})
    });
    const data = await r.json();
    if(!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
    pending.innerHTML = renderBot(data, q);
    if(data.refused) pending.classList.add('refuse');
    const copyBtn = pending.querySelector('[data-copy]');
    if(copyBtn){
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(data.answer);
        copyBtn.textContent = 'Copied ✓';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1500);
      };
    }
  }catch(e){ pending.innerHTML = '<span class="err">' + esc(e.message) + '</span>'; }
  finally{ busy = false; sendBtn.disabled = false; chat.scrollTop = chat.scrollHeight; }
}
function renderDocs(s){
  $('#doc-count').textContent = s.total_documents;
  $('#totals').innerHTML = '<span class="badge acc">' + s.total_documents + ' docs</span><span class="badge acc">' + s.total_pages + ' pages</span><span class="badge acc">' + s.total_chunks + ' chunks</span>';
  $('#docs').innerHTML = s.documents.length ? s.documents.map(d => '<div class="doc"><div class="n">📄 ' + esc(d.filename) + '</div><div class="badges"><span class="badge">' + d.pages + ' pages</span><span class="badge">' + d.n_chunks + ' chunks</span></div></div>').join('') : '<div class="badge">No documents yet</div>';
}
async function refreshDocs(){
  try{
    renderDocs(await (await fetch(apiUrl('/api/documents'), {headers: SESSION_HEADERS()})).json());
  }catch(e){}
}
async function upload(fileList){
  const files = [...fileList];
  if(!files.length) return;
  const fd = new FormData(); files.forEach(f => fd.append('files', f));
  $('#toast').innerHTML = '<span class="typing">Indexing ' + files.length + ' file(s)…</span>';
  try{
    const r = await fetch(apiUrl('/api/upload'), {method:'POST', headers: SESSION_HEADERS(), body: fd});
    const data = await r.json();
    if(!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Upload failed');
    $('#toast').innerHTML = data.results.map(x => '<div class="' + (x.status === 'ok' ? '' : 'err') + '">' + (x.status === 'ok' ? '✓ ' : '• ') + esc(x.filename) + ': ' + esc(x.status === 'ok' ? x.pages + ' pages, ' + x.chunks + ' chunks indexed' + (x.ocr_pages ? ' (' + x.ocr_pages + ' OCR)' : '') : x.message) + '</div>').join('');
    renderDocs(data);
  }catch(e){ $('#toast').innerHTML = '<div class="err">' + esc(e.message) + '</div>'; }
}
const drop = $('#drop'), fileInput = $('#file');
drop.onclick = () => fileInput.click();
fileInput.onchange = () => { upload(fileInput.files); fileInput.value = ''; };
['dragenter','dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => upload(e.dataTransfer.files));
$('#load-samples').onclick = async () => {
  $('#toast').innerHTML = '<span class="typing">Loading sample documents…</span>';
  try{
    const r = await fetch(apiUrl('/api/load-samples'), {method:'POST', headers: SESSION_HEADERS()});
    const data = await r.json();
    if(!r.ok) throw new Error(data.detail || 'Failed to load samples');
    $('#toast').innerHTML = data.results.map(x => '<div>✓ ' + esc(x.filename) + ': ' + esc(x.status) + '</div>').join('');
    renderDocs(data);
  }catch(e){ $('#toast').innerHTML = '<div class="err">' + esc(e.message) + '</div>'; }
};
$('#clear').onclick = async () => {
  if(confirm('Remove all indexed documents?')){
    renderDocs(await (await fetch(apiUrl('/api/documents'), {method:'DELETE', headers: SESSION_HEADERS()})).json());
    $('#toast').innerHTML = '';
  }
};
$('#clear-chat').onclick = () => emptyState();
$('#form').onsubmit = e => { e.preventDefault(); send(); };
input.addEventListener('keydown', e => { if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); send(); } });
fetch(apiUrl('/health')).then(r => r.json()).then(h => { $('#health').textContent = h.device.toUpperCase() + ' · ' + h.generator; }).catch(() => { $('#health').textContent = 'offline'; });
emptyState(); refreshDocs();
</script>
</body>
</html>
"""
