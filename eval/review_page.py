"""The blind review page: one self-contained HTML file that lets a person rate answers on the judge's rubric.

Design rules (they matter because the page holds real questions and answers):
  * no network: a Content-Security-Policy forbids every request, so nothing typed or shown can leave the browser;
  * blind: the page gets only id / question / answer / optional reference, never the model, the mode or any judge score;
  * the data is embedded as JSON with < > & escaped, and every string is shown with textContent, so an answer that contains
    markup or "</script>" is displayed as text, never run;
  * progress is kept in localStorage and the labels leave only through the "Download labels" button (a JSONL file).
"""
from __future__ import annotations

import hashlib
import json

from app.quality.judge import CRITERIA, RUBRIC_VERSION

GUIDE = {
    "correctness": "5 = fully right; 4 = right with a trivial slip; 3 = partly right; 2 = mostly wrong; 1 = wrong. Use the reference when there is one.",
    "relevance": "5 = answers exactly what was asked; 3 = partly on topic; 1 = does not address the question.",
    "completeness": "5 = covers everything asked; 3 = misses part of it; 1 = barely started.",
    "instruction_following": "5 = respects every format / length / style instruction in the question; 1 = ignores them.",
}


def queue_id(items: list[dict]) -> str:
    """Identifies this exact set of items, so progress saved for another queue is never mixed in."""
    return hashlib.sha256("\n".join(sorted(i["id"] for i in items)).encode()).hexdigest()[:12]


def embed_json(obj) -> str:
    """JSON that is safe inside <script type="application/json">: no sequence in it can close the tag or start a comment."""
    return (json.dumps(obj, ensure_ascii=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render_page(items: list[dict]) -> str:
    blind = [{"id": i["id"], "question": i["question"], "answer": i["answer"], "reference": i.get("reference")} for i in items]
    data = {"queue_id": queue_id(items), "rubric_version": RUBRIC_VERSION, "items": blind,
            "criteria": [{"key": c, "label": c.replace("_", " "), "help": GUIDE[c]} for c in CRITERIA]}
    return PAGE.replace("__DATA__", embed_json(data))


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Rate answers</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --muted: #777; --accent: #2563eb; }
  body { font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 0 auto; padding: 16px; box-sizing: border-box; }
  header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  h1 { font-size: 18px; margin: 0; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 18px 0 4px; }
  pre { white-space: pre-wrap; word-break: break-word; font: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; margin: 0; max-height: 40vh; overflow: auto; }
  .bar { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; margin-bottom: 4px; }
  .bar > div { height: 100%; background: var(--accent); width: 0; }
  .row { display: grid; grid-template-columns: 170px 1fr; gap: 8px; align-items: center; padding: 6px 0; border-top: 1px solid var(--line); }
  .row.active { background: #2563eb12; }
  .row small { color: var(--muted); grid-column: 1 / -1; }
  .scale button { width: 40px; height: 36px; margin-right: 6px; border: 1px solid var(--line); border-radius: 8px; background: transparent; color: inherit; font: inherit; cursor: pointer; }
  .scale button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.nav, input, textarea { font: inherit; padding: 6px 10px; border: 1px solid var(--line); border-radius: 8px; background: transparent; color: inherit; }
  button.nav { cursor: pointer; } button.nav.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  textarea { width: 100%; box-sizing: border-box; min-height: 52px; margin-top: 10px; }
  .muted { color: var(--muted); font-size: 13px; } .warn { color: #b45309; font-size: 13px; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
</style>
</head>
<body>
<header>
  <h1>Rate answers <span class="muted" id="where"></span></h1>
  <label class="muted">Your reviewer id <input id="reviewer" maxlength="40" size="14" placeholder="e.g. alice" autocomplete="off"></label>
</header>
<div class="bar"><div id="progress"></div></div>
<div class="muted" id="counts"></div>

<h2>Question</h2><pre id="question"></pre>
<div id="refbox" hidden><h2>Reference answer (trusted)</h2><pre id="reference"></pre></div>
<h2>Answer to rate</h2><pre id="answer"></pre>

<h2>Your ratings (1 = very poor, 5 = excellent)</h2>
<div id="rows"></div>
<textarea id="note" maxlength="2000" placeholder="Optional note (why? anything odd?)"></textarea>
<div class="actions">
  <button class="nav" id="prev">&larr; Previous</button>
  <button class="nav primary" id="next">Save and next &rarr;</button>
  <button class="nav" id="skip">Skip (cannot tell)</button>
  <span style="flex:1"></span>
  <button class="nav" id="download">Download labels</button>
  <button class="nav" id="reset">Clear my progress</button>
</div>
<p class="muted">Keys: 1-5 rate the highlighted row, then move to the next row; Enter saves and goes on; arrows move between items.
Everything stays in this browser tab until you press Download labels. This page makes no network requests.</p>
<p class="warn" id="msg" role="status"></p>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const ITEMS = DATA.items, CRITERIA = DATA.criteria, STORE = "human-review:" + DATA.queue_id;
const $ = id => document.getElementById(id);
let mem = null;                                   // fallback when localStorage is unavailable (some file:// setups)
let state = load();
let pos = Math.min(state.pos || 0, ITEMS.length - 1), active = 0, draft = {};

function load() {
  try { const raw = localStorage.getItem(STORE); if (raw) return JSON.parse(raw); } catch (e) { mem = mem || {}; }
  return mem || { reviewer: "", labels: {}, pos: 0 };
}
function save() {
  state.pos = pos;
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { mem = state; say("Progress cannot be saved in this browser: download your labels before closing the tab."); }
}
function say(text) { $("msg").textContent = text || ""; }

function build() {
  const rows = $("rows"); rows.textContent = "";
  CRITERIA.forEach((c, i) => {
    const row = document.createElement("div"); row.className = "row"; row.dataset.i = i;
    const label = document.createElement("strong"); label.textContent = c.label;
    const scale = document.createElement("div"); scale.className = "scale";
    for (let v = 1; v <= 5; v++) {
      const b = document.createElement("button"); b.type = "button"; b.textContent = v; b.dataset.v = v;
      b.addEventListener("click", () => { draft[c.key] = v; active = Math.min(i + 1, CRITERIA.length - 1); paint(); });
      scale.appendChild(b);
    }
    const help = document.createElement("small"); help.textContent = c.help;
    row.append(label, scale, help); rows.appendChild(row);
  });
}
function show() {
  const it = ITEMS[pos], saved = state.labels[it.id];
  draft = saved ? Object.assign({}, saved.scores) : {};
  $("note").value = saved ? (saved.note || "") : "";
  $("question").textContent = it.question; $("answer").textContent = it.answer;
  $("refbox").hidden = !it.reference; $("reference").textContent = it.reference || "";
  active = 0; paint(); say("");
}
function paint() {
  document.querySelectorAll(".row").forEach((row, i) => {
    row.classList.toggle("active", i === active);
    row.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(draft[CRITERIA[i].key] === Number(b.dataset.v))));
  });
  const done = Object.keys(state.labels).length;
  $("where").textContent = "item " + (pos + 1) + " of " + ITEMS.length + (state.labels[ITEMS[pos].id] ? " (rated)" : "");
  $("counts").textContent = done + " of " + ITEMS.length + " rated" + (state.reviewer ? " as " + state.reviewer : "");
  $("progress").style.width = (100 * done / ITEMS.length) + "%";
  $("reviewer").value = state.reviewer || "";
}
function commit() {
  if (!CRITERIA.every(c => draft[c.key])) { say("Rate all four rows first (or press Skip)."); return false; }
  state.labels[ITEMS[pos].id] = { scores: Object.assign({}, draft), note: $("note").value.trim(), at: new Date().toISOString() };
  save(); return true;
}
function go(delta) { pos = Math.max(0, Math.min(ITEMS.length - 1, pos + delta)); save(); show(); }

$("next").addEventListener("click", () => { if (commit()) { if (pos < ITEMS.length - 1) go(1); else { paint(); say("That was the last item. Press Download labels."); } } });
$("prev").addEventListener("click", () => go(-1));
$("skip").addEventListener("click", () => { delete state.labels[ITEMS[pos].id]; save(); if (pos < ITEMS.length - 1) go(1); else paint(); });
$("reviewer").addEventListener("input", e => { state.reviewer = e.target.value.trim(); save(); paint(); });
$("reset").addEventListener("click", () => { if (confirm("Delete all ratings stored in this browser for this queue?")) { state = { reviewer: state.reviewer, labels: {}, pos: 0 }; pos = 0; save(); show(); } });
$("download").addEventListener("click", () => {
  const who = (state.reviewer || "").trim();
  if (!/^[A-Za-z0-9._-]{1,40}$/.test(who)) { say("Enter a reviewer id first (letters, digits, . _ -)."); return; }
  const lines = ITEMS.filter(it => state.labels[it.id]).map(it => JSON.stringify({
    id: it.id, reviewer: who, scores: state.labels[it.id].scores, note: state.labels[it.id].note, at: state.labels[it.id].at,
    queue: DATA.queue_id, rubric: DATA.rubric_version }));
  if (!lines.length) { say("Nothing rated yet."); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], { type: "application/x-ndjson" }));
  a.download = "labels-" + who + ".jsonl"; document.body.appendChild(a); a.click(); a.remove();
  say(lines.length + " labels downloaded as labels-" + who + ".jsonl. Import them with: python -m eval.human_review import <file>");
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (/^[1-5]$/.test(e.key)) { draft[CRITERIA[active].key] = Number(e.key); active = Math.min(active + 1, CRITERIA.length - 1); paint(); }
  else if (e.key === "Enter") { e.preventDefault(); $("next").click(); }
  else if (e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1);
});
build(); show();
</script>
</body>
</html>
"""
