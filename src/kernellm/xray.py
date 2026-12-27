"""Zero-dependency self-contained HTML X-Ray Inspector for KerneLLM databases."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .store import KernelStore


def build_xray_html(
    db_path: str | Path,
    *,
    eval_json_path: str | Path | None = None,
    out_path: str | Path = "xray.html",
) -> Path:
    """Export an interactive single-file HTML X-Ray Inspector for Disk, RAM, Causal Graph, and Eval."""
    out = Path(out_path)
    if str(db_path) != ":memory:":
        db_p = Path(db_path)
        if db_p.exists() and out.exists():
            try:
                if os.path.samefile(out, db_p):
                    raise ValueError(f"Refusing to overwrite input SQLite database with X-Ray HTML: {out}")
            except OSError:
                pass
        # Also block overwriting the DB path or its SQLite WAL/SHM sidecar files (including case-variant paths)
        db_res = str(db_p.resolve())
        out_res = str(out.resolve())
        if out_res.lower() in {db_res.lower(), (db_res + "-wal").lower(), (db_res + "-shm").lower()}:
            raise ValueError(f"Refusing to overwrite input SQLite database or sidecar with X-Ray HTML: {out}")
    store = KernelStore(db_path, read_only=True)
    try:
        runs = [r.model_dump() for r in store.list_runs()]
        events = store.list_all_events()
        axes_map = store.get_axes_map([e.id for e in events])
        edges = [e.model_dump() for e in store.get_all_edges()]

        nodes: list[dict[str, Any]] = []
        for ev in events:
            ax = axes_map.get(ev.id)
            nodes.append(
                {
                    "id": ev.id,
                    "handle": ev.handle,
                    "run_id": ev.run_id,
                    "kind": ev.kind.value,
                    "tool_name": ev.tool_name,
                    "token_count": ev.token_count,
                    "entities": ev.entities,
                    "content": ev.content,
                    "role": ax.epistemic_kind.value if ax else "UNKNOWN",
                    "authority": ax.authority.value if ax else "UNKNOWN",
                    "scope": ax.scope.value if ax else "UNKNOWN",
                    "reconstructibility": round(ax.reconstructibility, 3) if ax else 0.0,
                    "state_delta": round(ax.state_delta, 3) if ax else 0.0,
                    "in_ram": ax.in_ram if ax else False,
                    "access_count": ax.access_count if ax else 0,
                }
            )
    finally:
        store.close()

    eval_data: list[dict[str, Any]] = []
    if eval_json_path is not None:
        ep = Path(eval_json_path)
        if not ep.is_file():
            raise FileNotFoundError(f"Eval JSON file not found: {ep}")
        eval_data = json.loads(ep.read_text(encoding="utf-8"))
        if not isinstance(eval_data, list):
            raise ValueError(f"Eval JSON must be a list of case objects: {ep}")

    payload = {
        "db_name": Path(db_path).name,
        "runs": runs,
        "nodes": nodes,
        "edges": edges,
        "eval": eval_data,
    }
    data_json = (
        json.dumps(payload, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    html = _TEMPLATE.replace("__XRAY_DATA__", data_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KerneLLM — X-Ray Inspector</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131824; --panel2: #1a2132; --border: #263147;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #60a5fa; --green: #34d399;
    --amber: #fbbf24; --red: #f87171; --purple: #a78bfa; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  header { padding: 18px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  header .sub { color: var(--muted); font-size: 13px; }
  main { padding: 20px 24px; max-width: 1480px; margin: 0 auto; display: grid; gap: 18px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi .lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 4px; }
  .kpi .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .card h2 { margin: 0 0 12px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }
  .grid2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }
  @media (max-width: 980px) { .grid2 { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  tr:hover td { background: rgba(96, 165, 250, 0.06); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .b-DECISION { background: rgba(52,211,153,.15); color: var(--green); }
  .b-REJECTION, .b-CONTRADICTS { background: rgba(248,113,113,.18); color: var(--red); }
  .b-CORRECTION, .b-SUPERSEDES { background: rgba(251,191,36,.16); color: var(--amber); }
  .b-OPEN_THREAD, .b-DEPENDS_ON { background: rgba(167,139,250,.18); color: var(--purple); }
  .b-FACT, .b-CONTINUES { background: rgba(96,165,250,.15); color: var(--accent); }
  .b-MUTATION { background: rgba(34,211,238,.15); color: var(--cyan); }
  .b-SCAFFOLDING { background: rgba(139,155,180,.14); color: var(--muted); }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
  .btn { background: var(--panel2); border: 1px solid var(--border); color: var(--text); padding: 5px 10px;
         border-radius: 7px; font-size: 12px; cursor: pointer; }
  .btn.active { border-color: var(--accent); color: var(--accent); }
  .list { max-height: 460px; overflow: auto; display: flex; flex-direction: column; gap: 6px; }
  .node-row { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; cursor: pointer; }
  .node-row:hover, .node-row.sel { border-color: var(--accent); }
  .node-top { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; font-size: 12px; }
  .preview { color: var(--muted); font-size: 12px; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  pre { background: #090c12; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
        white-space: pre-wrap; word-break: break-word; font-size: 12px; max-height: 300px; overflow: auto; margin: 8px 0 0 0; }
  .eval-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }
  @media (max-width: 980px) { .eval-grid { grid-template-columns: 1fr; } }
  .arm { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .arm h4 { margin: 0 0 6px 0; font-size: 12px; color: var(--muted); }
  .arm-body { font-size: 12.5px; white-space: pre-wrap; max-height: 260px; overflow: auto; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<header>
  <div>
    <h1>KerneLLM — X-Ray Inspector</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="sub">Zero LLM Prose · Disk ↔ RAM ↔ L1 Cache</div>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="card" id="eval-section" style="display:none">
    <h2>Behavioral Continuity A/B/C Proof (Full Oracle vs KerneLLM L1 vs Token-Matched Recency Tail)</h2>
    <div id="eval-body"></div>
  </section>
  <section class="card">
    <h2>Run Compression &amp; L1 Cache Curve</h2>
    <div id="chart-wrap"></div>
    <table id="runs-table" style="margin-top:12px"></table>
  </section>
  <section class="grid2">
    <div class="card">
      <h2>Memory Explorer (Disk &amp; RAM)</h2>
      <div class="controls" id="filters"></div>
      <div class="list" id="node-list"></div>
    </div>
    <div class="card">
      <h2>Node Inspector &amp; Causal Edges</h2>
      <div id="detail">Click any event on the left to inspect its exact verbatim Disk payload, intrinsic axes, and causal edges.</div>
    </div>
  </section>
</main>
<script>
const DATA = __XRAY_DATA__;
const nodeById = Object.fromEntries(DATA.nodes.map(n => [n.id, n]));
const ramNodes = DATA.nodes.filter(n => n.in_ram);
const contradictions = DATA.edges.filter(e => e.relation === 'CONTRADICTS');
const depends = DATA.edges.filter(e => e.relation === 'DEPENDS_ON');
const totalRaw = DATA.nodes.reduce((a, n) => a + n.token_count, 0);
const maxL1 = Math.max(0, ...DATA.runs.map(r => r.l1_tokens));
const meanL1 = DATA.runs.length ? Math.round(DATA.runs.reduce((a, r) => a + r.l1_tokens, 0) / DATA.runs.length) : 0;

document.getElementById('subtitle').textContent =
  `DB: ${DATA.db_name} · ${DATA.runs.length} Runs · ${DATA.nodes.length} Disk events`;

const kpis = [
  ['Disk Events', DATA.nodes.length, `${totalRaw.toLocaleString()} raw tokens`],
  ['Active RAM', ramNodes.length, `${Math.round(100 * (1 - ramNodes.length / Math.max(1, DATA.nodes.length)))}% offloaded to Disk`],
  ['Mean / Max L1', `${meanL1.toLocaleString()} / ${maxL1.toLocaleString()}`, `${(totalRaw / Math.max(1, maxL1)).toFixed(1)}× peak compression`],
  ['Causal Edges', DATA.edges.length, `${depends.length} DEPENDS_ON · ${contradictions.length} CONTRADICTS`],
];
document.getElementById('kpis').innerHTML = kpis.map(([l, v, s]) =>
  `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`
).join('');

// SVG compression chart
if (DATA.runs.length > 0) {
  let cum = 0;
  const pts = DATA.runs.map(r => {
    const row = { run: r.run_id, raw: cum, l1: r.l1_tokens };
    cum += DATA.nodes.filter(n => n.run_id === r.run_id).reduce((a, n) => a + n.token_count, 0);
    return row;
  });
  const W = 900, H = 170, pad = 34;
  const maxY = Math.max(1000, ...pts.map(p => Math.max(p.raw, p.l1)));
  const x = i => pad + (i / Math.max(1, pts.length - 1)) * (W - 2 * pad);
  const y = v => H - pad - (v / maxY) * (H - 2 * pad);
  const pathRaw = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.raw).toFixed(1)}`).join(' ');
  const pathL1 = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.l1).toFixed(1)}`).join(' ');
  document.getElementById('chart-wrap').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:190px;background:#090c12;border:1px solid var(--border);border-radius:8px">
      <path d="${pathRaw}" fill="none" stroke="#f87171" stroke-width="2.5" />
      <path d="${pathL1}" fill="none" stroke="#34d399" stroke-width="2.5" />
      ${pts.map((p, i) => `<circle cx="${x(i)}" cy="${y(p.l1)}" r="3.5" fill="#34d399"/>`).join('')}
      <text x="${pad}" y="18" fill="#f87171" font-size="11">Raw Cumulative Tokens (max ${maxY.toLocaleString()})</text>
      <text x="${pad + 270}" y="18" fill="#34d399" font-size="11">KerneLLM L1 Cache (max ${maxL1.toLocaleString()})</text>
    </svg>`;

  document.getElementById('runs-table').innerHTML =
    `<thead><tr><th>Run</th><th>L1 Tokens</th><th>Verbatim / Ptr</th><th>RAM</th><th>MMU (ms)</th><th>Trigger Prompt</th></tr></thead><tbody>` +
    DATA.runs.map(r => `<tr>
      <td class="mono">run_${r.run_id}</td>
      <td class="mono">${r.l1_tokens.toLocaleString()}</td>
      <td class="mono">${r.l1_verbatim_count} / ${r.l1_pointer_count}</td>
      <td class="mono">${r.ram_size_at_start}</td>
      <td class="mono">${Math.round(r.mmu_latency_ms)}</td>
      <td>${escapeHtml(r.trigger_prompt.slice(0, 90))}</td>
    </tr>`).join('') + `</tbody>`;
}

// Eval section
if (DATA.eval && DATA.eval.length > 0) {
  document.getElementById('eval-section').style.display = 'block';
  document.getElementById('eval-body').innerHTML = DATA.eval.map(c => `
    <div style="margin-bottom:16px;padding-bottom:14px;border-bottom:1px solid var(--border)">
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center">
        <div><strong>${escapeHtml(c.case_id)}</strong> — <span style="color:var(--muted)">${escapeHtml(c.description)}</span></div>
        <div>
          <span class="badge b-DECISION">${Number(c.compression_ratio).toFixed(1)}× compression (${Number(c.l1_tokens).toLocaleString()} vs ${Number(c.oracle_tokens).toLocaleString()} tok)</span>
          <span class="badge ${c.head_to_head === 'L1_BETTER' ? 'b-DECISION' : c.head_to_head === 'TIE' ? 'b-FACT' : 'b-REJECTION'}">Verdict: ${escapeHtml(c.head_to_head)}</span>
        </div>
      </div>
      <div style="margin-top:6px;font-size:12.5px">Prompt: <span class="mono">${escapeHtml(c.prompt)}</span></div>
      <div style="margin-top:4px;font-size:12px;color:var(--muted)">
        Calibrated Judge (gemini-decision-2): L1 match Oracle = <strong style="color:var(--green)">${(Number(c.l1_matches_oracle)*100).toFixed(1)}%</strong> ·
        Recency Tail match Oracle = <strong style="color:var(--amber)">${(Number(c.tail_matches_oracle)*100).toFixed(1)}%</strong> ·
        L1 faithful = ${(Number(c.l1_no_hallucination)*100).toFixed(1)}% · MMU = ${Number(c.mmu_latency_ms).toFixed(1)}ms
      </div>
      <div class="eval-grid">
        <div class="arm"><h4>ORACLE (${Number(c.oracle_tokens).toLocaleString()} tok)</h4><div class="arm-body">${escapeHtml(c.oracle_answer)}</div></div>
        <div class="arm" style="border-color:var(--green)"><h4>KERNELLM L1 (${Number(c.l1_tokens).toLocaleString()} tok · ${Number(c.l1_verbatim_count)}V/${Number(c.l1_pointer_count)}P)</h4><div class="arm-body">${escapeHtml(c.l1_answer)}</div></div>
        <div class="arm"><h4>RECENCY TAIL (${Number(c.tail_tokens).toLocaleString()} tok)</h4><div class="arm-body">${escapeHtml(c.tail_answer)}</div></div>
      </div>
    </div>`).join('');
}

// Memory Explorer
let currentFilter = 'RAM_SEMANTIC';
const filterDefs = [
  ['RAM_SEMANTIC', `Semantic RAM (${DATA.nodes.filter(n => n.in_ram && n.kind !== 'tool_unit').length})`],
  ['RAM_ALL', `All RAM (${ramNodes.length})`],
  ['CONTRADICTS', `Contradictions (${contradictions.length})`],
  ['DISK_ALL', `All Disk (${DATA.nodes.length})`],
];
function renderFilters() {
  document.getElementById('filters').innerHTML = filterDefs.map(([k, lbl]) =>
    `<button class="btn ${currentFilter === k ? 'active' : ''}" onclick="setFilter('${k}')">${lbl}</button>`
  ).join('');
}
window.setFilter = function(f) { currentFilter = f; renderFilters(); renderNodes(); };

let selectedId = null;
function renderNodes() {
  let list = DATA.nodes;
  if (currentFilter === 'RAM_SEMANTIC') list = DATA.nodes.filter(n => n.in_ram && n.kind !== 'tool_unit');
  else if (currentFilter === 'RAM_ALL') list = ramNodes;
  else if (currentFilter === 'CONTRADICTS') {
    const ids = new Set(contradictions.flatMap(e => [e.src_id, e.dst_id]));
    list = DATA.nodes.filter(n => ids.has(n.id));
  }
  document.getElementById('node-list').innerHTML = list.map(n => `
    <div class="node-row ${selectedId === n.id ? 'sel' : ''}" onclick="selectNode(${Number(n.id)})">
      <div class="node-top">
        <span class="mono"><strong>${escapeHtml(n.handle)}</strong></span>
        <span class="mono" style="color:var(--muted)">run_${Number(n.run_id)}</span>
        <span class="badge b-${escapeHtml(n.role)}">${escapeHtml(n.role)}</span>
        <span style="color:var(--muted)">${escapeHtml(n.authority)}</span>
        <span style="color:var(--muted)">rec=${Number(n.reconstructibility)}</span>
        <span class="mono" style="margin-left:auto;color:var(--muted)">${Number(n.token_count)} tok ${n.in_ram ? '· RAM' : '· DISK'}</span>
      </div>
      <div class="preview">${escapeHtml(n.content.slice(0, 140).replace(/\\n/g, ' '))}</div>
    </div>`).join('');
}

window.selectNode = function(id) {
  selectedId = id;
  renderNodes();
  const n = nodeById[id];
  const outEdges = DATA.edges.filter(e => e.src_id === id);
  const inEdges = DATA.edges.filter(e => e.dst_id === id);
  document.getElementById('detail').innerHTML = `
    <div class="node-top">
      <strong class="mono" style="font-size:15px">${escapeHtml(n.handle)}</strong>
      <span class="badge b-${escapeHtml(n.role)}">${escapeHtml(n.role)}</span>
      <span class="badge b-FACT">${escapeHtml(n.authority)}</span>
      <span class="badge b-SCAFFOLDING">${escapeHtml(n.scope)}</span>
      <span class="mono" style="color:var(--muted)">rec=${Number(n.reconstructibility)} · delta=${Number(n.state_delta)} · ${n.in_ram ? 'IN RAM' : 'DISK ONLY'}</span>
    </div>
    <div style="margin-top:8px;font-size:12px;color:var(--muted)">Entities: <span class="mono">${escapeHtml(n.entities.join(', ') || 'none')}</span></div>
    <pre>${escapeHtml(n.content)}</pre>
    <h3 style="font-size:12px;text-transform:uppercase;color:var(--muted);margin:14px 0 6px 0">Outgoing Edges (${outEdges.length})</h3>
    ${outEdges.map(e => `<div style="font-size:12px;margin-bottom:4px"><span class="badge b-${escapeHtml(e.relation)}">${escapeHtml(e.relation)} p=${Number(e.probability).toFixed(2)}</span> → <a href="#" onclick="selectNode(${Number(e.dst_id)});return false" style="color:var(--accent)" class="mono">evt_${Number(e.dst_id)}</a> <span style="color:var(--muted)">${escapeHtml((nodeById[e.dst_id]?.content || '').slice(0, 70))}</span></div>`).join('') || '<div style="font-size:12px;color:var(--muted)">None</div>'}
    <h3 style="font-size:12px;text-transform:uppercase;color:var(--muted);margin:14px 0 6px 0">Incoming Edges (${inEdges.length})</h3>
    ${inEdges.map(e => `<div style="font-size:12px;margin-bottom:4px"><a href="#" onclick="selectNode(${Number(e.src_id)});return false" style="color:var(--accent)" class="mono">evt_${Number(e.src_id)}</a> <span class="badge b-${escapeHtml(e.relation)}">${escapeHtml(e.relation)} p=${Number(e.probability).toFixed(2)}</span> → <span class="mono">this</span></div>`).join('') || '<div style="font-size:12px;color:var(--muted)">None</div>'}
  `;
};

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

renderFilters();
renderNodes();
if (ramNodes.length) selectNode(ramNodes[ramNodes.length - 1].id);
</script>
</body>
</html>
"""
