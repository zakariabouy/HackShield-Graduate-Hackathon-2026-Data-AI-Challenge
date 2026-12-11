"""Evidence graph: the decision, its reasons and fraud signals, what they cite, and the files behind.

Display only. It draws what the pipeline already produced (``decision`` and the full
EvidenceStore) and computes nothing: an edge exists because a reason or a fraud signal lists
that evidence id or clause id. Clicking a node highlights everything it is linked to.
"""

from __future__ import annotations

import json

NODE_H, GAP, HEAD, DETAIL = 46, 8, 32, 112
ICON = {"form": "📝", "contract": "📄", "pdf": "🧾", "image": "📷", "audio": "🎙️"}


def build(decision: dict, full: dict, decision_label: str, route_label: str, tone: str) -> dict:
    """Nodes in four columns and the edges between them."""
    evidences = {e["evidence_id"]: e for e in full["evidences"]}
    clauses = {c["clause_id"]: c for c in full["clauses"]}
    nodes: dict[str, dict] = {}
    edges: list[tuple[str, str]] = []

    def add(nid, col, kind, title, text="", meta=""):
        nodes.setdefault(nid, {"id": nid, "col": col, "kind": kind, "title": title, "text": text, "meta": meta})
        return nid

    def source_of(ev: dict) -> str:
        name = ev["source_ref"].split("#", 1)[0] or ev["source_type"]
        return add("src:" + name, 3, "source", f'{ICON.get(ev["source_type"], "•")} {name}',
                   f'Source file read by the {ev["produced_by"].replace("_", " ")}.', ev["source_type"])

    def cite(parent: str, cid: str):
        if cid in evidences:
            ev = evidences[cid]
            add(cid, 2, "evidence", cid, ev["claim"], f'{ev["source_ref"]} · confidence {ev["confidence"]:.2f}')
            edges.append((parent, cid))
            edges.append((cid, source_of(ev)))
        elif cid in clauses:
            cl = clauses[cid]
            add(cid, 2, "clause", f'{cid} · {cl["title"]}', cl["text"], f'contract clause · retrieval score {cl["score"]:.2f}')
            edges.append((parent, cid))
            edges.append((cid, add("src:contract", 3, "source", "📄 auto-policy.md", "The insurance contract, one chunk per clause.",
                                   "contract")))

    amount = ""
    if decision.get("eligible_amount_eur") is not None and decision["decision"] == "covered":
        amount = f' · {decision["eligible_amount_eur"]:,.0f} EUR'
    root = add("decision", 0, "decision", decision_label + amount, decision.get("explanation", ""),
               f'{route_label} · fraud score {decision["fraud_score"]:.2f} ({decision["fraud_risk"]})')
    nodes[root]["tone"] = tone
    for n, r in enumerate(decision["reasons"]):
        rid = add(f"reason:{n}", 1, "reason", r["code"].replace("_", " ").capitalize(), r["text"], "reason of the decision")
        edges.append((root, rid))
        for cid in r["citations"]:
            cite(rid, cid)
    for n, s in enumerate(full["fraud"]["signals"]):
        sid = add(f"signal:{n}", 1, "signal", f'+{s["weight"]:.2f} {s["code"].replace("_", " ")}', s["description"],
                  f'fraud signal · weight {s["weight"]:.2f}')
        edges.append((root, sid))
        for cid in s["evidence_ids"]:
            cite(sid, cid)
    edges = list(dict.fromkeys(edges))
    shown = sum(n["kind"] == "evidence" for n in nodes.values())
    return {"nodes": list(nodes.values()), "edges": edges, "unused": len(evidences) - shown}


def height(graph: dict) -> int:
    tallest = max(sum(n["col"] == c for n in graph["nodes"]) for c in range(4))
    return HEAD + max(tallest, 2) * (NODE_H + GAP) + DETAIL + 16


def render(graph: dict) -> str:
    """A self-contained HTML page (no network access) for ``st.iframe``."""
    data = json.dumps(graph, ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__DATA__", data).replace("__NODE_H__", str(NODE_H)).replace("__GAP__", str(GAP)) \
        .replace("__HEAD__", str(HEAD))


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box} html,body{margin:0;padding:0;background:#fff;color:#14193A;
  font-family:"Source Sans Pro","Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif;font-size:14px}
#wrap{position:relative;width:100%}
#cols{position:absolute;left:0;right:0;top:0;display:flex;font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;color:#5B6380;font-weight:600}
#cols div{position:absolute;top:6px}
svg{position:absolute;left:0;top:0;pointer-events:none}
path{fill:none;stroke:#C3CAE3;stroke-width:1.6;transition:stroke .15s,opacity .15s}
path.on{stroke:#00008F;stroke-width:2.4} path.dim{opacity:.18}
.n{position:absolute;height:__NODE_H__px;border:1px solid #D9DEED;border-radius:10px;background:#fff;padding:6px 10px;cursor:pointer;
   overflow:hidden;transition:opacity .15s,box-shadow .15s,border-color .15s;display:flex;flex-direction:column;justify-content:center}
.n:hover{border-color:#00008F} .n.dim{opacity:.25} .n.on{border-color:#00008F;box-shadow:0 0 0 2px rgba(0,0,143,.18)}
.n.sel{box-shadow:0 0 0 3px rgba(0,0,143,.45)}
.n b{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:13.5px}
.n span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:12px;color:#5B6380}
.n.decision{background:#00008F;border-color:#00008F;color:#fff;height:auto;min-height:74px;padding:10px 12px}
.n.decision b{font-size:15px;white-space:normal;line-height:1.2;margin-bottom:4px} .n.decision span{color:#D5DAF7;white-space:normal}
.n.decision.ok{background:#1A7F4B;border-color:#1A7F4B} .n.decision.bad,.n.decision.alert{background:#B3261E;border-color:#B3261E}
.n.decision.warn{background:#B25E00;border-color:#B25E00} .n.decision.skip{background:#5B6380;border-color:#5B6380}
.n.reason{border-left:5px solid #00008F} .n.signal{border-left:5px solid #B3261E;background:#FFF8F7}
.n.clause{border-left:5px solid #1F3FD0;background:#F6F7FD} .n.evidence b{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#00008F}
.n.source{background:#F3F5FB}
#detail{position:absolute;left:0;right:0;border:1px solid #BFC7EE;background:#F6F7FD;border-radius:10px;padding:8px 14px;height:104px;overflow:auto}
#detail b{font-size:14.5px} #detail p{margin:4px 0 0 0;line-height:1.45} #detail small{color:#5B6380;overflow-wrap:anywhere}
#detail .hint{color:#5B6380}
</style></head><body><div id="wrap"><div id="cols"></div><svg id="svg"></svg><div id="nodes"></div><div id="detail"></div></div>
<script>
const G = __DATA__, NODE_H = __NODE_H__, GAP = __GAP__, HEAD = __HEAD__;
const COLS = ["Decision", "Why", "Cited evidence and clauses", "Source files"];
const FRAC = [0, 0.21, 0.47, 0.8], WFRAC = [0.17, 0.22, 0.29, 0.20];
const wrap = document.getElementById("wrap"), svg = document.getElementById("svg"), box = document.getElementById("nodes"),
      detail = document.getElementById("detail"), cols = document.getElementById("cols");
const by = {}; G.nodes.forEach(n => by[n.id] = n);
const out = {}, inn = {}; G.edges.forEach(([a, b]) => { (out[a] = out[a] || []).push(b); (inn[b] = inn[b] || []).push(a); });
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
let selected = null;
function reach(id, map, seen) { (map[id] || []).forEach(x => { if (!seen.has(x)) { seen.add(x); reach(x, map, seen); } }); return seen; }
function hint() {
  detail.innerHTML = '<span class="hint">Click any box to follow the decision to its proof: what it relies on is highlighted, the rest fades.' +
    (G.unused > 0 ? " " + G.unused + " more pieces of evidence were collected and not needed for this decision." : "") + "</span>";
}
function select(id) {
  selected = selected === id ? null : id;
  const on = selected ? new Set([selected, ...reach(selected, out, new Set()), ...reach(selected, inn, new Set())]) : null;
  document.querySelectorAll(".n").forEach(el => { el.classList.toggle("dim", !!on && !on.has(el.dataset.id));
    el.classList.toggle("on", !!on && on.has(el.dataset.id)); el.classList.toggle("sel", el.dataset.id === selected); });
  document.querySelectorAll("path").forEach(p => { const hit = !!on && on.has(p.dataset.a) && on.has(p.dataset.b);
    p.classList.toggle("on", hit); p.classList.toggle("dim", !!on && !hit); });
  if (!selected) return hint();
  const n = by[selected];
  detail.innerHTML = "<b>" + esc(n.title) + "</b><p dir='auto'>" + esc(n.text) + "</p><small>" + esc(n.meta) + "</small>";
}
function draw() {
  const W = wrap.clientWidth, pos = {}, count = [0, 0, 0, 0];
  const tallest = Math.max(...[0, 1, 2, 3].map(c => G.nodes.filter(n => n.col === c).length));
  const bodyH = Math.max(tallest, 2) * (NODE_H + GAP);
  box.innerHTML = ""; cols.innerHTML = "";
  COLS.forEach((t, c) => { const d = document.createElement("div"); d.textContent = t; d.style.left = FRAC[c] * W + "px"; cols.appendChild(d); });
  G.nodes.forEach(n => {
    const k = G.nodes.filter(m => m.col === n.col).length, i = count[n.col]++;
    const h = n.kind === "decision" ? 104 : NODE_H;
    const y = HEAD + (bodyH - (k * (NODE_H + GAP) - GAP)) / 2 + i * (NODE_H + GAP) - (n.kind === "decision" ? (h - NODE_H) / 2 : 0);
    const x = FRAC[n.col] * W, w = WFRAC[n.col] * W;
    pos[n.id] = {x, y, w, h};
    const el = document.createElement("div");
    el.className = "n " + n.kind + (n.tone ? " " + n.tone : ""); el.dataset.id = n.id;
    el.style.cssText = "left:" + x + "px;top:" + y + "px;width:" + w + "px" + (n.kind === "decision" ? ";height:" + h + "px" : "");
    el.innerHTML = "<b>" + esc(n.title) + "</b><span dir='auto'>" + esc(n.kind === "decision" ? n.meta : n.text) + "</span>";
    el.title = n.text; el.onclick = e => { e.stopPropagation(); select(n.id); };
    box.appendChild(el);
  });
  const H = HEAD + bodyH + 8;
  svg.setAttribute("width", W); svg.setAttribute("height", H);
  svg.innerHTML = G.edges.map(([a, b]) => { const p = pos[a], q = pos[b]; if (!p || !q) return "";
    const x1 = p.x + p.w, y1 = p.y + p.h / 2, x2 = q.x, y2 = q.y + q.h / 2, m = (x1 + x2) / 2;
    return '<path data-a="' + esc(a) + '" data-b="' + esc(b) + '" d="M' + x1 + " " + y1 + " C" + m + " " + y1 + "," + m + " " + y2 + "," + x2 + " " + y2 + '"/>'; }).join("");
  detail.style.top = H + "px"; wrap.style.height = (H + 112) + "px";
  const keep = selected; selected = null; if (keep) select(keep); else hint();
}
wrap.onclick = () => { if (selected) select(selected); };
window.addEventListener("resize", draw); draw();
</script></body></html>"""
