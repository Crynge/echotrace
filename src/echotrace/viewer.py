"""A self-contained HTML timeline for a trace. No server, no CDN: one file you can attach to a PR."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .model import Trace

_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ · Echotrace</title>
<style>
:root{--bg:#0b1020;--panel:#131a2e;--line:#232c47;--text:#e6e9f2;--muted:#8b93a7;--llm:#7c5cff;--tool:#22d3ee;--step:#f59e0b;--http:#64748b;--run:#22c55e;--err:#ef4444}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;background:var(--bg);color:var(--text)}
header{padding:20px 24px;border-bottom:1px solid var(--line)}h1{margin:0;font-size:20px}.sub{color:var(--muted);font-size:13px;margin-top:4px}
.stats{display:flex;gap:12px;flex-wrap:wrap;padding:16px 24px}.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}
.stat b{display:block;font-size:20px}.stat span{color:var(--muted);font-size:12px}
main{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:16px;padding:0 24px 24px}
.tl{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px 0;overflow:hidden}
.row{display:grid;grid-template-columns:260px 1fr;align-items:center;padding:4px 12px;cursor:pointer;font-size:13px}
.row:hover,.row.sel{background:#1b2440}.name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kind{display:inline-block;font-size:10px;font-weight:700;text-transform:uppercase;padding:1px 6px;border-radius:4px;margin-right:6px;color:#0b1020}
.track{position:relative;height:16px}.bar{position:absolute;height:12px;top:2px;border-radius:3px;min-width:2px}
.detail{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;overflow:auto;max-height:80vh}
.detail h2{font-size:15px;margin:0 0 8px}pre{background:var(--bg);padding:10px;border-radius:8px;overflow:auto;font-size:12px;white-space:pre-wrap;word-break:break-word}
.attrs{font-size:12px;color:var(--muted)}.err{color:var(--err)}
@media(max-width:900px){main{grid-template-columns:1fr}.row{grid-template-columns:160px 1fr}}
</style></head><body>
<header><h1>__TITLE__</h1><div class="sub" id="sub"></div></header>
<div class="stats" id="stats"></div>
<main><div class="tl" id="tl"></div><div class="detail" id="detail"><div class="sub">Select a span to see its input and output.</div></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const T=JSON.parse(document.getElementById('data').textContent);
const C={llm:'var(--llm)',tool:'var(--tool)',step:'var(--step)',http:'var(--http)',run:'var(--run)',retrieval:'var(--tool)'};
const spans=T.spans;const t0=Math.min(...spans.map(s=>s.start));const t1=Math.max(...spans.map(s=>s.end||s.start));const total=Math.max(t1-t0,0.001);
const byParent={};spans.forEach(s=>{(byParent[s.parent_id]=byParent[s.parent_id]||[]).push(s)});
Object.values(byParent).forEach(a=>a.sort((x,y)=>x.start-y.start));
const order=[];(function walk(pid,depth){(byParent[pid]||[]).forEach(s=>{order.push([s,depth]);walk(s.id,depth+1)})})(null,0);
spans.filter(s=>s.parent_id&&!spans.some(p=>p.id===s.parent_id)).forEach(s=>order.push([s,0]));
document.getElementById('sub').textContent=new Date(T.created*1000).toLocaleString()+' · trace '+T.id+(T.metadata.replay_of?' · replay of '+T.metadata.replay_of:'');
const x=T.totals;const stat=(v,l)=>`<div class="stat"><b>${v}</b><span>${l}</span></div>`;
document.getElementById('stats').innerHTML=stat((x.duration_ms/1000).toFixed(2)+'s','duration')+stat(x.llm_calls,'LLM calls')+stat(x.tool_calls,'tool calls')
+stat((x.input_tokens+x.output_tokens).toLocaleString(),'tokens')+stat(x.cost_usd==null?'n/a':'$'+x.cost_usd.toFixed(4),'cost')+stat(x.errors,'errors');
const tl=document.getElementById('tl');
order.forEach(([s,d])=>{const r=document.createElement('div');r.className='row';
const n=document.createElement('div');n.className='name';n.style.paddingLeft=(d*14)+'px';
const k=document.createElement('span');k.className='kind';k.style.background=s.error?'var(--err)':C[s.kind];k.textContent=s.kind;
n.append(k,document.createTextNode(s.name+(s.attributes.replayed?' ↺':'')));
const tr=document.createElement('div');tr.className='track';const b=document.createElement('div');b.className='bar';
b.style.left=((s.start-t0)/total*100)+'%';b.style.width=(((s.end||s.start)-s.start)/total*100)+'%';b.style.background=s.error?'var(--err)':C[s.kind];
b.title=s.duration_ms+' ms';tr.append(b);r.append(n,tr);r.onclick=()=>{document.querySelectorAll('.row').forEach(e=>e.classList.remove('sel'));r.classList.add('sel');show(s)};tl.append(r)});
function show(s){const d=document.getElementById('detail');d.innerHTML='';const h=document.createElement('h2');h.textContent=s.kind+' · '+s.name;d.append(h);
const a=document.createElement('div');a.className='attrs';const attrs={...s.attributes};delete attrs.http;
a.textContent=s.duration_ms+' ms · '+Object.entries(attrs).filter(([k,v])=>v!==null&&typeof v!=='object').map(([k,v])=>k+'='+v).join(' · ');d.append(a);
if(s.error){const e=document.createElement('p');e.className='err';e.textContent=s.error;d.append(e)}
for(const [label,val] of [['Input',s.input],['Output',s.output]]){if(val==null)continue;const l=document.createElement('h2');l.textContent=label;const p=document.createElement('pre');
p.textContent=typeof val==='string'?val:JSON.stringify(val,null,2);d.append(l,p)}}
</script></body></html>"""


def render_html(trace: Trace) -> str:
    data = json.dumps(trace.to_dict(), default=str).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", html.escape(trace.name)).replace("__DATA__", data)


def write_html(trace: Trace, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(trace), encoding="utf-8")
    return p
