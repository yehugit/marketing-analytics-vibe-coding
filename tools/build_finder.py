"""Build the question finder (docs/finder/index.html) from finder/questions.json."""
import html, json, pathlib
ROOT = pathlib.Path(__file__).parent.parent
Q = json.loads((ROOT / "finder" / "questions.json").read_text())
OUT = ROOT / "docs" / "finder"; OUT.mkdir(parents=True, exist_ok=True)
TITLES = {1:"Analytics with AI Assistants",2:"Marketing Data and Data Preparation",3:"Consumer Choice Models",4:"Regression and Market Response",5:"Prediction and Machine Learning",6:"Segmentation",7:"Positioning and Perceptual Maps",8:"Targeting and Personalization",9:"Customer Lifetime Value",10:"Product Design and Conjoint Analysis",11:"New Product Diffusion",12:"Pricing",13:"Advertising and Attribution",14:"Sales Promotions",15:"Distribution and Sales Force",16:"Experiments and A/B Testing",17:"Causal Inference from Observational Data",18:"Text Analytics",19:"Voice and Image Analytics",20:"Synthetic Respondents",21:"Marketing Mix Modeling"}
page = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What do you want to know? | Marketing Analytics with Vibe Coding</title><style>
:root{--ink:#1d2330;--muted:#5b6475;--line:#e3e6ec;--bg:#fafbfc;--accent:#2f5d8a;--warn:#a5481b}
*{box-sizing:border-box}body{margin:0;font:17px/1.6 Georgia,serif;color:var(--ink);background:var(--bg)}
header{background:#fff;border-bottom:1px solid var(--line);padding:14px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header a{color:var(--accent);text-decoration:none;font:15px system-ui,sans-serif}header .title{font-weight:600;font-size:16px}
main{max-width:1100px;margin:0 auto;padding:24px;display:grid;grid-template-columns:minmax(260px,380px) 1fr;gap:28px}
@media(max-width:820px){main{grid-template-columns:1fr}}
h1{grid-column:1/-1;margin:0;font-size:1.6em}.lead{grid-column:1/-1;margin:0;color:var(--muted)}
input{width:100%;font:16px system-ui,sans-serif;padding:9px 12px;border:1px solid var(--line);border-radius:8px;margin-bottom:12px}
.grp{font:600 12px system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:16px 0 6px}
.q{display:block;width:100%;text-align:left;background:#fff;border:1px solid var(--line);border-radius:8px;padding:9px 12px;margin:6px 0;font:15px/1.4 system-ui,sans-serif;color:var(--ink);cursor:pointer}
.q[aria-selected=true]{border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
#detail{background:#fff;border:1px solid var(--line);border-radius:12px;padding:22px 26px;align-self:start;position:sticky;top:16px}
#detail h2{margin:0 0 4px;font-size:1.35em}.ch{font:14px system-ui,sans-serif;color:var(--muted)}
#detail h3{font:600 13px system-ui,sans-serif;letter-spacing:.05em;text-transform:uppercase;color:var(--accent);margin:20px 0 6px}
.trap{border-left:3px solid var(--warn);padding:6px 12px;background:#fbf4f0}
.prompt{background:#f4f6f9;border-radius:8px;padding:12px 76px 12px 14px;margin:8px 0;font-size:15px;position:relative}
.prompt button{position:absolute;top:8px;right:8px;font:12px system-ui,sans-serif;border:1px solid var(--line);background:#fff;border-radius:6px;padding:3px 8px;cursor:pointer}
.tag{font:600 11px system-ui,sans-serif;color:#7a5200;background:#fdf1d8;border-radius:4px;padding:1px 6px;white-space:nowrap}
.note{font:13px system-ui,sans-serif;color:var(--muted)}ul{margin:4px 0;padding-left:1.2em}
</style><script src="/analytics.js" async></script>
</head><body><header><span class="title">Marketing Analytics with Vibe Coding</span>
<a href="../index.html">Home</a><a href="../exercises/index.html">Exercises</a></header><main>
<h1>What do you want to know?</h1><p class="lead">Pick the question you are trying to answer. You will see the data it takes, the methods that answer it, the trap to watch for, and prompts to start from. Questions marked Beyond the book are not covered in the book; they point to the chapters whose methods they build on.</p>
<div><input id="s" placeholder="Search questions, methods, or data" aria-label="Search"><div id="list"></div></div>
<section id="detail" aria-live="polite"></section></main>
<script>
const Q=__DATA__, T=__TITLES__;
const list=document.getElementById('list'), det=document.getElementById('detail'), s=document.getElementById('s');
const esc=t=>t.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function show(i){const q=Q[i];document.querySelectorAll('.q').forEach(b=>b.setAttribute('aria-selected',b.dataset.i==i));
 det.innerHTML=`<h2>${esc(q.q)}</h2><div class="ch">${q.beyond?'<span class="tag">Beyond the book</span> Builds on ':''}${q.ch.map(c=>`Chapter ${c}: ${T[c]}`).join(' &middot; ')}</div>
 <h3>Data you need</h3><ul>${q.data.map(d=>`<li>${esc(d)}</li>`).join('')}</ul>
 <h3>Methods</h3><ul>${q.methods.map(d=>`<li>${esc(d)}</li>`).join('')}</ul>
 <h3>Watch for</h3><div class="trap">${esc(q.trap)}</div>
 <h3>Prompts to start from</h3>${q.prompts.map(p=>`<div class="prompt"><button>Copy</button>${esc(p)}</div>`).join('')}
 <p class="note">Describe your own data to the assistant along with the prompt. Check every result before you report it.</p>`;
 det.querySelectorAll('.prompt button').forEach((b,k)=>b.onclick=()=>{navigator.clipboard.writeText(q.prompts[k]);b.textContent='Copied'});
 history.replaceState(null,'','#q'+i);}
function render(){const t=s.value.toLowerCase();let g='',h='';
 Q.forEach((q,i)=>{const hay=((q.beyond?'beyond the book ':'')+q.q+' '+q.methods.join(' ')+' '+q.data.join(' ')).toLowerCase();if(t&&!hay.includes(t))return;
  if(q.group!==g){g=q.group;h+=`<div class="grp">${esc(g)}</div>`}
  h+=`<button class="q" data-i="${i}">${esc(q.q)}${q.beyond?' <span class="tag">Beyond the book</span>':''}</button>`});
 list.innerHTML=h||'<p class="note">No question matches. Try a method or a kind of data.</p>';
 list.querySelectorAll('.q').forEach(b=>b.onclick=()=>show(+b.dataset.i));}
s.oninput=render;render();const m=location.hash.match(/^#q(\\d+)/);show(m?+m[1]:0);
</script></body></html>"""
(OUT / "index.html").write_text(page.replace("__DATA__", json.dumps(Q)).replace("__TITLES__", json.dumps(TITLES)))
print("wrote", OUT / "index.html", len(Q), "questions")
