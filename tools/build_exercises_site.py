"""Build the exercises web app (static HTML) from staging/exercises/*.md.

Run:  python tools/build_exercises_site.py   -> writes docs/exercises/
Preview: python -m http.server -d docs 8000
"""
import html, pathlib, re
import markdown

HERE = pathlib.Path(__file__).parent
SRC = HERE.parent / "exercises"
OUT = HERE.parent / "docs" / "exercises"
REPO = "https://github.com/yehugit/marketing-analytics-vibe-coding/tree/main"

CSS = """
:root{--ink:#1d2330;--muted:#5b6475;--line:#e3e6ec;--bg:#fafbfc;--accent:#2f5d8a;--warn:#a5481b}
*{box-sizing:border-box}body{margin:0;font:17px/1.6 Georgia,'Times New Roman',serif;color:var(--ink);background:var(--bg)}
header{background:#fff;border-bottom:1px solid var(--line);padding:14px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header a{color:var(--accent);text-decoration:none;font-family:system-ui,sans-serif;font-size:15px}
header .title{font-weight:600;color:var(--ink);font-size:16px}
main{max-width:820px;margin:0 auto;padding:28px 24px 80px}
h1{font-size:1.6em;line-height:1.25;margin:.2em 0 .6em}
.intro{color:var(--muted)}
.tools{font-family:system-ui,sans-serif;font-size:14px;display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}
.tools button,.tools a{border:1px solid var(--line);background:#fff;border-radius:6px;padding:6px 12px;cursor:pointer;color:var(--ink);text-decoration:none}
.tools button[aria-pressed=true]{background:var(--accent);color:#fff;border-color:var(--accent)}
.ex{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:14px 0}
.ex .n{font-family:system-ui,sans-serif;font-weight:600;color:var(--accent);font-size:14px}
.ex.planted .n{color:var(--warn)}
.badge{font-family:system-ui,sans-serif;font-size:12px;border:1px solid var(--warn);color:var(--warn);border-radius:999px;padding:1px 8px;margin-left:6px}
.ex label{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted);display:flex;gap:6px;align-items:center;margin-top:8px}
.ex.done{opacity:.6}
code{font-size:.85em;background:#f1f3f6;padding:1px 4px;border-radius:4px}
ol.toc{padding-left:1.2em}ol.toc li{margin:6px 0}ol.toc a{color:var(--accent);text-decoration:none}
.count{color:var(--muted);font-family:system-ui,sans-serif;font-size:13px}
"""

JS = """
const key='vibe-ex-'+document.body.dataset.ch;
const done=new Set(JSON.parse(localStorage.getItem(key)||'[]'));
document.querySelectorAll('.ex').forEach(ex=>{
  const cb=ex.querySelector('input');
  if(done.has(ex.id)){cb.checked=true;ex.classList.add('done')}
  cb.addEventListener('change',()=>{cb.checked?done.add(ex.id):done.delete(ex.id);
    ex.classList.toggle('done',cb.checked);localStorage.setItem(key,JSON.stringify([...done]))});
});
const btn=document.getElementById('planted');
btn&&btn.addEventListener('click',()=>{const on=btn.getAttribute('aria-pressed')!=='true';
  btn.setAttribute('aria-pressed',on);
  document.querySelectorAll('.ex').forEach(ex=>{ex.hidden=on&&!ex.classList.contains('planted')})});
"""

def page(title, body, ch=""):
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}</style><script src="/analytics.js" async></script>
</head><body data-ch="{ch}"><header><span class="title">Marketing Analytics with Vibe Coding</span>
<a href="../index.html">Home</a><a href="../finder/index.html">Question finder</a><a href="index.html">All chapters</a></header><main>{body}</main><script>{JS}</script></body></html>"""

def parse(md):
    lines = md.splitlines()
    title = re.sub(r"^#\s*", "", lines[0]).replace(": Exercises", "")
    intro, items, cur = [], [], None
    for ln in lines[1:]:
        m = re.match(r"^(\d+)\.\s+(.*)", ln)
        if m:
            cur = [int(m.group(1)), m.group(2)]; items.append(cur)
        elif cur and ln.strip():
            cur[1] += "\n" + ln.strip()
        elif not cur and ln.strip():
            intro.append(ln)
    return title, "\n".join(intro), items

def main():
    OUT.mkdir(exist_ok=True)
    toc = []
    for f in sorted(SRC.glob("ch*.md")):
        num, topic = re.match(r"ch(\d+)-(.+)\.md", f.name).groups()
        title, intro, items = parse(f.read_text())
        cards = []
        for n, text in items:
            planted = text.startswith("(Planted error.)")
            text = text.replace("(Planted error.) ", "", 1) if planted else text
            badge = '<span class="badge">Planted error</span>' if planted else ""
            cards.append(f'<div class="ex{" planted" if planted else ""}" id="e{n}"><div class="n">Exercise {n}{badge}</div>'
                         f'{markdown.markdown(text)}<label><input type="checkbox"> Done</label></div>')
        np = sum('class="ex planted"' in c for c in cards)
        body = (f"<h1>{html.escape(title)}</h1><div class='intro'>{markdown.markdown(intro)}</div>"
                f"<div class='tools'><button id='planted' aria-pressed='false'>Show planted errors only</button>"
                "</div>" + "".join(cards))
        name = f"ch{num}.html"
        (OUT / name).write_text(page(title, body, num))
        toc.append(f"<li><a href='{name}'>{html.escape(title)}</a> <span class='count'>{len(items)} exercises, {np} planted errors</span></li>")
    body = ("<h1>Exercises</h1><p class='intro'>The exercises for each chapter of the book. For each one, write your request to the "
            "assistant, run the code it returns, and check the result before reporting it. Tick exercises off as you finish them; "
            "your progress is saved in this browser.</p><ol class='toc'>" + "".join(toc) + "</ol>")
    (OUT / "index.html").write_text(page("Exercises", body))
    print(f"wrote {len(toc)} chapter pages to {OUT}")

if __name__ == "__main__":
    main()
