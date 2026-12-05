# Widget modules for Figures 7.1-7.4 from figures/fig7_maps.csv (written by python/ch07_main.py).
# Run from the chapter folder (positioning): python figures/widgets/gen.py
# Axis words on 7.2 follow the Python signs: everyday value at the top, premium at the bottom.
import csv, json
rows = list(csv.DictReader(open('figures/fig7_maps.csv')))
def js(v):
    if isinstance(v, bool): return 'true' if v else 'false'
    if isinstance(v, (int, float)): return repr(v)
    return "'" + str(v).replace("'", "\\'") + "'"
def obj(d): return '{' + ','.join(f'{k}:{js(v)}' for k, v in d.items()) + '}'
def arr(L): return '[' + ','.join(obj(d) for d in L) + ']'

# generic panel map: sources pts, panels, links
MAP_BODY = """({pts, panels, links, datum}) => { const x0 = 40, y0 = 96, pw = PW, ph = PH, gap = 40; return <svg viewBox='0 0 760 VH' role='img' aria-label='TITLE' fontSize='13'><text data-claude-text-id='title' x='40' y='30' fontSize='16' fontWeight='600' fill='var(--cds-text-primary)'>TITLE</text><text data-claude-text-id='subtitle' x='40' y='52' fill='var(--cds-text-secondary)'>SUBTITLE</text>{panels.map(p => { const ps = pts.filter(r => r.panel === p.slug); const xs = ps.map(r => r.x), ys = ps.map(r => r.y); const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys); const s = Math.min((pw - 120) / (xmax - xmin), (ph - 60) / (ymax - ymin)); const bx = x0 + p.order * (pw + gap), cx = bx + pw / 2 - s * (xmin + xmax) / 2, cy = y0 + ph / 2 + s * (ymin + ymax) / 2; const X = v => cx + s * v, Y = v => cy - s * v; return <g key={p.slug} data-claude-anchor={`panel-${p.slug}`}><rect x={bx} y={y0} width={pw} height={ph} fill='none' stroke='var(--cds-chart-grid)'/>{Y(0) > y0 && Y(0) < y0 + ph ? <line x1={bx} x2={bx + pw} y1={Y(0)} y2={Y(0)} stroke='var(--cds-chart-grid)'/> : null}{X(0) > bx && X(0) < bx + pw ? <line x1={X(0)} x2={X(0)} y1={y0} y2={y0 + ph} stroke='var(--cds-chart-grid)'/> : null}<text x={bx + 8} y={y0 - 26} fontWeight='600' fill='var(--cds-text-primary)' {...datum(p, 'name')}>{p.name}</text><text x={bx + 8} y={y0 - 8} fill='var(--cds-text-secondary)' {...datum(p, 'note')}>{p.note}</text>{links.filter(l => l.panel === p.slug).map(l => ps.filter(r => r.brand === l.a).map(a => ps.filter(r => r.brand === l.b).map(b => <line key={l.a + l.b} x1={X(a.x)} y1={Y(a.y)} x2={X(b.x)} y2={Y(b.y)} stroke='var(--cds-chart-categorical-1)' strokeWidth='1.5' strokeDasharray='4 3'/>)))}{ps.map(r => <g key={r.brand}><circle cx={X(r.x)} cy={Y(r.y)} r='5' fill={r.hl ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-muted)'} {...datum(r, 'x')}><title>{`${r.brand}: (${r.x}, ${r.y}) on the ${p.name.toLowerCase()} map`}</title></circle><text x={X(r.x) + r.ldx} y={Y(r.y) + r.ldy} textAnchor={r.anchor} fontWeight={r.hl ? 600 : 400} fill={r.hl ? 'var(--cds-text-primary)' : 'var(--cds-text-secondary)'} {...datum(r, 'brand')}>{r.brand}</text></g>)}</g>; })}NOTE</svg>; }"""

def widget(slug, title, subtitle, panels, pts, links, PW, PH, note=''):
    VH = 96 + PH + (50 if note else 24)
    body = (MAP_BODY.replace('PW', str(PW)).replace('PH', str(PH)).replace('VH', str(VH))
            .replace('SUBTITLE', subtitle).replace('TITLE', title).replace('NOTE', note))
    return (f"export default () => <claude.Visualize data-claude-component='{slug}' sources={{{{pts:{{kind:'data', data:{arr(pts)}}}, "
            f"panels:{{kind:'data', data:{arr(panels)}}}, links:{{kind:'data', data:{arr(links)}}}}}}}>{{{body}}}</claude.Visualize>;")

def P(fig, panel, slug, hl=(), lab={}):
    out = []
    for r in rows:
        if r['fig'] == fig and r['panel'] == panel and r['kind'] == 'brand':
            dx, dy, an = lab.get(r['label'], (0, -10, 'middle'))
            out.append(dict(panel=slug, brand=r['label'], x=round(float(r['x']), 2 if abs(float(r['x'])) < 100 else 0),
                            y=round(float(r['y']), 2 if abs(float(r['y'])) < 100 else 0), hl=r['label'] in hl, ldx=dx, ldy=dy, anchor=an))
    return out
import sys
LAB = json.loads(open('figures/widgets/labels.json').read()) if len(sys.argv) > 1 else {}
def lab(k): return {b: tuple(v) for b, v in LAB.get(k, {}).items()}

# 7.1: alternate labels above / below along the line
p71 = P('7.1', 'Unscaled ratings', 'unscaled', lab=lab('unscaled'))
order = sorted(p71, key=lambda r: r['x'])
for i, r in enumerate(order):
    if r['brand'] not in LAB.get('unscaled', {}):
        r['ldy'] = -12 if i % 2 == 0 else 22
w71 = widget('map-unscaled', 'Unscaled, the map is a fizz scale with one usable axis',
  'Both axes drawn to the same scale: the brands differ almost only from left to right',
  [dict(slug='unscaled', order=0, name='Unscaled ratings', note='Component 1: 98.8% of the variation, nearly all of it fizz. Component 2: 1.0%.')],
  p71, [], 680, 116)

w73 = widget('map-switching', 'Correcting switching for brand size moves the map toward the truth',
  'Dashed line: Tidewick and its true closest rival, Quenby',
  [dict(slug='raw', order=0, name='Raw switching counts', note='Distances vs. truth: correlation 0.469'),
   dict(slug='index', order=1, name='Switching relative to size', note='Distances vs. truth: correlation 0.716')],
  P('7.3', 'Raw switching counts', 'raw', hl=('Tidewick', 'Quenby'), lab=lab('raw')) + P('7.3', 'Switching relative to size', 'index', hl=('Tidewick', 'Quenby'), lab=lab('index')),
  [dict(panel='raw', a='Tidewick', b='Quenby'), dict(panel='index', a='Tidewick', b='Quenby')], 340, 320)

w74 = widget('map-text', 'Raw word counts map review length; weighted text recovers the positions',
  'Highlighted: Fennoway, Coralith, and Quenby, the brands whose fans write the longest reviews',
  [dict(slug='rawtext', order=0, name='Raw word counts', note='Distances vs. truth: correlation 0.285'),
   dict(slug='tfidf', order=1, name='tf-idf, normalized, centered', note='Distances vs. truth: correlation 0.882')],
  P('7.4', 'Raw word counts', 'rawtext', hl=('Fennoway', 'Coralith', 'Quenby'), lab=lab('rawtext')) + P('7.4', 'tf-idf, normalized, centered', 'tfidf', hl=('Fennoway', 'Coralith', 'Quenby'), lab=lab('tfidf')),
  [], 340, 320)

# 7.2 biplot
br = P('7.2', 'Standardized ratings', 'std', hl=tuple(r['label'] for r in rows), lab=lab('std'))
at = [dict(attr=r['label'].replace('_', ' '), x=round(float(r['x']), 2), y=round(float(r['y']), 2),
           ldx=LAB.get('attr', {}).get(r['label'], [0, 0, 'middle'])[0], ldy=LAB.get('attr', {}).get(r['label'], [0, 0, 'middle'])[1],
           anchor=LAB.get('attr', {}).get(r['label'], [0, 0, 'middle'])[2])
      for r in rows if r['fig'] == '7.2' and r['kind'] == 'attribute']
B72 = """({pts, arrows, datum}) => { const x0 = 40, y0 = 70, pw = 680, ph = 470; const xs = pts.map(r => r.x), ys = pts.map(r => r.y); const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys); const s = Math.min((pw - 160) / (xmax - xmin), (ph - 80) / (ymax - ymin)); const cx = x0 + pw / 2 - s * (xmin + xmax) / 2, cy = y0 + ph / 2 + s * (ymin + ymax) / 2; const X = v => cx + s * v, Y = v => cy - s * v; return <svg viewBox='0 0 760 560' role='img' aria-label='Standardized, the map recovers the two dimensions that drive preference' fontSize='13'><text data-claude-text-id='title' x='40' y='30' fontSize='16' fontWeight='600' fill='var(--cds-text-primary)'>Standardized, the map recovers the two dimensions that drive preference</text><text data-claude-text-id='subtitle' x='40' y='52' fill='var(--cds-text-secondary)'>Arrows show attribute directions; project a brand onto an arrow's line to read its rating</text><rect x={x0} y={y0} width={pw} height={ph} fill='none' stroke='var(--cds-chart-grid)'/><line x1={x0} x2={x0 + pw} y1={Y(0)} y2={Y(0)} stroke='var(--cds-chart-grid)'/><line x1={X(0)} x2={X(0)} y1={y0} y2={y0 + ph} stroke='var(--cds-chart-grid)'/><g data-claude-anchor='axis-names'><text data-claude-text-id='axis-right' x={x0 + pw - 8} y={Y(0) - 8} textAnchor='end' fill='var(--cds-text-secondary)'>wholesome</text><text data-claude-text-id='axis-left' x={x0 + 8} y={Y(0) - 8} fill='var(--cds-text-secondary)'>indulgent</text><text data-claude-text-id='axis-top' x={X(0) + 8} y={y0 + 18} fill='var(--cds-text-secondary)'>everyday value</text><text data-claude-text-id='axis-bottom' x={X(0) + 8} y={y0 + ph - 10} fill='var(--cds-text-secondary)'>premium</text></g><g data-claude-anchor='arrows'>{arrows.map(a => <g key={a.attr}><line x1={X(0)} y1={Y(0)} x2={X(a.x)} y2={Y(a.y)} stroke='var(--cds-chart-muted)' strokeWidth='1.5' {...datum(a, 'x')}><title>{`${a.attr}: loading direction (${a.x}, ${a.y})`}</title></line><circle cx={X(a.x)} cy={Y(a.y)} r='2.5' fill='var(--cds-chart-muted)'/><text x={X(a.x * 1.08) + a.ldx} y={Y(a.y * 1.08) + a.ldy + 4} textAnchor={a.anchor} fontSize='12' fill='var(--cds-text-secondary)' {...datum(a, 'attr')}>{a.attr}</text></g>)}</g><g data-claude-anchor='brands'>{pts.map(r => <g key={r.brand}><circle cx={X(r.x)} cy={Y(r.y)} r='5' fill='var(--cds-chart-categorical-1)' {...datum(r, 'x')}><title>{`${r.brand}: (${r.x}, ${r.y})`}</title></circle><text x={X(r.x) + r.ldx} y={Y(r.y) + r.ldy} textAnchor={r.anchor} fontWeight='600' fill='var(--cds-text-primary)' {...datum(r, 'brand')}>{r.brand}</text></g>)}</g></svg>; }"""
w72 = (f"export default () => <claude.Visualize data-claude-component='map-standardized' sources={{{{pts:{{kind:'data', data:{arr(br)}}}, arrows:{{kind:'data', data:{arr(at)}}}}}}}>{{{B72}}}</claude.Visualize>;")
for name, w in [('w71', w71), ('w72', w72), ('w73', w73), ('w74', w74)]:
    open('figures/widgets/' + name + '.jsx', 'w').write(w)
    print(name, len(w))
