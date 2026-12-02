"""Markdown -> HTML for the paper. Handles exactly the subset used in Ghosts_in_the_Weights.md:
headings, pipe tables, bullets, fenced code, paragraphs, **bold**, *italic*, code spans, images."""
import html, re

FENCE = chr(96) * 3


def inline(s):
    s = html.escape(s)
    s = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', r'<img alt="\1" src="\2">', s)
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', s)
    s = re.sub(r'\x60([^\x60]+)\x60', r'<code>\1</code>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
    s = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', s)
    return s


def convert(md):
    out, i, lines = [], 0, md.split('\n')
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith(FENCE):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith(FENCE):
                buf.append(html.escape(lines[i]))
                i += 1
            out.append('<pre><code>' + '\n'.join(buf) + '</code></pre>')
            i += 1
            continue
        m = re.match(r'^(#{1,4})\s+(.*)', ln)
        if m:
            n = len(m.group(1))
            out.append('<h%d>%s</h%d>' % (n, inline(m.group(2)), n))
            i += 1
            continue
        if ln.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
            head, body = cells[0], [c for c in cells[1:] if not set(''.join(c)) <= set('-: ')]
            t = ['<table><thead><tr>' + ''.join('<th>%s</th>' % inline(c) for c in head) + '</tr></thead><tbody>']
            for r in body:
                t.append('<tr>' + ''.join('<td>%s</td>' % inline(c) for c in r) + '</tr>')
            t.append('</tbody></table>')
            out.append('\n'.join(t))
            continue
        if ln.startswith('- '):
            out.append('<ul>')
            while i < len(lines) and lines[i].startswith('- '):
                buf = [lines[i][2:]]
                i += 1
                while i < len(lines) and lines[i].startswith('  ') and lines[i].strip():
                    buf.append(lines[i].strip())
                    i += 1
                out.append('<li>' + inline(' '.join(buf)) + '</li>')
            out.append('</ul>')
            continue
        if ln.startswith('!['):
            out.append('<figure>%s</figure>' % inline(ln))
            i += 1
            continue
        buf = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '|', '- ', FENCE, '![')):
            buf.append(lines[i])
            i += 1
        out.append('<p>' + inline(' '.join(buf)) + '</p>')
    return '\n'.join(out)


md = open('paper/Ghosts_in_the_Weights.md').read()
body = convert(md)
css = """
@page { size: A4; margin: 20mm 19mm 18mm 19mm; }
html { font-size: 10.4pt; }
body { font-family: "DejaVu Serif", Georgia, serif; color: #16191d; line-height: 1.52;
       max-width: 168mm; margin: 0 auto; text-align: justify; hyphens: auto; }
h1 { font-size: 21pt; line-height: 1.2; text-align: left; letter-spacing: -0.01em;
     margin: 0 0 6pt 0; font-weight: 600; }
h1 + p em { color: #5b6470; font-size: 9.4pt; }
h2 { font-size: 13pt; margin: 20pt 0 6pt; text-align: left; font-weight: 600;
     break-after: avoid; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 15pt 0 4pt; text-align: left; font-weight: 600;
     break-after: avoid; page-break-after: avoid; }
p { margin: 0 0 7pt; }
ul { margin: 0 0 8pt 0; padding-left: 16pt; }
li { margin-bottom: 4pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt; font-size: 8.8pt;
        font-family: "DejaVu Sans", Helvetica, sans-serif; text-align: left;
        break-inside: avoid; page-break-inside: avoid; }
th { border-top: 1.1pt solid #2b3038; border-bottom: 0.6pt solid #2b3038; padding: 4pt 5pt;
     font-weight: 600; background: #f5f6f8; }
td { border-bottom: 0.3pt solid #d8dbe0; padding: 3.4pt 5pt; }
tbody tr:last-child td { border-bottom: 1.1pt solid #2b3038; }
figure { margin: 12pt 0 14pt; text-align: center; break-inside: avoid; page-break-inside: avoid; }
img { max-width: 100%; }
figure img { max-width: 96%; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt; background: #f2f3f5;
       padding: 0.5pt 2.5pt; border-radius: 2pt; }
pre { background: #f6f7f9; border-left: 2pt solid #b9c0ca; padding: 7pt 9pt; overflow: visible;
      break-inside: avoid; }
pre code { background: none; font-size: 8.1pt; line-height: 1.4; }
strong { font-weight: 650; }
h2:first-of-type { margin-top: 14pt; }
"""
htm = '<!doctype html><html><head><meta charset="utf-8"><title>Ghosts in the Weights</title>' \
      '<style>' + css + '</style></head><body>\n' + body + '\n</body></html>'
open('paper/Ghosts_in_the_Weights.html', 'w').write(htm)
print('html bytes', len(htm))
