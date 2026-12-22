# -*- coding: utf-8 -*-
from docx import Document
from docx.shared import RGBColor
import sys

path = sys.argv[1]
doc = Document(path)

print("=== SECTIONS ===")
for i, s in enumerate(doc.sections):
    print(i, "page", round(s.page_width / 914400, 2), "x", round(s.page_height / 914400, 2),
          "margins", round(s.left_margin / 914400, 2), round(s.right_margin / 914400, 2),
          round(s.top_margin / 914400, 2), round(s.bottom_margin / 914400, 2))

print("=== PARAGRAPHS ===")
for i, p in enumerate(doc.paragraphs):
    text = p.text.replace("\n", "\\n")
    print(f"[{i}] style={p.style.name!r} align={p.alignment} text={text!r}")
    for j, r in enumerate(p.runs):
        fmt = []
        if r.bold:
            fmt.append("bold")
        if r.italic:
            fmt.append("italic")
        if r.underline:
            fmt.append("underline")
        if r.font.name:
            fmt.append(f"font={r.font.name}")
        if r.font.size:
            fmt.append(f"size={r.font.size.pt}")
        try:
            if r.font.color and r.font.color.rgb:
                fmt.append(f"color={r.font.color.rgb}")
        except Exception:
            pass
        print(f"    run[{j}] {r.text!r} {' '.join(fmt)}")

print("=== TABLES ===")
for ti, t in enumerate(doc.tables):
    print(f"TABLE {ti}: rows={len(t.rows)} cols={len(t.columns)} style={t.style.name if t.style else None}")
    for ri, row in enumerate(t.rows):
        print("  row", ri, [c.text.replace("\n", "\\n") for c in row.cells])

print("=== INLINE SHAPES ===")
for i, s in enumerate(doc.inline_shapes):
    print(i, s.type, round(s.width / 914400, 2), "x", round(s.height / 914400, 2))

print("=== HEADERS/FOOTERS ===")
for si, s in enumerate(doc.sections):
    for name in ("header", "footer"):
        part = getattr(s, name)
        for pi, p in enumerate(part.paragraphs):
            if p.text.strip():
                print(si, name, pi, repr(p.text))

print("=== STYLES (used) ===")
used = {p.style.name for p in doc.paragraphs}
print(sorted(used))
