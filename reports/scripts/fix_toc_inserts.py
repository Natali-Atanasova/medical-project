# -*- coding: utf-8 -*-
"""Премахва погрешно вмъкнатите в съдържанието абзаци и ги слага в 6.2."""
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

path = Path("reports/Доклад_Medical_Project_updated.docx")
doc = Document(path)

prefixes = [
    "Пълното приложение (OCR, SQLite, HMAC) не може да работи на GitHub Pages",
    "Проектът е в GitHub; GitHub Actions изпълнява 6-те теста",
]
texts = []
for p in list(doc.paragraphs):
    if any(p.text.strip().startswith(pre) for pre in prefixes):
        texts.append(p.text)
        p._element.getparent().remove(p._element)

heading = None
for p in doc.paragraphs:
    if p.style.name == "Heading 2" and p.text.strip().startswith("6.3. Правна рамка"):
        heading = p
        break
if heading is None:
    raise SystemExit("6.3 heading not found")

for text in texts:
    np = heading.insert_paragraph_before(style="Normal")
    np.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    np.add_run(text)

doc.save(path)
print("fixed paragraphs:", len(texts))
