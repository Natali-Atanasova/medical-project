# -*- coding: utf-8 -*-
from pathlib import Path
from docx import Document
import re

path = Path("reports/Доклад_Medical_Project_updated.docx")
assets = Path("reports/assets")
doc = Document(path)

# Заменя трите екранни снимки с последните версии (след превод на UI етикетите).
replacements = {
    "rId8": assets / "dashboard.png",
    "rId9": assets / "capture.png",
    "rId14": assets / "document.png",
}
for rId, file in replacements.items():
    rel = doc.part.rels[rId]
    rel.target_part._blob = file.read_bytes()
    print("replaced", rId, rel.target_ref, len(rel.target_part.blob))

# Актуализира номерата на страниците в ръчното съдържание.
for label, page in [
    ("6.3. Правна рамка", 17),
    ("7. Заключение", 17),
    ("Използвана литература", 18),
]:
    for p in doc.paragraphs:
        if p.style.name == "Normal" and p.text.strip().startswith(label):
            last = p.runs[-1]
            last.text = re.sub(r"\d+\s*$", str(page), last.text)
            print("toc", label, repr(p.text))
            break

doc.save(path)
print("saved", path.stat().st_size)
