# -*- coding: utf-8 -*-
from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

path = Path("reports/Доклад_Medical_Project_updated.docx")
doc = Document(path)

for p in doc.paragraphs:
    if p.text.strip().startswith("Статичната демонстрация в GitHub Pages"):
        p.runs[0].text = (
            "Статичната демонстрация в GitHub Pages показва началния екран, примерен документ, търсене, "
            "одит и екрана за снимане. Камерата, рамката и откриването на размазване работят в браузъра; "
            "OCR и качването изискват пълното приложение."
        )
        for r in p.runs[1:]:
            r.text = ""
    if p.text.strip().startswith("Проектът е в GitHub; GitHub Actions"):
        p.runs[0].text = (
            "GitHub Actions изпълнява 6-те теста при всеки push, а отделен workflow публикува docs/ в "
            "GitHub Pages."
        )
        for r in p.runs[1:]:
            r.text = ""

table13 = next(t for t in doc.tables if t.rows[0].cells[0].text.strip() == "Файл")
for row in table13.rows:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))

doc.save(path)
print("layout fixed")
