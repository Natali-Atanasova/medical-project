# -*- coding: utf-8 -*-
from pathlib import Path
from docx import Document
from docx.shared import Inches

path = Path("reports/Доклад_Medical_Project_updated.docx")
doc = Document(path)
for i, shape in enumerate(doc.inline_shapes):
    if i >= 2:  # новите три екранни снимки
        ratio = shape.height / shape.width
        shape.width = Inches(5.2)
        shape.height = Inches(5.2 * ratio)
        print("resized", i, round(shape.width / 914400, 2), round(shape.height / 914400, 2))
for p in doc.paragraphs:
    if p.text.strip().startswith("Фиг. 4.") and len(p.runs) > 1:
        p.runs[1].text = (" Екран за снимане с рамка и live-проверка на остротата, светлината, движението и "
                          "площта на листа; в статичната демонстрация камерата се стартира с бутон.")
        break
doc.save(path)
