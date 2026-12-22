# -*- coding: utf-8 -*-
"""Обновява доклада с текущата реализация на проекта и добавя екранни снимки."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC = Path("reports/Доклад_Medical_Project_original.docx")
DST = Path("reports/Доклад_Medical_Project_updated.docx")
ASSETS = Path("reports/assets")

doc = Document(SRC)


def find(prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise KeyError(prefix)


def insert_paragraph_before(ref, text: str):
    p = ref.insert_paragraph_before(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(text)
    return p


def insert_figure_before(ref, image_path: Path, number: str, caption: str, width_in=6.2):
    p = ref.insert_paragraph_before(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image_path), width=Inches(width_in))

    c = ref.insert_paragraph_before(style="Normal")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(number)
    r.bold = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
    r2 = c.add_run(" " + caption)
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = RGBColor(0x52, 0x51, 0x4E)
    return p, c


def set_single_run_text(p, text: str):
    if not p.runs:
        p.add_run(text)
        return
    p.runs[0].text = text
    for r in p.runs[1:]:
        r.text = ""


# 1. Точен размер на каноничния набор (3.3)
p = find("Пълният набор с чистите листове")
set_single_run_text(
    p,
    "Пълният набор с чистите листове, снимките и изрязаните редове за дообучаване заема около 2.4 GB "
    "(чистите листове и снимките ~1.3 GB, rec_crops ~1.1 GB) и не е в хранилището. За класификацията е "
    "достатъчен само текстът, който се генерира за около минута с параметъра ",
)

# 2. Нови екрани и фигури в 6.2 (преди списъка със защитата)
ref = find("Защитата на личните данни е вградена в базата:")
insert_paragraph_before(
    ref,
    "Интерфейсът е преработен изцяло: адаптивна навигация, начален екран със статистика, отделни екрани "
    "за документи, снимане, търсене и одит. Публичната демонстрация (Фиг. 3) показва същия интерфейс със "
    "синтетични данни.",
)
insert_figure_before(
    ref,
    ASSETS / "dashboard.png",
    "Фиг. 3.",
    "Публичната демонстрация: начален екран с документи, търсене и достъп до камерата.",
)
insert_paragraph_before(
    ref,
    "Екранът за снимане (Фиг. 4) използва камерата на браузъра и анализира кадрите в реално време: търси "
    "рамката на листа, изчислява дисперсията на Лапласиан (острота), яркост, контраст, движение и площ на "
    "листа. При няколко последователни добри кадъра може да заснеме автоматично; иначе чака потвърждение. "
    "Това е проверка на входа, а не гаранция, че OCR ще прочете всичко правилно.",
)
insert_figure_before(
    ref,
    ASSETS / "capture.png",
    "Фиг. 4.",
    "Екран за снимане с рамка и live-проверка на остротата, светлината, движението и площта на листа.",
)
insert_paragraph_before(
    ref,
    "Страницата на документа (Фиг. 5) показва извлечените полета, разчетения текст и техническите метрики. "
    "Ако OCR полетата са за проверка, интерфейсът казва „OCR изисква проверка“ и не представя снимката като "
    "„добра“ само заради висока острота. Локалният контраст (медиана на 32×32 блока) беше добавен, за да се "
    "хващат нискоконтрастни снимки, които глобалната метрика пропуска; така снимка с висока острота, но нисък "
    "локален контраст, отива за проверка.",
)
insert_figure_before(
    ref,
    ASSETS / "document.png",
    "Фиг. 5.",
    "Документ с извлечените полета и техническа оценка на качеството; OCR статусът е „за проверка“.",
)

# 3. Актуализирани ограничения и публична демонстрация (6.2)
p = find("Тези свойства се проверяват от 6 автоматични теста.")
set_single_run_text(
    p,
    "Тези свойства се проверяват от 6 автоматични теста. Локалната база няма TLS, CSRF, ограничаване на "
    "заявките и резервни копия, а снимките не са криптирани; публичният Render конфиг добавя HTTPS от "
    "хостинга, но остава demo с ефимерна база. За реален продукт са нужни Postgres и обектно хранилище, ключ "
    "в HSM или Key Vault, оценка на въздействието (DPIA) и правен преглед.",
)

p = find("Статичната демонстрация в GitHub Pages")
set_single_run_text(
    p,
    "Статичната демонстрация в GitHub Pages (https://natali-atanasova.github.io/medical-project/) показва "
    "началния екран, примерен документ, търсене, одит и екрана за снимане. Камерата, рамката и откриването на "
    "размазване работят в браузъра; OCR и качването изискват пълното приложение. Всички данни в "
    "демонстрацията са синтетични.",
)

heading63 = find("6.3. Правна рамка")
insert_paragraph_before(
    heading63,
    "Пълното приложение (OCR, SQLite, HMAC) не може да работи на GitHub Pages, защото Pages е статичен. "
    "Затова са добавени Dockerfile, render.yaml и .devcontainer: Render/Codespaces пускат пълния сървър, а "
    "локално приложението стартира с python -m app.server. Публичната Pages демонстрация е само UI и live "
    "проверка на кадъра; OCR там не се изпълнява.",
)
insert_paragraph_before(
    heading63,
    "Проектът е в GitHub; GitHub Actions изпълнява 6-те теста и py_compile при всеки push, а отделен workflow "
    "публикува docs/ в GitHub Pages. Това прави промените проверими и демонстрацията възпроизводима.",
)

# 4. Таблица 13 — нови файлове
table13 = next(t for t in doc.tables if t.rows[0].cells[0].text.strip() == "Файл")
for name, purpose in [
    ("app/quality.py", "Технически метрики: острота, яркост, глобален/локален контраст, отблясък, площ"),
    ("app/static/", "CSS/JS за адаптивния интерфейс и live-проверката на камерата"),
    ("Dockerfile, render.yaml, .devcontainer/", "Публичен demo в Render/Codespaces; пълното приложение"),
    (".github/workflows/", "CI тестове и публикуване на GitHub Pages"),
]:
    row = table13.add_row()
    row.cells[0].text = name
    row.cells[1].text = purpose

# 5. Заключение — добавка за приложението и публичната демонстрация
ref_concl = find("Ограничения.")
insert_paragraph_before(
    ref_concl,
    "Приложението е реализирано като работеща MVP база: вход с роли, качване и снимане, OCR във фонова "
    "нишка, преглед на полетата, търсене по HMAC токен, одит и техническа оценка на качеството. Публичната "
    "демонстрация на интерфейса е в GitHub Pages, а пълното приложение може да се пусне локално, в Codespaces "
    "или чрез Docker/Render. Това прави резултатите не само измерени, но и достъпни за преглед и повторение.",
)

doc.save(DST)
print("saved", DST, DST.stat().st_size)
print("paragraphs", len(doc.paragraphs), "tables", len(doc.tables), "images", len(doc.inline_shapes))
