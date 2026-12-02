#!/usr/bin/env python3
"""
Генератор v3: по-реалистични синтетични медицински документи + позиция на всеки ред.

Нови спрямо v2 (по истинските документи в data/real_documents):
  - 3 вида документи:
      free  - амбулаторен лист в свободен вид (като v2)
      nzok  - бланка МЗ-НЗОК: ДВЕ КОЛОНИ, ЦИФРИ В КВАДРАТЧЕТА (ЕГН, УИН, рег. №, дата, МКБ), ЧАВКИ (X)
      epi   - епикриза от болница: плътен двустранно подравнен текст, лабораторни резултати
  - 5 специалности: + Гастроентерология, Неврология
  - пациенти с 0-3 придружаващи заболявания от ДРУГИ специалности, с техните постоянни лекарства
    в терапията -> класификацията вече не е тривиална (както в живота)
  - общи оплаквания между специалностите (задух, умора, световъртеж, болка зад гръдната кост...)
  - всеки ред текст се записва с позиция (кутия) -> данни за обучение на ДЕТЕКТОРА на редове;
    печатите се маркират като "###" (текст, който детекторът да не чете като съдържание)
  - "снимката" се прави с augment.py (калибрирана по истинските снимки), а кутиите се пренасят
    върху нея (четириъгълници)

Изход:
  <out>/clean/doc_00001.png   чист лист
  <out>/photo/doc_00001.jpg   "снимка" (augment.py), ИЗПРАВЕНА (като след ocr_pipeline) - за обучение
  <out>/labels.jsonl          текст (в реда на четене), вид, специалност, МКБ (основна + придружаващи),
                              полета, редове с кутии (clean + photo)

  python generate_dataset_v3.py --n 30   --out data/_sample      # проба
  python generate_dataset_v3.py --n 3000 --out data/synthetic    # каноничният набор (пази backup)
"""
import argparse
import json
import math
import os
import random
import sys
from datetime import date, timedelta
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_dataset as G   # имена, ЕГН, лекари, градове, печати, подписи, шрифтове, съдържание за 3 специалности
import augment as A

W, H = G.W, G.H  # A4 при 150 dpi: 1240 x 1754

# =============================================================================
# 1. МЕДИЦИНСКО СЪДЪРЖАНИЕ: + Гастроентерология, Неврология
# =============================================================================
D = dict(G.D)
D["Гастроентерология"] = [
    dict(code="K21.0", name="Гастроезофагеална рефлуксна болест с езофагит", age=(25, 80),
         complaints=["парене и киселини зад гръдната кост", "регургитация", "болка в епигастриума след хранене",
                     "подуване на корема", "кисел вкус в устата сутрин", "дразнеща кашлица нощем"],
         history=["Хиатална херния, установена при ФГС преди {y} години.", "Оплакванията са от около {y} месеца."],
         bp=((115, 145), (70, 90)), hr=(64, 88),
         findings=["Корем мек, неболезнен, без патологични резистенции. Черен дроб и слезка не се палпират увеличени.",
                   "Корем мек, леко болезнен в епигастриума при дълбока палпация. Перисталтика запазена."],
         tests=["ФГС: езофагит гр. А по Лос Анджелис, хиатална херния.", "Хеликобактер пилори антиген във фецес: отрицателен."],
         therapy=[[("Контролок", "пантопразол", "40 мг", "1 х 1 т. сутрин на гладно, 8 седмици"),
                   ("Гавискон", "алгинат", "суспензия", "10 мл след хранене и преди сън")],
                  [("Нексиум", "езомепразол", "40 мг", "1 х 1 т. сутрин на гладно")]]),
    dict(code="K29.5", name="Хроничен гастрит, неуточнен", age=(20, 80),
         complaints=["тежест в епигастриума", "гадене", "ранно засищане", "болка в горната част на корема"],
         history=["Оплакванията са от около {y} месеца.", "Гастрит от {y} години."],
         bp=((110, 140), (65, 88), ), hr=(62, 86),
         findings=["Корем мек, болезнен в епигастриума при палпация, без перитонеално дразнене."],
         tests=["Хеликобактер пилори антиген във фецес: положителен.", "ФГС: хиперемия и оток на антралната лигавица."],
         therapy=[[("Контролок", "пантопразол", "40 мг", "2 х 1 т. преди хранене, 14 дни"),
                   ("Амоксицилин", "амоксицилин", "1000 мг", "2 х 1 т., 14 дни"),
                   ("Кларитромицин", "кларитромицин", "500 мг", "2 х 1 т., 14 дни")]]),
    dict(code="K58.9", name="Синдром на раздразненото черво без диария", age=(20, 65),
         complaints=["подуване на корема", "коремни болки, облекчаващи се след дефекация", "редуване на запек и нормални изпражнения",
                     "чувство за непълно изхождане"],
         history=["Оплакванията са от {y} години, засилват се при стрес.", "Колоноскопия преди {y} години: без патология."],
         bp=((110, 135), (65, 85)), hr=(64, 84),
         findings=["Корем мек, дифузно чувствителен при палпация, без резистенции. Перисталтика запазена."],
         tests=["ПКК, CRP: в норма. Фекален калпротектин: 32 мкг/г."],
         therapy=[[("Дебридат", "тримебутин", "200 мг", "3 х 1 т. преди хранене")],
                  [("Дюспаталин", "мебеверин", "200 мг", "2 х 1 капс. преди хранене")]]),
    dict(code="K76.0", name="Мастна дегенерация на черния дроб", age=(30, 75),
         complaints=["тежест в дясното подребрие", "лесна уморяемост", "гадене"],
         history=["Повишени чернодробни ензими, установени преди {y} месеца."],
         bp=((125, 150), (75, 92)), hr=(66, 86),
         findings=["Повишено хранене. Черен дроб палпира на 2 см под ребрената дъга, мек, неболезнен."],
         tests=["ALAT 68 U/L, ASAT 45 U/L, GGT 72 U/L.", "Абдоминална ехография: хиперехогенен, увеличен черен дроб."],
         therapy=[[("Есенциале форте Н", "есенциални фосфолипиди", "300 мг", "3 х 2 капс. с храна")]]),
]
D["Неврология"] = [
    dict(code="G43.9", name="Мигрена, неуточнена", age=(18, 60),
         complaints=["пулсиращо главоболие в едната половина на главата", "гадене по време на пристъпите",
                     "свръхчувствителност към светлина (фотофобия)", "пристъпи 2-4 пъти месечно"],
         history=["Мигрена от {y} години.", "Пристъпите са зачестили през последните {y} месеца."],
         bp=((110, 135), (65, 85)), hr=(62, 84),
         findings=["Неврологичен статус: без огнищна неврологична симптоматика. Менингорадикуларни симптоми отрицателни."],
         tests=["КАТ на глава: без патологични промени."],
         therapy=[[("Имигран", "суматриптан", "50 мг", "1 т. при пристъп, до 2 т. дневно"),
                   ("Ибупрофен", "ибупрофен", "400 мг", "при нужда")]]),
    dict(code="M54.5", name="Болка в долната част на гърба", age=(25, 80),
         complaints=["болка в кръста с ирадиация към левия крак", "скованост сутрин", "болка при навеждане"],
         history=["Оплакванията са от {y} седмици след вдигане на тежест.", "Дискова херния L4-L5 от {y} години."],
         bp=((120, 145), (70, 90)), hr=(64, 86),
         findings=["Паравертебрален мускулен спазъм лумбално. Ласег (+) вляво на 45 градуса. Ахилесов рефлекс запазен."],
         tests=["Рентгенография на ЛС гръбначен стълб: остеохондроза L4-L5."],
         therapy=[[("Мовалис", "мелоксикам", "15 мг", "1 х 1 т. след храна, 10 дни"),
                   ("Сирдалуд", "тизанидин", "4 мг", "1 х 1 т. вечер"),
                   ("Милгама", "бенфотиамин/пиридоксин", "100/100 мг", "1 х 1 др. дневно")]]),
    dict(code="G40.9", name="Епилепсия, неуточнена", age=(18, 70),
         complaints=["генерализирани тонично-клонични пристъпи", "краткотрайни изключвания на съзнанието"],
         history=["Епилепсия от {y} години, последен пристъп преди 4 месеца."],
         bp=((110, 135), (65, 85)), hr=(62, 84),
         findings=["Неврологичен статус: без огнищна симптоматика."],
         tests=["ЕЕГ: огнищна епилептиформена активност темпорално вляво."],
         therapy=[[("Кепра", "леветирацетам", "500 мг", "2 х 1 т. дневно")]]),
    dict(code="I67.2", name="Церебрална атеросклероза", age=(55, 90),
         complaints=["световъртеж (вертиго)", "шум в ушите", "намалена памет", "неустойчивост при ходене"],
         history=["Хипертония от {y} години."],
         bp=((140, 170), (80, 95)), hr=(64, 88),
         findings=["Неврологичен статус: неустойчив в позата на Ромберг. Без парези."],
         tests=["Доплерова сонография на каротидни артерии: атеросклеротични плаки без значима стеноза."],
         therapy=[[("Аспирин протект", "ацетилсалицилова киселина", "100 мг", "1 х 1 т. след обяд"),
                   ("Бетасерк", "бетахистин", "24 мг", "2 х 1 т. дневно"),
                   ("Аторис", "аторвастатин", "20 мг", "1 х 1 т. вечер")]]),
    dict(code="G63.2", name="Диабетна полиневропатия", age=(45, 85),
         complaints=["изтръпване и парене в стъпалата", "болки в краката нощем", "намалена чувствителност в пръстите"],
         history=["Захарен диабет тип 2 от {y} години."],
         bp=((125, 150), (75, 90)), hr=(66, 88),
         findings=["Намалена повърхностна и вибрационна чувствителност по тип чорапи. Ахилесови рефлекси отслабени."],
         tests=["ЕМГ: сензорно-моторна аксонална полиневропатия на долните крайници."],
         therapy=[[("Тиогама", "алфа-липоева киселина", "600 мг", "1 х 1 т. сутрин на гладно"),
                   ("Милгама", "бенфотиамин/пиридоксин", "100/100 мг", "2 х 1 др. дневно")]]),
]
SPECIALTIES = list(D)
SPEC_CODE = {"Кардиология": "05", "Ендокринология": "16", "Пулмология": "17", "Гастроентерология": "07", "Неврология": "11"}  # условни
DEPARTMENT = {s: "ОТДЕЛЕНИЕ ПО " + s.upper() for s in SPECIALTIES}

# Придружаващи заболявания: (МКБ, име, специалност, постоянно лекарство или None)
COMORBID = [
    ("I10", "Есенциална хипертония", "Кардиология", ("Престариум", "периндоприл", "5 мг", "1 х 1 т. сутрин")),
    ("E11.9", "Захарен диабет тип 2", "Ендокринология", ("Глюкофаж", "метформин", "1000 мг", "2 х 1 т. с храна")),
    ("E03.9", "Хипотиреоидизъм", "Ендокринология", ("Еутирокс", "левотироксин", "50 мкг", "1 х 1 т. сутрин на гладно")),
    ("E06.3", "Автоимунен тиреоидит", "Ендокринология", None),
    ("E78.0", "Чиста хиперхолестеролемия", "Ендокринология", ("Аторис", "аторвастатин", "20 мг", "1 х 1 т. вечер")),
    ("K21.0", "Гастроезофагеална рефлуксна болест", "Гастроентерология", ("Контролок", "пантопразол", "40 мг", "1 х 1 т. сутрин")),
    ("J45.9", "Бронхиална астма", "Пулмология", ("Вентолин", "салбутамол", "100 мкг/доза", "1-2 впръсквания при нужда")),
    ("I48", "Предсърдно мъждене", "Кардиология", ("Ксарелто", "ривароксабан", "20 мг", "1 х 1 т. с вечеря")),
    ("M35.0", "Синдром на Сьогрен", "Ревматология", None),
    ("G43.9", "Мигрена", "Неврология", ("Имигран", "суматриптан", "50 мг", "при пристъп")),
    ("E66.0", "Затлъстяване", "Ендокринология", None),
    ("J44.9", "ХОББ", "Пулмология", ("Спирива Респимат", "тиотропий", "2,5 мкг", "1 х 2 инхалации")),
    ("K58.9", "Синдром на раздразненото черво", "Гастроентерология", None),
]
# общи оплаквания (едни и същи думи в различни специалности)
SHARED_COMPLAINTS = ["лесна уморяемост", "задух при усилие", "световъртеж", "отпадналост", "гадене", "главоболие",
                     "болка зад гръдната кост", "сърцебиене", "безсъние"]

HOSPITALS = ["УМБАЛ „Асклепион-Юг“", "МБАЛ „Хеликон“", "УМБАЛ „Тракия Медика“", "МБАЛ „Родопи-Мед“",
             "УМБАЛ „Дунав Хелт“", "МБАЛ „Витамед Север“", "УМБАЛ „Света Ирина Медикъл“", "МБАЛ „Пирин Клиник“"]
# (болниците, адресите и хората са измислени - синтетичните документи не трябва да носят имена на истински болници)


# =============================================================================
# 2. ЗАПИС (съдържание, независимо от бланката)
# =============================================================================
def lab_panel(spec, rng):
    v = lambda a, b, d=1: f"{rng.uniform(a, b):.{d}f}"
    items = [("Левкоцити (WBC)", v(4.2, 10.5, 2)), ("Еритроцити (RBC)", v(3.9, 5.4, 2)), ("Хемоглобин (HGB)", v(112, 158)),
             ("Хематокрит (HCT)", v(0.36, 0.48, 3)), ("Тромбоцити (PLT)", v(160, 380)), ("Глюкоза - серум", v(4.1, 7.8, 2)),
             ("Креатинин - серум", v(55, 110)), ("Урея - серум", v(3.1, 8.2)), ("Общ белтък - серум", v(62, 80)),
             ("ASAT - серум", v(14, 40)), ("ALAT - серум", v(10, 45)), ("CRP", v(0.2, 9.5)), ("Калий", v(3.6, 5.1)),
             ("Натрий", v(135, 145))]
    if spec == "Ендокринология":
        items += [("HbA1c", v(6.5, 10.5) + "%"), ("TSH", v(0.4, 12, 2))]
    if spec == "Кардиология":
        items += [("Холестерол - общ", v(4.2, 7.4, 2)), ("LDL-холестерол", v(2.1, 5.1, 2)), ("NT-proBNP", v(80, 3200, 0))]
    if spec == "Гастроентерология":
        items += [("Билирубин - общ", v(5, 25)), ("GGT - серум", v(12, 90)), ("Липаза", v(15, 60)), ("алфа-Амилаза", v(30, 110))]
    rng.shuffle(items)
    return " ; ".join(f"{k} - {val}" for k, val in items) + " ;"


def build_record(idx, rng_seed, category=None, doc_type=None):
    random.seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    category = category or random.choice(SPECIALTIES)
    doc_type = doc_type or random.choices(["free", "nzok", "epi"], weights=[0.35, 0.35, 0.3])[0]
    dx = random.choice(D[category])
    visit = date(2018, 1, 1) + timedelta(days=random.randint(0, 3100))
    pat = G.make_person(*dx["age"], visit)
    doc = G.make_doctor(pat["rzi"])
    y = random.randint(2, 15)
    complaints = random.sample(dx["complaints"], k=min(len(dx["complaints"]), random.randint(2, 4)))
    if random.random() < 0.45:
        complaints.insert(random.randint(0, len(complaints)), random.choice(SHARED_COMPLAINTS))
    # придружаващи: 0-3, по-често от други специалности
    pool = [c for c in COMORBID if c[0] != dx["code"]]
    comorb = random.sample(pool, k=random.choices([0, 1, 2, 3], weights=[0.3, 0.35, 0.25, 0.1])[0])
    sbp = random.randint(*dx["bp"][0]); dbp = random.randint(*dx["bp"][1]); hr = random.randint(*dx["hr"])
    vit = f"АН: {sbp}/{dbp} mmHg; Пулс: {hr}/мин"
    fill = dict(y=y, hr=hr, glu=f"{random.uniform(7.2, 13.5):.1f}".replace(".", ","),
                hba1c=f"{random.uniform(7.0, 10.5):.1f}".replace(".", ","), tsh=f"{random.uniform(6.5, 24):.1f}".replace(".", ","))
    hist = random.choice(dx["history"]).format(**fill)
    if comorb:
        hist += " Придружаващи заболявания: " + ", ".join(c[1] for c in comorb) + "."
    anamnesis = "Оплаквания от: " + ", ".join(complaints) + ". " + hist + " " + random.choice(G.FAMILY) + " " + random.choice(G.ALLERGY)
    status = ("Общо състояние: " + random.choice(["добро", "задоволително", "относително добро"]) +
              ". В съзнание, контактен, ориентиран. " + random.choice(dx["findings"]))
    tests = " ".join(t.format(**fill) for t in random.sample(dx["tests"], k=random.randint(1, len(dx["tests"]))))
    drugs = list(random.choice(dx["therapy"]))
    chronic = [c[3] for c in comorb if c[3] and random.random() < 0.8]   # постоянни лекарства от другите болести
    sheet_no = "".join(random.choice("0123456789") for _ in range(8)) + random.choice(["", "ABC" + str(random.randint(1, 9)),
                                                                                     "DE" + str(random.randint(1, 9)) + "D"])
    clinic = f"{random.choice(G.CLINIC_PREFIX)} {random.choice(G.CLINIC_NAMES)}"
    los = random.randint(3, 9)
    return dict(id=f"doc_{idx:05d}", doc_type=doc_type, category=category, visit=visit, discharge=visit + timedelta(days=los),
                sheet_no=sheet_no, reg_no=pat["rzi"] + "".join(random.choice("0123456789") for _ in range(8)),
                clinic=clinic, hospital=random.choice(HOSPITALS), iz_no=f"{random.randint(1000, 39999)}/{visit.year}",
                patient=pat, doctor=doc, spec_code=SPEC_CODE[category], dx=dx, comorbid=comorb, complaints=complaints,
                anamnesis=anamnesis, status=status, vitals=vit, tests=tests, labs=lab_panel(category, rng),
                therapy=drugs, chronic=chronic,
                advice=random.choice(G.ADVICE.get(category, ["Контролен преглед след 1 месец.",
                                                              "Контролен преглед след 3 месеца с изследвания."])),
                time=f"{random.randint(8, 17):02d}:{random.randint(0, 59):02d}")


def rp_lines(r):
    out = [f"Rp. {i}. {b} ({inn}) {dose} - {sig}" for i, (b, inn, dose, sig) in enumerate(r["therapy"], 1)]
    if r["chronic"]:
        out.append("Продължава досегашната терапия: " + "; ".join(f"{b} ({inn}) {dose} - {sig}" for b, inn, dose, sig in r["chronic"]) + ".")
    return out


# =============================================================================
# 3. РИСУВАНЕ С ЗАПИС НА РЕДОВЕТЕ
# =============================================================================
class Page:
    def __init__(self, fonts, serif=False):
        paper = tuple(random.randint(246, 255) for _ in range(3))
        self.img = Image.new("RGBA", (W, H), paper + (255,))
        self.d = ImageDraw.Draw(self.img)
        self.lines = []          # dict(text, box=[x0,y0,x1,y1], kind)
        self.ink = (random.randint(0, 35),) * 3
        regs = [f for f in fonts["regular"] if ("Serif" in f or "times" in f.lower()) == serif] or fonts["regular"]
        bolds = [f for f in fonts["bold"] if ("Serif" in f or "times" in f.lower()) == serif] or fonts["bold"]
        self.reg, self.bold = random.choice(regs), random.choice(bolds)
        self._cache = {}

    def f(self, size, bold=False):
        k = (size, bold)
        if k not in self._cache:
            self._cache[k] = ImageFont.truetype(self.bold if bold else self.reg, size)
        return self._cache[k]

    def text(self, x, y, s, size=20, bold=False, record=True, anchor=None, kind="text"):
        if not s:
            return (x, y, x, y)
        font = self.f(size, bold)
        if anchor == "center":
            x = x - self.d.textlength(s, font=font) / 2
        self.d.text((x, y), s, font=font, fill=self.ink)
        b = self.d.textbbox((x, y), s, font=font)
        if record:
            self.lines.append(dict(text=s, box=[float(v) for v in b], kind=kind))
        return b

    def para(self, x, y, w, s, size=20, lh=None, justify=False, first_bold=None, ymax=None):
        """Текст в колона с ширина w. first_bold: удебелено заглавие в началото на първия ред.
        Връща y след последния ред (или None, ако не се побира до ymax)."""
        font, fb = self.f(size), self.f(size, True)
        lh = lh or int(size * 1.38)
        words = s.split()
        lines, cur = [], []
        lead = (first_bold + " ") if first_bold else ""
        for wd in words:
            test = " ".join(cur + [wd])
            extra = self.d.textlength(lead, font=fb) if (first_bold and not lines) else 0
            if self.d.textlength(test, font=font) + extra <= w or not cur:
                cur.append(wd)
            else:
                lines.append(cur); cur = [wd]
        if cur:
            lines.append(cur)
        for i, ln in enumerate(lines):
            if ymax and y + lh > ymax:
                return None
            xx = x; parts = []
            if i == 0 and first_bold:
                self.d.text((xx, y), first_bold, font=fb, fill=self.ink)
                parts.append(self.d.textbbox((xx, y), first_bold, font=fb))
                xx += self.d.textlength(first_bold + " ", font=fb)
            avail = x + w - xx
            if justify and i < len(lines) - 1 and len(ln) > 1:
                total = sum(self.d.textlength(wd, font=font) for wd in ln)
                gap = (avail - total) / (len(ln) - 1)
                for wd in ln:
                    self.d.text((xx, y), wd, font=font, fill=self.ink)
                    parts.append(self.d.textbbox((xx, y), wd, font=font))
                    xx += self.d.textlength(wd, font=font) + gap
            else:
                t = " ".join(ln)
                self.d.text((xx, y), t, font=font, fill=self.ink)
                parts.append(self.d.textbbox((xx, y), t, font=font))
            txt = ((first_bold + " ") if (i == 0 and first_bold) else "") + " ".join(ln)
            self.lines.append(dict(text=txt, box=[float(min(p[0] for p in parts)), float(min(p[1] for p in parts)),
                                                  float(max(p[2] for p in parts)), float(max(p[3] for p in parts))], kind="text"))
            y += lh
        return y

    def boxes(self, x, y, chars, cell=26, size=20, gaps=(), record=True):
        """Цифри/букви в квадратчета; gaps = позиции, след които има точка (дата, МКБ)."""
        font = self.f(size); xx = x; shown = ""
        for i, ch in enumerate(chars):
            self.d.rectangle([xx, y, xx + cell, y + cell + 4], outline=self.ink, width=2)
            if ch.strip():
                tw = self.d.textlength(ch, font=font)
                self.d.text((xx + (cell - tw) / 2, y + 2), ch, font=font, fill=self.ink)
            shown += ch
            xx += cell
            if i in gaps:
                self.d.text((xx + 2, y + 4), ".", font=font, fill=self.ink); xx += 10; shown += "."
        if record and shown.strip("."):
            self.lines.append(dict(text=shown.strip(), box=[float(x), float(y), float(xx), float(y + cell + 4)], kind="boxed"))
        return xx

    def checkbox(self, x, y, label, checked, size=18):
        s = size + 4
        self.d.rectangle([x, y, x + s, y + s], outline=self.ink, width=2)
        if checked:
            self.d.line([x + 3, y + 3, x + s - 3, y + s - 3], fill=self.ink, width=3)
            self.d.line([x + s - 3, y + 3, x + 3, y + s - 3], fill=self.ink, width=3)
        self.text(x + s + 8, y, label, size)

    def hline(self, x0, x1, y, w=2):
        self.d.line([x0, y, x1, y], fill=self.ink, width=w)

    def vline(self, x, y0, y1, w=2):
        self.d.line([x, y0, x, y1], fill=self.ink, width=w)

    def stamp_and_signature(self, r, x, y):
        G.draw_signature(self.img, x, y)
        sx, sy = random.randint(W // 2, W - 220), y + random.randint(-60, 50)
        before = np.asarray(self.img).copy()
        G.draw_stamp(self.img, sx, sy, r["doctor"], r["category"], r["clinic"], self.reg)
        diff = np.any(np.asarray(self.img) != before, axis=2)
        ys, xs = np.nonzero(diff)
        if len(xs):
            self.lines.append(dict(text="###", box=[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], kind="ignore"))


# ----------------------------------------------------------------------------- бланка: свободен лист
def render_free(r, fonts):
    p = Page(fonts)
    pat, doc = r["patient"], r["doctor"]
    mx = random.randint(80, 115); y = random.randint(65, 95); base = random.randint(19, 23); lh = int(base * 1.4)
    p.text(mx, y, r["clinic"], base, True); y += lh
    p.text(mx, y, f"гр. {pat['city']}, Рег. № {r['reg_no']}", base); y += lh + 8
    p.hline(mx, W - mx, y); y += 18
    p.text(W / 2, y, f"АМБУЛАТОРЕН ЛИСТ № {r['sheet_no']} / {r['visit']:%d.%m.%Y} г.", base + 8, True, anchor="center"); y += lh + 20
    for line in (f"Лекар: {doc['name']}, специалност: {r['category']}, УИН: {doc['uin']}",
                 f"Пациент: {pat['name']}, ЕГН: {pat['egn']}, възраст: {pat['age']} г.", f"Адрес: {pat['address']}"):
        y = p.para(mx, y, W - 2 * mx, line, base) or y
    y += 14
    dxl = f"Основна: {r['dx']['code']} - {r['dx']['name']}" + "".join(f"\nПридружаващи: {c[0]} - {c[1]}" for c in r["comorbid"])
    for title, body in (("АНАМНЕЗА:", r["anamnesis"]), ("ОБЕКТИВНО СЪСТОЯНИЕ:", r["status"] + " " + r["vitals"]),
                        ("ИЗСЛЕДВАНИЯ:", r["tests"]), ("ДИАГНОЗА (МКБ-10):", dxl), ("ТЕРАПИЯ:", "\n".join(rp_lines(r))),
                        ("ПРЕПОРЪКИ:", r["advice"])):
        if y > H - 300:
            break
        p.text(mx, y, title, base, True); y += lh
        for chunk in body.split("\n"):
            ny = p.para(mx, y, W - 2 * mx, chunk, base, ymax=H - 260)
            if ny is None:
                break
            y = ny
        y += 10
    y = max(y + 30, H - 230)
    p.text(mx, y, f"Лекар: ............................  ({doc['name']})", base)
    p.stamp_and_signature(r, mx + 120, y + 70)
    return p


# ----------------------------------------------------------------------------- бланка МЗ-НЗОК (две колони, квадратчета)
def render_nzok(r, fonts):
    p = Page(fonts)
    pat, doc = r["patient"], r["doctor"]
    m, s, t = 50, 15, 19                       # поле, размер на малките надписи, размер на текста
    mid = W // 2 + random.randint(-20, 20)
    y = 40
    p.text(m, y, "Пациент", 21, True)
    p.boxes(m + 110, y, list(pat["egn"]), cell=24, size=18)
    p.boxes(m + 110 + 24 * 10 + 30, y, list(pat["rzi"]), cell=24, size=18)
    p.boxes(m + 110 + 24 * 12 + 50, y, list(f"{random.randint(1, 30):02d}"), cell=24, size=18)
    p.text(mid + 20, y, "Лекар", 21, True)
    p.boxes(mid + 110, y, list(r["reg_no"]), cell=24, size=18)
    y += 34
    p.text(m + 110, y, "ЕГН(ЛНЧ) на пациента", s); p.text(m + 110 + 24 * 10 + 30, y, "РЗОК №", s)
    p.text(m + 110 + 24 * 12 + 50, y, "здравен район", s)
    p.text(mid + 110, y, "регистрационен номер на лечебното заведение", s)
    y += 30
    p.text(m, y, pat["name"].upper() if random.random() < 0.5 else pat["name"], t)
    p.boxes(mid + 110, y, list(doc["uin"]), cell=24, size=18)
    y += 32
    p.text(m, y, "име, презиме и фамилия по лична карта", s); p.text(mid + 110, y, "УИН на лекаря", s)
    y += 28
    p.text(m, y, f"Адрес: гр.(с.) {pat['city']}", t)
    p.boxes(mid + 20, y, list(r["spec_code"]), cell=24, size=18)
    p.text(mid + 90, y, doc["name"].replace("д-р ", "").upper(), t, True)
    y += 32
    p.text(m, y, pat["address"].split(", ", 1)[-1][:52], s + 2)
    p.text(mid + 20, y, "код специалност", s); p.text(mid + 200, y, "име и фамилия", s)
    y += 30
    p.hline(m, W - m, y, 4); y += 14
    b = p.text(m, y, "АМБУЛАТОРЕН ЛИСТ №.", 22, True)
    p.boxes(b[2] + 14, y, list(r["sheet_no"][:12]), cell=24, size=18)
    dd = f"{r['visit']:%d%m%Y}"
    p.text(mid + 150, y, "дата", 20, True)
    p.boxes(mid + 210, y, list(dd), cell=22, size=17, gaps=(1, 3))
    p.text(W - 180, y, "час", 20, True)
    p.boxes(W - 130, y, list(r["time"].replace(":", "")), cell=22, size=17, gaps=(1,))
    y += 44
    p.hline(m, W - m, y, 3); y += 10
    top = y
    p.vline(mid, top, H - 230)
    # ---- лява колона: чавки
    ly = top + 8
    p.text(m + 120, ly, "Посещение за:", 20, True); ly += 32
    visit_kind = random.choice(["консултация", "диспансерен преглед", "профилактика"])
    for lbl in ["консултация", "профилактика", "детско здравеопазване", "диспансерен преглед", "ВСД",
                "експертиза на работоспособността", "по искане на ТЕЛК"]:
        p.checkbox(m, ly, lbl, lbl == visit_kind); ly += 30
    ly += 8
    p.text(m + 120, ly, "Вид преглед", 20, True); ly += 32
    amb = random.random() < 0.9
    p.checkbox(m, ly, "амбулаторен", amb); p.checkbox(m + 260, ly, "домашен", not amb); ly += 30
    first = random.random() < 0.6
    p.checkbox(m + 30, ly, "първичен", first); p.checkbox(m + 290, ly, "вторичен", not first); ly += 40
    p.text(m + 100, ly, "Издадени документи", 20, True); ly += 32
    for lbl in ["Медицински направления за консултация", "Направления за МДД", "рецепта / електронно предписание",
                "болничен лист", "медицинска бележка", "етапна епикриза"]:
        p.checkbox(m, ly, lbl, random.random() < 0.25); ly += 30
    # ---- дясна колона
    x0, cw = mid + 15, W - m - mid - 25
    ry = top + 8
    ymax = H - 240
    p.text(x0, ry, "Основна диагноза", 20, True)
    code = r["dx"]["code"]
    p.text(x0 + cw - 210, ry, "МКБ", 18)
    p.boxes(x0 + cw - 160, ry - 2, list(code.replace(".", "")), cell=24, size=18, gaps=(2,) if "." in code else ())
    ry += 34
    ry = p.para(x0, ry, cw, r["dx"]["name"], t) + 8
    p.hline(x0, x0 + cw, ry, 1); ry += 8
    p.text(x0, ry, "Придружаващи заболявания и усложнения", 19, True); ry += 32
    for c in r["comorbid"][:3]:
        p.text(x0, ry, c[1], t)
        p.boxes(x0 + cw - 160, ry - 2, list(c[0].replace(".", "")), cell=24, size=18, gaps=(2,) if "." in c[0] else ())
        ry += 32
    ry += 6
    for title, body in (("Анамнеза", r["anamnesis"]), ("Обективно състояние", r["status"] + " " + r["vitals"]),
                        ("Изследвания", r["tests"]), ("Терапия", "\n".join(rp_lines(r)))):
        if ry > ymax - 60:
            break
        p.hline(x0, x0 + cw, ry, 1); ry += 6
        p.text(x0, ry, title, 20, True); ry += 30
        for chunk in body.split("\n"):
            ny = p.para(x0, ry, cw, chunk, t - 1, ymax=ymax)
            if ny is None:
                break
            ry = ny
        ry += 8
    p.hline(m, W - m, H - 225, 3)
    p.text(m, H - 210, "Информиран съм за необходимите медицински дейности, назначената терапия и очакваните резултати", s + 1)
    p.text(m, H - 120, "Лекар/медицинска сестра/акушерка", s + 1)
    p.stamp_and_signature(r, m + 80, H - 165)
    return p


# ----------------------------------------------------------------------------- епикриза
def render_epi(r, fonts):
    p = Page(fonts, serif=random.random() < 0.6)
    pat = r["patient"]
    m = random.randint(60, 90); base = random.randint(19, 22); lh = int(base * 1.36)
    y = 45
    p.text(W / 2, y, r["hospital"], 34, True, anchor="center"); y += 46
    p.text(W / 2, y, f"гр. {pat['city']}, ул. „{random.choice(['Иван Вазов', 'Христо Ботев', 'Г. С. Раковски', 'Шипка'])}“ № {random.randint(1, 90)}", 18, anchor="center"); y += 30
    p.hline(m, W - m, y, 2); y += 10
    p.text(W / 2, y, DEPARTMENT[r["category"]], 26, anchor="center"); y += 40
    chief = f"Началник отделение: {G.make_doctor(pat['rzi'])['name'].replace('д-р', 'Д-р')}"
    p.text(m, y, chief, 17, True)
    doc_line = f"Лекуващ лекар: {r['doctor']['name'].replace('д-р', 'Д-р')}"
    tw = p.d.textlength(doc_line, font=p.f(17, True))
    p.text(max(m, W - m - tw), y, doc_line, 17, True); y += 40
    p.text(W / 2, y, "ЕПИКРИЗА", 28, True, anchor="center"); y += 44
    p.text(W / 2, y, f"към ИЗ № {r['iz_no']}", 21, anchor="center"); y += 32
    y = p.para(m, y, W - 2 * m, f"на {pat['name']}, {pat['age']} г., ЕГН {pat['egn']}, от гр. {pat['city']}", base) + 2
    p.text(W / 2, y, f"дата на постъпване: {r['visit']:%d.%m.%Y} г., дата на изписване: {r['discharge']:%d.%m.%Y} г.", base - 1, anchor="center")
    y += lh + 14
    ymax = H - 200
    dxl = f"{r['dx']['code']} {r['dx']['name']}" + ("; придружаващи: " + "; ".join(f"{c[0]} {c[1]}" for c in r["comorbid"]) if r["comorbid"] else "")
    blocks = [("ДИАГНОЗА МКБ 10:", dxl), ("АНАМНЕЗА:", r["anamnesis"]),
              ("ОБЕКТИВНО СЪСТОЯНИЕ:", r["status"] + " " + r["vitals"]),
              ("ИЗСЛЕДВАНИЯ:", f"Лаборатория: КЛИНИЧНА ЛАБОРАТОРИЯ Номер: {random.randint(10000, 99999)} От дата: {r['visit']:%d.%m.%Y} " + r["labs"] + " " + r["tests"]),
              ("ПРОВЕДЕНО ЛЕЧЕНИЕ:", "; ".join(f"{b} ({inn}) {dose}" for b, inn, dose, _ in r["therapy"]) + "."),
              ("ПРЕПОРЪКИ ПРИ ИЗПИСВАНЕ:", " ".join(rp_lines(r)) + " " + r["advice"])]
    if random.random() < 0.5:   # диагнозата е след анамнезата в някои болници
        blocks[0], blocks[1] = blocks[1], blocks[0]
    for title, body in blocks:
        ny = p.para(m, y, W - 2 * m, body, base, lh=lh, justify=True, first_bold=title, ymax=ymax)
        if ny is None:
            break
        y = ny + 6
    y = max(y + 20, H - 180)
    p.text(m, y, "Лекуващ лекар: ....................", base)
    chief = "Началник отделение: ...................."
    tw = p.d.textlength(chief, font=p.f(base))
    p.text(max(m, W - m - tw), y, chief, base)
    p.stamp_and_signature(r, m + 200, y + 70)
    return p


RENDER = {"free": render_free, "nzok": render_nzok, "epi": render_epi}


# =============================================================================
# 4. ЗАПИС НА ФАЙЛОВЕ
# =============================================================================
def work(args):
    idx, out, seed, fonts, category, doc_type = args
    np.random.seed((seed * 7 + idx) % 2 ** 32)   # draw_stamp ползва глобалния np.random
    r = build_record(idx, seed + idx, category, doc_type)
    p = RENDER[r["doc_type"]](r, fonts)
    clean = p.img.convert("RGB")
    cid = r["id"]
    clean.save(os.path.join(out, "clean", f"{cid}.png"), optimize=True)
    rng = np.random.default_rng(seed * 7 + idx)
    photo, P = A.augment(clean, rng)
    quads = A.transform_boxes([l["box"] for l in p.lines], P)
    # изправяне: в истинската система ocr_pipeline завърта листа; тук завъртаме снимката обратно
    rot = P.get("rotation", 0)
    if rot:
        Wf, Hf = P["frame"]
        photo = photo.rotate(rot, expand=True)
        def unrot(x, y):     # точка в кадъра -> точка в изправения кадър (обратно на часовника с rot)
            if rot == 90:
                return y, Wf - x
            if rot == 180:
                return Wf - x, Hf - y
            return Hf - y, x       # 270
        quads = [[list(unrot(x, y)) for x, y in q] for q in quads]
    photo.save(os.path.join(out, "photo", f"{cid}.jpg"), quality=int(rng.integers(55, 92)))
    text = "\n".join(l["text"] for l in p.lines if l["kind"] != "ignore")
    pat = r["patient"]
    return {
        "id": cid, "doc_type": r["doc_type"], "category": r["category"],
        "clean_image": f"clean/{cid}.png", "photo_image": f"photo/{cid}.jpg",
        "text": text,
        "labels": {"icd10": r["dx"]["code"], "diagnosis": r["dx"]["name"],
                   "comorbidities": [c[0] for c in r["comorbid"]], "comorbidity_specialties": [c[2] for c in r["comorbid"]],
                   "date": f"{r['visit']:%d.%m.%Y}", "symptoms": r["complaints"],
                   "therapy": [{"brand": b, "inn": i, "dose": d, "sig": s} for b, i, d, s in r["therapy"] + r["chronic"]]},
        "fields": {"sheet_no": r["sheet_no"], "reg_no": r["reg_no"], "uin": r["doctor"]["uin"], "spec_code": r["spec_code"],
                   "iz_no": r["iz_no"] if r["doc_type"] == "epi" else None},
        "pii": {"patient_name": pat["name"], "egn": pat["egn"], "address": pat["address"],
                "doctor_name": r["doctor"]["name"], "uin": r["doctor"]["uin"]},
        "lines": [dict(text=l["text"], kind=l["kind"], box_clean=l["box"], quad_photo=q) for l, q in zip(p.lines, quads)],
        "augment": {k: v for k, v in P.items() if k not in ("M",)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="data/_sample")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--start", type=int, default=1, help="продължава от този номер (добавя към labels.jsonl)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    fonts = G.find_fonts("fonts")
    for sub in ("clean", "photo"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    # равномерно по специалности и видове документи
    combos = [(s, t) for s in SPECIALTIES for t in ("free", "nzok", "epi")]
    jobs = [(i, a.out, a.seed, fonts) + combos[i % len(combos)] for i in range(a.start, a.start + a.n)]
    mode = "w" if a.start == 1 else "a"
    with open(os.path.join(a.out, "labels.jsonl"), mode, encoding="utf-8") as fo, Pool(a.workers) as pool:
        for k, row in enumerate(pool.imap(work, jobs, chunksize=4), 1):
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 50 == 0 or k == a.n:
                print(f"{a.start + k - 1}/{a.start + a.n - 1}", flush=True)
    print("Готово:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
