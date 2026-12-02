#!/usr/bin/env python3
"""
Генератор на синтетични български амбулаторни листове (текст + изображения).

За всеки документ се създават:
  out/clean/doc_00001.png   - чисто сканиране
  out/noisy/doc_00001.jpg   - същият документ, "сниман с телефон" (шум, наклон, сянка, размазване...)
  out/labels.jsonl          - ред на документ: точен текст, категория, МКБ-10, симптоми, лекарства, жизнени показатели

Защо не Faker: Faker('bg_BG') дава американски адреси ("Овнарски Dam Suite 359, WV"),
а шрифтът по подразбиране в Pillow няма кирилица -> квадратчета. Тук и двете са решени:
собствени български списъци + проверка, че шрифтът наистина рисува кирилица.

Всички лица, ЕГН, УИН и адреси са ИЗМИСЛЕНИ. Не ползвайте реални данни.

Употреба:
  python generate_dataset.py --n 5000 --out dataset
  python generate_dataset.py --n 20 --out test_run --seed 1     # бърз тест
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

# =============================================================================
# 1. ШРИФТОВЕ (с проверка за кирилица)
# =============================================================================
FONT_CANDIDATES = {
    "regular": [
        "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/verdana.ttf", "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    ],
    "bold": [
        "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/timesbd.ttf", "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/verdanab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
}


def supports_cyrillic(path):
    """Шрифт без кирилица рисува 'Ж' като празно квадратче (.notdef) - същото като несъществуващ символ."""
    def pic(f, s):
        im = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(im).text((4, 4), s, font=f, fill=255)
        return np.asarray(im)
    try:
        f = ImageFont.truetype(path, 32)
        notdef = pic(f, "\u0378")  # неразпределена Unicode позиция -> .notdef (квадратче)
        return all(pic(f, ch).any() and not np.array_equal(pic(f, ch), notdef) for ch in "Жщю")
    except Exception:
        return False


def find_fonts(extra_dir=None):
    found = {"regular": [], "bold": []}
    for kind, paths in FONT_CANDIDATES.items():
        for p in paths:
            if os.path.exists(p) and supports_cyrillic(p):
                found[kind].append(p)
    if extra_dir and os.path.isdir(extra_dir):
        for fn in os.listdir(extra_dir):
            if fn.lower().endswith((".ttf", ".otf")):
                p = os.path.join(extra_dir, fn)
                if supports_cyrillic(p):
                    found["bold" if "bold" in fn.lower() or fn.lower().endswith("bd.ttf") else "regular"].append(p)
    if not found["regular"]:
        sys.exit("Не е намерен шрифт с кирилица. Сложете .ttf файл (напр. DejaVuSans.ttf) в папка 'fonts' "
                 "и подайте --fonts fonts")
    if not found["bold"]:
        found["bold"] = found["regular"]
    return found


# =============================================================================
# 2. ИЗМИСЛЕНИ ЛИЧНИ ДАННИ (български)
# =============================================================================
MALE_FIRST = ["Георги", "Иван", "Димитър", "Николай", "Петър", "Христо", "Стоян", "Тодор", "Васил", "Атанас",
              "Йордан", "Калоян", "Красимир", "Любомир", "Мартин", "Пламен", "Радослав", "Симеон", "Цветан",
              "Владимир", "Емил", "Борислав", "Ангел", "Кирил", "Огнян", "Валентин", "Стефан", "Илия"]
FEMALE_FIRST = ["Мария", "Иванка", "Елена", "Йорданка", "Пенка", "Даниела", "Росица", "Цветанка", "Галина",
                "Надежда", "Светла", "Милена", "Десислава", "Петя", "Гергана", "Антоанета", "Веселина",
                "Радка", "Стефка", "Теодора", "Виктория", "Николета", "Емилия", "Снежана", "Катя", "Лиляна"]
SURNAME_ROOTS = ["Иванов", "Петров", "Георгиев", "Димитров", "Николов", "Стоянов", "Тодоров", "Христов",
                 "Попов", "Колев", "Ангелов", "Йорданов", "Маринов", "Василев", "Атанасов", "Костов",
                 "Илиев", "Кирилов", "Стефанов", "Михайлов", "Пеев", "Добрев", "Цонев", "Минчев",
                 "Радев", "Славов", "Бонев", "Жеков", "Вълчев", "Генчев", "Лазаров", "Русев"]

# Бащино име -> правилна форма (Васил -> Василев, Николай -> Николаев, Илия -> Илиев)
PATRONYMIC = {"Георги": "Георгиев", "Димитър": "Димитров", "Николай": "Николаев", "Христо": "Христов",
              "Васил": "Василев", "Йордан": "Йорданов", "Любомир": "Любомиров", "Илия": "Илиев",
              "Петър": "Петров", "Тодор": "Тодоров", "Ангел": "Ангелов", "Кирил": "Кирилов",
              "Емил": "Емилов", "Симеон": "Симеонов", "Цветан": "Цветанов", "Стефан": "Стефанов"}

CITIES = [  # (град, пощенски код, РЗИ код, квартали/улици)
    ("София", "1000", "22", ["ж.к. „Люлин“", "ж.к. „Младост 1“", "ж.к. „Надежда 2“", "ж.к. „Дружба 1“",
                               "ул. „Пиротска“", "бул. „Витоша“", "ул. „Шипка“", "ж.к. „Красна поляна“"]),
    ("Пловдив", "4000", "16", ["ж.к. „Тракия“", "ул. „Капитан Райчо“", "бул. „Шести септември“", "ж.к. „Смирненски“"]),
    ("Варна", "9000", "03", ["ж.к. „Младост“", "ул. „Цар Симеон I“", "ж.к. „Владислав Варненчик“", "бул. „Сливница“"]),
    ("Бургас", "8000", "02", ["ж.к. „Изгрев“", "ж.к. „Славейков“", "ул. „Александровска“", "ж.к. „Меден рудник“"]),
    ("Русе", "7000", "18", ["ж.к. „Дружба 3“", "ул. „Борисова“", "ж.к. „Здравец“"]),
    ("Стара Загора", "6000", "24", ["ж.к. „Три чучура“", "ул. „Цар Иван Шишман“", "ж.к. „Казански“"]),
    ("Плевен", "5800", "15", ["ж.к. „Сторгозия“", "ул. „Васил Левски“", "ж.к. „Дружба“"]),
    ("Велико Търново", "5000", "04", ["ул. „Никола Габровски“", "ж.к. „Бузлуджа“", "ул. „Стефан Стамболов“"]),
    ("Благоевград", "2700", "01", ["ул. „Тодор Александров“", "ж.к. „Освобождение“"]),
    ("Шумен", "9700", "27", ["ж.к. „Тракия“", "бул. „Славянски“"]),
    ("Хасково", "6300", "26", ["ж.к. „Орфей“", "ул. „Г. С. Раковски“"]),
    ("Враца", "3000", "06", ["ж.к. „Сениче“", "ул. „Христо Ботев“"]),
]

CLINIC_PREFIX = ["Медицински център", "ДКЦ", "Медико-дентален център", "Групова практика за специализирана помощ",
                 "Индивидуална практика за специализирана помощ"]
CLINIC_NAMES = ["„Асклепий-Мед“", "„Здраве Плюс“", "„Хипократ 7“", "„Медика Вита“", "„Кардиомед-Юг“",
                "„Св. Лука Медикъл“", "„Балкан Мед“", "„Евромедикус“", "„Пулс“", "„Ендомед“", "„Респиро“"]

SPEC_CODES = {"Кардиология": "05", "Ендокринология": "16", "Пулмология": "17"}  # условни кодове


def egn_checksum(nine):
    w = [2, 4, 8, 5, 10, 9, 7, 3, 6]
    s = sum(int(d) * k for d, k in zip(nine, w)) % 11
    return "0" if s == 10 else str(s)


def make_egn(birth: date, male: bool):
    y, m, d = birth.year, birth.month, birth.day
    if y >= 2000:
        m += 40
    elif y < 1900:
        m += 20
    region = random.randint(0, 99)  # 7-8-ма цифра
    ninth = random.choice([0, 2, 4, 6, 8] if male else [1, 3, 5, 7, 9])
    nine = f"{y % 100:02d}{m:02d}{d:02d}{region:02d}{ninth}"
    return nine + egn_checksum(nine)


def make_person(age_min, age_max, visit):
    male = random.random() < 0.5
    age = random.randint(age_min, age_max)
    birth = visit - timedelta(days=age * 365 + random.randint(0, 364))
    root = random.choice(SURNAME_ROOTS)
    father = random.choice(MALE_FIRST)
    middle = PATRONYMIC.get(father, father + "ов")
    if male:
        first, middle, last = random.choice(MALE_FIRST), middle, root
    else:
        first, middle, last = random.choice(FEMALE_FIRST), middle + "а", root + "а"
    city, zipc, rzi, streets = random.choice(CITIES)
    st = random.choice(streets)
    if st.startswith("ж.к."):
        addr = f"гр. {city} {zipc}, {st} бл. {random.randint(1, 450)}, вх. {random.choice('АБВГ')}, " \
               f"ет. {random.randint(1, 14)}, ап. {random.randint(1, 90)}"
    else:
        addr = f"гр. {city} {zipc}, {st} № {random.randint(1, 120)}"
    real_age = visit.year - birth.year - ((visit.month, visit.day) < (birth.month, birth.day))
    return {"name": f"{first} {middle} {last}", "male": male, "birth": birth, "age": real_age,
            "egn": make_egn(birth, male), "address": addr, "city": city, "rzi": rzi}


def make_doctor(rzi):
    male = random.random() < 0.45
    first = random.choice(MALE_FIRST if male else FEMALE_FIRST)
    last = random.choice(SURNAME_ROOTS) + ("" if male else "а")
    uin = rzi + "".join(str(random.randint(0, 9)) for _ in range(8))
    return {"name": f"д-р {first} {last}", "uin": uin}


# =============================================================================
# 3. МЕДИЦИНСКО СЪДЪРЖАНИЕ
#    Всеки ключ: МКБ-10 код -> описание + пулове за анамнеза/статус/терапия.
#    Лекарствата са с реалистични дозировки (търговско име + INN).
# =============================================================================
D = {
    "Кардиология": [
        dict(code="I10", name="Есенциална (първична) хипертония", age=(40, 85),
             complaints=["цефалгия, предимно в тилната област", "световъртеж (вертиго)", "шум в ушите",
                         "сърцебиене (палпитации)", "лесна уморяемост", "епизоди на зачервяване на лицето",
                         "периодична прекордиална тежест"],
             history=["Хипертония от {y} години, нередовен прием на медикаменти.",
                      "Повишени стойности на АН от около {y} години, досега без системно лечение."],
             bp=((150, 185), (90, 110)), hr=(68, 96),
             findings=["Сърдечна дейност ритмична, тонове ясни, акцент на II тон над аортата.",
                       "Сърдечна дейност ритмична, ясни тонове, без патологични шумове."],
             tests=["ЕКГ: синусов ритъм, ЧСС {hr}/мин, ляв тип, без остри ST-T промени."],
             therapy=[[("Престариум", "периндоприл", "5 мг", "1 х 1 т. сутрин"),
                       ("Норваск", "амлодипин", "5 мг", "1 х 1 т. вечер")],
                      [("Лодоз", "бизопролол/хидрохлоротиазид", "5/6,25 мг", "1 х 1 т. сутрин")],
                      [("Тритейс", "рамиприл", "5 мг", "1 х 1 т. сутрин"),
                       ("Тертенсиф SR", "индапамид", "1,5 мг", "1 х 1 т. сутрин")]]),
        dict(code="I25.1", name="Атеросклеротична болест на сърцето", age=(50, 85),
             complaints=["стенокардна болка при физическо натоварване, отзвучаваща в покой",
                         "задух (диспнея) при изкачване на 1-2 етажа", "стягане зад гръдната кост",
                         "лесна уморяемост"],
             history=["Преживян миокарден инфаркт преди {y} години, ПКИ със стент на LAD.",
                      "Стабилна стенокардия от {y} години."],
             bp=((125, 150), (75, 90)), hr=(58, 78),
             findings=["Сърдечна дейност ритмична, тонове леко приглушени, без шумове.",
                       "Сърдечна дейност ритмична, без патологични шумове. Дишане везикуларно."],
             tests=["ЕКГ: синусов ритъм, ЧСС {hr}/мин, Q-зъбци в II, III, aVF.",
                    "ЕхоКГ: EF 48%, хипокинезия на долната стена."],
             therapy=[[("Аспирин протект", "ацетилсалицилова киселина", "100 мг", "1 х 1 т. след обяд"),
                       ("Конкор", "бизопролол", "5 мг", "1 х 1 т. сутрин"),
                       ("Аторис", "аторвастатин", "40 мг", "1 х 1 т. вечер")],
                      [("Плавикс", "клопидогрел", "75 мг", "1 х 1 т. дневно"),
                       ("Розувастатин Актавис", "розувастатин", "20 мг", "1 х 1 т. вечер"),
                       ("Нитроминт", "нитроглицерин", "0,4 мг/доза", "сублингвално при болка")]]),
        dict(code="I48", name="Предсърдно мъждене и трептене", age=(55, 90),
             complaints=["неравномерно сърцебиене", "задух при физическо усилие", "отпадналост",
                         "световъртеж", "чувство за прескачане на сърцето"],
             history=["Пароксизми на ритъмни нарушения от {y} години.",
                      "Хипертония от {y} години."],
             bp=((120, 160), (70, 95)), hr=(88, 132),
             findings=["Сърдечна дейност аритмична, тонове с различна сонорност, пулсов дефицит.",
                       "Сърдечна дейност абсолютно аритмична, без шумове."],
             tests=["ЕКГ: предсърдно мъждене с камерна честота {hr}/мин.",
                    "CHA2DS2-VASc: 3 т. HAS-BLED: 1 т."],
             therapy=[[("Ксарелто", "ривароксабан", "20 мг", "1 х 1 т. с вечеря"),
                       ("Конкор", "бизопролол", "5 мг", "1 х 1 т. сутрин")],
                      [("Еликуис", "апиксабан", "5 мг", "2 х 1 т. дневно"),
                       ("Беталок ЗОК", "метопролол", "50 мг", "1 х 1 т. сутрин")],
                      [("Прадакса", "дабигатран", "150 мг", "2 х 1 капс. дневно"),
                       ("Кордарон", "амиодарон", "200 мг", "1 х 1 т. 5 дни седмично")]]),
        dict(code="I50.0", name="Застойна сърдечна недостатъчност", age=(60, 92),
             complaints=["диспнея при минимално усилие", "ортопнея - спи с 2-3 възглавници",
                         "отоци по подбедриците, по-изразени вечер", "нощна кашлица", "намален толеранс към усилие"],
             history=["Исхемична кардиомиопатия от {y} години.", "Хипертония от {y} години."],
             bp=((105, 140), (60, 85)), hr=(78, 104),
             findings=["Сърдечна дейност ритмична, тахикардна, ритъм на галоп. Двустранно базални влажни хрипове. "
                       "Хепатомегалия +2 см. Двустранни перималеоларни отоци.",
                       "Сърдечна дейност ритмична, приглушени тонове. Отслабено дишане базално вдясно. Отоци по подбедриците."],
             tests=["NT-proBNP: 2850 pg/ml.", "ЕхоКГ: EF 32%, дилатирана лява камера."],
             therapy=[[("Фурантрил", "фуроземид", "40 мг", "1 х 1 т. сутрин"),
                       ("Верошпирон", "спиронолактон", "25 мг", "1 х 1 т. дневно"),
                       ("Ентресто", "сакубитрил/валсартан", "49/51 мг", "2 х 1 т. дневно"),
                       ("Джардинс", "емпаглифлозин", "10 мг", "1 х 1 т. сутрин")],
                      [("Торасемид", "торасемид", "10 мг", "1 х 1 т. сутрин"),
                       ("Конкор", "бизопролол", "2,5 мг", "1 х 1 т. сутрин"),
                       ("Форсига", "дапаглифлозин", "10 мг", "1 х 1 т. сутрин")]]),
    ],
    "Ендокринология": [
        dict(code="E11.9", name="Неинсулинозависим захарен диабет без усложнения", age=(40, 85),
             complaints=["полиурия", "полидипсия", "сухота в устата", "лесна уморяемост",
                         "сърбеж по кожата", "замъглено зрение", "покачване на тегло"],
             history=["Захарен диабет тип 2 от {y} години.", "Установени повишени стойности на КЗ преди {y} месеца."],
             bp=((125, 150), (75, 92)), hr=(66, 88),
             findings=["Затлъстяване от централен тип. Кожа суха. Периферни пулсации запазени.",
                       "Повишено хранене. Сърдечна дейност ритмична. Сетивност на долни крайници запазена."],
             tests=["КЗ на гладно: {glu} ммол/л. HbA1c: {hba1c}%.", "Креатинин: 84 мкмол/л. eGFR: 78 мл/мин."],
             therapy=[[("Глюкофаж XR", "метформин", "1000 мг", "1 х 1 т. с вечеря")],
                      [("Сиофор", "метформин", "850 мг", "2 х 1 т. с храна"),
                       ("Диапрел MR", "гликлазид", "60 мг", "1 х 1 т. със закуска")],
                      [("Янумет", "ситаглиптин/метформин", "50/1000 мг", "2 х 1 т. с храна"),
                       ("Джардинс", "емпаглифлозин", "10 мг", "1 х 1 т. сутрин")]]),
        dict(code="E10.9", name="Инсулинозависим захарен диабет без усложнения", age=(18, 60),
             complaints=["епизоди на хипогликемия - тремор, изпотяване", "колебания в кръвната захар",
                         "полиурия", "отслабване на тегло"],
             history=["Захарен диабет тип 1 от {y} години, на интензифицирано инсулиново лечение."],
             bp=((110, 130), (65, 85)), hr=(64, 86),
             findings=["Нормостеничен. Места на инжектиране без липодистрофии.",
                       "Кожа с нормален цвят. Сърдечна дейност ритмична."],
             tests=["КЗ на гладно: {glu} ммол/л. HbA1c: {hba1c}%."],
             therapy=[[("Тресиба", "инсулин деглудек", "18 Е", "s.c. вечер"),
                       ("НовоРапид", "инсулин аспарт", "6-8-6 Е", "s.c. преди основните хранения")],
                      [("Лантус", "инсулин гларжин", "20 Е", "s.c. в 22 ч."),
                       ("Хумалог", "инсулин лиспро", "6-8-6 Е", "s.c. преди хранене")]]),
        dict(code="E03.9", name="Хипотиреоидизъм, неуточнен", age=(25, 80),
             complaints=["отпадналост", "зиморничавост", "сънливост", "запек", "наддаване на тегло",
                         "суха кожа", "косопад", "отоци около очите"],
             history=["Автоимунен тиреоидит (Хашимото) от {y} години."],
             bp=((110, 140), (70, 90)), hr=(54, 68),
             findings=["Щитовидна жлеза неувеличена, с плътно-еластична консистенция. Кожа суха, бледа.",
                       "Лек периорбитален оток. Брадикардия. Щитовидна жлеза палпаторно без възли."],
             tests=["TSH: {tsh} mIU/L. FT4: 8,4 pmol/L. Anti-TPO: 412 IU/ml.",
                    "Ехография на щитовидна жлеза: хипоехогенен, нехомогенен паренхим."],
             therapy=[[("Еутирокс", "левотироксин", "50 мкг", "1 х 1 т. сутрин на гладно")],
                      [("L-Тироксин Берлин-Хеми", "левотироксин", "75 мкг", "1 х 1 т. 30 мин. преди закуска")]]),
        dict(code="E05.0", name="Тиреотоксикоза с дифузна гуша", age=(20, 65),
             complaints=["сърцебиене", "изпотяване", "тремор на ръцете", "отслабване на тегло при запазен апетит",
                         "раздразнителност", "безсъние", "непоносимост към топлина"],
             history=["Оплакванията са от около {y} месеца."],
             bp=((130, 155), (60, 80)), hr=(98, 124),
             findings=["Дифузно увеличена щитовидна жлеза, мека, неболезнена. Фин тремор на пръстите. "
                       "Кожа топла, влажна. Лек екзофталм.",
                       "Тахикардия. Щитовидна жлеза дифузно увеличена, над нея съдов шум."],
             tests=["TSH: 0,01 mIU/L. FT4: 46 pmol/L. TRAb: 8,2 IU/L."],
             therapy=[[("Тирозол", "тиамазол", "10 мг", "3 х 1 т. дневно"),
                       ("Конкор", "бизопролол", "5 мг", "1 х 1 т. сутрин")],
                      [("Метизол", "тиамазол", "5 мг", "3 х 2 т. дневно"),
                       ("Пропранолол Софарма", "пропранолол", "40 мг", "3 х 1 т. дневно")]]),
    ],
    "Пулмология": [
        dict(code="J45.0", name="Астма с преобладаващ алергичен компонент", age=(18, 65),
             complaints=["пристъпи на експираторна диспнея", "свиркащо дишане", "суха дразнеща кашлица, по-изразена нощем",
                         "стягане в гърдите", "кихане и ринорея при контакт с полени"],
             history=["Бронхиална астма от {y} години. Алергия към полени и домашен прах."],
             bp=((110, 135), (65, 85)), hr=(72, 98), temp=(36.4, 36.8), spo2=(94, 98),
             findings=["Дишане везикуларно, удължен експириум, единични сухи свиркащи хрипове двустранно.",
                       "Перкуторно ясен белодробен тон. Аускултаторно удължено издишване, сухи хрипове."],
             tests=["ФИД: ФЕО1 72% от должния, положителен бронходилататорен тест (+16%)."],
             therapy=[[("Симбикорт Турбухалер", "будезонид/формотерол", "160/4,5 мкг", "2 х 1 инхалация"),
                       ("Сингулер", "монтелукаст", "10 мг", "1 х 1 т. вечер")],
                      [("Серетид Дискус", "салметерол/флутиказон", "50/250 мкг", "2 х 1 инхалация"),
                       ("Вентолин", "салбутамол", "100 мкг/доза", "1-2 впръсквания при пристъп")]]),
        dict(code="J44.9", name="Хронична обструктивна белодробна болест, неуточнена", age=(50, 85),
             complaints=["хронична продуктивна кашлица с бяла храчка", "диспнея при усилие",
                         "свиркащо дишане", "чести респираторни инфекции"],
             history=["Тютюнопушене - 40 пакетогодини.", "ХОББ от {y} години."],
             bp=((125, 150), (75, 90)), hr=(78, 100), temp=(36.5, 36.9), spo2=(89, 94),
             findings=["Емфизематозен гръден кош. Хиперсонорен перкуторен тон. Отслабено везикуларно дишане, "
                       "удължен експириум, сухи хрипове двустранно.",
                       "Бъчвовиден гръден кош. Отслабено дишане двустранно с разпръснати сухи хрипове."],
             tests=["ФИД: ФЕО1/ФВК 0,58; ФЕО1 54% от должния.", "Рентгенография: белези на емфизем."],
             therapy=[[("Спирива Респимат", "тиотропий", "2,5 мкг", "1 х 2 инхалации сутрин")],
                      [("Аноро Елипта", "умеклидиниум/вилантерол", "55/22 мкг", "1 х 1 инхалация дневно"),
                       ("Флуимуцил", "ацетилцистеин", "600 мг", "1 х 1 т. дневно")],
                      [("Трелиджи Елипта", "флутиказон/умеклидиниум/вилантерол", "92/55/22 мкг", "1 х 1 инхалация")]]),
        dict(code="J18.9", name="Пневмония, неуточнена", age=(25, 85),
             complaints=["фебрилитет до 39°C", "продуктивна кашлица с жълто-зелена храчка", "втрисане",
                         "болка в гърдите при дишане", "отпадналост", "задух"],
             history=["Оплакванията са от {y} дни.", "Без придружаващи заболявания."],
             bp=((110, 135), (65, 85)), hr=(92, 112), temp=(38.1, 39.4), spo2=(91, 95),
             findings=["Притъпен перкуторен тон базално вдясно. Аускултаторно крепитации и бронхиално дишане вдясно базално.",
                       "Отслабено дишане вляво базално с влажни дребномехурни хрипове."],
             tests=["ПКК: левкоцити 14,2 x10^9/л, CRP 96 мг/л.", "Рентгенография: инфилтративна сянка в долното поле вдясно."],
             therapy=[[("Аугментин", "амоксицилин/клавуланова киселина", "875/125 мг", "2 х 1 т. 7 дни"),
                       ("АЦЦ", "ацетилцистеин", "600 мг", "1 х 1 т. дневно"),
                       ("Парацетамол", "парацетамол", "500 мг", "при t° над 38,5°C")],
                      [("Сумамед", "азитромицин", "500 мг", "1 х 1 т. 3 дни"),
                       ("Цефтриаксон", "цефтриаксон", "1 г", "i.m. 1 х дневно 7 дни")]]),
        dict(code="J20.9", name="Остър бронхит, неуточнен", age=(18, 80),
             complaints=["кашлица, първоначално суха, след това продуктивна", "субфебрилитет", "болки в гърлото",
                         "хрема", "дразнене зад гръдната кост"],
             history=["Оплакванията са от {y} дни след простуда."],
             bp=((110, 135), (65, 85)), hr=(74, 96), temp=(37.1, 37.9), spo2=(95, 98),
             findings=["Везикуларно дишане с разпръснати сухи и единични влажни хрипове двустранно.",
                       "Гърло зачервено. Дишане везикуларно, със сухи хрипове."],
             tests=["ПКК: в норма. CRP: 12 мг/л."],
             therapy=[[("Флуимуцил", "ацетилцистеин", "600 мг", "1 х 1 т. дневно"),
                       ("Ибупрофен", "ибупрофен", "400 мг", "при нужда, до 3 пъти дневно")],
                      [("Бромхексин", "бромхексин", "8 мг", "3 х 1 т. дневно"),
                       ("Синекод", "бутамират", "сироп", "3 х 15 мл")]]),
    ],
}

FAMILY = ["Фамилна обремененост: майка с хипертония.", "Фамилна обремененост: баща с прекаран инфаркт.",
          "Фамилна обремененост: майка със захарен диабет тип 2.", "Фамилна обремененост: брат с бронхиална астма.",
          "Без фамилна обремененост.", "Фамилна обремененост: баща с мозъчен инсулт."]
COMORBID = {  # придружаващи заболявания от ДРУГИ специалности -> правят класификацията по-трудна
    "Кардиология": [("E11.9", "Захарен диабет тип 2"), ("E66.0", "Затлъстяване"), ("J44.9", "ХОББ")],
    "Ендокринология": [("I10", "Есенциална хипертония"), ("E78.0", "Чиста хиперхолестеролемия")],
    "Пулмология": [("I10", "Есенциална хипертония"), ("J30.1", "Алергичен ринит")],
}
ADVICE = {
    "Кардиология": ["Самоконтрол на АН и пулс, водене на дневник. Контрол след 1 месец.",
                    "Ограничаване на готварската сол под 5 г/ден. Контрол след 1 месец."],
    "Ендокринология": ["Диабетна диета, самоконтрол на КЗ. Контрол след 3 месеца с HbA1c.",
                       "Контрол на TSH след 6 седмици."],
    "Пулмология": ["Спиране на тютюнопушенето. Дихателна гимнастика.",
                   "Обилни течности, домашен режим. Контролна рентгенография след 4 седмици."],
}
ALLERGY = ["Алергии: не съобщава.", "Алергии: пеницилин.", "Алергии: не съобщава.", "Алергии: аналгин.", "Алергии: НСПВС."]


# =============================================================================
# 4. СГЛОБЯВАНЕ НА ДОКУМЕНТА (структура -> текст)
# =============================================================================
def build_record(idx, category=None):
    category = category or random.choice(list(D))
    dx = random.choice(D[category])
    visit = date(2025, 1, 1) + timedelta(days=random.randint(0, 600))
    pat = make_person(*dx["age"], visit)
    doc = make_doctor(pat["rzi"])
    y = random.randint(2, 15)

    complaints = random.sample(dx["complaints"], k=min(len(dx["complaints"]), random.randint(2, 4)))
    sbp = random.randint(*dx["bp"][0]); dbp = random.randint(*dx["bp"][1]); hr = random.randint(*dx["hr"])
    vit = {"АН": f"{sbp}/{dbp} mmHg", "Пулс": f"{hr}/мин"}
    if "temp" in dx:
        vit["T°"] = f"{random.uniform(*dx['temp']):.1f}°C".replace(".", ",")
    if "spo2" in dx:
        vit["SpO2"] = f"{random.randint(*dx['spo2'])}%"
    if category == "Ендокринология":
        h = random.randint(155, 190); w = random.randint(60, 118)
        vit["Ръст/Тегло"] = f"{h} см / {w} кг"
        vit["ИТМ"] = f"{w / (h / 100) ** 2:.1f}".replace(".", ",")

    fill = dict(y=y, hr=hr, glu=f"{random.uniform(7.2, 13.5):.1f}".replace(".", ","),
                hba1c=f"{random.uniform(7.0, 10.5):.1f}".replace(".", ","),
                tsh=f"{random.uniform(6.5, 24):.1f}".replace(".", ","))
    anamnesis = "Оплаквания от: " + ", ".join(complaints) + ". " + random.choice(dx["history"]).format(**fill)
    anamnesis += " " + random.choice(FAMILY) + " " + random.choice(ALLERGY)
    status = "Общо състояние: " + random.choice(["добро", "задоволително", "относително добро", "увредено"]) + ". " \
             "В съзнание, контактен, ориентиран. " + random.choice(dx["findings"])
    tests = random.sample(dx["tests"], k=random.randint(1, len(dx["tests"])))
    tests = " ".join(t.format(**fill) for t in tests)
    drugs = random.choice(dx["therapy"])

    comorb = random.sample(COMORBID[category], k=random.choice([0, 0, 1, 2]))
    advice = random.choice(ADVICE[category] + ["Контролен преглед след 1 месец.",
                                               "Контролен преглед след 3 месеца с изследвания."])
    clinic = f"{random.choice(CLINIC_PREFIX)} {random.choice(CLINIC_NAMES)}"
    return {
        "id": f"doc_{idx:05d}", "category": category, "visit": visit.strftime("%d.%m.%Y"),
        "sheet_no": f"{random.randint(1, 999999):06d}", "clinic": clinic, "clinic_city": pat["city"],
        "rzi": pat["rzi"], "rcz": f"{pat['rzi']}{random.randint(10000000, 99999999)}",
        "doctor": doc, "spec": category, "patient": pat,
        "anamnesis": anamnesis, "vitals": vit, "status": status, "tests": tests,
        "dx": {"code": dx["code"], "name": dx["name"]}, "comorbid": comorb,
        "therapy": drugs, "advice": advice, "complaints": complaints,
    }


def record_to_sections(r):
    p = r["patient"]
    vit = "; ".join(f"{k}: {v}" for k, v in r["vitals"].items())
    dx = f"Основна: {r['dx']['code']} - {r['dx']['name']}"
    for c, n in r["comorbid"]:
        dx += f"\nПридружаващи: {c} - {n}"
    ther = "\n".join(f"Rp. {i}. {b} ({inn}) {dose} - {sig}" for i, (b, inn, dose, sig) in enumerate(r["therapy"], 1))
    return {
        "header": [r["clinic"], f"гр. {r['clinic_city']}, Рег. № {r['rcz']}",
                   f"АМБУЛАТОРЕН ЛИСТ № {r['sheet_no']} / {r['visit']} г."],
        "ids": [f"Лекар: {r['doctor']['name']}, специалност: {r['spec']}, УИН: {r['doctor']['uin']}",
                f"Пациент: {p['name']}, ЕГН: {p['egn']}, възраст: {p['age']} г.",
                f"Адрес: {p['address']}"],
        "sections": [("Анамнеза", r["anamnesis"]),
                     ("Обективно състояние", r["status"] + "\n" + vit),
                     ("Изследвания", r["tests"]),
                     ("Диагноза (МКБ-10)", dx),
                     ("Терапия", ther),
                     ("Препоръки", r["advice"])],
        # долният ред се рисува на всяка страница; трябва да е и във верния текст
        "footer": [f"Лекар: ............................  ({r['doctor']['name']})"],
    }


def record_to_text(sec):
    out = list(sec["header"]) + list(sec["ids"])
    for title, body in sec["sections"]:
        out.append(f"{title.upper()}:")
        out.append(body)
    out += list(sec.get("footer", []))
    return "\n".join(out)


# =============================================================================
# 5. РЕНДЕРИРАНЕ (A4, 150 dpi)
# =============================================================================
W, H = 1240, 1754


def wrap(draw, text, font, max_w):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            t = (cur + " " + word).strip()
            if draw.textlength(t, font=font) <= max_w:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


STAMP_INKS = [(40, 60, 160), (70, 40, 140), (30, 90, 170), (110, 50, 120), (25, 25, 60)]
SIG_INKS = [(20, 30, 90), (10, 10, 20), (30, 50, 140)]


def arc_text(d, cx, cy, radius, text, font, col, start, span):
    """Текст по дъга (за кръгъл печат)."""
    n = max(len(text), 1)
    for i, ch in enumerate(text):
        a = start + (i + 0.5) * span / n
        d.text((cx + radius * math.cos(a) - 6, cy + radius * math.sin(a) - 9), ch, font=font, fill=col)


def draw_stamp(img, x, y, doctor, spec, clinic, font_path):
    """Личен печат на лекаря: кръгъл / овален / правоъгълен, различен цвят, наклон, бледост и непълен отпечатък."""
    S = 360  # печатът се рисува в малко платно и после се залепва (много по-бързо)
    X, Y = min(max(x, S // 2), W - S // 2), min(max(y, S // 2), H - S // 2)
    x = y = S // 2
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = random.choice(STAMP_INKS) + (random.randint(110, 200),)
    fs = ImageFont.truetype(font_path, random.randint(14, 18))
    kind = random.choice(["round", "round", "oval", "rect"])
    name = doctor["name"].upper()
    if kind == "rect":
        w, h = random.randint(230, 290), random.randint(90, 115)
        d.rectangle([x - w // 2, y - h // 2, x + w // 2, y + h // 2], outline=col, width=random.randint(2, 4))
        lines = [name, spec.upper(), f"УИН {doctor['uin']}"]
        for i, t in enumerate(lines):
            tw = d.textlength(t, font=fs)
            d.text((x - tw / 2, y - h // 2 + 12 + i * (h - 20) // 3), t, font=fs, fill=col)
    else:
        rx = random.randint(80, 100); ry = rx if kind == "round" else int(rx * random.uniform(0.7, 0.85))
        d.ellipse([x - rx, y - ry, x + rx, y + ry], outline=col, width=random.randint(3, 5))
        if random.random() < 0.7:
            d.ellipse([x - rx + 16, y - ry + 16, x + rx - 16, y + ry - 16], outline=col, width=2)
        arc_text(d, x, y, (rx + ry) / 2 - 10, (clinic.split("„")[-1].strip("“") + " * ")[:26], fs, col, math.pi, math.pi)
        arc_text(d, x, y, (rx + ry) / 2 - 10, spec.upper()[:18], fs, col, 0.15 * math.pi, 0.7 * math.pi)
        for i, t in enumerate([name.replace("Д-Р ", "")[:16], doctor["uin"]]):
            tw = d.textlength(t, font=fs)
            d.text((x - tw / 2, y - 18 + i * 22), t, font=fs, fill=col)
    layer = layer.rotate(random.uniform(-25, 25), center=(x, y), resample=Image.BICUBIC)
    # непълен / неравномерен отпечатък: маска с петна
    a = np.asarray(layer).copy()
    keep = np.random.rand(*a.shape[:2]) > random.uniform(0.0, 0.35)
    if random.random() < 0.4:  # едната страна по-бледа (неравен натиск)
        grad = np.linspace(random.uniform(0.2, 0.6), 1.0, a.shape[1])[None, :]
        a[..., 3] = (a[..., 3] * grad).astype(np.uint8)
    a[..., 3] = a[..., 3] * keep
    img.alpha_composite(Image.fromarray(a), dest=(X - S // 2, Y - S // 2))


def draw_signature(img, x, y):
    """Подпис: случайни ръкописни щрихи (Безие криви), различни за всеки документ."""
    d = ImageDraw.Draw(img)
    col = random.choice(SIG_INKS) + (230,)
    width = random.randint(2, 4)
    cx = x
    for _ in range(random.randint(1, 3)):  # 1-3 отделни щриха
        pts = [(cx, y + random.randint(-15, 15))]
        for _ in range(random.randint(4, 9)):
            px, py = pts[-1]
            pts.append((px + random.randint(10, 45), y + random.randint(-35, 30)))
        curve = []
        for i in range(len(pts) - 2):  # гладка крива през контролните точки
            p0, p1, p2 = pts[i], pts[i + 1], pts[i + 2]
            for t in np.linspace(0, 1, 12):
                curve.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0],
                              (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]))
        if len(curve) > 1:
            d.line(curve, fill=col, width=width, joint="curve")
        cx = pts[-1][0] + random.randint(5, 25)
    if random.random() < 0.5:  # завъртулка / подчертаване
        d.line([(x - 10, y + 30), (cx, y + 25 + random.randint(-10, 10))], fill=col, width=width)


def render(sec, fonts, r):
    reg = random.choice(fonts["regular"]); bold = random.choice(fonts["bold"])
    base = random.randint(21, 25)
    f = ImageFont.truetype(reg, base); fb = ImageFont.truetype(bold, base)
    fh = ImageFont.truetype(bold, base + 9)
    paper = tuple(random.randint(246, 255) for _ in range(3))
    img = Image.new("RGBA", (W, H), paper + (255,))
    d = ImageDraw.Draw(img)
    ink = (random.randint(0, 30),) * 3
    mx = random.randint(80, 120); y = random.randint(70, 100); maxw = W - 2 * mx
    lh = int(base * 1.45)

    d.text((mx, y), sec["header"][0], font=fb, fill=ink); y += lh
    d.text((mx, y), sec["header"][1], font=f, fill=ink); y += lh + 10
    d.line([mx, y, W - mx, y], fill=ink, width=2); y += 22
    title = sec["header"][2]
    d.text(((W - d.textlength(title, font=fh)) / 2, y), title, font=fh, fill=ink); y += lh + 22

    boxed = random.random() < 0.5  # половината бланки с рамка около идентификационните данни
    y0 = y
    for line in sec["ids"]:
        for l in wrap(d, line, f, maxw - 20):
            d.text((mx + 10, y), l, font=f, fill=ink); y += lh
    if boxed:
        d.rectangle([mx, y0 - 10, W - mx, y + 4], outline=ink, width=2)
    y += 24
    for title, body in sec["sections"]:
        d.text((mx, y), title.upper() + ":", font=fb, fill=ink); y += lh
        for l in wrap(d, body, f, maxw):
            d.text((mx, y), l, font=f, fill=ink); y += lh
        y += 14
        if y > H - 260:
            break
    # долен колонтитул: понякога веднага след текста, понякога най-долу на листа
    y = min(y + random.randint(30, 120), H - 200) if random.random() < 0.5 else max(y + 30, H - random.randint(200, 300))
    d.text((mx, y), f"Лекар: ............................  ({r['doctor']['name']})", font=f, fill=ink)
    draw_signature(img, mx + random.randint(90, 200), y + 70)   # под текста, за да не цапа реда
    sx = random.randint(W // 2 - 50, W - mx - 130)
    sy = y + random.randint(-90, 60)  # понякога печатът застъпва текста над него - както в живота
    draw_stamp(img, sx, sy, r["doctor"], r["spec"], r["clinic"], reg)
    return img.convert("RGB")


# =============================================================================
# 6. "ГРЕШКИ" В СНИМКАТА - симулация на телефонна снимка / лош скенер
# =============================================================================
def degrade(img):
    ops = []
    arr_img = img

    if random.random() < 0.6:  # сянка/неравномерно осветление
        g = np.linspace(random.uniform(0.55, 0.85), 1.0, W)[None, :] if random.random() < 0.5 \
            else np.linspace(1.0, random.uniform(0.55, 0.85), H)[:, None]
        a = np.asarray(arr_img).astype(np.float32) * (g[..., None] if g.ndim == 2 else g)
        arr_img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); ops.append("shadow")

    if random.random() < 0.35:  # гънка на листа
        dd = ImageDraw.Draw(arr_img)
        yy = random.randint(H // 3, 2 * H // 3)
        dd.line([0, yy, W, yy + random.randint(-30, 30)], fill=(170, 170, 170), width=random.randint(2, 4))
        ops.append("fold")

    if random.random() < 0.25:  # петно (кафе)
        layer = Image.new("RGBA", arr_img.size, (0, 0, 0, 0)); dd = ImageDraw.Draw(layer)
        cx, cy, rr = random.randint(100, W - 100), random.randint(100, H - 100), random.randint(60, 140)
        dd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(150, 110, 60, 60), outline=(120, 80, 40, 110), width=6)
        arr_img = Image.alpha_composite(arr_img.convert("RGBA"), layer).convert("RGB"); ops.append("stain")

    if random.random() < 0.7:  # перспектива: лист на маса, сниман под ъгъл
        m = 0.06
        dx = lambda: random.uniform(0, m) * W
        dy = lambda: random.uniform(0, m) * H
        bg = tuple(random.randint(60, 150) for _ in range(3))
        canvas = Image.new("RGB", (int(W * 1.12), int(H * 1.12)), bg)
        canvas.paste(arr_img, (int(W * 0.06), int(H * 0.06)))
        cw, ch = canvas.size
        quad = (dx(), dy(), dx(), ch - dy(), cw - dx(), ch - dy(), cw - dx(), dy())
        arr_img = canvas.transform((W, H), Image.QUAD, quad, Image.BICUBIC); ops.append("perspective")
    elif random.random() < 0.8:  # само наклон
        arr_img = arr_img.rotate(random.uniform(-4, 4), resample=Image.BICUBIC, expand=False,
                                 fillcolor=(235, 235, 235)); ops.append("rotate")

    if random.random() < 0.5:
        arr_img = arr_img.filter(ImageFilter.GaussianBlur(random.uniform(0.6, 1.8))); ops.append("blur")
    elif random.random() < 0.3:  # размазване от движение
        k = random.choice([5, 7, 9]); a = np.asarray(arr_img).astype(np.float32)
        a = sum(np.roll(a, s, axis=1) for s in range(-(k // 2), k // 2 + 1)) / k  # хоризонтално движение
        arr_img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        ops.append("motion_blur")

    if random.random() < 0.4:  # ниска резолюция
        s = random.uniform(0.4, 0.65)
        arr_img = arr_img.resize((int(W * s), int(H * s)), Image.BILINEAR).resize((W, H), Image.BILINEAR)
        ops.append("lowres")

    if random.random() < 0.4:
        arr_img = ImageEnhance.Contrast(arr_img).enhance(random.uniform(0.5, 0.8)); ops.append("low_contrast")

    if random.random() < 0.6:  # сензорен шум
        a = np.asarray(arr_img).astype(np.float32)
        a += np.random.normal(0, random.uniform(5, 18), a.shape)
        arr_img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); ops.append("noise")

    if random.random() < 0.15:  # сол и пипер (стар факс/ксерокс)
        a = np.asarray(arr_img).copy(); msk = np.random.rand(*a.shape[:2])
        a[msk < 0.004] = 0; a[msk > 0.996] = 255
        arr_img = Image.fromarray(a); ops.append("salt_pepper")

    if random.random() < 0.2:
        arr_img = arr_img.convert("L").convert("RGB"); ops.append("grayscale")
    return arr_img, ops, random.randint(25, 70)  # JPEG качество


# =============================================================================
# 7. MAIN
# =============================================================================
def work(args):
    idx, out, seed, fonts, category = args
    random.seed(seed + idx); np.random.seed((seed + idx) % 2 ** 32)
    rec = build_record(idx, category)
    sec = record_to_sections(rec)
    img = render(sec, fonts, rec)
    img.save(os.path.join(out, "clean", f"{rec['id']}.png"), optimize=True)
    noisy, ops, q = degrade(img)
    noisy.save(os.path.join(out, "noisy", f"{rec['id']}.jpg"), quality=q)
    p = rec["patient"]
    return {
        "id": rec["id"], "category": rec["category"], "text": record_to_text(sec),
        "clean_image": f"clean/{rec['id']}.png", "noisy_image": f"noisy/{rec['id']}.jpg",
        "degradations": ops + [f"jpeg_q{q}"],
        "labels": {
            "icd10": rec["dx"]["code"], "diagnosis": rec["dx"]["name"],
            "comorbidities": [c for c, _ in rec["comorbid"]],
            "symptoms": rec["complaints"], "vitals": rec["vitals"],
            "therapy": [{"brand": b, "inn": i, "dose": ds, "sig": s} for b, i, ds, s in rec["therapy"]],
        },
        # PII полета отделно - за обучение на анонимизатора (NER за ЕГН/имена/адреси)
        "pii": {"patient_name": p["name"], "egn": p["egn"], "address": p["address"],
                "doctor_name": rec["doctor"]["name"], "uin": rec["doctor"]["uin"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", default="data/synthetic_new")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", type=int, default=1, help="от кой номер да продължи (добавя към labels.jsonl)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fonts", default="fonts", help="папка с допълнителни .ttf шрифтове (по избор)")
    a = ap.parse_args()

    fonts = find_fonts(a.fonts)
    print("Шрифтове с кирилица:", *[os.path.basename(x) for x in fonts["regular"] + fonts["bold"]])
    os.makedirs(os.path.join(a.out, "clean"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "noisy"), exist_ok=True)

    cats = list(D)  # равномерно разпределение по специалности
    end = a.start + a.n
    jobs = [(i, a.out, a.seed, fonts, cats[i % len(cats)]) for i in range(a.start, end)]
    mode = "w" if a.start == 1 else "a"
    with open(os.path.join(a.out, "labels.jsonl"), mode, encoding="utf-8") as fo, Pool(a.workers) as pool:
        for k, row in enumerate(pool.imap(work, jobs, chunksize=8), 1):
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 100 == 0 or k == a.n:
                print(f"{a.start + k - 1}/{end - 1}", flush=True)
    print("Готово:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
