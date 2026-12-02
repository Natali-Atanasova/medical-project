#!/usr/bin/env python3
"""
Пълна обработка на снимка на медицински документ -> текст в правилния ред.

  1. Ориентация: открива дали листът е завъртян на 90/180/270 градуса и го изправя
  2. Изправяне на наклон: малки наклони (1-15 градуса) от снимане под ъгъл
  3. OCR: RapidOCR PP-OCRv5 (кирилица) с настройките, измерени върху истинските снимки
  4. Оформление: открива бланки с ДВЕ КОЛОНИ (бланка МЗ-НЗОК) и чете колона по колона,
     вместо да слива левия и десния ред в един
  5. Квадратчета: "2 3 0 0 0 0 8 1 8 1" -> "2300008181", "К 3 5 . 9" -> "K35.9"

  python ocr_pipeline.py снимка.jpg [още.jpg ...]             # печата текста
  python ocr_pipeline.py снимка.jpg --save-upright изправени/  # записва и изправената снимка

  from ocr_pipeline import DocumentOCR
  res = DocumentOCR().read("снимка.jpg")      # res["text"], res["rotation"], res["skew"], res["columns"]
"""
import argparse
import json
import math
import os
import re
import statistics
import sys

import numpy as np
from PIL import Image, ImageOps

TUNED = {"Global.text_score": 0.0, "Det.thresh": 0.2, "Det.box_thresh": 0.3}


# ============================================================================= помощни
def _bgr(im):
    return np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


def _rot(im, deg):
    """Завъртане по часовниковата стрелка на deg градуса (0/90/180/270)."""
    return im.rotate(-deg, expand=True) if deg % 360 else im


def _box_geom(b):
    xs = [p[0] for p in b]; ys = [p[1] for p in b]
    return min(xs), min(ys), max(xs), max(ys)


CYR = re.compile(r"[А-Яа-яЁё]")


# ============================================================================= квадратчета
_LAT = str.maketrans({"А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M", "О": "O", "Р": "P",
                      "Т": "T", "Х": "X", "І": "I", "Ј": "J"})


def fix_boxed(line):
    """
    Сглобява символи от бланки с квадратчета, които OCR чете разделени:
      ЕГН/УИН/номера: '2 3 0 0 0 0 8 1 8 1' -> '2300008181'   (>= 4 единични цифри поред)
      дати:           '1 4 . 1 0 . 2 0 2 2' -> '14.10.2022'
      МКБ:            'К 3 5 . 9' / 'K35 .9' -> 'K35.9'
    """
    # поредица от >= 4 знака, ПОВЕЧЕТО единични цифри (по 1 в квадратче), разделени с интервали/черти
    def join(m):
        toks = [t for t in re.split(r"[\s|]+", m.group(0)) if t]
        singles = sum(1 for t in toks if re.fullmatch(r"\d|[.,]", t))
        if len(toks) >= 4 and singles >= 0.75 * len(toks):
            return "".join(toks)
        return m.group(0)
    line = re.sub(r"(?<![\w.])\d{1,2}(?:[\s|]+(?:\d{1,2}|[.,]))+(?![\w])", join, line)
    # МКБ код в квадратчета: буква, 2 цифри, по желание .цифра
    line = re.sub(r"\b([A-ZА-Я])\s*(\d)\s*(\d)\s*[.,]\s*(\d)\b", lambda m: m.group(1).translate(_LAT) + m.group(2) + m.group(3) + "." + m.group(4), line)
    line = re.sub(r"\b([A-TV-ZАВЕКМНОРСТХ])\s+(\d)\s+(\d)\b(?!\s*(?:x|х|мг|г\.|дни|т\.|/|мл))",
                  lambda m: m.group(1).translate(_LAT) + m.group(2) + m.group(3), line)
    # код, залепен за "МКБ": 'MKBK35- 9' -> 'МКБ K35.9'
    line = re.sub(r"(МКБ|MKB|Mкб|МKБ|MK6|МК6)\s*([A-TV-ZАВЕКМНОРСТХ])\s?(\d)\s?(\d)(?:\s?[.,\-]\s?(\d))?",
                  lambda m: "МКБ " + m.group(2).translate(_LAT) + m.group(3) + m.group(4) + ("." + m.group(5) if m.group(5) else ""), line)
    # МКБ, разкъсан от квадратчетата: 'K5 8 9', 'K35- 9', 'МКБK35 .9' -> 'K58.9', 'K35.9'
    line = re.sub(r"(?<![A-Za-z0-9])([A-TV-ZАВЕКМНОРСТХ])\s?(\d)\s?(\d)\s?[.,\-]?\s?(\d)(?![\d.,]|\s*(?:x|х|мг|г\.|дни|т\.|/|мл))",
                  lambda m: m.group(1).translate(_LAT) + m.group(2) + m.group(3) + "." + m.group(4), line)
    # МКБ с отделно квадратче за подрубриката, без точка: 'E06 9' -> 'E06.9'
    line = re.sub(r"\b([A-TV-Z]\d\d)\s+(\d)\b(?!\s*(?:x|х|мг|г\.|дни|т\.|/))", r"\1.\2", line)
    return line


MKB_WORD = re.compile(r"(?<![А-Яа-яA-Za-z])(?:МКБ|MKБ|МKБ|MKB|МКB|MK5|МК5|MK6|МК6|МKБ|Mкб|мкб|МкБ)(?![А-Яа-яA-Za-z])")
_CODE = r"\|?([A-TV-ZАВЕКМНОРСТХЈ1Il|])[\s|]?(\d)[\s|]?(\d)(?:[\s|]?[.,]?[\s|]?(\d))?(?!\d)\|?"


def normalize_icd(text):
    """
    Поправя МКБ кодовете след OCR (измерено върху синтетични бланки и истински документи):
      - 'МКБ' прочетено като MK5 / MK6 / MKБ
      - чертите на квадратчетата като '|': '|G|6|3|2' -> 'G632'
      - буквата I прочетена като 1 или |: 'I48' -> '148', 'I25.1' -> '125.1' (МКБ код не започва с цифра)
      - изгубена точка: 'E039' -> 'E03.9'
    Пипа само кодове след 'МКБ', 'Основна:', 'Придружаващи:' или 'ДИАГНОЗА'.
    """
    text = MKB_WORD.sub("МКБ", text)

    def fix(m):
        letter = m.group(2)
        letter = "I" if letter in "1Il|" else letter.translate(_LAT)
        code = letter + m.group(3) + m.group(4) + ("." + m.group(5) if m.group(5) else "")
        pre = m.group(1)
        return pre + ("" if pre[-1:].isspace() or pre.endswith(":") else " ") + code
    ctx = r"((?:МКБ(?:\s*-?\s*10)?|Основна|Придружаващи|ДИАГНОЗА(?:\s+МКБ(?:\s*-?\s*10)?)?)\s*:?\s*)"
    text = re.sub(ctx + _CODE, fix, text)
    # останалите черти от квадратчета (номера, дати): '|2|2|1|6|' -> '2216'
    text = re.sub(r"(?:\|?[A-ZА-Я0-9.,]\|){2,}[A-ZА-Я0-9.,]?\|?", lambda m: m.group(0).replace("|", ""), text)
    return re.sub(r"\|(?=\d)|(?<=\d)\|", "", text)


ICD_RE = re.compile(r"\b([A-TV-ZА-Я])\s?(\d{2})(?:\s?[.,]\s?(\d))?\b")


def extract_icd(text):
    """Всички МКБ-10 кодове в текста, нормализирани до латиница (K35.9)."""
    out = []
    for m in ICD_RE.finditer(text):
        letter = m.group(1).translate(_LAT)
        if not ("A" <= letter <= "Z"):
            continue
        code = letter + m.group(2) + ("." + m.group(3) if m.group(3) else "")
        if code not in out:
            out.append(code)
    return out


# ============================================================================= оформление
def _lines(items):
    """Групира кутии в редове (по вертикално припокриване), отляво надясно."""
    items = sorted(items, key=lambda i: (i["y0"] + i["y1"]) / 2)
    lines, cur = [], []
    for it in items:
        if cur:
            top = statistics.mean(c["y0"] for c in cur); bot = statistics.mean(c["y1"] for c in cur)
            if not (top <= (it["y0"] + it["y1"]) / 2 <= bot):
                lines.append(cur); cur = []
        cur.append(it)
    if cur:
        lines.append(cur)
    return [sorted(l, key=lambda c: c["x0"]) for l in lines]


def find_column_split(items, width):
    """
    Търси вертикална линия x, която разделя страницата на две колони:
    малко кутии я пресичат, а отляво и отдясно има много текст.
    Връща x или None (едноколонен документ).
    """
    if len(items) < 12:
        return None
    best = None
    for frac in np.linspace(0.3, 0.7, 41):
        x = frac * width
        cross = sum(1 for i in items if i["x0"] < x < i["x1"])
        left = sum(1 for i in items if i["x1"] <= x)
        right = sum(1 for i in items if i["x0"] >= x)
        if left < 6 or right < 6:
            continue
        score = cross / len(items)
        if best is None or score < best[0]:
            best = (score, x, left, right)
    if best and best[0] <= 0.12:
        # проверка: двете колони трябва да се застъпват вертикално (иначе е просто текст отляво/отдясно)
        x = best[1]
        L = [i for i in items if i["x1"] <= x]; R = [i for i in items if i["x0"] >= x]
        ly = (min(i["y0"] for i in L), max(i["y1"] for i in L)); ry = (min(i["y0"] for i in R), max(i["y1"] for i in R))
        overlap = max(0, min(ly[1], ry[1]) - max(ly[0], ry[0]))
        if overlap > 0.3 * min(ly[1] - ly[0], ry[1] - ry[0]):
            return x
    return None


def layout_text(items, width):
    """Текст в реда на четене. При две колони: широките редове (заглавия) прекъсват потока,
    а между тях се чете първо лявата, после дясната колона."""
    x = find_column_split(items, width)
    if x is None:
        return "\n".join(" ".join(c["text"] for c in l) for l in _lines(items)), False
    spanning = [i for i in items if i["x0"] < x < i["x1"]]
    rest = [i for i in items if not (i["x0"] < x < i["x1"])]
    # разделители по вертикала = широките кутии
    cuts = sorted((i["y0"] + i["y1"]) / 2 for i in spanning)
    out, prev = [], -1e9
    for c in cuts + [1e18]:
        sec = [i for i in rest if prev <= (i["y0"] + i["y1"]) / 2 < c]
        for col in ([i for i in sec if i["x1"] <= x], [i for i in sec if i["x1"] > x]):
            out += [" ".join(t["text"] for t in l) for l in _lines(col)]
        for s in spanning:
            if (s["y0"] + s["y1"]) / 2 == c:
                out.append(s["text"])
        prev = c
    return "\n".join(o for o in out if o.strip()), True


# ============================================================================= линии на бланката
def remove_form_lines(im):
    """
    Маха дългите хоризонтални и вертикални линии (рамки, квадратчета, подчертавания) на бланката.
    Детекторът на OCR често слепва цифрите в квадратчетата с рамката или ги пропуска.
    Буквите не се засягат: те са много по-къси от линиите.
    """
    import cv2
    g = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = g.shape
    # хоризонтални линии: дълги поне ~1/12 от ширината (удебелен голям текст има къси хоризонтални щрихи,
    # а с ядро 1/30 заглавието "АМБУЛАТОРЕН ЛИСТ" се изтриваше - измерено върху тестовите снимки)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, w // 12), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 40)))
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    # оставяме само ТЪНКИ линии (дебелината на линия на бланката е няколко px; петно текст е по-дебело)
    lines = np.zeros_like(bw)
    for mask, horizontal in ((hl, True), (vl, False)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            thick = st[i, 3] if horizontal else st[i, 2]
            if thick <= max(4, int(0.006 * (h if horizontal else w))):
                lines[lab == i] = 255
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    if lines.mean() / 255 < 0.002:          # почти няма линии -> не пипаме
        return im, 0.0
    out = np.asarray(im.convert("RGB")).copy()
    bg = cv2.medianBlur(out, 21)            # фонът на хартията под линията
    out[lines > 0] = bg[lines > 0]
    return Image.fromarray(out), float(lines.mean() / 255)


# ============================================================================= главен клас
class DocumentOCR:
    def __init__(self, gpu=None, model="cyrillic_v5", remove_lines=True, rec_model=None, rec_dict=None,
                 use_cls=False, assume_upright=False):
        """rec_model: наш дообучен четец (models/rec_bg.onnx). rec_dict: речникът му
        (tools/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt) - RapidOCR го изисква за собствен модел.

        use_cls=False: без класификатора за ориентация на отделния ред. Измерено: той обърна/изяде
        реда "Пациент: ..., ЕГН: ..." на част от истинските снимки, макар листът да е изправен
        (страницата вече е ориентирана от orientation()).
        assume_upright=True: снимката вече е изправена (test_set/) -> пропуска скъпото търсене на ориентация."""
        self.remove_lines = remove_lines
        self.use_cls = use_cls
        self.assume_upright = assume_upright
        from rapidocr import RapidOCR, LangRec, OCRVersion, ModelType
        lang = {"cyrillic_v5": LangRec.CYRILLIC, "eslav_v5": LangRec.ESLAV}[model]
        p = {"Rec.lang_type": lang, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
             "Global.log_level": "error", **TUNED}
        if rec_model:
            if not rec_dict or not os.path.exists(rec_dict):
                raise SystemExit("за собствен модел трябва --rec-dict (ppocrv5_cyrillic_dict.txt)")
            p["Rec.model_path"] = rec_model; p["Rec.rec_keys_path"] = rec_dict
        if gpu == "dml":
            p["EngineConfig.onnxruntime.use_dml"] = True
        elif gpu == "cuda":
            p["EngineConfig.onnxruntime.use_cuda"] = True
        self.eng = RapidOCR(params=p)

    def ocr(self, im):
        """Пълен OCR (откриване + ориентация на реда + разпознаване). Флаговете се подават изрично,
        защото RapidOCR помни последния режим (напр. само откриване)."""
        return self.eng(_bgr(im), use_det=True, use_cls=self.use_cls, use_rec=True)

    # ---------- 1. ориентация
    def _probe(self, im):
        """OCR БЕЗ обръщане на отделните редове: иначе обърнатият лист изглежда също толкова четим."""
        return self.eng(_bgr(im), use_det=True, use_cls=False, use_rec=True)

    def _probe_stats(self, im):
        """Една проба: (оценка = увереност x брой кирилски букви, медианна увереност на кирилските редове, брой редове)."""
        r = self._probe(im)
        if not r.txts:
            return 0.0, 0.0, 0
        score = sum(s * len(CYR.findall(t)) for t, s in zip(r.txts, r.scores))
        cyr = [s for t, s in zip(r.txts, r.scores) if len(CYR.findall(t)) >= 3]
        return score, (statistics.median(cyr) if cyr else 0.0), len(cyr)

    def orientation(self, im):
        """0/90/180/270. Откриване на редове (бързо) -> вертикални ли са; после проба за посоката.
        Изправен лист: 1 откриване + 1 проба. Съмнителен: + 1 проба за обратната посока."""
        small = im.copy(); small.thumbnail((1100, 1100))
        det = self.eng(_bgr(small), use_cls=False, use_rec=False)
        boxes = [] if det.boxes is None else det.boxes
        geoms = [_box_geom(b) for b in boxes]
        geoms = [g for g in geoms if max(g[2] - g[0], g[3] - g[1]) > 25]
        vertical = sum(1 for g in geoms if (g[3] - g[1]) > 1.5 * (g[2] - g[0]))
        cands = (90, 270) if geoms and vertical > 0.5 * len(geoms) else (0, 180)
        s0, conf0, n0 = self._probe_stats(_rot(small, cands[0]))
        if n0 >= 5 and conf0 > 0.85:
            return cands[0]
        s1, _, _ = self._probe_stats(_rot(small, cands[1]))
        return cands[0] if s0 >= s1 else cands[1]

    # ---------- 2. наклон
    @staticmethod
    def skew_angle(boxes):
        angs = []
        for b in boxes:
            (x0, y0), (x1, y1) = b[0], b[1]
            w = math.hypot(x1 - x0, y1 - y0)
            g = _box_geom(b)
            if w > 3 * (g[3] - g[1]) and w > 80:
                angs.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
        return statistics.median(angs) if len(angs) >= 5 else 0.0

    # ---------- главна функция
    def read(self, src, save_upright=None):
        im = ImageOps.exif_transpose(Image.open(src) if isinstance(src, (str, os.PathLike)) else src).convert("RGB")
        if max(im.size) < 2000:                     # малки снимки -> x2 (измерено: повече открити думи)
            im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        rot = 0 if self.assume_upright else self.orientation(im)
        im = _rot(im, rot)
        # 1-во четене: оригиналът (без махане на линии и без изправяне) -> наклон + резервни редове
        r = self.ocr(im)
        skew = self.skew_angle(r.boxes) if r.boxes is not None else 0.0
        if not (0.7 < abs(skew) < 15):
            skew = 0.0
        first = list(zip(r.boxes, r.txts, r.scores)) if r.txts else []
        W0, H0 = im.size
        if skew:
            # изправянето на СНИМКАТА и второ четене дават повече прочетени полета (особено цифри
            # в квадратчета), отколкото само изправяне на координатите - измерено върху истинските документи
            im = im.rotate(skew, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)
        line_frac = 0.0
        if self.remove_lines:
            im, line_frac = remove_form_lines(im)
        mapped_first = []
        if skew or line_frac > 0:
            r = self.ocr(im)
            # Детекторът е нестабилен близо до прага: ред от 1-вото четене понякога изчезва във 2-рото
            # (измерено: заглавието изчезва при наклон 3.759°, но не при 3.760°; махането на линии понякога
            # маха и удебелено заглавие). Затова пазим редовете от 1-вото четене, пренесени в новите координати.
            t = math.radians(skew); c, s_ = math.cos(t), math.sin(t)
            cx, cy, cx2, cy2 = W0 / 2, H0 / 2, im.width / 2, im.height / 2
            for b, txt, sc in first:
                pts = [((x - cx) * c + (y - cy) * s_ + cx2, -(x - cx) * s_ + (y - cy) * c + cy2) for x, y in b]
                mapped_first.append((pts, txt, sc))
        items = []
        if r.txts:
            for b, t, sc in zip(r.boxes, r.txts, r.scores):
                x0, y0, x1, y1 = _box_geom(b)
                items.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=t, score=float(sc)))
        for pts, t, sc in mapped_first:
            x0, y0, x1, y1 = _box_geom(pts)
            area = max((x1 - x0) * (y1 - y0), 1)
            covered = 0.0
            for it in items:
                ix = max(0, min(x1, it["x1"]) - max(x0, it["x0"])); iy = max(0, min(y1, it["y1"]) - max(y0, it["y0"]))
                covered += ix * iy
            if covered / area < 0.3 and len(t.strip()) >= 3:   # този ред липсва във второто четене
                items.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=t, score=float(sc), from_first_pass=True))
        text, two_cols = layout_text(items, im.width) if items else ("", False)
        text = normalize_icd("\n".join(fix_boxed(l) for l in text.split("\n")))
        try:
            import fields as _fields
            fld = _fields.extract(text)
        except Exception:
            fld = {}
        if save_upright:
            im.save(save_upright, quality=92)
        return dict(text=text, rotation=rot, skew=round(skew, 2), columns=2 if two_cols else 1, form_lines=round(line_frac, 4),
                    icd=extract_icd(text), lines=items, fields=fld)


def run_test_set(ocr, test_dir, out_csv, name):
    """Всички приети снимки от test_set -> CSV за evaluate_ocr.py real --rapidocr. Може да се прекъсне и продължи."""
    import csv
    man = [json.loads(l) for l in open(os.path.join(test_dir, "manifest.jsonl"), encoding="utf-8")]
    man = [r for r in man if r.get("accepted")]
    done = set()
    if os.path.exists(out_csv):
        done = {(r["model"], r["file"]) for r in csv.DictReader(open(out_csv, encoding="utf-8-sig"))}
    new = not os.path.exists(out_csv)
    with open(out_csv, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "file", "condition", "page", "error", "text", "rotation"])
        if new:
            w.writeheader()
        for i, r in enumerate(man):
            if (name, r["file"]) in done:
                continue
            cands = [os.path.join(test_dir, r["file"]), os.path.join(test_dir, r["condition"], os.path.basename(r["file"])),
                     os.path.join(test_dir, os.path.basename(r["file"]))]
            path = next((c for c in cands if os.path.exists(c)), cands[0])
            try:
                res = ocr.read(path); err = ""
            except Exception as e:                      # една лоша снимка не спира всичко
                res = dict(text="", rotation=0); err = repr(e)
            w.writerow(dict(model=name, file=r["file"], condition=r["condition"], page=r["page"], error=err,
                            text=res["text"], rotation=res["rotation"])); f.flush()
            print(f"{i + 1}/{len(man)} {r['file']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--save-upright", help="папка за изправените снимки")
    ap.add_argument("--gpu", choices=["dml", "cuda"])
    ap.add_argument("--rec-model", help="собствен (дообучен) четец .onnx")
    ap.add_argument("--rec-dict", default=os.path.join("tools", "PaddleOCR", "ppocr", "utils", "dict", "ppocrv5_cyrillic_dict.txt"))
    ap.add_argument("--test-set", help="папка data/real_photos/test_set -> чете всички снимки в CSV")
    ap.add_argument("--csv", default=os.path.join("results", "rapidocr", "pipeline_results.csv"))
    ap.add_argument("--name", default=None, help="име на метода в CSV (по подразбиране pipeline или pipeline_ft)")
    ap.add_argument("--line-cls", action="store_true",
                    help="включи класификатора за ориентация на отделния ред (по подразбиране изключен: обърща реда с ЕГН)")
    ap.add_argument("--no-line-cls", action="store_true", help=argparse.SUPPRESS)  # стар флаг, вече по подразбиране
    ap.add_argument("--assume-upright", action="store_true",
                    help="снимките вече са изправени (test_set/) -> пропуска търсенето на ориентация")
    a = ap.parse_args()
    ocr = DocumentOCR(gpu=a.gpu, rec_model=a.rec_model, rec_dict=a.rec_dict if a.rec_model else None,
                      use_cls=a.line_cls and not a.no_line_cls, assume_upright=a.assume_upright)
    if a.test_set:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        return run_test_set(ocr, a.test_set, a.csv, a.name or ("pipeline_ft" if a.rec_model else "pipeline_v3"))
    for p in a.images:
        dst = None
        if a.save_upright:
            os.makedirs(a.save_upright, exist_ok=True)
            dst = os.path.join(a.save_upright, os.path.splitext(os.path.basename(p))[0] + "_upright.jpg")
        r = ocr.read(p, dst)
        f = r.get("fields") or {}
        egn = (f.get("egn") or {}).get("value")
        sheet = (f.get("sheet_no") or {}).get("value")
        print(f"===== {os.path.basename(p)} | завъртане {r['rotation']}°, наклон {r['skew']}°, колони {r['columns']}, МКБ {r['icd']}")
        print(f"      ЕГН: {egn}{'  (ПРОВЕРКА)' if (f.get('egn') or {}).get('review') else ''} | № лист: {sheet} | дати: {', '.join(f.get('dates', [])[:3])}")
        print(r["text"])


if __name__ == "__main__":
    main()
