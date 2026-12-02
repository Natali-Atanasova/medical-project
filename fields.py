# -*- coding: utf-8 -*-
"""
Точно извличане на ключовите полета от OCR текст.

Защо не "намираме числото в текста":
  * ЕГН има контролна цифра и валидна дата на раждане -> грешка в OCR може да се хване и поправи.
  * ЕГН може да е прочетено с 9 или 11 цифри (изпусната/добавена) -> търсим валидното 10-цифрено.
  * В документа има и други 10-цифрени номера (УИН, рег. №) -> контекстът "ЕГН"/"ЛНЧ" и съгласието
    между няколко четения решават кой е правилният.
  * Ако няма сигурен отговор, полето се маркира за човешка проверка, вместо да се гадае.

Полетата са независими от модела: работят върху текста/редовете от всеки OCR.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field as dc_field
from typing import Iterable

# ---------------------------------------------------------------- нормализация
# Обърквания, измерени в истинския OCR (кирилица/латиница/квадратчета).
LOOKALIKE = str.maketrans({
    "О": "0", "о": "0", "O": "0", "o": "0", "Θ": "0",
    "З": "3", "з": "3", "З": "3",
    "l": "1", "I": "1", "|": "1", "!": "1", "І": "1", "ı": "1",
    "б": "6", "S": "5", "B": "8", "В": "8",
})
DIGITISH = "0-9ОоOoΘЗзlI|!ІıбSBВ"
_SEP = " \t|"

LINE_RE = re.compile(rf"(?<![{DIGITISH}])([0-9ОоOoΘЗзlI|!ІıбSBВ][0-9ОоOoΘЗзlI|!ІıбSBВ \t|]{{0,40}})")


def norm_digits(s: str) -> str:
    """Оставя само цифри, след като обърне обърканите знаци (О->0, l->1, ...)."""
    return re.sub(r"[\s|]", "", (s or "").translate(LOOKALIKE))


def _digit_groups_pos(line: str) -> list[tuple[str, int]]:
    """(низ от цифри, начална позиция) за всяка група в реда."""
    out = []
    for m in LINE_RE.finditer(line or ""):
        g = norm_digits(m.group(1))
        if g:
            out.append((g, m.start()))
    return out


def _digit_groups(line: str) -> list[str]:
    """Групи от цифри/объркани знаци в един ред, като интервалите вътре се махат.
    '2 3 0 0 0 0 8 1 8 1' -> '2300008181'; 'ЕГН: 9611111299' -> '9611111299'."""
    return [g for g, _ in _digit_groups_pos(line)]


# ---------------------------------------------------------------- ЕГН
EGN_W = (2, 4, 8, 5, 10, 9, 7, 3, 6)


def egn_checksum_ok(s: str) -> bool:
    if len(s) != 10 or not s.isdigit():
        return False
    r = sum(int(s[i]) * EGN_W[i] for i in range(9)) % 11
    if r == 10:
        r = 0
    return r == int(s[9])


def egn_birth(s: str) -> datetime.date | None:
    """Дата на раждане от ЕГН (месец +20/+40 за 1800/2000), или None."""
    if len(s) != 10 or not s.isdigit():
        return None
    yy, mm, dd = int(s[0:2]), int(s[2:4]), int(s[4:6])
    if mm > 40:
        mm -= 40
        year = 2000 + yy
    elif mm > 20:
        mm -= 20
        year = 1800 + yy
    else:
        year = 1900 + yy
    try:
        return datetime.date(year, mm, dd)
    except ValueError:
        return None


def egn_valid(s: str) -> bool:
    return egn_checksum_ok(s) and egn_birth(s) is not None


def _one_sub(s: str) -> Iterable[str]:
    for i in range(10):
        for d in "0123456789":
            if d != s[i]:
                yield s[:i] + d + s[i + 1:]


def _one_insert(s: str) -> Iterable[str]:
    for i in range(len(s) + 1):
        for d in "0123456789":
            yield s[:i] + d + s[i:]


def _one_delete(s: str) -> Iterable[str]:
    for i in range(len(s)):
        yield s[:i] + s[i + 1:]


def egn_variants(obs: str, deep: bool = False) -> list[str]:
    """Всички валидни ЕГН на Хеминг/вмъкване/изтриване разстояние <=1 от наблюдението.
    deep=True добавя и две грешки, само ако една не стига (по-бавно)."""
    obs = norm_digits(obs)
    out = []
    if egn_valid(obs):
        out.append(obs)
    if len(obs) == 10:
        out += [c for c in _one_sub(obs) if egn_valid(c)]
    elif len(obs) == 9:
        out += [c for c in _one_insert(obs) if egn_valid(c)]
    elif len(obs) == 11:
        out += [c for c in _one_delete(obs) if egn_valid(c)]
    if not out and deep:
        if len(obs) == 10:
            for a in _one_sub(obs):
                for b in _one_sub(a):
                    if egn_valid(b):
                        out.append(b)
        elif len(obs) == 9:
            for a in _one_insert(obs):
                for b in _one_sub(a):
                    if egn_valid(b):
                        out.append(b)
    # dedupe, запазвайки реда
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c); uniq.append(c)
    return uniq


# ---------------------------------------------------------------- контекст
_EGN_CTX = re.compile(r"(?i)([ЕE]ГН|[ЛL]НЧ|Е\.?Г\.?Н|EGN|УИН|UIN)")
_LABELS = {"egn": ("ЕГН", "ЛНЧ", "EGN"), "uin": ("УИН", "UIN"), "sheet": ("ЛИСТ", "№", "НОМЕР"),
           "date": ("ДАТА", "ИЗПИСВАНЕ", "ПОСТЪПВАНЕ", "РАЖДАНЕ")}
# "ЛИСТ" често се чете с латински J/С/Т: JИСТ, ЛИCТ, JИCТ
LIST_WORD = r"(?:ЛИСТ|[ЛJЈ][ИM][СC][ТT])"


def _ctx_score(text: str, kind: str) -> int:
    t = (text or "").upper()
    if kind == "egn":
        if re.search(r"[ЛL]НЧ", t):
            return 4
        if re.search(r"[ЕE]ГН|EGN", t):
            return 4
        if "ПАЦИЕНТ" in t:
            return 2
        return 0
    if kind == "sheet":
        if re.search(r"(?i)" + LIST_WORD, t) and "№" in t:
            return 4
        if "№" in t:
            return 2
        return 0
    if kind == "date":
        return 3 if any(w in t for w in ("ДАТА", "ИЗПИСВАНЕ", "ПОСТЪПВАНЕ")) else 0
    return 0


@dataclass
class Field:
    value: str | None
    confidence: float = 0.0
    alternatives: list[str] = dc_field(default_factory=list)
    review: bool = False
    source: str = ""

    def as_dict(self):
        return dict(value=self.value, confidence=round(self.confidence, 2),
                    alternatives=self.alternatives, review=self.review, source=self.source)


def _first_date(text: str) -> datetime.date | None:
    for s in extract_dates(text):
        try:
            return datetime.datetime.strptime(s, "%d.%m.%Y").date()
        except ValueError:
            continue
    return None


def _age_bonus(cand: str, ctx: str, doc_date: datetime.date | None) -> int:
    """Съвпада ли възрастта, написана на листа, с датата на раждане от ЕГН."""
    if doc_date is None:
        return 0
    m = re.search(r"(?i)възраст\s*:?\s*(\d{1,3})", ctx or "")
    if not m:
        return 0
    b = egn_birth(cand)
    if b is None:
        return 0
    age = doc_date.year - b.year - ((doc_date.month, doc_date.day) < (b.month, b.day))
    return 4 if age == int(m.group(1)) else -3


def extract_egn(text: str, lines: list[str] | None = None) -> Field:
    """ЕГН от цял текст (и по желание редовете, в реда на четене)."""
    lines = lines if lines is not None else (text or "").split("\n")
    doc_date = _first_date(text)
    votes: dict[str, float] = {}
    info: dict[str, list[str]] = {}
    for i, ln in enumerate(lines):
        prev = lines[i - 1] if i > 0 else ""
        for g, start in _digit_groups_pos(ln):
            if not (8 <= len(g) <= 12):
                continue
            before = (prev + " " + ln[:start])[-90:].upper()
            if re.search(r"[ЛL]НЧ|[ЕE]ГН|EGN", before):
                cscore = 4
            elif re.search(r"УИН|UIN", before):
                continue                      # номерът на лекаря не е ЕГН
            elif "ПАЦИЕНТ" in before:
                cscore = 2
            elif _ctx_score(prev, "egn") >= 4:
                cscore = 3
            else:
                continue                      # без контекст не гадаем по 10-цифрени номера
            for cand in egn_variants(g, deep=False):
                dist = 0 if cand == g else 1
                pos_bonus = 1 if dist and len(cand) == len(g) + 1 and cand[:len(g)] == g else 0
                score = (cscore * 10 + (8 if dist == 0 else 4) + (2 if egn_birth(cand) else 0)
                         + _age_bonus(cand, ln, doc_date) + pos_bonus)
                votes[cand] = votes.get(cand, 0) + score
                info.setdefault(cand, []).append(f"{'ЕГН' if cscore >= 4 else 'num'}:" + ln[:60])
    if not votes:
        return Field(None, 0.0, [], True, "none")
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    alts = [v for v, _ in ranked[1:4]]
    # Увереност: колко по-добър е първият от втория + има ли контекст
    second = ranked[1][1] if len(ranked) > 1 else 0
    margin = (best_score - second) / max(best_score, 1)
    conf = 0.55 + 0.4 * min(1.0, margin) + (0.05 if info[best] and info[best][0].startswith("ЕГН") else 0)
    review = conf < 0.8 or (len(alts) > 0 and margin < 0.15)
    return Field(best, min(conf, 0.99), alts, review, info[best][0] if info.get(best) else "")


def _cand_set(f: dict) -> set[str]:
    s = set(f.get("alternatives") or [])
    if f.get("value"):
        s.add(f["value"])
    return s


def fuse_egn(base: dict, second: dict) -> dict:
    """Второ мнение по ЕГН (два резултата от extract_egn().as_dict()).

    Приема се само ако:
      * base вече е сигурен, или
      * двата модела имат точно един общ кандидат (agree_any), или
      * върховете им съвпадат и вторият не е в review.
    Иначе се връща base (review). Измерено на 147: +14 auto, 0 грешки.
    """
    if not base.get("review") and base.get("value"):
        return base
    common = _cand_set(base) & _cand_set(second)
    if len(common) == 1:
        v = next(iter(common))
        return {**base, "value": v, "confidence": max(float(base.get("confidence") or 0), 0.9),
                "alternatives": [], "review": False, "source": "fusion"}
    if base.get("value") and second.get("value") == base["value"] and not second.get("review"):
        return {**base, "review": False, "source": "fusion"}
    return base


# ---------------------------------------------------------------- номер на документ
_SHEET_PATTERNS = [
    # "АМБУЛАТОРЕН ЛИСТ № 743548" (нашите бланки; числото е непрекъснато)
    ("list", re.compile(rf"(?i){LIST_WORD}\s*№?\s*[.:]?\s*([0-9]{{4,8}})")),
    # "ЛИСТ № 21260/2018" (истински документ; годината е част от номера)
    ("list_slash", re.compile(rf"(?i){LIST_WORD}\s*№?\s*[.:]?\s*([0-9]{{4,8}}/[0-9]{{4}})")),
    # "из № 36224/2018" (епикриза)
    ("iz", re.compile(r"(?i)ИЗ\s*№\s*([0-9]{2,6}/[0-9]{4})")),
    # общ "№ 123456" / "№ 21260/2018"
    ("num", re.compile(r"(?i)№\s*[.:]?\s*([0-9]{4,10}(?:/[0-9]{4})?)")),
    # алфанумеричен номер от бланка МЗ-НЗОК: 69124911ABC9
    ("alnum", re.compile(r"(?i)№\s*[.:]?\s*([0-9]{6,12}[A-Z]{1,4}[0-9]?)")),
]
_SHEET_CLEAN = re.compile(r"[^0-9A-Za-zА-Яа-я/.\-]")


def extract_sheet(text: str, lines: list[str] | None = None) -> Field:
    lines = lines if lines is not None else (text or "").split("\n")
    votes: dict[str, tuple[float, bool, bool]] = {}
    for i, ln in enumerate(lines):
        ctx = " ".join(lines[max(0, i - 1):i + 1])
        cu = ctx.upper()
        has_list = bool(re.search(r"(?i)" + LIST_WORD, cu))
        if "РЕГ" in cu and not has_list:
            continue                      # "Рег. № ..." е регистрация на лечебното заведение
        ln2 = ln.translate(LOOKALIKE)     # 74З548 -> 743548
        for kind, pat in _SHEET_PATTERNS:
            if kind == "num" and (has_list or "РЕГ" in cu):
                continue
            for m in pat.finditer(ln2):
                val = _SHEET_CLEAN.sub("", m.group(1)).strip(".,-")
                if not val or not re.search(r"\d", val):
                    continue
                if len(val) < 4 or len(val) > 20:
                    continue
                if re.fullmatch(r"[А-Яа-яA-Za-z]{3,}", val):
                    continue
                ctx_score = 10 if (has_list and "№" in cu) else (4 if "№" in cu else 0)
                if ctx_score == 0:
                    continue
                bonus = 3.0 if ("/" in val) else 0.0
                if kind in ("list", "list_slash") and "/" not in val:
                    bonus += 1.0
                score = ctx_score + bonus + (2.0 if 4 <= len(val.split("/")[0]) <= 8 else 0.0)
                # подозрително: къс номер или залепена дата без "/" -> не автоматично
                sus = False
                if kind in ("list", "list_slash") and "/" not in val:
                    if len(val) <= 4:
                        sus = True
                    if "/" not in ln and re.search(r"\d{2}[.\s]\d{2}[.\s]\d{4}", ln):
                        sus = True
                old = votes.get(val)
                votes[val] = (max(old[0], score) if old else score,
                              (old[1] if old else False) or (kind in ("list", "list_slash")),
                              (old[2] if old else False) or sus)
    if not votes:
        return Field(None, 0.0, [], True, "none")
    ranked = sorted(votes.items(), key=lambda kv: -kv[1][0])
    best, (bs, has_list, sus) = ranked[0]
    second = ranked[1][1][0] if len(ranked) > 1 else 0
    margin = (bs - second) / max(bs, 1)
    conf = 0.55 + 0.4 * min(1.0, margin) + (0.05 if has_list else 0.0)
    if sus:
        conf = min(conf, 0.6)
    review = (not has_list) or conf < 0.8 or sus
    return Field(best, min(conf, 0.99), [v for v, _ in ranked[1:4]], review,
                 "list" if has_list else "num")


# ---------------------------------------------------------------- дати
_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{2,4})(?!\d)")


def extract_dates(text: str, lines: list[str] | None = None) -> list[str]:
    lines = lines if lines is not None else (text or "").split("\n")
    out = []
    for ln in lines:
        for m in _DATE_RE.finditer(ln):
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y < 100:
                y += 2000 if y < 30 else 1900
            try:
                dt = datetime.date(y, mo, d)
            except ValueError:
                continue
            s = dt.strftime("%d.%m.%Y")
            if s not in out:
                out.append(s)
    return out


# ---------------------------------------------------------------- МКБ
def extract_icd_codes(text: str) -> list[str]:
    from ocr_pipeline import extract_icd, normalize_icd
    return extract_icd(normalize_icd(text or ""))


def extract(text: str, lines: list[str] | None = None) -> dict:
    """Всички ключови полета наведнъж."""
    lines = lines if lines is not None else (text or "").split("\n")
    egn = extract_egn(text, lines)
    sheet = extract_sheet(text, lines)
    dates = extract_dates(text, lines)
    return {
        "egn": egn.as_dict(),
        "sheet_no": sheet.as_dict(),
        "dates": dates,
        "icd": extract_icd_codes(text),
        "needs_review": bool(egn.review or sheet.review),
    }


if __name__ == "__main__":
    import sys
    txt = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else sys.stdin.read()
    import json
    print(json.dumps(extract(txt), ensure_ascii=False, indent=2))
