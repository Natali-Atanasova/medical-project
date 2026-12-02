#!/usr/bin/env python3
"""
RapidOCR върху истинските снимки + честно сравнение с Tesseract.

Какво е подобрено спрямо първата версия:
  - чете ИЗПРАВЕНИТЕ снимки от test_set/ (не суровите от photos/, част от които са на 90/270 градуса)
    и пропуска 4-те нечетими (test_set/_rejected)
  - сравнява с ВЕРНИЯ текст (print_set/print_set_v2_labels.jsonl) -> CER = % грешни символи
  - проверява ключовите полета, от които зависи системата: ЕГН, № на листа, УИН
    (без вярно ЕГН търсенето по HMAC не работи)
  - подрежда редовете отгоре-надолу и отляво-надясно (RapidOCR връща отделни кутии)
  - сравнява няколко модела (кирилица v5, източнославянски v5) и Tesseract на ЕДНИ И СЪЩИ снимки
  - продължава оттам, където е спрял (ако го прекъснеш)

Инсталация (PowerShell, в папката Medical Project):
  py -3.12 -m venv .venv-ocr
  & ".\\.venv-ocr\\Scripts\\python.exe" -m pip install rapidocr onnxruntime rapidfuzz pillow

Пускане:
  & ".\\.venv-ocr\\Scripts\\python.exe" run_rapidocr.py
  & ".\\.venv-ocr\\Scripts\\python.exe" run_rapidocr.py --models cyrillic_v5 eslav_v5   # сравнение на модели
  & ".\\.venv-ocr\\Scripts\\python.exe" run_rapidocr.py --gpu dml                       # видеокарта (виж по-долу)

Видеокарта: за тази задача (150 снимки) процесорът стига. Ако все пак искаш GPU на Windows:
  pip uninstall onnxruntime ; pip install onnxruntime-directml      (работи с Intel, AMD и NVIDIA)
  NVIDIA + CUDA: pip uninstall onnxruntime ; pip install onnxruntime-gpu   и  --gpu cuda
  Не инсталирай onnxruntime и onnxruntime-directml/-gpu едновременно - пречат си.

Резултати:  rapidocr/results.csv  (по снимка)  и  rapidocr/SUMMARY.md  (обобщение)
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEST = ROOT / "data" / "real_photos" / "test_set"

MODELS = {
    # име: (lang_type, ocr_version)
    "cyrillic_v5": ("CYRILLIC", "PPOCRV5"),
    "eslav_v5": ("ESLAV", "PPOCRV5"),      # източнославянски (руски, украински, беларуски) - за сравнение
    "cyrillic_v3": ("CYRILLIC", "PPOCRV4"),  # по-старият кирилски модел
}


# ----------------------------------------------------------------------------- текст и метрики
def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def lev(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:  # резервен вариант без rapidfuzz (по-бавен)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def cer(pred, truth):
    t = norm(truth)
    return lev(norm(pred), t) / max(len(t), 1)


DIGIT_FIX = str.maketrans({"О": "0", "о": "0", "O": "0", "o": "0", "З": "3", "l": "1", "I": "1", "|": "1"})


def field_ok(pred, value):
    """Точно ли е полето (цялото число), а не подниз от по-дълго число."""
    if value is None or value == "":
        return False
    digits = re.sub(r"\s", "", (pred or "").translate(DIGIT_FIX))
    return str(value) in set(re.findall(r"\d+", digits))


def reading_order(boxes, txts):
    """Подрежда кутиите в редове (по вертикално припокриване), после отляво надясно."""
    items = []
    for b, t in zip(boxes, txts):
        ys = [p[1] for p in b]; xs = [p[0] for p in b]
        items.append((min(ys), max(ys), min(xs), t))
    items.sort(key=lambda i: (i[0] + i[1]) / 2)
    lines, cur = [], []
    for it in items:
        if cur:
            top = statistics.mean(c[0] for c in cur); bot = statistics.mean(c[1] for c in cur)
            mid = (it[0] + it[1]) / 2
            if not (top <= mid <= bot):
                lines.append(cur); cur = []
        cur.append(it)
    if cur:
        lines.append(cur)
    return "\n".join(" ".join(c[3] for c in sorted(l, key=lambda c: c[2])) for l in lines)


# ----------------------------------------------------------------------------- данни
def load_items(limit=None):
    man = [json.loads(l) for l in open(TEST / "manifest.jsonl", encoding="utf-8")]
    man = [r for r in man if r.get("accepted")]
    labels = {}
    for l in open(ROOT / "data" / "print_set" / "print_set_v2_labels.jsonl", encoding="utf-8"):
        r = json.loads(l); labels[r["page"]] = r
    tess = {}
    p = TEST / "ocr_text.jsonl"
    if p.exists():
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); tess[r["file"]] = r["ocr_text"]
    items = []
    for r in man:
        lab = labels[r["page"]]
        sheet = re.search(r"ЛИСТ № (\d+)", lab["text"]).group(1)
        items.append(dict(file=r["file"], condition=r["condition"], page=r["page"], truth=lab["text"],
                          egn=lab["pii"]["egn"], uin=lab["pii"]["uin"], sheet=sheet,
                          tesseract=tess.get(os.path.basename(r["file"]))))
    return items[:limit] if limit else items


# Настройки, измерени върху истинските снимки (evaluate_ocr.py): по-чувствително откриване на редове.
# По подразбиране RapidOCR изпуска цели редове на бледи/размазани снимки; това връща част от тях.
TUNED = {"Global.text_score": 0.0, "Det.thresh": 0.2, "Det.box_thresh": 0.3}


def make_engine(model, gpu, tuned=True):
    from rapidocr import RapidOCR, LangRec, OCRVersion, ModelType
    lang, ver = MODELS[model]
    params = {"Rec.lang_type": getattr(LangRec, lang), "Rec.ocr_version": getattr(OCRVersion, ver),
              "Rec.model_type": ModelType.MOBILE, "Global.log_level": "error"}
    if tuned:
        params.update(TUNED)
    if gpu == "dml":
        params["EngineConfig.onnxruntime.use_dml"] = True
    elif gpu == "cuda":
        params["EngineConfig.onnxruntime.use_cuda"] = True
    return RapidOCR(params=params)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cyrillic_v5"], choices=list(MODELS))
    ap.add_argument("--gpu", choices=["none", "dml", "cuda"], default="none")
    ap.add_argument("--limit", type=int, default=None, help="само първите N снимки (бърз тест)")
    ap.add_argument("--out", default="results/rapidocr")
    ap.add_argument("--default-settings", action="store_true",
                    help="фабричните настройки на RapidOCR (без подобренията) - за сравнение")
    a = ap.parse_args()
    tuned = not a.default_settings

    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.csv"
    cols = ["model", "file", "condition", "page", "cer", "egn_ok", "sheet_ok", "uin_ok", "seconds", "error", "text"]
    done = set()
    if res_path.exists():
        with open(res_path, encoding="utf-8-sig", newline="") as f:
            done = {(r["model"], r["file"]) for r in csv.DictReader(f) if not r["error"]}
    items = load_items(a.limit)
    print(f"Снимки за тест: {len(items)} (изправени, от test_set)")

    new_file = not res_path.exists()
    with open(res_path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new_file:
            w.writeheader()
        for model in a.models:
            key = model + ("_tuned" if tuned else "")
            todo = [it for it in items if (key, it["file"]) not in done]
            if not todo:
                continue
            print(f"\n== {model}: зареждане на модела (първия път се сваля от интернет)...")
            eng = make_engine(model, a.gpu, tuned)
            for k, it in enumerate(todo, 1):
                t0 = time.perf_counter(); text, err = "", ""
                try:
                    from PIL import Image
                    im = Image.open(TEST / it["file"]).convert("RGB")
                    if tuned and max(im.size) < 2000:  # малки снимки (1440 px) -> x2: повече думи се откриват
                        im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
                    import numpy as np
                    r = eng(np.asarray(im)[:, :, ::-1])  # RapidOCR очаква BGR
                    if r.txts:
                        text = reading_order(r.boxes, r.txts)
                except Exception as e:
                    err = repr(e)
                sec = time.perf_counter() - t0
                w.writerow(dict(model=key, file=it["file"], condition=it["condition"], page=it["page"],
                                cer=round(cer(text, it["truth"]), 4) if not err else "",
                                egn_ok=int(field_ok(text, it["egn"])), sheet_ok=int(field_ok(text, it["sheet"])),
                                uin_ok=int(field_ok(text, it["uin"])), seconds=round(sec, 2), error=err, text=text))
                f.flush()
                print(f"\r  {k}/{len(todo)}  {sec:.1f} s/снимка", end="", flush=True)
            print()
    summarize(out, items)


def summarize(out, items):
    with open(out / "results.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["error"]]
    # Tesseract на същите снимки - за сравнение
    for it in items:
        if it["tesseract"] is not None:
            rows.append(dict(model="tesseract", file=it["file"], condition=it["condition"],
                             cer=cer(it["tesseract"], it["truth"]), egn_ok=int(field_ok(it["tesseract"], it["egn"])),
                             sheet_ok=int(field_ok(it["tesseract"], it["sheet"])),
                             uin_ok=int(field_ok(it["tesseract"], it["uin"])), seconds=""))
    conds = sorted({r["condition"] for r in rows})
    models = list(dict.fromkeys(["tesseract"] + [r["model"] for r in rows]))
    L = ["# RapidOCR срещу Tesseract върху истинските снимки", "",
         "CER = % грешни символи спрямо верния текст (по-малко = по-добре). Медиана по снимки.", "",
         "| Модел | Снимки | CER общо | " + " | ".join(f"CER {c}" for c in conds)
         + " | ЕГН вярно | № лист вярно | УИН вярно | сек/снимка |",
         "|---|---|---|" + "---|" * len(conds) + "---|---|---|---|"]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue                                  # напр. няма Tesseract текстове
        med = lambda xs: f"{statistics.median(xs) * 100:.1f}%" if xs else "-"
        pct = lambda k: f"{sum(int(r[k]) for r in rs) / len(rs) * 100:.0f}%"
        secs = [float(r["seconds"]) for r in rs if r.get("seconds") not in ("", None)]
        L.append(f"| {m} | {len(rs)} | **{med([float(r['cer']) for r in rs])}** | "
                 + " | ".join(med([float(r["cer"]) for r in rs if r["condition"] == c]) for c in conds)
                 + f" | {pct('egn_ok')} | {pct('sheet_ok')} | {pct('uin_ok')} | "
                 + (f"{statistics.mean(secs):.1f}" if secs else "-") + " |")
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nЗаписано: {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
