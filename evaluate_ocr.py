#!/usr/bin/env python3
"""
Една и съща оценка за ВСИЧКИ OCR-и (Tesseract, EasyOCR, RapidOCR/PP-OCRv5, по-късно и нашия дообучен модел)
върху ДВА набора:
  real       - 147-те истински снимки (дневна светлина / лампа / намачкани), верен текст от print_set
  synthetic  - генерирани изображения (dataset_v2/noisy или augment.py), верен текст от labels.jsonl

Защо не стига "обработени: 151, грешки: 0": това значи само, че програмата не е гръмнала.
Тук се сравнява с ВЕРНИЯ текст на всеки лист.

Метрики (по снимка, после медиана и средно):
  CER          - % грешни символи (Левенщайн). Чувствителна към РЕДА на текста: ако OCR разбърка
                 редовете, CER расте, дори буквите да са верни.
  Думи (recall)- % от думите на листа (>= 3 букви), които OCR е прочел точно, БЕЗ значение от реда.
                 Показва чистото разпознаване на букви.
  ЕГН / № лист / УИН - прочетено ли е полето точно (от тях зависи търсенето и свързването на документа).
  Пълен успех  - ЕГН И № на листа вярно едновременно (документът може автоматично да се закачи към пациента).

  python evaluate_ocr.py real --tesseract data/real_photos/test_set/ocr_text.jsonl --rapidocr results/rapidocr/results.csv \
        --easyocr EasyOCR_CPU=ocr_results.csv EasyOCR_GPU=ocr_results_gpu.csv
"""
import argparse
import collections
import csv
import json
import os
import re
import statistics
import sys

csv.field_size_limit(10 ** 8)


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


def lev(a, b):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b)


def cer(pred, truth):
    t = norm(truth)
    return lev(norm(pred), t) / max(len(t), 1)


def words(s):
    return [w.lower() for w in re.findall(r"\w+", s or "") if len(w) >= 3 and not w.isdigit()]


def word_recall(pred, truth):
    g = collections.Counter(words(truth)); p = collections.Counter(words(pred))
    return sum(min(c, p[w]) for w, c in g.items()) / max(sum(g.values()), 1)


DIGIT_FIX = str.maketrans({"О": "0", "о": "0", "O": "0", "o": "0", "З": "3", "l": "1", "I": "1", "|": "1"})


def field_ok(pred, value):
    """Точно ли е полето: цялата стойност трябва да е отделно число в текста,
    а не подниз от по-дълго число (старият substring показател завишаваше резултата)."""
    if value is None or value == "":
        return False
    runs = set(re.findall(r"\d+", re.sub(r"\s", "", (pred or "").translate(DIGIT_FIX))))
    return str(value) in runs


def score(pred, truth, egn, sheet, uin):
    e, s, u = field_ok(pred, egn), field_ok(pred, sheet), field_ok(pred, uin)
    return dict(cer=cer(pred, truth), word_recall=word_recall(pred, truth), egn=e, sheet=s, uin=u, full=e and s)


# ----------------------------------------------------------------------------- отчет
def table(results, group_key, title):
    """results: list of dict(engine, group, metrics...)"""
    engines = list(dict.fromkeys(r["engine"] for r in results))
    groups = sorted({r[group_key] for r in results})
    L = [f"## {title}", "",
         "| OCR | Снимки | CER (медиана) | Думи прочетени | ЕГН вярно | № лист вярно | УИН вярно | Пълен успех* |",
         "|---|---|---|---|---|---|---|---|"]
    for e in engines:
        rs = [r for r in results if r["engine"] == e]
        L.append(row(e, rs))
    for g in groups:
        L += ["", f"**{g}**", "", "| OCR | Снимки | CER | Думи | ЕГН | № лист | УИН | Пълен успех |", "|---|---|---|---|---|---|---|---|"]
        for e in engines:
            rs = [r for r in results if r["engine"] == e and r[group_key] == g]
            if rs:
                L.append(row(e, rs))
    return L


def row(name, rs):
    pct = lambda k: f"{100 * sum(r[k] for r in rs) / len(rs):.0f}%"
    return (f"| {name} | {len(rs)} | **{100 * statistics.median(r['cer'] for r in rs):.1f}%** | "
            f"{100 * statistics.mean(r['word_recall'] for r in rs):.1f}% | {pct('egn')} | {pct('sheet')} | {pct('uin')} | {pct('full')} |")


# ----------------------------------------------------------------------------- истински снимки
def load_truth_real(manifest, print_labels):
    man = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    labs = {}
    for l in open(print_labels, encoding="utf-8"):
        r = json.loads(l); labs[r["page"]] = r
    out = {}
    for r in man:
        if not r.get("accepted"):
            continue
        lab = labs[r["page"]]
        m = re.search(r"ЛИСТ № (\d+)", lab["text"])
        out[r["file"]] = dict(file=r["file"], src=r["src"].replace("\\", "/"), condition=r["condition"], truth=lab["text"],
                              egn=lab["pii"]["egn"], uin=lab["pii"].get("uin"),
                              sheet=m.group(1) if m else None)
    return out


def cmd_real(a):
    truth = load_truth_real(a.manifest, a.print_labels)
    by_src = {t["src"]: t for t in truth.values()}
    by_base = {os.path.basename(f): t for f, t in truth.items()}
    results = []

    def add(engine, t, text):
        results.append(dict(engine=engine, condition=t["condition"], file=t["file"],
                            **score(text, t["truth"], t["egn"], t["sheet"], t["uin"])))

    if a.tesseract and os.path.exists(a.tesseract):
        for l in open(a.tesseract, encoding="utf-8"):
            r = json.loads(l)
            if r["file"] in by_base:
                add("Tesseract (bul)", by_base[r["file"]], r["ocr_text"])
    for spec in a.easyocr or []:
        name, path = spec.split("=", 1)
        n = 0
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            t = by_src.get(f"photos/{r['folder']}/{r['filename']}")
            if t and not r.get("error"):
                add(name, t, r["text"]); n += 1
        print(f"{name}: {n} снимки свързани с верния текст", file=sys.stderr)
    for rpath in [p for p in (a.rapidocr or []) if os.path.exists(p)]:
        names = {"cyrillic_v5": "RapidOCR PP-OCRv5 кирилица", "cyrillic_v5_tuned": "RapidOCR PP-OCRv5 кирилица, подобрени настройки",
                 "eslav_v5": "RapidOCR PP-OCRv5 изт.-слав.", "eslav_v5_tuned": "RapidOCR PP-OCRv5 изт.-слав., подобрени настройки",
                 "cyrillic_v3": "RapidOCR PP-OCRv3 кирилица",
                 "pipeline": "ocr_pipeline (завъртане + наклон + линии + колони + квадратчета)",
                 "pipeline_keep_lines": "ocr_pipeline без махане на линиите",
                 "pipeline_v3": "ocr_pipeline + сливане на двете четения",
                 "pipeline_ft": "ocr_pipeline + ДООБУЧЕН четец (наш модел)"}
        for r in csv.DictReader(open(rpath, encoding="utf-8-sig")):
            t = truth.get(r["file"].replace("\\", "/"))
            if t and not r["error"]:
                add(names.get(r["model"], r["model"]), t, r["text"])
    L = ["# Оценка на OCR върху истинските снимки", "",
         f"{len(truth)} снимки (без 4-те нечетими), верен текст за всяка. "
         "\\* Пълен успех = ЕГН и № на листа прочетени точно -> документът се закача автоматично към пациента.", ""]
    L += table(results, "condition", "Обобщение")
    write(a.out, "OCR_REAL.md", L, results)


# ----------------------------------------------------------------------------- синтетични изображения
def cmd_synthetic(a):
    labels = {}
    for l in open(a.labels, encoding="utf-8"):
        r = json.loads(l); labels[r["id"]] = r
    results = []
    for spec in a.outputs:
        name, path = spec.split("=", 1)
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            lab = labels[r["id"]]
            sheet = re.search(r"ЛИСТ № (\d+)", lab["text"])
            results.append(dict(engine=name, set=r.get("set", "synthetic"), file=r["id"],
                                **score(r["text"], lab["text"], lab["pii"]["egn"],
                                        sheet.group(1) if sheet else None,
                                        (lab.get("pii") or {}).get("uin"))))
    L = ["# Оценка на OCR върху синтетични изображения", ""] + table(results, "set", "Обобщение")
    write(a.out, "OCR_SYNTHETIC.md", L, results)


def write(out, name, L, results):
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, name), "w", encoding="utf-8").write("\n".join(L))
    if not results:
        print("няма резултати за запис"); return
    with open(os.path.join(out, name.replace(".md", "_per_image.csv")), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("real")
    r.add_argument("--manifest", default="data/real_photos/test_set/manifest.jsonl")
    r.add_argument("--print-labels", default="data/print_set/print_set_v2_labels.jsonl")
    r.add_argument("--tesseract", default="data/real_photos/test_set/ocr_text.jsonl")
    r.add_argument("--rapidocr", nargs="*", default=["results/rapidocr/results.csv", "results/rapidocr/pipeline_results.csv"])
    r.add_argument("--easyocr", nargs="*", help="ИМЕ=файл.csv (колони folder, filename, text)")
    r.add_argument("--out", default="results/ocr_evaluation")
    s = sub.add_parser("synthetic")
    s.add_argument("--labels", default="data/synthetic/labels.jsonl")
    s.add_argument("--outputs", nargs="+", required=True, help="ИМЕ=файл.jsonl (id, text, set)")
    s.add_argument("--out", default="results/ocr_evaluation")
    a = ap.parse_args()
    {"real": cmd_real, "synthetic": cmd_synthetic}[a.cmd](a)


if __name__ == "__main__":
    main()
