# -*- coding: utf-8 -*-
"""
Точна оценка на ключовите полета върху истинските снимки.

За разлика от evaluate_ocr.py, тук "вярно" значи ТОЧНО равенство на полето,
а не "числото се среща някъде в текста":
  ЕГН      - точно 10-те цифри (след валидация/корекция по контролна цифра)
  № лист   - точния номер от бланката
  дата     - точната дата, извлечена като валидна дата
  МКБ      - точния код
  Пълен    - ЕГН и № лист едновременно

Освен това отчита:
  raw EGN / raw sheet - старият substring показател (за сравнение)
  review              - колко документа системата сама маркира за човешка проверка

  python evaluate_fields.py --csv results/rapidocr/pipeline_base_nocls.csv
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fields

csv.field_size_limit(10 ** 8)


def load_truth(manifest, print_labels):
    labs = {}
    for l in open(print_labels, encoding="utf-8"):
        r = json.loads(l)
        labs[r["page"]] = r
    man = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    out = {}
    for r in man:
        if not r.get("accepted"):
            continue
        lab = labs[r["page"]]
        m = re.search(r"ЛИСТ № (\d+)", lab["text"])
        d = re.search(r"(\d{2}\.\d{2}\.\d{4})", lab["text"])
        out[os.path.basename(r["file"])] = dict(
            file=r["file"], condition=r["condition"], page=r["page"],
            egn=lab["pii"]["egn"], sheet=m.group(1) if m else None,
            date=d.group(1) if d else None, icd=lab.get("labels", {}).get("icd10"),
            text=lab["text"],
        )
    return out


def cer(pred, truth):
    from rapidfuzz.distance import Levenshtein
    t = re.sub(r"\s+", " ", truth).strip()
    p = re.sub(r"\s+", " ", pred or "").strip()
    return Levenshtein.distance(p, t) / max(len(t), 1)


def score_one(text, gt):
    f = fields.extract(text)
    egn_val = f["egn"]["value"]
    sheet_val = f["sheet_no"]["value"]
    raw = fields.norm_digits(text)
    return dict(
        egn_ok=egn_val == gt["egn"], sheet_ok=gt["sheet"] is not None and sheet_val == gt["sheet"],
        date_ok=gt["date"] is not None and gt["date"] in f["dates"],
        icd_ok=gt["icd"] is not None and gt["icd"] in f["icd"],
        full_ok=(egn_val == gt["egn"]) and (gt["sheet"] is not None and sheet_val == gt["sheet"]),
        egn_raw=gt["egn"] in raw, sheet_raw=(gt["sheet"] in raw) if gt["sheet"] else False,
        egn=egn_val, sheet=sheet_val, review=f["needs_review"],
        egn_review=f["egn"]["review"], sheet_review=f["sheet_no"]["review"],
        cer=cer(text, gt["text"]),
    )


def row(rs):
    n = len(rs)
    pct = lambda k: f"{sum(bool(r[k]) for r in rs) / n * 100:.1f}%"
    return (f"| {n} | **{pct('egn_ok')}** | **{pct('sheet_ok')}** | {pct('date_ok')} | {pct('icd_ok')} | "
            f"**{pct('full_ok')}** | {pct('review')} | {pct('egn_raw')} | {pct('sheet_raw')} | "
            f"{statistics.median(r['cer'] for r in rs) * 100:.1f}% |")


def auto_line(rs):
    """Колко снимки системата приема автоматично и колко от тях са напълно верни."""
    if not rs:
        return "Автоматично приети: 0"
    auto = [r for r in rs if not r["review"]]
    ok = sum(1 for r in auto if r["full_ok"])
    return (f"**Автоматично приети (без review): {len(auto)}/{len(rs)} ({len(auto)/len(rs)*100:.0f}%) — "
            f"пълна точност {ok/max(len(auto),1)*100:.1f}%** (грешките отиват в review)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="CSV от ocr_pipeline.py (model,file,text)")
    ap.add_argument("--manifest", default="data/real_photos/test_set/manifest.jsonl")
    ap.add_argument("--print-labels", default="data/print_set/print_set_v2_labels_fixed.jsonl",
                    help="верен текст; fixed файлът включва долния ред 'Лекар: ...' (иначе CER е завишен)")
    ap.add_argument("--out", default="results/field_evaluation")
    ap.add_argument("--heldout-condition", default="namachkani",
                    help="условие, което се пази за финален тест (по подразбиране намачканите)")
    a = ap.parse_args()
    truth = load_truth(a.manifest, a.print_labels)
    os.makedirs(a.out, exist_ok=True)
    L = ["# Точно извличане на ключови полета", ""]
    all_rows = []
    for path in a.csv:
        rows = []
        for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
            gt = truth.get(os.path.basename(r.get("file", "")))
            if gt is None:
                continue
            sc = score_one(r.get("text", ""), gt)
            sc.update(model=r.get("model", os.path.basename(path)), file=r["file"],
                      condition=gt["condition"], page=gt["page"])
            rows.append(sc)
        if not rows:
            L.append(f"**{path}: няма съвпадащи редове**")
            continue
        model = rows[0]["model"]
        L += [f"## {model}", "",
              "| Снимки | ЕГН точно | № лист точно | Дата | МКБ | Пълен | review | raw ЕГН | raw № | CER мед. |",
              "|---|---|---|---|---|---|---|---|---|---|", row(rows), "", auto_line(rows), ""]
        for cond in sorted({r["condition"] for r in rows}):
            rs = [r for r in rows if r["condition"] == cond]
            L.append(f"| _{cond}_ | " + row(rs).lstrip("| "))
            L.append(f"| | {auto_line(rs)} | | | | | | | | |")
        held = [r for r in rows if r["condition"] == a.heldout_condition]
        dev = [r for r in rows if r["condition"] != a.heldout_condition]
        L += ["", f"**Пазено за тест ({a.heldout_condition}):**", "",
              "| Снимки | ЕГН точно | № лист точно | Дата | МКБ | Пълен | review | raw ЕГН | raw № | CER мед. |",
              "|---|---|---|---|---|---|---|---|---|---|", row(held) if held else "| 0 | - | - | - | - | - | - | - | - | - |",
              "", auto_line(held) if held else "",
              "", "**Останало (development, използвано за настройка):**", "",
              "| Снимки | ЕГН точно | № лист точно | Дата | МКБ | Пълен | review | raw ЕГН | raw № | CER мед. |",
              "|---|---|---|---|---|---|---|---|---|---|", row(dev) if dev else "| 0 | - | - | - | - | - | - | - | - | - |",
              "", auto_line(dev) if dev else "", ""]
        all_rows += rows
    L = ["# Точно извличане на ключови полета", "",
         "Точно = полето съвпада точно; raw = старото substring число (за сравнение).", ""] + L[2:]
    open(os.path.join(a.out, "FIELD_EVAL.md"), "w", encoding="utf-8").write("\n".join(L))
    with open(os.path.join(a.out, "FIELD_EVAL_per_image.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]) if all_rows else ["file"])
        w.writeheader()
        w.writerows(all_rows)
    print("\n".join(L))
    print("Записано:", os.path.join(a.out, "FIELD_EVAL.md"))


if __name__ == "__main__":
    main()
