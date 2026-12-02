#!/usr/bin/env python3
"""
Оценка върху ИСТИНСКИ медицински документи (data/real_documents), за които няма пълен верен текст,
а само ръчно преписани ключови полета и редът на заглавията (ground_truth_fields.json).

  Полета   - % от ключовите полета (МКБ кодове, дати, номера, УИН), намерени точно в текста
  Ред      - % от последователните двойки заглавия, които са в правилния ред
             (проверява дали четенето на колоните и завъртането са правилни)

Сравнява:  "само OCR" (RapidOCR с подобрените настройки, без предварителна обработка)
      и    "пълна обработка" (ocr_pipeline.py: завъртане + наклон + колони + квадратчета)

  python evaluate_real_documents.py
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from ocr_pipeline import DocumentOCR, _bgr, _box_geom, layout_text, _LAT  # noqa: E402


def _norm(s):
    s = s.translate(_LAT)
    s = re.sub(r"(?<=\d)[\s|]+(?=[\d.,/])|(?<=[\d.,/])[\s|]+(?=\d)", "", s)  # цифри, разделени от квадратчета
    return s


def field_found(text, f):
    return _norm(f).lower() in _norm(text).lower()


def order_score(text, headers):
    t = text.lower(); pos = []
    for h in headers:
        al = fuzz.partial_ratio_alignment(h.lower(), t)
        pos.append(al.dest_start if al and al.score >= 80 else None)
    pairs = [(a, b) for a, b in zip(pos, pos[1:])]
    ok = sum(1 for a, b in pairs if a is not None and b is not None and a < b)
    return ok / max(len(pairs), 1), sum(p is not None for p in pos)


def plain_ocr(ocr, path):
    """Без предварителна обработка: снимката както е, редове отгоре надолу."""
    im = Image.open(path).convert("RGB")
    r = ocr.ocr(im)
    items = [dict(zip(("x0", "y0", "x1", "y1"), _box_geom(b)), text=t) for b, t in zip(r.boxes, r.txts)] if r.txts else []
    from ocr_pipeline import _lines
    return "\n".join(" ".join(c["text"] for c in l) for l in _lines(items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "real_documents"))
    ap.add_argument("--out", default=os.path.join("data", "real_documents", "ocr_results"))  # съдържа лични данни -> остава при документите
    ap.add_argument("--save-upright", action="store_true", help="записва изправените документи в <dir>/upright/")
    ap.add_argument("--rec-model", help="дообучен четец .onnx -> добавя метод 'пълна обработка + дообучен модел'")
    ap.add_argument("--rec-dict", default=os.path.join("tools", "PaddleOCR", "ppocr", "utils", "dict", "ppocrv5_cyrillic_dict.txt"))
    ap.add_argument("--no-line-cls", action="store_true", help="(стар флаг; вече по подразбиране)")
    ap.add_argument("--line-cls", action="store_true", help="включи класификатора за ориентация на отделния ред")
    a = ap.parse_args()
    gt = json.load(open(os.path.join(a.dir, "ground_truth_fields.json"), encoding="utf-8"))
    use_cls = a.line_cls and not a.no_line_cls
    ocr = DocumentOCR(use_cls=use_cls)
    ocr_keep_lines = DocumentOCR(remove_lines=False, use_cls=use_cls)
    ocr_ft = DocumentOCR(rec_model=a.rec_model, rec_dict=a.rec_dict, use_cls=use_cls) if a.rec_model else None
    METHODS = ["само OCR", "обработка, без махане на линиите", "пълна обработка"] + (["пълна обработка + дообучен модел"] if ocr_ft else [])
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, g in gt.items():
        if name.startswith("_"):
            continue
        path = os.path.join(a.dir, name)
        base = plain_ocr(ocr, path)
        up = os.path.join(a.dir, "upright", name.replace(".jpg", "_upright.jpg")) if a.save_upright else None
        if up:
            os.makedirs(os.path.dirname(up), exist_ok=True)
        res = ocr.read(path, up)
        res_kl = ocr_keep_lines.read(path)
        variants = [("само OCR", base), ("обработка, без махане на линиите", res_kl["text"]), ("пълна обработка", res["text"])]
        if ocr_ft:
            variants.append(("пълна обработка + дообучен модел", ocr_ft.read(path)["text"]))
        for method, text in variants:
            f = sum(field_found(text, x) for x in g["fields"]) / len(g["fields"])
            o, nh = order_score(text, g["order"])
            missing = [x for x in g["fields"] if not field_found(text, x)]
            rows.append(dict(doc=name, type=g["type"], method=method, fields=f, order=o, missing=missing,
                             rotation=res["rotation"] if method != "само OCR" else 0,
                             columns=res["columns"] if method != "само OCR" else 1))
            tag = {"само OCR": "plain", "пълна обработка": "pipeline",
                   "пълна обработка + дообучен модел": "pipeline_ft"}.get(method, "pipeline_keep_lines")
            open(os.path.join(a.out, f"{name[:-4]}_{tag}.txt"), "w",
                 encoding="utf-8").write(text)
        print(f"{name}: завъртане {res['rotation']}°, наклон {res['skew']}°, колони {res['columns']}, МКБ {res['icd']}", flush=True)
    L = ["# Истински документи: само OCR срещу пълна обработка", "",
         "| Документ | Вид | Метод | Ключови полета | Ред на заглавията | Завъртане | Колони | Липсващи полета |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['doc']} | {r['type']} | {r['method']} | {r['fields'] * 100:.0f}% | {r['order'] * 100:.0f}% | "
                 f"{r['rotation']}° | {r['columns']} | {', '.join(r['missing']) or '-'} |")
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        L.append(f"| **Средно** | | **{m}** | **{np.mean([r['fields'] for r in rs]) * 100:.0f}%** | "
                 f"**{np.mean([r['order'] for r in rs]) * 100:.0f}%** | | | |")
    open(os.path.join(a.out, "REAL_DOCUMENTS.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
