#!/usr/bin/env python3
"""
Превръща синтетичните данни v3 във формата за дообучаване на PaddleOCR (PP-OCRv5).

  ДЕТЕКТОР (намира редовете):   det_train.txt / det_val.txt
      photo/doc_00001.jpg<TAB>[{"transcription": "...", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]
      печатите са "###" -> PaddleOCR ги игнорира при обучението

  ЧЕТЕЦ (разпознава буквите):    rec_crops/*.jpg  +  rec_train.txt / rec_val.txt
      rec_crops/doc_00001_007.jpg<TAB>текстът на реда
      всеки ред се изрязва от "снимката" и се изправя (перспектива) до височина 48 px

  Разделяне по ДОКУМЕНТИ (не по редове), за да няма един и същ лист и в обучение, и в проверка.

  python export_paddle_data.py --data data/synthetic --dict cyrillic_dict.txt
      --dict: речникът на символите на модела (от PaddleOCR: ppocr/utils/dict/cyrillic_dict.txt).
      Редове със символи извън речника се пропускат и се броят в отчета.
"""
import argparse
import json
import os
import random
import re
import sys
import time

import cv2
import numpy as np


def crop_quad(img, quad, h=48, pad_x=0.2):
    q = np.array(quad, np.float32)
    w_top = np.linalg.norm(q[1] - q[0]); w_bot = np.linalg.norm(q[2] - q[3])
    h_l = np.linalg.norm(q[3] - q[0]); h_r = np.linalg.norm(q[2] - q[1])
    hh = max(h_l, h_r, 1.0); ww = max(w_top, w_bot, 1.0)
    pad = 0.2 * hh                                   # поле около реда (намачкването мести буквите с няколко px)
    c = q.mean(0)
    q = c + (q - c) * np.array([1 + 2 * pad_x * hh / ww, 1 + 2 * pad / hh], np.float32)
    W = max(int(round(ww * h / hh)), 8)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, h], [0, h]]))
    return cv2.warpPerspective(img, M, (W, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------- дълги редове
# Официалната конфигурация на PP-OCRv5 (cyrillic_PP-OCRv5_mobile_rec.yaml) има max_text_length 25 и
# картинки 48x320. Редове с повече от 25 символа PaddleOCR ги ИЗХВЪРЛЯ мълчаливо при обучението.
# При нас това са ~половината редове (медиана 27 символа). Затова дългите редове се режат на парчета
# <= 25 символа между думите. Интервалите се търсят на ЧИСТИЯ лист (там са точни, без шум),
# броят им трябва да е точно равен на интервалите в текста, после парчетата се пренасят върху
# снимката със същата геометрия (хомография от всички редове: чист лист -> изправена снимка).
MAX_LEN = 25


def doc_homography(r):
    src, dst = [], []
    for l in r["lines"]:
        x0, y0, x1, y1 = l["box_clean"]
        src += [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; dst += l["quad_photo"]
    Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
    return Hm


def word_spans(clean_gray, box, n_words):
    """x-интервали на думите в реда на чистия лист, или None ако броят не съвпада точно."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    ink = (clean_gray[max(y0, 0):y1, max(x0, 0):x1] < 140).any(0)
    cols = np.where(ink)[0]
    if len(cols) == 0:
        return None
    hh = max(y1 - y0, 1)
    runs, x = [], cols[0]
    while x <= cols[-1]:
        if not ink[x]:
            g0 = x
            while not ink[x]:
                x += 1
            runs.append((g0, x))
        x += 1
    for k in (0.18, 0.15, 0.22, 0.12, 0.26):
        gaps = [g for g in runs if g[1] - g[0] >= k * hh]
        if len(gaps) == n_words - 1:
            edges = [cols[0]] + [v for g in gaps for v in g] + [cols[-1] + 1]
            return [(x0 + edges[2 * i], x0 + edges[2 * i + 1]) for i in range(n_words)]
    return None


def split_line(photo, Hm, clean_gray, line, max_len=MAX_LEN):
    """-> [(crop, text)] (парчета <= max_len) или [] ако не може да се среже сигурно."""
    words = line["text"].split()
    spans = word_spans(clean_gray, line["box_clean"], len(words))
    if spans is None:
        return []
    groups, cur = [], [0]
    for i in range(1, len(words)):
        if len(" ".join(words[cur[0]:i + 1])) <= max_len:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    _, y0, _, y1 = line["box_clean"]
    out = []
    for g in groups:
        t = " ".join(words[g[0]:g[-1] + 1])
        if len(t) > max_len or not re.search(r"[0-9A-Za-zА-Яа-я]", t):
            continue                                   # една дълга "дума" (напр. точки за подпис) -> пропусни
        xa, xb = spans[g[0]][0], spans[g[-1]][1]
        pts = np.float32([[xa, y0], [xb, y0], [xb, y1], [xa, y1]])
        q = cv2.perspectiveTransform(pts[None], Hm)[0]
        crop = crop_quad(photo, q, pad_x=0.12)
        if crop.shape[1] >= 12:
            out.append((crop, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--dict", help="речник на символите на модела (по желание)")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--budget", type=float, default=1e9, help="секунди за една порция; пусни пак, за да продължи")
    ap.add_argument("--max-len", type=int, default=MAX_LEN, help="max_text_length от конфигурацията на модела")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.data, "labels.jsonl"), encoding="utf-8")][:a.max_docs]
    charset = None
    if a.dict:
        charset = set(open(a.dict, encoding="utf-8").read().splitlines()) | {" "}
    random.Random(a.seed).shuffle(rows)
    nval = max(1, int(len(rows) * a.val))
    split = {r["id"]: ("val" if i < nval else "train") for i, r in enumerate(rows)}
    os.makedirs(os.path.join(a.data, "rec_crops"), exist_ok=True)
    idx_dir = os.path.join(a.data, "rec_crops", "_index")   # по 1 файл на документ -> може да се продължи
    os.makedirs(idx_dir, exist_ok=True)
    t0 = time.time(); pending = 0
    stats = dict(lines=0, skipped_charset=0, skipped_small=0, unsplittable=0, unknown=set())
    for r in rows:
        ip = os.path.join(idx_dir, r["id"] + ".json")
        if os.path.exists(ip):
            continue
        if time.time() - t0 > a.budget:
            pending += 1; continue
        ann, recs = [], []
        img = cv2.imread(os.path.join(a.data, r["photo_image"]))
        H, W = img.shape[:2]
        Hm, clean_gray = None, None
        if any(len(l["text"]) > a.max_len and l["kind"] != "ignore" for l in r["lines"]):
            Hm = doc_homography(r)
            clean_gray = cv2.imread(os.path.join(a.data, r["clean_image"]), cv2.IMREAD_GRAYSCALE)
        for k, l in enumerate(r["lines"]):
            q = l["quad_photo"]
            if any(x < 0 or x > W or y < 0 or y > H for x, y in q):
                continue                          # редът е частично/изцяло извън кадъра -> не вадим невалидни точки
            text = "###" if l["kind"] == "ignore" else l["text"]
            ann.append({"transcription": text, "points": [[int(round(x)), int(round(y))] for x, y in q]})
            if text == "###":
                continue
            stats["lines"] += 1
            if charset is not None:
                bad = {c for c in text if c not in charset}
                if bad:
                    stats["skipped_charset"] += 1; stats["unknown"] |= bad
                    continue
            if any(x < 0 or x > W or y < 0 or y > H for x, y in q):
                continue                          # частично извън кадъра -> не за четеца
            if len(text) <= a.max_len:
                pieces = [(crop_quad(img, q), text)]
            else:
                pieces = split_line(img, Hm, clean_gray, l, a.max_len)
                if not pieces:
                    stats["unsplittable"] += 1
            for j, (crop, t) in enumerate(pieces):
                if crop.shape[1] < 12:
                    stats["skipped_small"] += 1
                    continue
                name = f"rec_crops/{r['id']}_{k:03d}" + (f"_{j}" if len(pieces) > 1 or len(text) > a.max_len else "") + ".jpg"
                cv2.imwrite(os.path.join(a.data, name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                recs.append(f"{name}\t{t}")
        json.dump({"det": f"{r['photo_image']}\t{json.dumps(ann, ensure_ascii=False)}", "rec": recs},
                  open(ip, "w", encoding="utf-8"), ensure_ascii=False)
    if pending:
        print(f"остават {pending} документа - пусни отново"); sys.exit(3)
    det = {"train": [], "val": []}; rec = {"train": [], "val": []}
    for r in rows:
        d = json.load(open(os.path.join(idx_dir, r["id"] + ".json"), encoding="utf-8"))
        det[split[r["id"]]].append(d["det"]); rec[split[r["id"]]] += d["rec"]
    for sp in ("train", "val"):
        open(os.path.join(a.data, f"det_{sp}.txt"), "w", encoding="utf-8").write("\n".join(det[sp]) + "\n")
        open(os.path.join(a.data, f"rec_{sp}.txt"), "w", encoding="utf-8").write("\n".join(rec[sp]) + "\n")
    print(f"документи: обучение {len(det['train'])}, проверка {len(det['val'])}")
    print(f"редове за четеца: обучение {len(rec['train'])}, проверка {len(rec['val'])}")
    print(f"пропуснати в тази порция (символи извън речника): {stats['skipped_charset']} {''.join(sorted(stats['unknown']))[:80]}")
    print(f"дълги редове без сигурно рязане (пропуснати) в тази порция: {stats['unsplittable']}")


if __name__ == "__main__":
    main()
