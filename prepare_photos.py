#!/usr/bin/env python3
"""
Подготовка на истинските снимки за тест.

Какво прави за всяка снимка в photos/<телефон_светлина>/:
  1. Оправя ориентацията (снимките нямат EXIF ориентация -> Tesseract OSD + проверка в 4 посоки).
  2. Разпознава КОЯ страница е: чете цифрите (№ на листа, ЕГН, УИН, рег. №) и ги сравнява
     с print_set_v2_labels.jsonl. Не е нужно снимките да са подредени.
  3. Мери качеството: рязкост, яркост, контраст, отблясък, цветен оттенък, колко от кадъра заема листът.
  4. Пуска базов OCR (Tesseract, bul) и смята CER (процент грешни символи) спрямо верния текст.

Резултатите се кешират в test_set/_cache.jsonl, така че скриптът може да се спира и пуска пак
(обработва само новите снимки). Оригиналите в photos/ НЕ се пипат.

  python prepare_photos.py scan      # обработва (на порции, --budget секунди)
  python prepare_photos.py build     # прилага критериите и подрежда test_set/
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # 1 нишка на Tesseract процес -> паралелните процеси не си пречат

import cv2
import numpy as np
from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein

# ---------------------------------------------------------------------------
# Критерий за отхвърляне на тестова снимка.
# (Метриките за рязкост/яркост се записват, но НЕ се ползват за отхвърляне: проверено е, че
#  върху тези снимки не предсказват грешките на OCR. Проверката за качество в приложението за
#  снимане ще се калибрира отделно, на живо от камерата.)
# ---------------------------------------------------------------------------
QUALITY_RULES = {
    # Снимка се отхвърля САМО ако дори номерата на листа (№, ЕГН, УИН, рег. №) не могат да се прочетат
    # при нито една ориентация и нито един режим на OCR -> листът е нечетим и за човек
    # (всички такива са проверени и на око). Четливи, но трудни снимки ОСТАВАТ в теста -
    # иначе тестът показва по-добър резултат от реалния.
    "min_match_score": 2,     # точно съвпадение на ключ = 2 т., съвпадение с 1 сгрешена цифра = 1 т.
}

DIGIT_FIX = str.maketrans({"О": "0", "о": "0", "O": "0", "o": "0", "З": "3", "з": "3",
                           "l": "1", "I": "1", "|": "1", "!": "1", "б": "6", "S": "5", "B": "8"})


def load_labels(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    keys = {}  # цифров ключ -> номер на страница
    for r in rows:
        m = re.search(r"ЛИСТ № (\d+)", r["text"])
        reg = re.search(r"Рег\. № (\d+)", r["text"])
        for k in [m.group(1) if m else None, r["pii"]["egn"], r["pii"]["uin"], reg.group(1) if reg else None]:
            if k:
                keys.setdefault(k, set()).add(r["page"])
    return {r["page"]: r for r in rows}, keys


def norm_text(s):
    return re.sub(r"\s+", " ", s).strip()


def tess(img_path, args, psm=3, lang="bul"):
    out = subprocess.run(["tesseract", img_path, "-", "-l", lang, "--psm", str(psm),
                          "--tessdata-dir", args.tessdata], capture_output=True, text=True)
    return out.stdout if lang != "osd" else out.stdout + out.stderr


def osd_rotation(img_path, args):
    out = subprocess.run(["tesseract", img_path, "-", "--psm", "0", "--tessdata-dir", args.tessdata],
                         capture_output=True, text=True)
    m = re.search(r"Rotate: (\d+)", out.stdout + out.stderr)
    return int(m.group(1)) if m else 0


def match_page(text, keys):
    """
    Връща (страница, точки). Точно съвпадение на ключ = 2 т., с една сгрешена/липсваща/излишна
    цифра = 1 т. Приемаме страница при >= min_match_score точки -> едно случайно почти-съвпадение
    не стига, за да се сбърка страницата.
    """
    t = text.translate(DIGIT_FIX)
    runs = set(re.findall(r"\d{5,}", t)) | set(re.findall(r"\d{5,}", t.replace(" ", "")))
    score = {}
    for k, pages in keys.items():
        best = 0
        for run in runs:
            if k in run:
                best = 2; break
            L = len(k)
            for n in (L - 1, L, L + 1):
                if n <= len(run) and any(Levenshtein.distance(run[i:i + n], k) <= 1 for i in range(len(run) - n + 1)):
                    best = max(best, 1)
        if best:
            for p in pages:
                score[p] = score.get(p, 0) + best
    if not score:
        return None, 0
    page = max(score, key=score.get)
    return page, score[page]


def text_stats(img):
    """
    Метрики, мерени директно от буквите (не зависят от фона, купчината листове и сенките):
      paper       - яркост на хартията около текста
      ink_depth   - колко по-тъмно е мастилото от хартията (контраст на текста)
      paper_warmth- R-B на хартията около текста (жълт оттенък)
    """
    a = np.asarray(img.convert("RGB")); h, w = a.shape[:2]
    s = 1600 / max(h, w)
    a = cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bgk = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32)   # локален фон (хартията)
    ink = ((bgk - g) > np.maximum(18, 0.12 * bgk)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hts = st[1:, 3]; wds = st[1:, 2]; ar = st[1:, 4]
    ok = (hts >= 3) & (hts <= 80) & (wds <= 3 * hts) & (wds >= 2) & (ar >= 5)   # приличат на букви
    near = cv2.dilate(ink, np.ones((7, 7), np.uint8)) > 0
    ring = near & (ink == 0)                                            # хартия непосредствено до буквите
    if ok.sum() < 50 or ring.sum() < 500:
        return {"paper": 0, "ink_depth": 0, "paper_warmth": 0.0, "n_chars": int(ok.sum())}
    return {
        "paper": int(np.median(g[ring])),
        "ink_depth": int(np.percentile((bgk - g)[ink > 0], 75)),
        "paper_warmth": round(float(a[..., 0][ring].mean() - a[..., 2][ring].mean()), 1),
        "n_chars": int(ok.sum()),
    }


def quality(img):
    """Метрики върху листа (не върху фона)."""
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    # намиране на листа: най-голямата светла област
    blur = cv2.GaussianBlur(g, (9, 9), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(g)
    area, angle = 0.0, 0.0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c) / (h * w)
        cv2.drawContours(mask, [c], -1, 255, -1)
        rect = cv2.minAreaRect(c)
        angle = rect[2] % 90
        angle = angle - 90 if angle > 45 else angle
    page = g[mask > 0] if area > 0.05 else g.ravel()
    # рязкост: Лапласиан само върху пиксели с текст (ръбове), иначе празната хартия я "разрежда"
    lap = cv2.Laplacian(g, cv2.CV_64F)
    edges = (cv2.Canny(g, 60, 150) > 0) & (mask > 0 if area > 0.05 else True)
    sharp = float(lap[edges].var()) / 100.0 if edges.sum() > 500 else 0.0
    rgb = np.asarray(img).reshape(-1, 3)[(mask.ravel() > 0) if area > 0.05 else slice(None)]
    return {
        "sharpness": round(sharp, 1),
        "brightness": int(np.median(page)),
        "contrast": int(np.percentile(page, 95) - np.percentile(page, 5)),
        "glare": round(float((page >= 250).mean()), 4),
        "warmth": round(float(rgb[:, 0].mean() - rgb[:, 2].mean()), 1),  # >0 = жълт/топъл оттенък
        "page_area": round(area, 3),
        "skew_deg": round(float(angle), 1),
    }


def process(path, args, labels, keys):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    small = img.copy(); small.thumbnail((2000, 2000))
    q = quality(small)
    q.update(text_stats(small))
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "i.png")
        small.save(tmp)
        first = osd_rotation(tmp, args)
        order = [first] + [r for r in (0, 90, 180, 270) if r != first]
        need = QUALITY_RULES["min_match_score"]
        # 1) бързо намиране на ориентация + страница при ниска резолюция (~4 пъти по-бързо)
        low = small.copy(); low.thumbnail((1300, 1300))
        found = None
        for rot in order:
            (low.rotate(-rot, expand=True) if rot else low).save(tmp)
            page, votes = match_page(tess(tmp, args, psm=6), keys)
            if votes >= need:
                found, low_hit = rot, (page, votes); break
        # 2) пълен OCR (2000 px) само в правилната ориентация; ако не е намерена - пробваме пълния
        #    размер в 4-те посоки (бавно, но само за трудните снимки)
        best = None
        for rot in ([found] if found is not None else order):
            (small.rotate(-rot, expand=True) if rot else small).save(tmp)
            for psm in (3, 6):  # 3 = автоматичен layout; 6 = един блок (когато купчина листове обърква layout-а)
                text = tess(tmp, args, psm=psm)
                page, votes = match_page(text, keys)
                if best is None or votes > best[2]:
                    best = (rot, text, votes, page, psm)
                if votes >= 4:
                    break
            if best[2] >= need:
                break
    rot, text, votes, page, psm = best
    if found is not None and votes < QUALITY_RULES["min_match_score"]:
        page, votes = low_hit  # страницата е сигурно разпозната при ниската резолюция
    if votes < QUALITY_RULES["min_match_score"]:
        page = None
    res = {"src": path, "rotation": rot, "psm": psm, "page": page, "match_votes": votes, **q, "ocr_text": text}
    if page:
        gt = norm_text(labels[page]["text"])
        res["label_id"] = labels[page]["id"]
        res["category"] = labels[page]["category"]
        res["tesseract_cer"] = round(Levenshtein.distance(norm_text(text), gt) / len(gt), 4)
    return res


_LAB = None


def _safe_process(job):
    global _LAB
    p, args = job
    if _LAB is None:
        _LAB = load_labels(args.labels)
    try:
        return process(p, args, *_LAB)
    except Exception as e:
        return {"src": p, "error": str(e)}


def cmd_scan(args):
    labels, keys = load_labels(args.labels)
    os.makedirs(args.out, exist_ok=True)
    cache_p = os.path.join(args.out, "_cache.jsonl")
    done = set()
    if os.path.exists(cache_p):
        rows = [json.loads(l) for l in open(cache_p, encoding="utf-8")]
        if args.rescan_weak:  # махаме от кеша снимките без сигурно съвпадение -> ще се сканират пак
            keep = [r for r in rows if r.get("match_votes", 0) >= QUALITY_RULES["min_match_score"]]
            with open(cache_p, "w", encoding="utf-8") as fo:
                for r in keep:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"за повторно сканиране: {len(rows) - len(keep)}")
            rows = keep
        done = {r["src"] for r in rows}
    todo = [p for p in sorted(glob.glob(os.path.join(args.photos, "*", "*")))
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".heic", ".webp")) and p not in done]
    t0 = time.time(); n = 0
    from multiprocessing import Pool
    with open(cache_p, "a", encoding="utf-8") as fo, Pool(args.workers) as pool:
        it = pool.imap_unordered(_safe_process, [(p, args) for p in todo])
        for r in it:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); n += 1
            if time.time() - t0 > args.budget:
                pool.terminate()  # незавършените просто ще се обработят при следващото пускане
                break
    left = len(todo) - n
    print(f"обработени сега: {n}, общо готови: {len(done) + n}, остават: {left}")
    return left


def reject_reasons(r):
    if "error" in r:
        return ["file_error"]
    if not r.get("page"):
        return ["unreadable_page_not_identified"]
    return []


def cmd_build(args):
    rows = [json.loads(l) for l in open(os.path.join(args.out, "_cache.jsonl"), encoding="utf-8")]
    # ръчно потвърдени страници (снимки, които са четливи за човек, но OCR не ги разпознава)
    if os.path.exists(args.manual):
        labels, _ = load_labels(args.labels)
        manual = json.load(open(args.manual, encoding="utf-8"))
        for r in rows:
            if r["src"] in manual and not r.get("page"):
                pg = manual[r["src"]]["page"]
                r.update(page=pg, manual=manual[r["src"]]["note"], label_id=labels[pg]["id"],
                         category=labels[pg]["category"])
                if r.get("ocr_text") is not None:
                    gt = norm_text(labels[pg]["text"])
                    r["tesseract_cer"] = round(Levenshtein.distance(norm_text(r["ocr_text"]), gt) / len(gt), 4)
    # Изправените копия се записват постепенно (може на няколко пускания: --budget), а остарелите се махат.
    t0 = time.time()
    plan, seen = [], {}
    for r in sorted(rows, key=lambda r: (r["src"])):
        folder = os.path.basename(os.path.dirname(r["src"]))
        why = reject_reasons(r)
        base = f"{folder}_p{r['page']:02d}" if r.get("page") else f"{folder}_{os.path.splitext(os.path.basename(r['src']))[0]}"
        key = (folder, base, bool(why))
        seen[key] = seen.get(key, 0) + 1
        name = base + ("" if seen[key] == 1 else f"_{chr(96 + seen[key])}") + ".jpg"  # дубликат -> _b, _c
        dst_dir = os.path.join(args.out, "_rejected" if why else folder)
        plan.append((r, folder, why, dst_dir, name))
    pending = 0
    for r, folder, why, dst_dir, name in plan:
        dst = os.path.join(dst_dir, name)
        stamp = f"{r['src']}|{r.get('rotation')}"
        if os.path.exists(dst) and os.path.exists(dst + ".src") and open(dst + ".src", encoding="utf-8").read() == stamp:
            continue
        if time.time() - t0 > args.budget:
            pending += 1; continue
        os.makedirs(dst_dir, exist_ok=True)
        img = ImageOps.exif_transpose(Image.open(r["src"])).convert("RGB")
        if r.get("rotation"):
            img = img.rotate(-r["rotation"], expand=True)  # записваме изправено
        img.save(dst, quality=95)
        open(dst + ".src", "w", encoding="utf-8").write(stamp)
    if pending:
        print(f"записани са част от снимките, остават {pending} - пусни build отново")
        sys.exit(3)
    wanted = {os.path.join(d, n) for _, _, _, d, n in plan}
    for sub in os.listdir(args.out):
        sp = os.path.join(args.out, sub)
        if os.path.isdir(sp):
            for f in os.listdir(sp):
                fp = os.path.join(sp, f)
                if fp not in wanted and fp[:-4] not in wanted:
                    os.remove(fp)
    manifest = []
    for r, folder, why, dst_dir, name in plan:
        r2 = dict(r, file=os.path.relpath(os.path.join(dst_dir, name), args.out), condition=folder,
                  accepted=not why, reject_reasons=why)
        manifest.append(r2)
    with open(os.path.join(args.out, "manifest.jsonl"), "w", encoding="utf-8") as fo:
        for r in manifest:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    report(manifest, args.out)


def report(m, out):
    lines = ["# Отчет за тестовите снимки", ""]
    acc = [r for r in m if r["accepted"]]
    lines.append(f"Общо снимки: {len(m)} | приети: {len(acc)} | отхвърлени: {len(m) - len(acc)}")
    lines.append("")
    lines.append("| Условие | Приети | Отхвърлени | Покрити страници | Tesseract CER (медиана) | Рязкост (медиана) | Яркост | Топлота |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cond in sorted({r["condition"] for r in m}):
        rs = [r for r in m if r["condition"] == cond]
        a = [r for r in rs if r["accepted"]]
        cer = [r["tesseract_cer"] for r in a if "tesseract_cer" in r]
        med = lambda k: np.median([r[k] for r in rs if k in r]) if any(k in r for r in rs) else float("nan")
        cer_txt = f"{np.median(cer) * 100:.1f}% (n={len(cer)})" if cer else "-"
        lines.append(f"| {cond} | {len(a)} | {len(rs) - len(a)} | {len({r['page'] for r in a})}/50 | "
                     f"{cer_txt} | {med('sharpness'):.0f} | {med('brightness'):.0f} | {med('warmth'):+.0f} |")
    rej = [r for r in m if not r["accepted"]]
    if rej:
        lines += ["", "## Отхвърлени (проверени и на око)", "", "| Файл | Оригинал | Причина |", "|---|---|---|"]
        for r in rej:
            lines.append(f"| {r['file']} | {r['src']} | {', '.join(r['reject_reasons'])} |")
    lines += ["", "## Критерии", "", "```", json.dumps(QUALITY_RULES, indent=2), "```"]
    open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:12 + len({r['condition'] for r in m})]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "build"])
    ap.add_argument("--photos", default="data/real_photos/originals")
    ap.add_argument("--labels", default="data/print_set/print_set_v2_labels.jsonl")
    ap.add_argument("--out", default="data/real_photos/test_set")
    ap.add_argument("--tessdata", default=os.environ.get("TESSDATA_PREFIX", "tessdata"))
    ap.add_argument("--budget", type=float, default=1e9, help="секунди за една порция (scan)")
    ap.add_argument("--manual", default="data/real_photos/manual_pages.json")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--rescan-weak", action="store_true", help="сканирай пак снимките без сигурно съвпадение")
    a = ap.parse_args()
    if a.cmd == "scan":
        sys.exit(0 if cmd_scan(a) == 0 else 3)
    cmd_build(a)


if __name__ == "__main__":
    main()
