# -*- coding: utf-8 -*-
"""
Второ/трето мнение по ЕГН: base + Tesseract + дообучен модел.

Base pipeline-ът е безопасен: всичките му грешки по ЕГН са в review. Тук проверяваме
дали съгласието с друг OCR може да вдигне автоматичното покритие, без да приеме грешка.

  python fuse_egn.py --tesseract data/real_photos/test_set/ocr_text.jsonl
  python fuse_egn.py --second results/rapidocr/pipeline_ft_nocls.csv \
                     --tesseract data/real_photos/test_set/ocr_text.jsonl
"""
import argparse, csv, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fields


def load_csv(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        if r.get("error"):
            continue
        out[os.path.basename(r["file"])] = r.get("text", "")
    return out


def load_tess(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        out[os.path.basename(r["file"])] = r.get("ocr_text", "")
    return out


def load_truth(manifest, labels):
    labs = {}
    for l in open(labels, encoding="utf-8"):
        r = json.loads(l); labs[r["page"]] = r
    man = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    out = {}
    for r in man:
        if not r.get("accepted"):
            continue
        lab = labs[r["page"]]
        sm = re.search(r"ЛИСТ № (\d+)", lab["text"])
        out[os.path.basename(r["file"])] = dict(condition=r["condition"], page=r["page"],
                                               egn=lab["pii"]["egn"], sheet=sm.group(1) if sm else None)
    return out


def cand_set(f):
    s = set(f.get("alternatives") or [])
    if f.get("value"):
        s.add(f["value"])
    return s


def decide(b, secs, policy):
    """-> (value или None, reason). None = review."""
    if not b["review"] and b.get("value"):
        return b["value"], "base_auto"
    if policy == "base" or not secs:
        return None, "review"
    if policy == "agree_top":
        if b.get("value") and all(s.get("value") == b["value"] and not s["review"] for s in secs):
            return b["value"], "agree_top"
        return None, "review"
    if policy == "agree_any":
        common = cand_set(b)
        for s in secs:
            common &= cand_set(s)
        if len(common) == 1:
            return next(iter(common)), "agree_any"
        if b.get("value") and all(s.get("value") == b["value"] for s in secs):
            return b["value"], "agree_top"
        return None, "review"
    return None, "review"


def evaluate(name, policy, truth, base, sources, texts):
    auto = auto_err = rev = rev_err = new = 0
    full_auto = full_ok = 0
    by_cond = {}
    for fn, gt in truth.items():
        if fn not in base:
            continue
        b = fields.extract_egn(base[fn]).as_dict()
        secs = [fields.extract_egn(texts[s].get(fn, "")).as_dict() for s in sources]
        val, why = decide(b, secs, policy)
        sh = fields.extract_sheet(base[fn])
        c = by_cond.setdefault(gt["condition"], dict(n=0, auto=0, auto_err=0, full_auto=0, full_ok=0))
        c["n"] += 1
        if val is None:
            rev += 1
            if b.get("value") != gt["egn"]:
                rev_err += 1
        else:
            auto += 1; c["auto"] += 1
            if val != gt["egn"]:
                auto_err += 1; c["auto_err"] += 1
            if b["review"]:
                new += 1
        if val is not None and not sh.review:
            full_auto += 1; c["full_auto"] += 1
            if val == gt["egn"] and sh.value == gt["sheet"]:
                full_ok += 1; c["full_ok"] += 1
    return dict(name=name, policy=policy, auto=auto, auto_err=auto_err, review=rev,
                review_err=rev_err, newly_auto=new, full_auto=full_auto, full_ok=full_ok,
                by_cond=by_cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/rapidocr/pipeline_base_nocls.csv")
    ap.add_argument("--second", default="results/rapidocr/pipeline_ft_nocls.csv")
    ap.add_argument("--tesseract", default="data/real_photos/test_set/ocr_text.jsonl")
    ap.add_argument("--manifest", default="data/real_photos/test_set/manifest.jsonl")
    ap.add_argument("--labels", default="data/print_set/print_set_v2_labels.jsonl")
    ap.add_argument("--out", default="results/fusion")
    a = ap.parse_args()
    base = load_csv(a.base)
    texts = {}
    if os.path.exists(a.tesseract):
        texts["tess"] = load_tess(a.tesseract)
    if os.path.exists(a.second):
        texts["ft"] = load_csv(a.second)
    truth = load_truth(a.manifest, a.labels)
    print(f"base={len(base)} sources={ {k: len(v) for k, v in texts.items()} } truth={len(truth)}")
    combos = [(name,) for name in texts]
    if len(texts) > 1:
        combos.append(tuple(texts))
    rows = [evaluate("base", "base", truth, base, (), texts)]
    for combo in combos:
        for pol in ("agree_top", "agree_any"):
            rows.append(evaluate("+".join(combo), pol, truth, base, combo, texts))
    for r in rows:
        n = r["auto"] + r["review"]
        print(f"{r['name']:14s} {r['policy']:9s} auto={r['auto']}/{n} ({r['auto']/max(n,1)*100:.1f}%)  "
              f"auto_err={r['auto_err']}  review_err={r['review_err']}  new={r['newly_auto']}  "
              f"full_auto={r['full_auto']} full_ok={r['full_ok']} ({r['full_ok']/max(r['full_auto'],1)*100:.1f}%)")
        for cond, c in sorted(r["by_cond"].items()):
            print(f"    {cond:12s} auto={c['auto']}/{c['n']} err={c['auto_err']}  "
                  f"full={c['full_auto']}/{c['n']} ok={c['full_ok']}")
    os.makedirs(a.out, exist_ok=True)
    L = ["# ЕГН: base + второ/трето мнение", "",
         "| Източници | Политика | ЕГН auto | Грешки в auto | Нови auto | Пълен auto (ЕГН+№) | Пълен верен |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        n = r["auto"] + r["review"]
        L.append(f"| {r['name']} | {r['policy']} | {r['auto']}/{n} ({r['auto']/max(n,1)*100:.1f}%) | "
                 f"**{r['auto_err']}** | {r['newly_auto']} | {r['full_auto']}/{n} | "
                 f"**{r['full_ok']}/{max(r['full_auto'],1)} ({r['full_ok']/max(r['full_auto'],1)*100:.1f}%)** |")
    L += ["", "`agree_top`: приема се само ако base е сигурен, или всички източници дадат същата ЕГН и не са в review.",
          "`agree_any`: приема се и единствен общ кандидат от алтернативите на всички източници.",
          "Пълният auto е само когато и № листът не е в review."]
    open(os.path.join(a.out, "FUSION.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("Записано:", os.path.join(a.out, "FUSION.md"))


if __name__ == "__main__":
    main()
