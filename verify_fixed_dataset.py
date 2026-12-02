#!/usr/bin/env python3
"""
Проверка на генериран набор: броя, снимки, верен текст, footer, pii.uin, редове извън кадъра.

  python verify_fixed_dataset.py --data data/synthetic --expected 3000
"""
import argparse, json, os, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--expected", type=int, default=None)
    a = ap.parse_args()
    lp = os.path.join(a.data, "labels.jsonl")
    rows = [json.loads(l) for l in open(lp, encoding="utf-8")]
    first = rows[0] if rows else {}
    kind = "v3" if "lines" in first else ("v2" if "noisy_image" in first else "?")
    print(f"{a.data}: kind={kind} rows={len(rows)} expected={a.expected}")
    ids = set(); dup = 0; miss_clean = miss_photo = 0
    footer = 0; uin = 0; bad_lines = 0; total_lines = 0
    for r in rows:
        if r["id"] in ids:
            dup += 1
        ids.add(r["id"])
        if not os.path.exists(os.path.join(a.data, r.get("clean_image", ""))):
            miss_clean += 1
        img = r.get("photo_image") or r.get("noisy_image")
        if not img or not os.path.exists(os.path.join(a.data, img)):
            miss_photo += 1
        if re.search(r"Лекар:|Лекуващ лекар|Началник отделение|Лекар/медицинска", r.get("text", "")):
            footer += 1
        if (r.get("pii") or {}).get("uin"):
            uin += 1
        for ln in r.get("lines", []):
            total_lines += 1
            q = ln.get("quad_photo") or []
            if not q:
                continue
            # проверка срещу размерите на снимката (без да отваряме всяка)
            if any(not (-5 <= p[0] <= 5000 and -5 <= p[1] <= 7000) for p in q):
                bad_lines += 1
    print(f"  unique ids={len(ids)} duplicates={dup}")
    print(f"  missing clean={miss_clean} missing photo/noisy={miss_photo}")
    print(f"  text with footer={footer}/{len(rows)}")
    if kind == "v3":
        print(f"  pii.uin={uin}/{len(rows)}  lines={total_lines}  implausible quads={bad_lines}")
    if a.expected and len(rows) != a.expected:
        print("  *** WRONG COUNT ***")


if __name__ == "__main__":
    main()
