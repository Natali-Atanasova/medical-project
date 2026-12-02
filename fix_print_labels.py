#!/usr/bin/env python3
"""
Поправя верния текст на print_set: долният ред „Лекар: …“ е на всяка отпечатана
страница, но липсва в старите labels. Записва НОВ файл, старият не се пипа.

  python fix_print_labels.py
"""
import json
import os

SRC = os.path.join("data", "print_set", "print_set_v2_labels.jsonl")
DST = os.path.join("data", "print_set", "print_set_v2_labels_fixed.jsonl")
FOOTER = "Лекар: ............................"


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    n = 0
    for r in rows:
        name = (r.get("pii") or {}).get("doctor_name")
        if not name:
            continue
        line = f"{FOOTER}  ({name})"
        if line in r["text"]:
            continue
        r["text"] = r["text"].rstrip() + "\n" + line
        n += 1
    with open(DST, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"записани {len(rows)} реда, добавeн footer на {n}; -> {DST}")


if __name__ == "__main__":
    main()
