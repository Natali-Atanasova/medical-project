#!/usr/bin/env python3
"""
Един документ -> текст + ключови полета + специалност + флаг за проверка.

  python analyze.py снимка.jpg
  python analyze.py data/real_photos/test_set/dnevna/dnevna_p43.jpg --assume-upright
  python analyze.py снимка.jpg --json

Специалността се дава от ML модела (ако е наличен joblib/scikit-learn) и независимо
от правилото по главата на МКБ кода. При разминаване -> "ПРОВЕРКА ОТ ЧОВЕК".
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import classify  # self-contained: rapidfuzz only; sklearn се внася при нужда
import fields as fieldlib
from ocr_pipeline import DocumentOCR


def load_specialty_model(path):
    if not path or not os.path.exists(path):
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        # без joblib/scikit-learn остава правилото по МКБ; това не е грешка за OCR частта
        return None


def predict_specialty(text, bundle, min_conf):
    """-> (verdict, model_ans, model_conf, icd_ans, review, source)."""
    icd_ans, n_icd = classify.icd_vote(text)
    model_ans, model_conf = None, None
    if bundle is not None:
        m = bundle["model"]
        t = classify.mask_leaks(text) if bundle.get("mask") else text
        try:
            if hasattr(m, "predict_proba"):
                pr = m.predict_proba([t])[0]
                order = pr.argsort()[::-1]
                model_conf = float(pr[order[0]])
                if model_conf >= min_conf:
                    model_ans = m.classes_[order[0]]
            else:
                model_ans = m.predict([t])[0]
        except Exception:
            pass
    if model_ans and icd_ans and model_ans != icd_ans:
        return (f"ПРОВЕРКА ОТ ЧОВЕК (текст: {model_ans}, МКБ: {icd_ans})",
                model_ans, model_conf, icd_ans, True, "conflict")
    if model_ans:
        return model_ans, model_ans, model_conf, icd_ans, False, "ml"
    if icd_ans:
        return icd_ans, None, model_conf, icd_ans, True, "icd"
    return "друго / неясно", None, model_conf, None, True, "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model-path", default=os.path.join("results", "classification_v3", "specialty_word_lr_noise.joblib"))
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--assume-upright", action="store_true", help="снимките са от test_set/ (вече изправени)")
    ap.add_argument("--gpu", choices=["dml", "cuda"])
    ap.add_argument("--second-model", default=os.path.join("models", "rec_bg.onnx"),
                    help="второ мнение по ЕГН (дообучен четец); '' за изключване")
    ap.add_argument("--rec-dict", default=os.path.join("tools", "PaddleOCR", "ppocr", "utils", "dict", "ppocrv5_cyrillic_dict.txt"))
    a = ap.parse_args()
    bundle = load_specialty_model(a.model_path)
    ocr = DocumentOCR(gpu=a.gpu, use_cls=False, assume_upright=a.assume_upright)
    second = None
    if a.second_model and os.path.exists(a.second_model) and os.path.exists(a.rec_dict):
        second = DocumentOCR(gpu=a.gpu, rec_model=a.second_model, rec_dict=a.rec_dict,
                             use_cls=False, assume_upright=a.assume_upright)
    out_all = []
    for p in a.images:
        r = ocr.read(p)
        f = r.get("fields") or {}
        spec, m_ans, m_conf, i_ans, spec_review, src = predict_specialty(r["text"], bundle, a.min_conf)
        e = f.get("egn") or {}
        egn_source = "base"
        if e.get("review") and second is not None:
            try:
                f2 = second.read(p).get("fields") or {}
                fused = fieldlib.fuse_egn(e, f2.get("egn") or {})
                if fused.get("value") and not fused.get("review"):
                    e = fused
                    f["egn"] = fused
                    f["needs_review"] = bool((f.get("sheet_no") or {}).get("review"))
                    egn_source = "fusion"
            except Exception:
                pass
        s = f.get("sheet_no") or {}
        review = bool(spec_review or e.get("review") or s.get("review"))
        rec = dict(file=os.path.basename(p), specialty=spec, specialty_source=src,
                   specialty_confidence=m_conf, specialty_icd=i_ans,
                   egn=e.get("value"), egn_review=e.get("review"), egn_source=egn_source,
                   sheet_no=s.get("value"), sheet_review=s.get("review"),
                   dates=f.get("dates", []), icd=f.get("icd", []),
                   review=review, rotation=r["rotation"], skew=r["skew"], text=r["text"])
        out_all.append(rec)
        if a.json:
            print(json.dumps(rec, ensure_ascii=False, indent=2))
        else:
            conf = f" ({m_conf*100:.0f}%)" if m_conf is not None else ""
            print(f"===== {rec['file']}")
            print(f"Специалност: {spec}{conf}" + ("   [ПРОВЕРКА]" if review else ""))
            print(f"ЕГН: {rec['egn']}" + ("  [ПРОВЕРКА]" if rec["egn_review"] else "") +
                  ("  (второ мнение)" if egn_source == "fusion" else "") +
                  f" | № лист: {rec['sheet_no']}" + ("  [ПРОВЕРКА]" if rec["sheet_review"] else "") +
                  f" | МКБ: {', '.join(rec['icd']) or '-'}")
            print(f"Дати: {', '.join(rec['dates'][:5]) or '-'}")
            if a.text:
                print(r["text"])
    if a.json and len(out_all) > 1:
        print(json.dumps(out_all, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
