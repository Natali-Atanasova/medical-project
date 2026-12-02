# -*- coding: utf-8 -*-
"""OCR мост за приложението: снимка -> текст + полета + специалност.

Четецът е един глобален екземпляр (зарежда се при първия upload), защото зареждането
на модела е скъпо; достъпът е сериализиран с lock (RapidOCR не е гарантирано thread-safe).
"""
from __future__ import annotations

import os
import re
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_lock = threading.Lock()
_ocr = None
_bundle = None
_bundle_loaded = False


def _engine():
    global _ocr
    if _ocr is None:
        from ocr_pipeline import DocumentOCR
        # line-cls е изключен: измерено, че обърща реда с ЕГН на част от снимките.
        _ocr = DocumentOCR(use_cls=False)
    return _ocr


def _specialty_model():
    global _bundle, _bundle_loaded
    if not _bundle_loaded:
        _bundle_loaded = True
        try:
            from analyze import load_specialty_model
            _bundle = load_specialty_model(os.path.join(ROOT, "results", "classification_v3",
                                                        "specialty_word_lr_noise.joblib"))
        except Exception:
            _bundle = None
    return _bundle


def process(path: str) -> dict:
    """Пълен OCR + полета + специалност. Връща и суровото ЕГН (само за токена; не се пази)."""
    with _lock:
        r = _engine().read(path)
    text = r.get("text", "") or ""
    f = r.get("fields") or {}
    e = f.get("egn") or {}

    from analyze import predict_specialty
    verdict, m_ans, m_conf, icd_ans, spec_review, src = predict_specialty(text, _specialty_model(), 0.5)

    name = None
    m = re.search(r"Пациент\s*:\s*([^,\n]+)", text)
    if m:
        name = m.group(1).strip()
    return dict(
        text=text,
        egn=e.get("value"),
        egn_review=bool(e.get("review")),
        name=name,
        fields=f,
        specialty=verdict,
        specialty_source=src,
        specialty_confidence=m_conf,
        review=bool(e.get("review") or f.get("needs_review") or spec_review),
        rotation=r.get("rotation"),
        skew=r.get("skew"),
    )
