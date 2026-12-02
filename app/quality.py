# -*- coding: utf-8 -*-
"""Сървърно измерване на качеството на качена снимка (за review и за UI)."""
from __future__ import annotations

import os


def measure(path: str) -> dict:
    """Връща blur (дисперсия на Лапласиан), яркост, контраст, площ на листа, отблясък."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return {}
    try:
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if g is None:
            return {}
        h, w = g.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
        brightness = float(g.mean())
        contrast = float(g.std())
        glare = float((g >= 250).mean())
        # локален контраст: медиана на std по 32x32 блокове; глобалният std е подвеждащ при голям фон
        try:
            bs = 32
            vals = [float(g[y:y + bs, x:x + bs].std())
                    for y in range(0, g.shape[0] - bs + 1, bs)
                    for x in range(0, g.shape[1] - bs + 1, bs)]
            local_contrast = float(np.median(vals)) if vals else 0.0
        except Exception:
            local_contrast = 0.0
        # площ на най-голямата светла област (листът)
        try:
            _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            area = max((cv2.contourArea(c) for c in contours), default=0.0) / (g.shape[0] * g.shape[1])
        except Exception:
            area = 0.0
        return dict(blur=round(lap, 1), brightness=round(brightness, 1),
                    contrast=round(contrast, 1), local_contrast=round(local_contrast, 1),
                    page_area=round(float(area), 3), glare=round(glare, 4))
    except Exception:
        return {}


def verdict(q: dict) -> tuple[bool, list[str]]:
    """(добре ли е, причини). Прагове, съобразени с live capture."""
    if not q:
        return True, []
    reasons = []
    if q.get("blur", 999) < 35:
        reasons.append("размазано")
    if q.get("brightness", 128) < 55:
        reasons.append("тъмно")
    elif q.get("brightness", 128) > 242:
        reasons.append("твърде светло")
    if q.get("contrast", 50) < 24 or q.get("local_contrast", 99) < 6:
        reasons.append("слаб контраст")
    if q.get("glare", 0) > 0.25:
        reasons.append("отблясък")
    return not reasons, reasons
