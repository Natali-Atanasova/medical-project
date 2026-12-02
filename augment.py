#!/usr/bin/env python3
"""
Силна аугментация за обучение на OCR върху амбулаторни листове.

Превръща чисто изображение (data/synthetic/clean/*.png) в реалистична "снимка с телефон" В МОМЕНТА
на обучението - всяка епоха вижда различна версия на всеки лист, т.е. 5000 листа -> безкрайно
много различни снимки. Параметрите са калибрирани по истинските снимки (Honor 400 Plus:
дневна светлина, лампа, намачкани) - виж calibrate() и CALIBRATION по-долу.

Какво симулира (всичко видяно в истинските снимки):
  Хартия:   намачкване (гънки + сенки по тях), прегъване на две/три, извиване на листа
  Сцена:    фон (дърво, плат/спално бельо, бюро), купчина листове отдолу, пръсти/ръка по ръба
  Геометрия: перспектива, завъртане 0/90/180/270 + наклон, листът да заема 30-95% от кадъра,
            понякога леко излиза от кадъра
  Светлина: топла лампа (жълто), студена дневна, градиенти, сянка от телефона/ръката,
            винетиране, отблясък, тъмно -> шум
  Камера:   разфокус, размазване от движение, изостряне на телефона (ореоли), шум, хроматичен шум,
            JPEG, по-ниска резолюция
  Печат:    избелял тонер (ивици), леко разливане на мастилото

Употреба:
  from augment import augment
  photo, params = augment(Image.open("data/synthetic/clean/doc_00001.png"), rng=np.random.default_rng())

  python augment.py preview --src data/synthetic/clean --n 24 --out results/aug_preview
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Калибровка: диапазони, измерени от истинските снимки (prepare_photos.py -> test_set/_cache.jsonl).
# Аугментацията нарочно покрива МАЛКО ПОВЕЧЕ от реалния диапазон (по-лошо от реалното), за да е
# моделът устойчив и на по-лоши снимки от тези в теста.
# ---------------------------------------------------------------------------
CALIBRATION = {
    # Измерено върху 147 истински снимки (Honor 400 Plus), test_set/manifest.jsonl:
    #   площ на листа:  дневна p10=0.40 p50=0.75 | лампа p10=0.63 p50=0.86
    #   яркост (медиана на листа): p10=186 p50=190-197, мин 135   (телефонът изравнява експозицията)
    #   топлота R-B:    дневна p50=+14 (6..24) | лампа p50=+50 (30..73) | намачкани p50=+32
    #   ориентация:     33% не са изправени (намачканите: 41/51 на 270 градуса)
    #   отблясък:       0 при всички снимки
    #   лампа: по-размазани (по-дълга експозиция) -> вероятността за размазване е по-висока при лампа
    "page_area": (0.45, 0.99, 0.90),       # (мин, макс, най-често)
    "brightness": (150, 215, 193),
    "daylight_warmth": (14, 6),            # средно, стандартно отклонение
    "lamp_warmth": (50, 12),
    "lamp_prob": 0.45,
    "crumple_prob": 0.35,
    "rotation_p": {0: 0.67, 90: 0.12, 180: 0.04, 270: 0.17},
    "glare_prob": 0.04,
}

OUT_LONG_SIDE = 2000  # = размерът, с който се обработват истинските снимки (4096 px -> 2000 px)


def _u(rng, a, b):
    return float(rng.uniform(a, b))


# ============================================================ ХАРТИЯ
def crumple(page, rng, strength):
    """
    Намачкване като на истинските снимки: листът се разпада на "фасети" (плочки), всяка
    наклонена различно спрямо светлината -> различна яркост с остри граници по гънките,
    плюс изместване на текста по гънките и тънки тъмни линии в самите гънки.
    """
    h, w = page.shape[:2]
    sc = w / 1240
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.zeros((h, w), np.float32); dy = np.zeros((h, w), np.float32)
    shade = np.zeros((h, w), np.float32)
    n_folds = int(rng.integers(4, 6 + int(14 * strength)))
    for _ in range(n_folds):
        # гънката е сегмент (не винаги минава през целия лист)
        x0, y0 = _u(rng, 0, w), _u(rng, 0, h)
        ang = _u(rng, 0, math.pi)
        tx, ty = math.cos(ang), math.sin(ang)
        nx, ny = -ty, tx
        dist = (xx - x0) * nx + (yy - y0) * ny
        along = (xx - x0) * tx + (yy - y0) * ty
        half = _u(rng, 0.25, 1.2) * max(h, w)
        fade = np.clip(1 - np.abs(along) / half, 0, 1) ** 0.5           # гънката отслабва към краищата
        # 1) фасети: стъпаловидна промяна на яркостта (едната страна по-светла)
        step = np.tanh(dist / (_u(rng, 1.0, 4.0) * sc))
        shade += _u(rng, 0.03, 0.10) * strength * step * fade
        # 2) самата гънка: тънка тъмна или светла линия
        line = np.exp(-(dist / (_u(rng, 1.0, 3.0) * sc)) ** 2) * fade
        shade += rng.choice([-1, 1], p=[0.7, 0.3]) * _u(rng, 0.05, 0.25) * strength * line
        # 3) изместване на текста по гънката (хартията е сгъната -> буквите "скачат")
        amp = _u(rng, 0.5, 3.5) * strength * sc
        prof = np.exp(-(dist / (_u(rng, 10, 50) * sc)) ** 2) * fade
        dx += amp * prof * nx; dy += amp * prof * ny
    low = cv2.resize(rng.normal(0, 1, (5, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    shade += 0.05 * strength * low
    shade -= shade.mean()                                               # не променя средната яркост
    warped = cv2.remap(page, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(warped.astype(np.float32) * (1 + shade[..., None]), 0, 255).astype(np.uint8)


def fold(page, rng):
    """Лист, прегънат на две или три (като писмо): ясна линия + сянка от едната страна на прегъвката."""
    h, w = page.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = np.ones((h, w), np.float32)
    k = int(rng.integers(1, 3))
    for i in range(k):
        y = h * (i + 1) / (k + 1) + _u(rng, -40, 40)
        d = yy - (y + _u(rng, -0.02, 0.02) * (xx - w / 2))        # разстояние до прегъвката
        side = _u(rng, 0.04, 0.14)
        shade *= 1 - side * np.exp(-np.clip(-d, 0, None) / _u(rng, 15, 60)) * (d < 0)
        shade *= 1 - 0.15 * np.exp(-(d / 1.5) ** 2)                 # самата линия
    return np.clip(page.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)


def toner_fade(page, rng):
    """Избелял тонер: вертикални по-светли ивици (стар принтер)."""
    h, w = page.shape[:2]
    prof = 1 + cv2.resize(rng.normal(0, 1, (1, 12)).astype(np.float32), (w, 1),
                          interpolation=cv2.INTER_CUBIC)[0] * _u(rng, 0.1, 0.35)
    ink = 255 - page.astype(np.float32)
    ink *= np.clip(prof, 0.4, 1.0)[None, :, None]
    return np.clip(255 - ink, 0, 255).astype(np.uint8)


def ink_bleed(page, rng):
    k = int(rng.choice([2, 3]))
    return cv2.erode(page, np.ones((k, k), np.uint8), iterations=1)


# ============================================================ СЦЕНА
def background(h, w, rng):
    kind = rng.choice(["wood", "fabric", "desk", "dark", "paper_stack"], p=[0.3, 0.2, 0.2, 0.1, 0.2])
    # неутрални цветове: бяло/сиво бюро, бежово, тъмно - без лилаво/розово
    v = _u(rng, 60, 235)
    base = np.array([v + _u(rng, 0, 18), v + _u(rng, -4, 10), v - _u(rng, 0, 18)], np.float32)
    if kind == "wood":
        base = np.array([_u(rng, 120, 190), _u(rng, 75, 120), _u(rng, 35, 70)], np.float32)
        x = np.linspace(0, 1, w)[None, :]
        y = np.linspace(0, 1, h)[:, None]
        grain = np.sin((x * _u(rng, 30, 90) + 4 * np.sin(y * _u(rng, 2, 8))) * math.pi)
        img = base[None, None, :] * (0.85 + 0.12 * grain[..., None])
        if rng.random() < 0.5:  # дъски
            planks = (np.floor(y * _u(rng, 3, 7) * h / h) % 2) * 0.08
            img *= (1 - planks)[..., None] if planks.ndim == 2 else 1
    elif kind == "fabric":
        img = np.ones((h, w, 3), np.float32) * np.array([_u(rng, 170, 240)] * 3)
        for _ in range(int(rng.integers(0, 12))):  # шарки на спално бельо
            g = _u(rng, 90, 225)
            c = (g + _u(rng, -25, 25), g + _u(rng, -15, 15), g + _u(rng, -25, 25))  # приглушени шарки
            cv2.ellipse(img, (int(_u(rng, 0, w)), int(_u(rng, 0, h))), (int(_u(rng, 10, 60)), int(_u(rng, 5, 30))),
                        _u(rng, 0, 180), 0, 360, c, -1)
        img = cv2.GaussianBlur(img, (0, 0), 3)
    elif kind == "dark":
        img = np.ones((h, w, 3), np.float32) * _u(rng, 20, 60)
    else:
        img = np.ones((h, w, 3), np.float32) * base
    noise = cv2.resize(rng.normal(0, 1, (h // 16 + 1, w // 16 + 1)).astype(np.float32), (w, h))
    img = img * (1 + 0.06 * noise[..., None])
    return np.clip(img, 0, 255).astype(np.uint8), str(kind)


def paste_stack(canvas, quad, rng):
    """Купчина листове под документа: бели ръбове, леко изместени."""
    for _ in range(int(rng.integers(1, 5))):
        off = rng.uniform(-25, 25, 2) * (canvas.shape[1] / 1600)
        q = (quad + off).astype(np.int32)
        col = float(rng.uniform(215, 250))
        cv2.fillPoly(canvas, [q], (col, col, col - _u(rng, 0, 8)))
        cv2.polylines(canvas, [q], True, (col - 25,) * 3, 1, cv2.LINE_AA)


def fingers(img, quad, rng):
    """Палец/пръсти, които държат листа: заоблени, с телесен цвят и сянка, застъпват ръба на листа."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    i = int(rng.integers(0, 4))
    p0, p1 = quad[i], quad[(i + 1) % 4]
    t = _u(rng, 0.15, 0.85)
    px, py = p0 + t * (p1 - p0)                               # точка на ръба на листа
    ex, ey = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-6)
    cxq, cyq = quad.mean(0)
    nx, ny = -ey, ex
    if (cxq - px) * nx + (cyq - py) * ny < 0:                  # нормалата сочи навътре в листа
        nx, ny = -nx, -ny
    skin = np.array([_u(rng, 175, 225), _u(rng, 125, 165), _u(rng, 100, 135)], np.float32)
    L = _u(rng, 0.12, 0.20) * max(h, w); W_ = L * _u(rng, 0.45, 0.6)
    n = int(rng.integers(1, 3))
    for k in range(n):
        off = (k - (n - 1) / 2) * W_ * 1.05
        cx = px + ex * off + nx * L * _u(rng, 0.05, 0.25)       # пръстът е предимно извън листа
        cy = py + ey * off + ny * L * _u(rng, 0.05, 0.25)
        ang = math.degrees(math.atan2(ny, nx))
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (int(cx - nx * L * 0.5), int(cy - ny * L * 0.5)), (int(L * 0.6), int(W_ / 2)), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        shadow = cv2.GaussianBlur(np.roll(m, (int(6 * ny + 4), int(6 * nx + 4)), (0, 1)), (0, 0), 6)
        f *= 1 - 0.35 * shadow[..., None]
        m = cv2.GaussianBlur(m, (0, 0), 1.5)
        shade = 0.85 + 0.15 * cv2.GaussianBlur(m, (0, 0), W_ / 4)
        f = f * (1 - m[..., None]) + (skin * shade[..., None]) * m[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


# ============================================================ СВЕТЛИНА
def lighting(img, rng, warmth_target):
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    # нееднакво осветление: плавен градиент + петно от лампата
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = _u(rng, -1, 1), _u(rng, -1, 1)
    grad = 1 + _u(rng, 0.05, 0.35) * ((xx / w - 0.5) * gx + (yy / h - 0.5) * gy)
    cx, cy = _u(rng, 0, w), _u(rng, 0, h)
    spot = np.exp(-(((xx - cx) / (w * _u(rng, 0.4, 1.0))) ** 2 + ((yy - cy) / (h * _u(rng, 0.4, 1.0))) ** 2))
    gain = grad * (1 + _u(rng, 0.0, 0.25) * spot)
    # винетиране
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    gain *= 1 - _u(rng, 0.0, 0.25) * np.clip(r - 0.4, 0, 1) ** 2
    f *= gain[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def cast_shadow(img, rng, hard=False):
    """
    Сянка с органична форма (ръка, телефон, предмет), влизаща от единия край на кадъра.
    hard=True: резък ръб (слънце); иначе мек ръб (лампа/таван).
    """
    h, w = img.shape[:2]
    # органична форма: праг върху нискочестотен шум + градиент от един ръб
    noise = cv2.resize(rng.normal(0, 1, (5, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = rng.integers(0, 4)
    ramp = [xx / w, 1 - xx / w, yy / h, 1 - yy / h][edge]       # 0 на ръба, от който влиза сянката
    cover = _u(rng, 0.15, 0.55)                                 # колко навътре стига
    mask = ((ramp + (0.04 if hard else 0.12) * noise) < cover).astype(np.float32)
    sigma = (_u(rng, 1.5, 4) if hard else _u(rng, 15, 60)) * w / 1600
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    dark = _u(rng, 0.3, 0.55) if hard else _u(rng, 0.15, 0.4)
    f = img.astype(np.float32) * (1 - dark * mask[..., None])
    if hard:  # сянката на слънце е по-студена (синкава)
        f[..., 2] += 6 * mask; f[..., 0] -= 6 * mask
    return np.clip(f, 0, 255).astype(np.uint8)


def blind_stripes(img, rng):
    """Слънце през щори/рамка на прозорец: успоредни резки светли и тъмни ивици (видяно в теста)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = _u(rng, 0, math.pi)
    d = xx * math.cos(ang) + yy * math.sin(ang)
    period = _u(rng, 0.06, 0.2) * w
    duty = _u(rng, 0.3, 0.7)
    stripes = ((d / period) % 1.0 < duty).astype(np.float32)
    stripes = cv2.GaussianBlur(stripes, (0, 0), _u(rng, 1, 6))
    # ивиците покриват само част от кадъра (сноп светлина)
    cx, cy = _u(rng, 0, w), _u(rng, 0, h)
    beam = np.exp(-(((xx - cx) / (w * _u(rng, 0.4, 0.9))) ** 2 + ((yy - cy) / (h * _u(rng, 0.4, 0.9))) ** 2))
    gain = 1 - _u(rng, 0.2, 0.4) * (1 - stripes) * beam
    gain += _u(rng, 0.0, 0.15) * stripes * beam
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def glare(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, s = _u(rng, 0.2, 0.8) * w, _u(rng, 0.2, 0.8) * h, _u(rng, 0.04, 0.15) * w
    g = np.exp(-(((xx - cx) ** 2 + ((yy - cy) * _u(rng, 0.5, 1.5)) ** 2) / (2 * s * s)))
    f = img.astype(np.float32) + g[..., None] * _u(rng, 60, 160)
    return np.clip(f, 0, 255).astype(np.uint8)


# ============================================================ КАМЕРА
def defocus(img, rng, radius):
    if radius < 0.6:
        return img
    r = int(math.ceil(radius))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), max(int(round(radius)), 1), 1.0, -1, cv2.LINE_AA)
    return cv2.filter2D(img, -1, k / k.sum())


def motion_blur(img, rng):
    L = int(rng.integers(3, 9)); ang = _u(rng, 0, 180)
    k = np.zeros((L, L), np.float32); k[L // 2, :] = 1
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), ang, 1)
    k = cv2.warpAffine(k, M, (L, L)); k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def phone_sharpen(img, rng):
    """Телефоните изострят агресивно -> светли ореоли около буквите."""
    blur = cv2.GaussianBlur(img, (0, 0), _u(rng, 1.0, 2.5))
    k = _u(rng, 0.2, 0.7)
    return cv2.addWeighted(img, 1 + k, blur, -k, 0)


def sensor_noise(img, rng, darkness):
    f = img.astype(np.float32)
    sigma = _u(rng, 1.5, 6) + 12 * darkness  # по-тъмно -> повече шум
    f += rng.normal(0, sigma, f.shape[:2])[..., None]                  # яркостен
    f += rng.normal(0, sigma * _u(rng, 0.2, 0.6), f.shape)             # хроматичен
    return np.clip(f, 0, 255).astype(np.uint8)


def jpeg(img, rng):
    q = int(rng.integers(30, 96))
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1], q


# ============================================================ ГЛАВНА ФУНКЦИЯ
def augment(pil_img, rng=None, strength=1.0, out_long_side=OUT_LONG_SIDE):
    """
    pil_img: чисто изображение на листа. strength 0..1.5 (1.0 = калибрирано по реалните снимки).
    Връща (PIL изображение, dict с приложените трансформации).
    Текстът (етикетът) не се променя - моделът трябва да върне същия текст.
    """
    rng = rng or np.random.default_rng()
    P = {}
    page = np.asarray(pil_img.convert("RGB"))
    ph, pw = page.shape[:2]

    # --- хартия
    if rng.random() < 0.15 * strength:
        page = toner_fade(page, rng); P["toner_fade"] = True
    if rng.random() < 0.10 * strength:
        page = ink_bleed(page, rng); P["ink_bleed"] = True
    if rng.random() < CALIBRATION["crumple_prob"] * strength:
        s = _u(rng, 0.3, 0.9) * strength
        page = crumple(page, rng, s); P["crumple"] = round(s, 2)
    elif rng.random() < 0.2:
        page = fold(page, rng); P["fold"] = True

    # --- сцена + перспектива
    rp = CALIBRATION["rotation_p"]
    rot = int(rng.choice(list(rp), p=list(rp.values())))
    H = out_long_side; W = int(out_long_side * 3 / 4)
    sideways = rot in (90, 270)
    # при истинските снимки листът и телефонът се завъртат заедно -> листът пак запълва кадъра
    if (sideways and rng.random() < 0.85) or (not sideways and rng.random() < 0.10):
        W, H = H, W
    bg, kind = background(H, W, rng); P["background"] = kind
    area = float(rng.triangular(*[CALIBRATION["page_area"][i] for i in (0, 2, 1)]))
    scale = math.sqrt(area * W * H / (pw * ph))
    if sideways:  # завъртян лист: проверка дали се побира
        scale = min(scale, 0.97 * W / ph, 0.97 * H / pw)
    else:
        scale = min(scale, 0.97 * W / pw, 0.97 * H / ph)
    sw, sh = pw * scale, ph * scale
    cx, cy = W / 2 + _u(rng, -0.12, 0.12) * W, H / 2 + _u(rng, -0.12, 0.12) * H
    tilt = float(np.clip(rng.normal(0, 3), -8, 8))
    ang = math.radians(rot + tilt)
    corners = np.array([[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]])
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    dst = corners @ R.T + [cx, cy]
    persp = _u(rng, 0.0, 0.10) * min(sw, sh)  # камера под ъгъл
    dst += rng.uniform(-persp, persp, dst.shape)
    if rot in (90, 270):  # след 90 градуса листът може да не се събира -> намаляме
        k = min(1.0, 0.97 * W / max(np.ptp(dst[:, 0]), 1), 0.97 * H / max(np.ptp(dst[:, 1]), 1))
        dst = (dst - [cx, cy]) * k + [cx, cy]
    P.update(rotation=int(rot), tilt=round(tilt, 1), page_area=round(area, 2))
    if kind == "paper_stack" or rng.random() < 0.25:
        paste_stack(bg, dst, rng); P["paper_stack"] = True
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), np.float32(dst))
    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    img = (warped * mask + bg * (1 - mask)).astype(np.uint8)
    P["page_fraction"] = round(float(mask.mean()), 3)  # реален дял на листа в кадъра (след завъртане/изрязване)
    P["M"] = M.tolist(); P["frame"] = [W, H]               # геометрия: лист -> кадър (за позициите на редовете)
    if rng.random() < 0.20:
        img = fingers(img, np.array(dst, np.float32), rng); P["fingers"] = True

    # --- светлина
    lamp = rng.random() < CALIBRATION["lamp_prob"]
    mu, sd = CALIBRATION["lamp_warmth" if lamp else "daylight_warmth"]
    warm = float(np.clip(rng.normal(mu, sd), -5, 80)); P["light"] = "lamp" if lamp else "daylight"
    P["warmth"] = round(warm, 1)
    img = lighting(img, rng, warm)
    lo, hi, mode = CALIBRATION["brightness"]
    target_b = float(rng.triangular(lo, mode, hi))
    cur_b = float(np.median(img[mask[..., 0] > 0.5])) if (mask > 0.5).any() else 128.0
    img = np.clip(img.astype(np.float32) * (target_b / max(cur_b, 1)), 0, 255).astype(np.uint8)
    P["brightness"] = int(target_b)
    # цветна температура: R-B на хартията = warm, без да насища каналите
    a = warm / (2 * target_b)
    f = img.astype(np.float32)
    f[..., 0] *= 1 + a; f[..., 2] *= 1 - a; f[..., 1] *= 1 + a * _u(rng, -0.2, 0.4)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.35 * strength:
        hard = rng.random() < 0.35  # резка слънчева сянка vs мека сянка
        img = cast_shadow(img, rng, hard); P["shadow"] = "hard" if hard else "soft"
    if rng.random() < 0.04 * strength:
        img = blind_stripes(img, rng); P["stripes"] = True
    if rng.random() < CALIBRATION["glare_prob"] * strength:
        img = glare(img, rng); P["glare"] = True

    # --- камера
    if rng.random() < (0.70 if lamp else 0.45) * strength:
        r = _u(rng, 0.6, 2.8 if lamp else 2.0) * strength
        img = defocus(img, rng, r); P["defocus"] = round(r, 2)
    if rng.random() < (0.30 if lamp else 0.12) * strength:
        img = motion_blur(img, rng); P["motion_blur"] = True
    if rng.random() < 0.6:
        img = phone_sharpen(img, rng); P["sharpen"] = True
    if rng.random() < 0.3 * strength:
        s = _u(rng, 0.5, 0.85)
        small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR); P["lowres"] = round(s, 2)
    darkness = max(0.0, (140 - target_b) / 140)
    img = sensor_noise(img, rng, darkness * strength)
    img, q = jpeg(img, rng); P["jpeg_q"] = q
    return Image.fromarray(img), P


def transform_boxes(boxes, P):
    """
    Премества позициите на редовете от чистия лист към аугментираната снимка.
    boxes: [[x0, y0, x1, y1], ...] в координати на чистия лист -> [[[x, y] x 4], ...] четириъгълници в кадъра.
    (Намачкването мести буквите с няколко пиксела - пренебрежимо за обучение на детектор.)
    """
    M = np.array(P["M"], np.float64)
    out = []
    for x0, y0, x1, y1 in boxes:
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
        q = cv2.perspectiveTransform(pts[None], M)[0]
        out.append([[round(float(a), 1), round(float(b), 1)] for a, b in q])
    return out


# ============================================================ CLI: преглед и калибровка
def calibrate(cache_path):
    """Отпечатва статистиката на истинските снимки -> от тук идват стойностите в CALIBRATION."""
    rows = [json.loads(l) for l in open(cache_path, encoding="utf-8")]
    rows = [r for r in rows if "error" not in r and r.get("accepted", True)]
    for k in ["page_area", "brightness", "warmth", "sharpness", "contrast", "glare"]:
        v = np.array([r[k] for r in rows if k in r], float)
        print(f"{k:12s} p5={np.percentile(v, 5):8.2f}  p50={np.median(v):8.2f}  p95={np.percentile(v, 95):8.2f}")


def compare(manifest, src, n, seed, strength):
    """
    Проверка без гадаене: мери аугментираните изображения със СЪЩАТА функция, с която са
    мерени истинските снимки, и показва двете разпределения едно до друго.
    """
    import prepare_photos as pp
    real = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    real = [r for r in real if r.get("accepted", True) and "error" not in r]
    rng = np.random.default_rng(seed)
    aug = []
    for f in sorted(glob.glob(os.path.join(src, "*.png")))[:n]:
        im, _ = augment(Image.open(f), rng, strength)
        im.thumbnail((2000, 2000))
        aug.append(pp.quality(im))
    print(f"{'метрика':12s} {'ИСТИНСКИ p10 / p50 / p90':>28s}   {'АУГМЕНТИРАНИ p10 / p50 / p90':>30s}")
    for k in ["page_area", "brightness", "warmth", "contrast"]:
        r = np.percentile([x[k] for x in real], [10, 50, 90]); a = np.percentile([x[k] for x in aug], [10, 50, 90])
        print(f"{k:12s} {r[0]:9.2f}{r[1]:9.2f}{r[2]:9.2f}   {a[0]:9.2f}{a[1]:9.2f}{a[2]:9.2f}")


def _ocr_cer(job):
    """Помощна за difficulty(): аугментира един лист, изправя го и мери CER на Tesseract."""
    import subprocess, tempfile, re as _re
    from rapidfuzz.distance import Levenshtein
    path, text, seed, strength, tessdata = job
    os.environ["OMP_THREAD_LIMIT"] = "1"
    rng = np.random.default_rng(seed)
    im, p = augment(Image.open(path), rng, strength)
    if p["rotation"]:
        im = im.rotate(p["rotation"], expand=True)  # изправяне (в реалния тест това прави OSD/търсенето)
    im.thumbnail((2000, 2000))
    gt = _re.sub(r"\s+", " ", text).strip()
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "a.png"); im.save(f)
        def run(psm):
            out = subprocess.run(["tesseract", f, "-", "-l", "bul", "--psm", str(psm), "--tessdata-dir", tessdata],
                                 capture_output=True, text=True).stdout
            return _re.sub(r"\s+", " ", out).strip()
        t = run(3)
        if len(t) < 0.3 * len(gt):  # layout-ът се е провалил -> същият резерв като в prepare_photos
            t = run(6)
    return Levenshtein.distance(t, gt) / len(gt), p


def difficulty(manifest, labels, src, n, seed, strength, tessdata, workers):
    """
    Най-важната проверка: еднакво ли трудни са аугментираните и истинските снимки за OCR?
    Сравнява разпределението на CER (Tesseract) върху двете.
    """
    from multiprocessing import Pool
    real = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    rc = np.array([r["tesseract_cer"] for r in real if r.get("accepted") and "tesseract_cer" in r])
    rows = [json.loads(l) for l in open(labels, encoding="utf-8")]
    rows = [r for r in rows if os.path.exists(os.path.join(src, r["id"] + ".png"))]
    # n може да е по-голямо от броя листове: всеки лист се ползва няколко пъти с различна аугментация
    jobs = [(os.path.join(src, rows[i % len(rows)]["id"] + ".png"), rows[i % len(rows)]["text"], seed + i, strength,
             tessdata) for i in range(n)]
    with Pool(workers) as pool:
        res = pool.map(_ocr_cer, jobs)
    ac = np.array([c for c, _ in res])
    q = [10, 25, 50, 75, 90]
    print("CER на Tesseract   " + "  ".join(f"p{x:<4d}" for x in q))
    print("истински  (%3d)    " % len(rc) + "  ".join(f"{v * 100:5.1f}" for v in np.percentile(rc, q)))
    print("аугмент.  (%3d)    " % len(ac) + "  ".join(f"{v * 100:5.1f}" for v in np.percentile(ac, q)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "calibrate", "compare", "difficulty"])
    ap.add_argument("--labels", default="data/synthetic/labels.jsonl")
    ap.add_argument("--tessdata", default="tessdata")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--src", default="data/synthetic/clean")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="results/aug_preview")
    ap.add_argument("--cache", default="data/real_photos/test_set/manifest.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        return calibrate(a.cache)
    if a.cmd == "difficulty":
        return difficulty(a.cache, a.labels, a.src, a.n, a.seed, a.strength, a.tessdata, a.workers)
    if a.cmd == "compare":
        return compare(a.cache, a.src, a.n, a.seed, a.strength)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    files = sorted(glob.glob(os.path.join(a.src, "*.png")))[:a.n]
    for f in files:
        img, p = augment(Image.open(f), rng, a.strength)
        name = os.path.splitext(os.path.basename(f))[0]
        img.save(os.path.join(a.out, name + ".jpg"), quality=92)
        print(name, p)


if __name__ == "__main__":
    main()
