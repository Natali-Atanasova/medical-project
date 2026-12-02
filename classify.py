#!/usr/bin/env python3
"""
Класификация на амбулаторни листове по медицинска специалност
(Кардиология / Ендокринология / Пулмология).

Сравняват се няколко класически модела (като "котки срещу птици", но за документи):
  Naive Bayes, Logistic Regression, Linear SVM, Random Forest
и два вида признаци:
  думи (word TF-IDF)  срещу  буквени n-грами (char TF-IDF - устойчиви на грешки от OCR)
и два начина на обучение:
  чист текст  срещу  текст с изкуствени OCR грешки (текстова аугментация)

Честна проверка: в листа пише "специалност: Кардиология" и МКБ кодът (I/E/J) издава
специалността. Затова в режим --mask тези неща се МАХАТ преди обучение и преди тест
и моделът трябва да познае само от анамнеза, статус, изследвания и терапия.

Крайният тест е върху ИСТИНСКИТЕ снимки (test_set), разчетени с OCR, а не върху синтетичния текст.

  python classify.py compare  --ocr data/real_photos/test_set/ocr_text.jsonl          # сравнение на всички модели
  python classify.py train    --model char_lr_noise                  # обучава и записва модела
  python classify.py predict  снимка.jpg --tessdata tessdata         # класифицира нова снимка
  python classify.py image-baseline                                  # само по изображението (за сравнение)
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from rapidfuzz.distance import Levenshtein

SPECIALTIES = ["Кардиология", "Ендокринология", "Пулмология", "Гастроентерология", "Неврология"]


# =============================================================================
# 1. Махане на "издайниците" (за честна оценка)
# =============================================================================
def _letters(s):
    return re.sub(r"[^А-ЯA-Z]", "", s.upper())


def _is_header(line, word, thr=0.72):
    """Ред, който започва с дадено заглавие - търпи OCR грешки (ДИАГНОЗА -> ДИАГН0ЗА, ДИАТНОЗА...)."""
    head = _letters(line)[:len(word)]
    return len(head) >= len(word) - 2 and Levenshtein.normalized_similarity(head, word) >= thr


DX_START = ["ДИАГНОЗА", "ОСНОВНАДИАГНОЗА", "ПРИДРУЖАВАЩИЗАБОЛЯВАНИЯ"]
DX_END = ["АНАМНЕЗА", "ОБЕКТИВНО", "ИЗСЛЕДВАНИЯ", "ТЕРАПИЯ", "ПРЕПОРЪКИ", "ПРОВЕДЕНО", "ОБЩОСЪСТОЯНИЕ", "ПОСЕЩЕНИЕ", "ВИДПРЕГЛЕД"]


def mask_leaks(text):
    """
    Маха всичко, което директно издава специалността (за честна оценка):
      - секцията с диагнозата: 'ДИАГНОЗА...', 'Основна диагноза', 'Придружаващи заболявания' до следващото заглавие
      - думата за специалността навсякъде (вкл. 'ОТДЕЛЕНИЕ ПО КАРДИОЛОГИЯ')
      - 'код специалност' от бланката МЗ-НЗОК (2 цифри в квадратчета пред името на лекаря)
      - МКБ кодове
    Остават: оплаквания, анамнеза (вкл. придружаващите болести), статус, изследвания, терапия.
    """
    out, skip = [], False
    for ln in text.split("\n"):
        if any(_is_header(ln, h) for h in DX_START):
            skip = True
            continue
        if skip and any(_is_header(ln, h) for h in DX_END):
            skip = False
        if not skip:
            out.append(ln)
    t = "\n".join(out)
    spec_low = [s.lower() for s in SPECIALTIES]

    def repl(m):
        w = m.group(0).lower()
        if len(w) >= 7 and max(Levenshtein.normalized_similarity(w, s) for s in spec_low) >= 0.75:
            return " "
        return m.group(0)
    t = re.sub(r"[А-Яа-яA-Za-z]+", repl, t)
    t = re.sub(r"(?im)^\s*\d{2}\s*$", " ", t)                                   # самотен код (2 цифри)
    t = re.sub(r"\b\d{2}\s+(?=[А-Я]{3,}\s+[А-Я]{3,})", " ", t)                    # '05 ИВАН ПЕТРОВ'
    t = re.sub(r"(?i)код\s+специалност", " ", t)
    t = re.sub(r"\b[A-ZА-Я]\d{2}(?:[.,]\d)?\b", " ", t)                           # МКБ кодове
    return t


# =============================================================================
# 2. Текстова аугментация: изкуствени OCR грешки
#    Видени в истинския OCR: № -> Ме, mmHg -> штНа, Rp. -> Вр., HbA1c -> НЬАТс, кирилица <-> латиница
# =============================================================================
CONFUSE = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "к": "k",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "0", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "З": "3", "з": "3", "б": "6", "ш": "щ", "щ": "ш", "и": "н", "н": "и", "л": "п", "п": "л", "ъ": "ь", "ь": "ъ",
    "ж": "х", "м": "т", "т": "м", "й": "и", "ц": "п", "№": "Ме", "0": "О", "1": "l", "5": "S", "8": "В", "6": "б",
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х", "R": "В", "m": "т", "g": "а", "b": "Ь",
}
_CYR = "абвгдежзийклмнопрстуфхцчшщъьюя"


def ocr_noise(text, rng, rate):
    """rate ~ дял сгрешени символи. Плюс грешки на ниво ред (изпуснат / слят ред)."""
    lines = text.split("\n")
    keep = []
    for ln in lines:
        r = rng.random()
        if r < rate * 0.25:
            continue                                  # изпуснат ред (OCR не го е видял)
        if r < rate * 0.4 and keep:
            keep[-1] = keep[-1] + " " + ln            # два реда слети
            continue
        keep.append(ln)
    out = []
    for ch in "\n".join(keep):
        r = rng.random()
        if r >= rate:
            out.append(ch); continue
        r /= rate
        if r < 0.55:
            out.append(CONFUSE.get(ch, rng.choice(list(_CYR)) if ch.isalpha() else ch))
        elif r < 0.75:
            pass                                      # изтрит символ
        elif r < 0.85:
            out.append(ch + rng.choice(list(_CYR + ".,:'| ")))
        elif r < 0.95:
            out.append(" " if ch != " " else "")      # грешни интервали
        else:
            out.append(ch.swapcase())
    return "".join(out)


def augment_texts(texts, labels, rng, copies=2, rate=(0.0, 0.5)):
    X, y = list(texts), list(labels)
    for _ in range(copies):
        for t, l in zip(texts, labels):
            X.append(ocr_noise(t, rng, rng.uniform(*rate))); y.append(l)
    return X, y


# =============================================================================
# 3. Модели
# =============================================================================
def make_model(name):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    feats, clf = name.split("_")[:2]
    if feats == "char":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=150000,
                              sublinear_tf=True, lowercase=True)
    else:
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=80000,
                              sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w\w+\b")
    model = {
        "nb": ComplementNB(alpha=0.3),
        "lr": LogisticRegression(C=4.0, max_iter=3000),
        "svm": LinearSVC(C=0.5),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
    }[clf]
    if clf == "rf":  # гората не се справя със 150 000 разредени признака -> ограничаваме
        vec.set_params(max_features=20000)
    return make_pipeline(vec, model)


MODEL_NAMES = ["word_nb", "word_lr", "word_svm", "word_rf", "char_nb", "char_lr", "char_svm", "char_rf"]


# =============================================================================
# 4. Данни
# =============================================================================
def load_synthetic(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r["text"] for r in rows], [r["category"] for r in rows], [r["id"] for r in rows]


def load_real(manifest, ocr_path):
    """Истински снимки: категория от manifest, текст от OCR (ocr_text.jsonl или от manifest)."""
    man = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    man = [r for r in man if r.get("accepted")]
    ocr = {}
    if ocr_path and os.path.exists(ocr_path):
        for l in open(ocr_path, encoding="utf-8"):
            r = json.loads(l); ocr[r["file"]] = r["ocr_text"]
    X, y, cond, files = [], [], [], []
    for r in man:
        f = os.path.basename(r["file"])
        t = ocr.get(f, r.get("ocr_text"))
        if t is None:
            continue
        X.append(t); y.append(r["category"]); cond.append(r["condition"]); files.append(f)
    return X, y, cond, files


def split(ids, frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ids))
    k = int(len(ids) * frac)
    return idx[k:], idx[:k]


# =============================================================================
# 5. Команди
# =============================================================================
def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cmd_compare(a):
    from sklearn.metrics import accuracy_score, f1_score
    X, y, ids = load_synthetic(a.labels)
    Xr, yr, cond, _ = load_real(a.manifest, a.ocr)
    tr, va = split(ids)
    rng = np.random.default_rng(0)
    lines = ["# Сравнение на класификатори", "",
             f"Обучение: {len(tr)} синтетични листа | валидация: {len(va)} синтетични | "
             f"**тест: {len(Xr)} истински снимки (OCR: {a.ocr_name})**", ""]
    results = []
    for mask in ([False, True] if a.both else [a.mask]):
        prep = mask_leaks if mask else (lambda t: t)
        Xtr = [prep(X[i]) for i in tr]; ytr = [y[i] for i in tr]
        Xva = [prep(X[i]) for i in va]; yva = [y[i] for i in va]
        Xre = [prep(t) for t in Xr]
        Xtr_aug, ytr_aug = augment_texts(Xtr, ytr, rng, copies=2)
        for name in MODEL_NAMES:
            for noise in (False, True):
                t0 = time.time()
                m = make_model(name)
                m.fit(*(Xtr_aug, ytr_aug) if noise else (Xtr, ytr))
                pv = m.predict(Xva); pr = m.predict(Xre)
                acc_r = accuracy_score(yr, pr)
                k = int(round(acc_r * len(yr)))
                res = dict(mask=mask, model=name, noise=noise,
                           val_acc=accuracy_score(yva, pv), real_acc=acc_r,
                           real_f1=f1_score(yr, pr, average="macro"), ci=wilson(k, len(yr)),
                           secs=time.time() - t0,
                           by_cond={c: accuracy_score([yy for yy, cc in zip(yr, cond) if cc == c],
                                                      [pp for pp, cc in zip(pr, cond) if cc == c])
                                    for c in sorted(set(cond))})
                results.append(res)
                print(f"mask={mask!s:5} {name:9s} noise={noise!s:5}  val={res['val_acc']:.3f}  "
                      f"real={acc_r:.3f} [{res['ci'][0]:.2f}-{res['ci'][1]:.2f}]  f1={res['real_f1']:.3f}  "
                      f"{res['secs']:.0f}s", flush=True)
    conds = sorted(set(cond))
    for mask in sorted({r["mask"] for r in results}):
        lines += ["", f"## {'БЕЗ издайници (махнати: специалност, диагноза, МКБ)' if mask else 'Пълен текст'}", "",
                  "| Признаци | Модел | Обучение | Валидация (синт.) | **Истински снимки** | 95% интервал | F1 | "
                  + " | ".join(conds) + " |",
                  "|---|---|---|---|---|---|---|" + "---|" * len(conds)]
        for r in [r for r in results if r["mask"] == mask]:
            f, m = r["model"].split("_")
            lines.append(f"| {'букви' if f == 'char' else 'думи'} | {dict(nb='Naive Bayes', lr='Logistic Regression', svm='Linear SVM', rf='Random Forest')[m]} | "
                         f"{'с OCR шум' if r['noise'] else 'чист текст'} | {r['val_acc'] * 100:.1f}% | **{r['real_acc'] * 100:.1f}%** | "
                         f"{r['ci'][0] * 100:.0f}–{r['ci'][1] * 100:.0f}% | {r['real_f1']:.3f} | "
                         + " | ".join(f"{r['by_cond'][c] * 100:.0f}%" for c in conds) + " |")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "comparison.md"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(results, open(os.path.join(a.out, "comparison.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nЗаписано:", os.path.join(a.out, "comparison.md"))


def cmd_stress(a):
    """
    Стрес тест: точност при нарастващи OCR грешки (0% ... 90% сгрешени символи).
    Показва кой модел издържа най-дълго - тук моделите наистина се различават.
    """
    from sklearn.metrics import accuracy_score
    X, y, ids = load_synthetic(a.labels)
    tr, va = split(ids)
    rng = np.random.default_rng(1)
    Xtr = [mask_leaks(X[i]) for i in tr]; ytr = [y[i] for i in tr]
    Xva = [mask_leaks(X[i]) for i in va][:a.n]; yva = [y[i] for i in va][:a.n]
    Xtr_aug, ytr_aug = augment_texts(Xtr, ytr, rng, copies=2)
    levels = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
    noisy = {lv: [ocr_noise(t, np.random.default_rng(1000 + i), lv) for i, t in enumerate(Xva)] for lv in levels}
    lines = ["# Стрес тест: точност при нарастващи OCR грешки (без издайници)", "",
             "| Признаци | Модел | Обучение | " + " | ".join(f"{int(lv * 100)}%" for lv in levels) + " |",
             "|---|---|---|" + "---|" * len(levels)]
    for name in MODEL_NAMES:
        for aug in (False, True):
            m = make_model(name)
            m.fit(*(Xtr_aug, ytr_aug) if aug else (Xtr, ytr))
            accs = [accuracy_score(yva, m.predict(noisy[lv])) for lv in levels]
            f, mm = name.split("_")
            lines.append(f"| {'букви' if f == 'char' else 'думи'} | {dict(nb='Naive Bayes', lr='Logistic Regression', svm='Linear SVM', rf='Random Forest')[mm]} | "
                         f"{'с OCR шум' if aug else 'чист текст'} | " + " | ".join(f"{v * 100:.0f}%" for v in accs) + " |")
            print(lines[-1], flush=True)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "stress_test.md"), "w", encoding="utf-8").write("\n".join(lines))


def cmd_train(a):
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    X, y, ids = load_synthetic(a.labels)
    prep = mask_leaks if a.mask else (lambda t: t)
    Xp = [prep(t) for t in X]
    rng = np.random.default_rng(0)
    name, noise = a.model.replace("_noise", ""), a.model.endswith("_noise")
    Xt, yt = augment_texts(Xp, y, rng, copies=2) if noise else (Xp, y)
    m = make_model(name); m.fit(Xt, yt)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"specialty_{a.model}{'_masked' if a.mask else ''}.joblib")
    joblib.dump({"model": m, "mask": a.mask, "name": a.model}, path)
    print("Записан модел:", path)
    rep = [f"# Модел {a.model} {'(без издайници)' if a.mask else ''}", ""]
    if os.path.exists(a.manifest):
        Xr, yr, cond, files = load_real(a.manifest, a.ocr)
        pr = m.predict([prep(t) for t in Xr])
        rep += ["## Истински снимки", "", "```", classification_report(yr, pr, digits=3), "```", "",
                "Матрица на объркване (редове = вярно, колони = предсказано):", "",
                "| | " + " | ".join(SPECIALTIES) + " |", "|---|" + "---|" * len(SPECIALTIES)]
        cm = confusion_matrix(yr, pr, labels=SPECIALTIES)
        for s, row in zip(SPECIALTIES, cm):
            rep.append(f"| **{s}** | " + " | ".join(str(v) for v in row) + " |")
        wrong = [(f, t, p) for f, t, p in zip(files, yr, pr) if t != p]
        if wrong:
            rep += ["", "### Сгрешени", "", "| Снимка | Вярно | Предсказано |", "|---|---|---|"]
            rep += [f"| {f} | {t} | {p} |" for f, t, p in wrong]
    rep += ["", "## Най-важни признаци за всеки клас (какво е научил моделът)", ""]
    rep += explain(m)
    open(os.path.join(a.out, f"report_{a.model}{'_masked' if a.mask else ''}.md"), "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep[:30]))


def explain(m, k=15):
    vec, clf = m.steps[0][1], m.steps[-1][1]
    if not hasattr(clf, "coef_"):
        return ["(моделът няма линейни тегла)"]
    names = np.array(vec.get_feature_names_out())
    out = []
    for i, c in enumerate(clf.classes_):
        top = names[np.argsort(clf.coef_[i])[::-1][:k]]
        out.append(f"- **{c}**: " + ", ".join(f"`{t.strip()}`" for t in top))
    return out


def read_image_text(img_path, tessdata):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB"); im.thumbnail((2000, 2000))
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "i.png")
        best = ("", 0)
        for rot in (0, 90, 270, 180):   # снимката може да е завъртяна
            (im.rotate(-rot, expand=True) if rot else im).save(f)
            t = subprocess.run(["tesseract", f, "-", "-l", "bul", "--psm", "3", "--tessdata-dir", tessdata],
                               capture_output=True, text=True).stdout
            n = len(re.findall(r"[А-Яа-я]{4,}", t))
            if n > best[1]:
                best = (t, n)
            if n > 80:
                break
    return best[0]


ICD_CHAPTER = {"I": "Кардиология", "E": "Ендокринология", "J": "Пулмология", "K": "Гастроентерология", "G": "Неврология"}
ICD_RE = re.compile(r"(?<![A-Za-zА-Яа-я0-9])([A-Z])(\d\d)(?:\.\d)?(?![0-9])")
LAT = str.maketrans("АВЕКМНОРСТХ", "ABEKMHOPCTX")


def icd_vote(text):
    """Второ, независимо мнение: главата на МКБ кодовете (K -> храносмилателна система и т.н.).
    Връща (специалност или None, брой кодове). Кодовете от главите извън петте класа не гласуват."""
    t = (text or "").translate(LAT)
    # след "№" стои номер на документ (болничен лист № Е20...), не диагноза
    codes = [m.group(1) + m.group(2) for m in ICD_RE.finditer(t) if "№" not in t[max(0, m.start() - 4):m.start()]]
    votes = collections.Counter(ICD_CHAPTER[c[0]] for c in codes if c[0] in ICD_CHAPTER)
    if not votes:
        return None, len(codes)
    return votes.most_common(1)[0][0], len(codes)


def cmd_predict(a):
    """Снимки (Tesseract) или вече прочетени текстове (--texts file.jsonl с полета file, ocr_text).
    Ако най-високата вероятност е под --min-conf, отговорът е "друго / неясно" -
    документ от специалност, която моделът не познава, не трябва да се натиква в някоя от петте."""
    import joblib
    b = joblib.load(a.model_path)
    m, mask = b["model"], b["mask"]
    items = [(os.path.basename(p), read_image_text(p, a.tessdata)) for p in a.images]
    if a.texts:
        items += [(r["file"], r["ocr_text"]) for r in map(json.loads, open(a.texts, encoding="utf-8"))]
    for name, raw in items:
        text = mask_leaks(raw) if mask else raw
        if hasattr(m, "predict_proba"):
            pr = m.predict_proba([text])[0]
            order = np.argsort(pr)[::-1]
            model_ans = m.classes_[order[0]] if pr[order[0]] >= a.min_conf else None
            icd_ans, n_codes = icd_vote(raw)
            if model_ans and icd_ans and model_ans != icd_ans:
                verdict = f"ПРОВЕРКА ОТ ЧОВЕК (текст: {model_ans}, МКБ: {icd_ans})"
            else:
                verdict = model_ans or icd_ans or "друго / неясно"
            print(f"{name}: {verdict}  | текст: " + ", ".join(f"{m.classes_[i]} {pr[i] * 100:.0f}%" for i in order[:3])
                  + f" | МКБ: {icd_ans or '-'} ({n_codes} кода)")
        else:
            print(f"{name}: {m.predict([text])[0]}")


def cmd_image_baseline(a):
    """
    Класификатор САМО по картинката (както при "котки срещу птици") - без да се чете текстът.
    Показва защо при документи трябва да се чете съдържанието: всички листове изглеждат еднакво.
    """
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = [json.loads(l) for l in open(a.labels, encoding="utf-8")][:a.n]
    cache = os.path.join(a.out, "_thumbs.npz")
    if os.path.exists(cache):
        d = np.load(cache); Xi, yi = d["X"], list(d["y"])
    else:
        Xi, yi = [], []
        t0 = time.time()
        for r in rows:
            img_name = r.get("noisy_image") or r.get("photo_image")
            if not img_name:
                continue
            im = Image.open(os.path.join(os.path.dirname(a.labels), img_name)).convert("L").resize((48, 68))
            Xi.append(np.asarray(im, np.float32).ravel() / 255); yi.append(r["category"])
        Xi = np.array(Xi)
        os.makedirs(a.out, exist_ok=True); np.savez_compressed(cache, X=Xi, y=np.array(yi))
        print(f"миниатюри: {len(Xi)} за {time.time() - t0:.0f}s")
    tr, va = split(list(range(len(Xi))))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    m.fit(Xi[tr], [yi[i] for i in tr])
    acc = accuracy_score([yi[i] for i in va], m.predict(Xi[va]))
    chance = 100.0 / max(len(set(yi)), 1)
    print(f"Само по изображението (48x68 px, без OCR), синтетична валидация: {acc * 100:.1f}%  (случайно = {chance:.1f}%)")
    if os.path.exists(a.manifest):  # същият модел върху истинските снимки
        man = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
        man = [r for r in man if r.get("accepted")]
        Xr = np.array([np.asarray(Image.open(os.path.join(os.path.dirname(a.manifest), r["file"]))
                                  .convert("L").resize((48, 68)), np.float32).ravel() / 255 for r in man])
        accr = accuracy_score([r["category"] for r in man], m.predict(Xr))
        print(f"Само по изображението, ИСТИНСКИ снимки ({len(man)}): {accr * 100:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compare", "stress", "train", "predict", "image-baseline"])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--labels", default="data/synthetic/labels.jsonl")
    ap.add_argument("--manifest", default="data/real_photos/test_set/manifest.jsonl")
    ap.add_argument("--ocr", default="data/real_photos/test_set/ocr_text.jsonl")
    ap.add_argument("--out", default="results/classification_v3")
    ap.add_argument("--mask", action="store_true", help="махни издайниците (специалност, диагноза, МКБ)")
    ap.add_argument("--both", action="store_true", help="compare: и с, и без издайници")
    ap.add_argument("--model", default="word_lr_noise")
    ap.add_argument("--model-path", default="results/classification_v3/specialty_word_lr_noise.joblib")
    ap.add_argument("--tessdata", default="tessdata")
    ap.add_argument("--texts", help="predict: jsonl с готови OCR текстове (file, ocr_text)")
    ap.add_argument("--min-conf", type=float, default=0.5, help="predict: под този праг -> 'друго / неясно'")
    ap.add_argument("--ocr-name", default="ocr_pipeline", help="как се казва OCR-ът в отчета")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    {"compare": cmd_compare, "stress": cmd_stress, "train": cmd_train, "predict": cmd_predict, "image-baseline": cmd_image_baseline}[a.cmd](a)


if __name__ == "__main__":
    main()
