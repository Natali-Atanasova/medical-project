# -*- coding: utf-8 -*-
r"""Локално приложение: вход, качване/камера, OCR, преглед, търсене по ЕГН, одит.

  & ".\.venv-ocr\Scripts\python.exe" -m app.server --port 8765
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import db as dbmod  # noqa: E402
from app import ocr_service, quality  # noqa: E402

DB = None
STORAGE = os.path.join(ROOT, "app", "storage")
STATIC = os.path.join(ROOT, "app", "static")
MAX_BODY = 30 * 1024 * 1024
MAX_IMAGE = 20 * 1024 * 1024
SESSION_HOURS = 8

CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

ICON_DOC = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
            '<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v5h5"/><path d="M9 12h6M9 16h6"/></svg>')
ICON_CAM = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
            '<path d="M4 8h3l2-2h6l2 2h3v11H4z"/><circle cx="12" cy="13" r="4"/></svg>')
ICON_AUDIT = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
              '<path d="M5 4h14v16H5z"/><path d="M8 8h8M8 12h8M8 16h5"/></svg>')
ICON_SEARCH = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
               '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4"/></svg>')
ICON_OUT = ('<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8">'
            '<path d="M10 4H5v16h5"/><path d="M14 8l4 4-4 4"/><path d="M18 12H9"/></svg>')
ICON_UPLOAD = ('<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
               '<path d="M12 16V5"/><path d="m7 10 5-5 5 5"/><path d="M5 19h14"/></svg>')
ICON_CHECK = ('<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
              '<path d="m5 12 4 4L19 6"/></svg>')


def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", (name or "").strip()) if p]
    return (parts[0][0] + (parts[1][0] if len(parts) > 1 else "")).upper() if parts else "?"


def badge(review, status="done") -> str:
    if status == "processing":
        return '<span class="badge warn">обработва се</span>'
    if status == "error":
        return '<span class="badge bad">грешка</span>'
    if review:
        return '<span class="badge warn">за проверка</span>'
    return '<span class="badge ok">готово</span>'


def nav_link(href: str, label: str, icon: str, active: bool) -> str:
    cls = "active" if active else ""
    return f'<a class="{cls}" href="{href}">{icon}<span>{label}</span></a>'


def layout(user, title: str, body: str, active: str = "", flash: str = "") -> str:
    if user is None:
        return (f"<!doctype html><html lang='bg'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
                f"<title>{esc(title)} · MedDocs</title><link rel='stylesheet' href='/static/app.css'></head>"
                f"<body><div class='content'><div class='card'>{body}</div></div></body></html>")
    nav = (nav_link("/documents", "Документи", ICON_DOC, active == "documents")
           + nav_link("/capture", "Снимай", ICON_CAM, active == "capture")
           + (nav_link("/audit", "Одит", ICON_AUDIT, active == "audit") if user["role"] == "admin" else ""))
    who = user["display_name"] or user["username"]
    return f"""<!doctype html><html lang='bg'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>{esc(title)} · MedDocs</title><link rel='stylesheet' href='/static/app.css'></head><body>
<div class='app'>
  <aside class='sidebar' id='sidebar'>
    <div class='brand'><span class='logo'>{ICON_CHECK}</span><span>MedDocs<small>ДОКУМЕНТИ · OCR</small></span></div>
    <nav class='nav'>{nav}</nav>
    <div class='grow'></div>
    <div class='userbox'>
      <div class='avatar'>{esc(initials(who))}</div>
      <div class='who'><b>{esc(who)}</b><span>{esc(user['role'])}</span></div>
      <form method='post' action='/logout'><button class='logout' type='submit' title='Изход'>{ICON_OUT}</button></form>
    </div>
  </aside>
  <div class='main'>
    <header class='topbar'>
      <button class='menu-btn' id='menuBtn' aria-label='Меню'>☰</button>
      <div class='title'>{esc(title)}</div><div class='spacer'></div>
      {('<a class="btn secondary" href="/capture">Снимай</a>' if active != 'capture' else '')}
    </header>
    <main class='content'>
      {('<div class="flash">' + esc(flash) + '</div>') if flash else ''}
      {body}
    </main>
  </div>
</div>
<script src='/static/app.js' defer></script></body></html>"""


def login_page(msg: str = "") -> str:
    return f"""<!doctype html><html lang='bg'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Вход · MedDocs</title><link rel='stylesheet' href='/static/app.css'></head><body>
<div class='login-shell'>
  <section class='login-brand'>
    <div class='bigmark'><span class='logo'>{ICON_CHECK}</span> MedDocs</div>
    <div><h2>Медицинските документи,<br>подредени.</h2>
      <p>Качване или снимане на амбулаторни листове, епикризи и протоколи. Локален OCR,
      извлечени ЕГН/МКБ/дати, търсене без ЕГН в базата.</p>
      <ul><li>Псевдонимизация с HMAC ключ</li><li>Роли и одит на достъпа</li><li>Локална обработка, без облак</li></ul></div>
    <div class='small' style='color:#99f6e4'>MVP база · не е production</div>
  </section>
  <section class='login-form-wrap'><div class='login-card'>
    <h1>Вход</h1><p class='sub'>Влез, за да продължиш.</p>
    {('<div class="err">' + esc(msg) + '</div>') if msg else ''}
    <form method='post' action='/login'>
      <label>Потребител</label><input type='text' name='username' autofocus required>
      <label>Парола</label><input type='password' name='password' required>
      <p><button class='btn' type='submit' style='width:100%'>Вход</button></p>
    </form>
    <div class='hint'>Демо: <code>doctor</code> / <code>doctor12345</code><br>
    <code>admin</code> / <code>admin12345</code><br>Демо ЕГН: <code>9110063623</code></div>
  </div></section>
</div></body></html>"""


def docs_table(docs) -> str:
    if not docs:
        return '<div class="empty"><div class="big">📄</div><b>Няма документи</b><div>Качи първата снимка.</div></div>'
    rows = []
    for d in docs:
        patient = d["patient_name"] or "—"
        rows.append(
            f"<tr><td><a class='doc-link' href='/documents/{d['id']}'>#{d['id']}</a></td>"
            f"<td>{esc(patient)}</td><td>{esc(d['specialty'] or '—')}</td>"
            f"<td>{badge(d['review'], d['status'])}</td>"
            f"<td class='muted small'>{esc((d['created_at'] or '')[:16].replace('T', ' '))}</td></tr>")
    return ("<div class='table-wrap'><table><thead><tr><th>№</th><th>Пациент</th><th>Специалност</th>"
            "<th>Статус</th><th>Качен</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def dashboard_page(user, docs, stats, flash: str = "") -> str:
    body = f"""
    <section class='card hero'>
      <div><h1>Здравей, {esc((user['display_name'] or user['username']).split()[0])}.</h1>
        <p>Снимай документа с камерата или качи снимка. Полетата се извличат локално и се маркират за проверка.</p></div>
      <div class='actions'><a class='btn light' href='/capture'>{ICON_CAM} Снимай с камера</a>
        <a class='btn ghost' href='#upload'>Качи файл</a></div>
    </section>
    <div class='stats'>
      <div class='stat'><div class='n'>{stats['total']}</div><div class='l'>Документи</div></div>
      <div class='stat warn'><div class='n'>{stats['review']}</div><div class='l'>За проверка</div></div>
      <div class='stat'><div class='n'>{stats['patients']}</div><div class='l'>Пациенти</div></div>
      <div class='stat ok'><div class='n'>{stats['processing']}</div><div class='l'>Обработват се</div></div>
    </div>
    <div class='grid cols-2'>
      <div class='card' id='upload'><h2>Качване на файл</h2>
        <div class='upload-zone' id='dropzone'>
          <input id='uploadFile' type='file' accept='image/*'>
          {ICON_UPLOAD}
          <div><b>Пусни снимка тук</b> или натисни, за да избереш</div>
          <div class='small muted'>JPG / PNG / WEBP · до 20 MB</div>
        </div>
        <p class='small' id='uploadStatus'></p>
        <button class='btn secondary' id='uploadBtn' type='button'>Избери файл</button>
      </div>
      <div class='card'><h2>Търсене по ЕГН</h2>
        <form method='post' action='/search'>
          <label>ЕГН (10 цифри)</label>
          <input type='text' name='egn' maxlength='14' inputmode='numeric' required placeholder='••••••••••'>
          <p><button class='btn' type='submit'>{ICON_SEARCH} Търси</button></p>
        </form>
        <p class='small muted'>ЕГН не се пази в базата. Пази се HMAC токен; показват се последните 4 цифри.</p>
      </div>
    </div>
    <div class='card'><div class='toolbar'><h2 style='margin:0'>Последни документи</h2>
      <div class='spacer'></div><a class='small' href='/capture'>Снимай нов →</a></div>{docs_table(docs)}</div>
    """
    return layout(user, "Документи", body, "documents", flash)


def capture_page(user) -> str:
    body = f"""
    <h1>Снимай документа</h1>
    <p class='sub'>Постави листа в рамката. Приложението следи острота, светлина, движение и площта на листа;
    когато е добре, заснема автоматично (или натисни „Заснеми“).</p>
    <div class='camera-layout'>
      <div class='card camera-card'>
        <div class='camera-wrap' id='cameraWrap'>
          <video id='video' autoplay playsinline muted></video>
          <canvas id='overlay'></canvas>
          <div class='guide' id='guide'></div>
          <div class='camera-empty' id='cameraEmpty'>
            <div><div class='big' style='font-size:40px'>📷</div>
            <b>Камерата е спряна</b><div class='small'>Натисни „Стартирай камерата“.</div></div>
          </div>
          <div class='camera-hud'>
            <div class='status' id='status'>Камерата е спряна.</div>
            <div class='metrics'>
              <span class='metric' id='mSharp'>Острота <b>—</b></span>
              <span class='metric' id='mLight'>Светлина <b>—</b></span>
              <span class='metric' id='mMotion'>Движение <b>—</b></span>
              <span class='metric' id='mPage'>Лист <b>—</b></span>
            </div>
          </div>
        </div>
        <div class='camera-controls'>
          <button class='btn' id='startBtn' type='button'>▶ Стартирай камерата</button>
          <button class='btn secondary' id='stopBtn' type='button' disabled>Спри</button>
          <button class='btn secondary' id='switchBtn' type='button' disabled>Обърни камерата</button>
          <button class='btn' id='snapBtn' type='button' disabled>◉ Заснеми</button>
          <div class='spacer'></div>
          <label class='check'><input id='autoCapture' type='checkbox' checked> авто-заснемане</label>
        </div>
        <p class='small muted' style='margin:10px 0 0'>Live камерата работи на <b>localhost</b> или <b>HTTPS</b>.
        Ако браузърът не дава достъп, ползвай „Качи снимка“ по-долу.</p>
        <hr>
        <label>Качи снимка вместо камера</label>
        <input id='fallbackFile' type='file' accept='image/*' capture='environment'>
      </div>
      <aside class='card tips'>
        <h2>Как да снимаш</h2>
        <ol><li>Листът да е в рамката, без да излиза.</li><li>Равномерна светлина; избягвай сянка от телефона.</li>
        <li>Дръж неподвижно; изчакай зелената рамка/статус.</li><li>Ако е размазано — натисни леко за фокус.</li></ol>
        <div class='note'><b>Откриване на размазване:</b> приложението смята дисперсията на Лапласиан на живо.
        Ако е под прага, авто-заснемането не стартира.</div>
        <p class='small muted'>След заснемане можеш да прегледаш полетата и да коригираш при проверка.</p>
      </aside>
    </div>
    <script src='/static/capture.js' defer></script>"""
    return layout(user, "Снимай", body, "capture")


def fields_cards(fields: dict) -> str:
    e = fields.get("egn") or {}
    s = fields.get("sheet_no") or {}
    dates = fields.get("dates") or []
    icd = fields.get("icd") or []
    items = [("ЕГН", e.get("value") or "—", bool(e.get("review"))),
             ("№ лист", s.get("value") or "—", bool(s.get("review"))),
             ("Дати", ", ".join(dates[:6]) or "—", False),
             ("МКБ", ", ".join(icd) or "—", False)]
    return "<div class='kv-grid'>" + "".join(
        f"<div class='kv'><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}"
        + (" <span class='badge warn'>проверка</span>" if rev else "") + "</div></div>"
        for k, v, rev in items) + "</div>"


def quality_cards(q: dict, ocr_review: bool = False) -> str:
    if not q:
        return "<p class='muted small'>Няма измерено качество.</p>"
    ok, reasons = quality.verdict(q)
    contrast = q.get("contrast", 99)
    local = q.get("local_contrast", "—")
    contrast_hint = "нисък" if isinstance(contrast, (int, float)) and contrast < 24 else "високо е добре"
    local_hint = ("нисък за текст" if isinstance(local, (int, float)) and local < 6
                  else ("важно за текст" if isinstance(local, (int, float)) else "няма данни"))
    items = [("Острота", q.get("blur"), "високо е добре"),
             ("Яркост", q.get("brightness"), "50–240"),
             ("Контраст", contrast, contrast_hint),
             ("Локален контраст", local, local_hint),
             ("Площ на листа", f"{q.get('page_area', 0) * 100:.0f}%", "колко от кадъра е листът"),
             ("Отблясък", f"{q.get('glare', 0) * 100:.0f}%", "под 25%")]
    cards = "".join(f"<div class='q'><div class='n'>{esc(v)}</div><div class='l'>{esc(k)}</div>"
                    f"<div class='small muted'>{esc(h)}</div></div>" for k, v, h in items)
    if ocr_review:
        extra = f" · технически: {esc(', '.join(reasons))}" if reasons else ""
        note = ("<span class='badge warn'>OCR изисква проверка</span> "
                f"<span class='small muted'>техническите метрики не гарантират правилен OCR{extra}</span>")
    elif ok:
        note = "<span class='badge ok'>техническите метрики са в норма</span>"
    else:
        note = f"<span class='badge warn'>внимание: {esc(', '.join(reasons))}</span>"
    return f"<div class='toolbar'><span class='muted small'>Технически метрики от снимката.</span>" \
           f"<div class='spacer'></div>{note}</div><div class='quality-grid'>{cards}</div>"


def document_page(user, doc, fields: dict, q: dict, text: str, flash: str = "") -> str:
    poll = ""
    if doc["status"] == "processing":
        poll = """
<script>
const docId = __ID__;
async function poll(){
  try {
    const r = await fetch('/api/document/' + docId);
    const j = await r.json();
    if (j.status && j.status !== 'processing') { location.reload(); return; }
  } catch (e) {}
  setTimeout(poll, 1800);
}
setTimeout(poll, 1200);
</script>""".replace("__ID__", str(doc["id"]))
    if fields:
        fh = fields_cards(fields)
    elif doc["status"] == "done":
        fh = "<p class='muted' style='margin-top:14px'>Няма извлечени полета. Виж текста по-долу.</p>"
    else:
        fh = "<p class='muted' style='margin-top:14px'>Полетата още се извличат.</p>"
    body = f"""
    <p><a href='/documents'>← Документи</a></p>
    <div class='toolbar'>
      <div><h1 style='margin:0'>Документ #{doc['id']}</h1>
        <div class='muted small'>{esc(doc['original_name'])} · качен {esc((doc['created_at'] or '')[:16].replace('T', ' '))}</div></div>
      <div class='spacer'></div>{badge(doc['review'], doc['status'])}
    </div>
    <div class='card'>
      <div class='patient-head'>
        <div class='avatar'>{esc(initials(doc['patient_name'] or '?'))}</div>
        <div><h2 style='margin:0'>{esc(doc['patient_name'] or 'Пациент —')}</h2>
          <div class='muted small'>Специалност: <b>{esc(doc['specialty'] or '—')}</b></div></div>
      </div>
      {('<div class="err" style="margin-top:14px">OCR грешка. Виж server лога.</div>') if doc['status'] == 'error' else ''}
      {fh}
    </div>
    <div class='card'><h2>Технически метрики на снимката</h2>{quality_cards(q, bool(doc['review']))}</div>
    <div class='card'><h2>Разчетен текст <span class='muted small'>(ЕГН е скрито)</span></h2>
      <pre>{esc(text)}</pre></div>
    {poll}"""
    return layout(user, f"Документ #{doc['id']}", body, "documents", flash)


def search_page(user, patient, docs, masked: str, msg: str = "", denied: bool = False) -> str:
    if patient is None:
        result = f"<div class='card'><p>{esc(msg or 'Няма пациент с това ЕГН.')}</p></div>"
    elif denied:
        result = "<div class='card'><p class='err'>Няма достъп до този пациент.</p></div>"
    else:
        result = (f"<div class='card'><div class='patient-head'><div class='avatar'>{esc(initials(patient['display_name'] or '?'))}</div>"
                  f"<div><h2 style='margin:0'>{esc(patient['display_name'] or 'Пациент без име')}</h2>"
                  f"<div class='muted small'>ЕГН: {esc(masked)}</div></div></div>"
                  f"<h2 style='margin-top:18px'>Документи</h2>{docs_table(docs)}</div>")
    body = f"""<p><a href='/documents'>← Документи</a></p><h1>Търсене по ЕГН</h1>
    <div class='card'><form method='post' action='/search' class='form-row'>
      <div><label>ЕГН</label><input type='text' name='egn' maxlength='14' inputmode='numeric' required></div>
      <button class='btn' type='submit'>{ICON_SEARCH} Търси</button></form></div>{result}"""
    return layout(user, "Търсене", body, "documents")


def audit_page(user, rows) -> str:
    trs = "".join(
        f"<tr><td class='muted small'>{esc((r['ts'] or '')[:19].replace('T', ' '))}</td>"
        f"<td>{esc(r['actor'] or '—')}</td><td><b>{esc(r['action'])}</b></td>"
        f"<td>{esc(r['patient_name'] or '—')}</td><td>{esc(r['document_id'] or '—')}</td>"
        f"<td class='muted small'>{esc(r['ip'] or '')}</td><td class='muted small'>{esc(r['detail'] or '')}</td></tr>"
        for r in rows)
    body = ("<h1>Одит</h1><p class='sub'>Само администратор. Append-only; ЕГН не влиза в одита.</p>"
            "<div class='card'><div class='table-wrap'><table><thead><tr><th>Време</th><th>Кой</th><th>Действие</th>"
            "<th>Пациент</th><th>Документ</th><th>IP</th><th>Детайл</th></tr></thead><tbody>"
            + trs + "</tbody></table></div></div>")
    return layout(user, "Одит", body, "audit")


def redact_egn(text: str, egn: str) -> str:
    digits = "".join(c for c in (egn or "") if c.isdigit())
    if len(digits) != 10:
        return text
    pat = r"(?<!\d)" + r"[\s|.\-]*".join(re.escape(c) for c in digits) + r"(?!\d)"
    return re.sub(pat, "[ЕГН]", text)


def clean_fields(fields: dict, egn: str | None) -> dict:
    f = json.loads(json.dumps(fields or {}, ensure_ascii=False))
    e = f.get("egn") or {}
    f["egn"] = {"value": dbmod.mask_egn(egn), "masked": True, "review": bool(e.get("review")),
                "confidence": e.get("confidence")}
    f.pop("needs_review", None)
    return f


def process_document(doc_id: int, path: str, user_id: int, ip: str) -> None:
    try:
        q = quality.measure(path)
        qok, qreasons = quality.verdict(q)
        res = ocr_service.process(path)
        egn = res.get("egn")
        text = redact_egn(res.get("text", ""), egn) if egn else res.get("text", "")
        fields = clean_fields(res.get("fields") or {}, egn)
        patient_id = None
        if egn:
            try:
                token = dbmod.patient_token(egn)
                patient_id = DB.get_or_create_patient(token, res.get("name") or "")
                DB.grant_access(user_id, patient_id)
            except ValueError:
                patient_id = None
        review = bool(res.get("review") or not qok)
        DB.update_document(doc_id, patient_id=patient_id, status="done",
                           ocr_text_redacted=text,
                           fields_json=json.dumps(fields, ensure_ascii=False),
                           specialty=res.get("specialty"), review=1 if review else 0,
                           quality_json=json.dumps(q, ensure_ascii=False) if q else None,
                           processed_at=dbmod.iso())
        detail = f"egn={dbmod.mask_egn(egn)}; quality={','.join(qreasons) if qreasons else 'ok'}"
        DB.audit(user_id, "ocr_done", patient_id, doc_id, ip, detail)
    except Exception as e:
        traceback.print_exc()
        DB.update_document(doc_id, status="error", review=1, processed_at=dbmod.iso())
        DB.audit(user_id, "ocr_error", None, doc_id, ip, f"{type(e).__name__}: {str(e)[:200]}")


class Handler(BaseHTTPRequestHandler):
    server_version = "MedDocs/0.2"

    def log_message(self, fmt, *args):
        print(f"{self.client_address[0]} {fmt % args}", flush=True)

    def _cookie_token(self):
        raw = self.headers.get("Cookie") or ""
        for part in raw.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "sid":
                return v
        return None

    def _user(self):
        token = self._cookie_token()
        return DB.get_session(token) if token else None

    def _send(self, status, body: bytes, content_type: str, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _html(self, text: str, status=200, headers=()):
        self._send(status, text.encode("utf-8"), "text/html; charset=utf-8", headers)

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _redirect(self, where: str, headers=()):
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("твърде голяма заявка")
        return self.rfile.read(n)

    def _require(self):
        u = self._user()
        if u is None:
            self._redirect("/login")
            return None
        return u

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/health":
                return self._json({"ok": True, "app": "meddocs", "db": os.path.basename(DB.path)})
            if path.startswith("/static/"):
                return self._static(path)
            if path in ("/", "/login"):
                u = self._user()
                if u is not None:
                    return self._redirect("/documents")
                return self._html(login_page())
            if path == "/documents":
                u = self._require()
                if u is None:
                    return
                return self._html(dashboard_page(u, DB.list_documents(u), DB.stats(u)))
            if path == "/capture":
                u = self._require()
                if u is None:
                    return
                return self._html(capture_page(u))
            if path.startswith("/documents/"):
                u = self._require()
                if u is None:
                    return
                try:
                    doc_id = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    return self._html(layout(u, "Грешка", "<div class='card'>Невалиден документ.</div>", "documents"), 404)
                doc = DB.get_document(doc_id)
                if doc is None:
                    return self._html(layout(u, "Грешка", "<div class='card'>Няма такъв документ.</div>", "documents"), 404)
                if not DB.can_view(u, doc):
                    return self._html(layout(u, "Забранено", "<div class='card'>Няма достъп.</div>", "documents"), 403)
                DB.audit(u["id"], "view", doc["patient_id"], doc["id"], self.client_address[0], "")
                try:
                    fields = json.loads(doc["fields_json"] or "{}")
                    q = json.loads(doc["quality_json"] or "{}")
                except Exception:
                    fields, q = {}, {}
                return self._html(document_page(u, doc, fields, q, doc["ocr_text_redacted"] or ""))
            if path == "/audit":
                u = self._require()
                if u is None:
                    return
                if u["role"] != "admin":
                    return self._html(layout(u, "Забранено", "<div class='card'>Само администратор.</div>", "documents"), 403)
                return self._html(audit_page(u, DB.list_audit()))
            if path.startswith("/api/document/"):
                u = self._user()
                if u is None:
                    return self._json({"error": "unauthorized"}, 401)
                try:
                    doc_id = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    return self._json({"error": "bad id"}, 400)
                doc = DB.get_document(doc_id)
                if doc is None or not DB.can_view(u, doc):
                    return self._json({"error": "not found"}, 404)
                try:
                    fields = json.loads(doc["fields_json"] or "{}")
                    q = json.loads(doc["quality_json"] or "{}")
                except Exception:
                    fields, q = {}, {}
                return self._json({"id": doc["id"], "status": doc["status"], "specialty": doc["specialty"],
                                   "review": bool(doc["review"]), "fields": fields, "quality": q,
                                   "text": doc["ocr_text_redacted"] or ""})
            if path == "/api/me":
                u = self._user()
                if u is None:
                    return self._json({"error": "unauthorized"}, 401)
                return self._json({"username": u["username"], "role": u["role"], "display_name": u["display_name"]})
            return self._html(layout(self._user(), "404", "<div class='card'>Няма такава страница.</div>"), 404)
        except Exception as e:
            traceback.print_exc()
            return self._html(layout(self._user(), "Грешка", f"<div class='card err'>{esc(e)}</div>"), 500)

    def _static(self, path):
        name = os.path.basename(path)
        p = os.path.join(STATIC, name)
        ext = os.path.splitext(name)[1].lower()
        if ext not in CONTENT_TYPES or not os.path.isfile(p):
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        with open(p, "rb") as f:
            data = f.read()
        return self._send(200, data, CONTENT_TYPES[ext], [("Cache-Control", "public, max-age=3600")])

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/login":
                return self._login()
            if path == "/logout":
                return self._logout()
            if path == "/upload":
                return self._upload()
            if path == "/search":
                return self._search()
            return self._html(layout(self._user(), "404", "<div class='card'>Няма такава страница.</div>"), 404)
        except Exception as e:
            traceback.print_exc()
            return self._html(layout(self._user(), "Грешка", f"<div class='card err'>{esc(e)}</div>"), 500)

    def _login(self):
        form = parse_qs((self._body() or b"").decode("utf-8", "replace"))
        username = (form.get("username") or [""])[0].strip()
        password = (form.get("password") or [""])[0]
        user = DB.get_user_by_name(username) if username else None
        if user is None or not dbmod.verify_password(password, user["password_hash"]):
            DB.audit(None, "login_failed", None, None, self.client_address[0], detail=username[:50])
            return self._html(login_page("Грешно потребителско име или парола."), 401)
        token = DB.create_session(user["id"], hours=SESSION_HOURS)
        DB.audit(user["id"], "login", None, None, self.client_address[0], "")
        return self._redirect("/documents", headers=[
            ("Set-Cookie", f"sid={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={SESSION_HOURS*3600}")])

    def _logout(self):
        u = self._user()
        token = self._cookie_token()
        if token:
            DB.delete_session(token)
        if u is not None:
            DB.audit(u["id"], "logout", None, None, self.client_address[0], "")
        return self._redirect("/login", headers=[("Set-Cookie", "sid=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0")])

    def _upload(self):
        u = self._require()
        if u is None:
            return
        try:
            body = json.loads((self._body() or b"{}").decode("utf-8", "replace"))
        except Exception:
            return self._json({"error": "невалиден JSON"}, 400)
        raw_b64 = str(body.get("data") or "")
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(raw_b64, validate=False)
        except Exception:
            return self._json({"error": "невалиден файл"}, 400)
        if not raw or len(raw) > MAX_IMAGE:
            return self._json({"error": "файлът е празен или твърде голям"}, 400)
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(raw))
            fmt = (im.format or "").upper()
            im.verify()
        except Exception:
            return self._json({"error": "това не е поддържана снимка"}, 400)
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(fmt)
        if not ext:
            return self._json({"error": f"неподдържан формат: {fmt or '?'}"}, 400)
        os.makedirs(STORAGE, exist_ok=True)
        name = f"{os.urandom(16).hex()}{ext}"
        path = os.path.join(STORAGE, name)
        with open(path, "wb") as f:
            f.write(raw)
        digest = hashlib.sha256(raw).hexdigest()
        original = os.path.basename(str(body.get("filename") or f"upload{ext}"))[:120]
        doc_id = DB.create_document(u["id"], original, path, digest)
        DB.audit(u["id"], "upload", None, doc_id, self.client_address[0], detail=f"sha256={digest[:16]}")
        threading.Thread(target=process_document, args=(doc_id, path, u["id"], self.client_address[0]),
                         daemon=True).start()
        return self._json({"id": doc_id})

    def _search(self):
        u = self._require()
        if u is None:
            return
        form = parse_qs((self._body() or b"").decode("utf-8", "replace"))
        egn = (form.get("egn") or [""])[0].strip()
        digits = "".join(c for c in egn if c.isdigit())
        if len(digits) != 10:
            return self._html(search_page(u, None, [], "", "ЕГН трябва да е 10 цифри."), 400)
        token = dbmod.patient_token(digits)
        patient = DB.get_patient_by_token(token)
        DB.audit(u["id"], "search", patient["id"] if patient else None, None,
                 self.client_address[0], detail=f"last4={digits[-4:]}")
        if patient is None:
            return self._html(search_page(u, None, [], "", "Няма пациент с това ЕГН."))
        if not DB.can_access(u, patient["id"]):
            DB.audit(u["id"], "search_denied", patient["id"], None, self.client_address[0],
                     detail=f"last4={digits[-4:]}")
            return self._html(search_page(u, patient, [], dbmod.mask_egn(digits), denied=True), 403)
        return self._html(search_page(u, patient, DB.list_patient_documents(patient["id"]),
                                      dbmod.mask_egn(digits)))


def main():
    global DB, STORAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=os.environ.get("MEDICAL_DB", dbmod.DEFAULT_DB))
    ap.add_argument("--storage", default=os.environ.get("MEDICAL_STORAGE", STORAGE))
    a = ap.parse_args()
    STORAGE = a.storage
    os.makedirs(STORAGE, exist_ok=True)
    DB = dbmod.Database(a.db)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"MedDocs: http://{a.host}:{a.port}  DB={a.db}  storage={STORAGE}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
