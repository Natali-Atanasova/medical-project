# Локално приложение (MVP база)

Това е **основата на реалното приложение**, не финален продукт. Работи локално, без облак:

- вход с потребител/парола и роли (`admin`, `doctor`);
- качване на снимка → OCR → извлечени полета → преглед/`review`;
- търсене по ЕГН **без ЕГН в базата** — пази се `HMAC-SHA256(ключ, ЕГН)` като `patient.token`;
- достъп само до своите пациенти (admin вижда всички);
- append-only одит на вход, качване, преглед, търсене (SQLite тригери);
- SQLite + локална папка за снимки; без външни услуги.

## Стартиране

От `Medical Project`:

```
& ".\.venv-ocr\Scripts\python.exe" -m app.seed
& ".\.venv-ocr\Scripts\python.exe" -m app.server --port 8765
```

Отвори <http://127.0.0.1:8765>.

Демо потребители:

| Потребител | Парола | Роля |
|---|---|---|
| `doctor` | `doctor12345` | лекар, има достъп до демо пациента |
| `admin` | `admin12345` | администратор, вижда одита и всички |

Демо ЕГН за търсене: `9110063623` (синтетично). Показва се като `******3623`.

За качване избери снимка от `data/synthetic/photo/` (синтетична, без истински данни).

## Как работи

```
app/
├─ server.py      HTTP (stdlib) + страници + upload/search/audit
├─ db.py          SQLite схема, HMAC токен, пароли, сесии, одит
├─ ocr_service.py OCR мост (DocumentOCR + fields.py + classify.py)
├─ seed.py        демо потребители/пациент
└─ tests/         тестове на базата и сигурността
```

- **Пароли:** PBKDF2-SHA256, 200 000 итерации, сол; не се пазят в явен вид.
- **Сесии:** случаен токен в `sessions`, HttpOnly cookie, 8 часа.
- **ЕГН:** влиза само в `HMAC(ключ, ЕГН)`; ключът е `app/.hmac_key` или env `MEDICAL_HMAC_KEY`.
  В `documents.ocr_text_redacted` ЕГН е заменено с `[ЕГН]`; в `fields_json` стои само маскирано.
- **Одит:** `audit` таблица; `UPDATE/DELETE` се блокират от тригери.
- **Файлове:** `app/storage/<random>.<ext>`; достъп само през проверка на документа.
- **OCR:** `DocumentOCR(use_cls=False)`; фонова нишка; статус `processing`/`done`/`error`.
  Специалност: ML моделът от `results/classification_v3/`, ако sklearn/joblib е наличен; иначе МКД правилото.
- **Качество на снимката:** технически метрики (Laplacian, яркост, глобален/локален контраст, площ, отблясък).
  Те **не** са гаранция за правилен OCR; при `review` UI-ят казва „OCR изисква проверка“, а не „добро качество“.

## Тестове

```
python -m unittest app.tests.test_base
```

Тестват: HMAC токен ≠ ЕГН, пароли, достъп лекар/админ, append-only одит, документи, липса на ЕГН в базата.

## Backend contract (v0.2)

Това е стабилната граница между UI и OCR; OCR може да се подобрява, без да се пипа UI/базата.

| Метод | Път | Тяло/отговор |
|---|---|---|
| POST | `/login` | form `username,password` → 303 + `sid` cookie |
| POST | `/logout` | → 303, изтрива сесия |
| POST | `/upload` | JSON `{filename, data:base64}` → `{id}`; OCR е фонова |
| GET | `/api/document/<id>` | `{id,status,specialty,review,fields,quality,text}` |
| POST | `/search` | form `egn` → HTML резултат; ЕГН не се пази |
| GET | `/documents` | dashboard (docs + stats) |
| GET | `/capture` | live camera UI |
| GET | `/audit` | admin, append-only одит |

`fields` е резултатът на `fields.py`: `egn` (маскирано), `sheet_no`, `dates`, `icd`; `quality` е
`{blur, brightness, contrast, page_area, glare}`. `status`: `processing|done|error`; `review` е 0/1.

Схема: `users`, `sessions`, `patients(token=HMAC)`, `access`, `documents(quality_json)`, `audit`.
`patient.token = HMAC-SHA256(key, EGN)`; няма колона за ЕГН.

## SQLite или Postgres?

- **SQLite** (сега): един файл, нула конфигурация, идеален за локален MVP и един лекар. Един писател;
  няма мрежови потребители, репликация, централизирани роли/backup.
- **Postgres** (за реална клиника/болница): отделен сървър, много едновременни потребители, роли и права,
  репликация, backup, connection pooling, разширения. За multi-tenant/НЗИС интеграция се сменя слоят
  `app/db.py`; SQL е почти преносим.

Практически: остани на SQLite за демото; при 5+ лекари/едновременна употреба или централен сървър → Postgres.

## Ограничения (важно)

Това е **локална MVP база**:

- без TLS, CSRF токени, rate limiting и резервни копия;
- снимките се пазят неcryptирани на диска; ключът за HMAC е локален файл;
- SQLite е единичен сървър, не production база;
- няма интеграция с НЗИС, e-подпис, MDR/AI Act документация, DPIA;
- качвай само синтетични или собствени тестови данни; истинските документи от `data/real_documents` не влизат в приложението.

Следваща стъпка към реален продукт: Postgres + обектно хранилище, TLS, Key Vault/HSM за HMAC ключа,
CSRF/rate limit, backup, роли/делегиране, одит експорт, DPIA и правен преглед.
