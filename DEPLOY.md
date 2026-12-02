# Публичен demo

## GitHub Pages — статичен UI demo

<https://natali-atanasova.github.io/medical-project/>

Работи без сървър: dashboard, примерен документ, търсене, одит и **live camera + blur/frame detection**
в браузъра. OCR/качването не работят на Pages (няма Python backend); за тях ползвай Codespaces/Render.
Всички данни в demo са синтетични.

## Кратко: какво GitHub може и какво не

- **GitHub repository** — кодът е публичен: <https://github.com/Natali-Atanasova/medical-project>.
- **GitHub Pages** — само статични файлове. Това приложение е Python + OCR + SQLite, така че
  **не може да работи на GitHub Pages**.
- **GitHub Codespaces** — GitHub-hosted среда, в която пълното приложение работи; достъпна е с GitHub профил.
- **Render / Docker host** — препоръчаният начин за постоянен публичен URL от това repo.

## Render (препоръчано за постоянен URL)

1. Влез в <https://render.com> (има безплатен план).
2. **New → Blueprint**, свържи GitHub repo `Natali-Atanasova/medical-project`.
3. Render ще прочете [`render.yaml`](render.yaml) и ще build-не [`Dockerfile`](Dockerfile).
4. След deploy: публичен HTTPS URL; `/health` трябва да върне `{"ok": true}`.

Бележки:

- Безплатният Render има ~512 MB RAM; OCR на голяма снимка може да е бавна/OOM. Ако това се случи:
  Render Starter или **Hugging Face Spaces** (Docker, повече RAM/CPU) е по-добре.
- DB и качените снимки са ефимерни (ресет при restart); това е demo, не продукция.
- `MEDICAL_HMAC_KEY` се генерира от Render; при restart токените се сменят.
- HTTPS е задължителен за live camera; Render го дава.

## GitHub Codespaces (пълно приложение, GitHub-hosted)

Отвори:

**https://codespaces.new/Natali-Atanasova/medical-project**

- Изчакай `pip install` и `python -m app.seed` (postCreate).
- Порт **8765** се отваря автоматично; ако не — Ports → 8765 → Open in Browser.
- За да е достъпно за други: Ports → 8765 → Visibility → **Public**.
- Codespace-ът спи/спира; това е временен demo URL, не постоянен сайт.

## Hugging Face Spaces (алтернатива за OCR)

Създай Docker Space, качи repo-то (или го свържи с GitHub), задай `app_port: 8765` в Space README.
Повечето RAM/CPU от Render free; подходящо за OCR demo.

## Данни и поверителност

- Публичният demo използва **синтетични** документи; seed-ът създава демо потребители и пациент.
- **Не качвай истински медицински документи** в публичен demo, дори с съгласие: публичен URL + здравни
  данни е риск, който съгласието не премахва напълно. Истинските 4–5 документа остават локални/private.
- `data/real_documents/` е в `.gitignore` и не влиза в Docker образа.

## Локално

```
& ".\.venv-ocr\Scripts\python.exe" -m app.seed
& ".\.venv-ocr\Scripts\python.exe" -m app.server --port 8765
```

<http://127.0.0.1:8765> · `doctor` / `doctor12345` · `admin` / `admin12345` · демо ЕГН `9110063623`.
