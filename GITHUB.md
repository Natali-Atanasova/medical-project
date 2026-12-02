# GitHub

Repo: **https://github.com/Natali-Atanasova/medical-project**

Локалното repo е свързано с `origin`; клонът `main` е качен.

```
git status
git log --oneline -3
git remote -v
```

## Следващи промени

```
git add -A
git commit -m "описание"
git push
```

Git Credential Manager е настроен на тази машина; при нужда ще поиска вход в GitHub.
**Не ми пращай парола/токен в чата.**

## Какво НЕ влиза в repo

`.gitignore` пази извън git:

- `data/real_documents/` — истински здравни данни;
- `data/real_photos/` — снимки/тестове (големи);
- `data/synthetic/` — генерираният набор (~2.3 GB; регенерира се);
- `archive/`, `models/`, `tessdata/`, `tools/PaddleOCR/`, `.venv-*/`, `output/`;
- `app/app.db`, `app/.hmac_key`, `app/storage/` — локална база/ключ/качени снимки.

Repo-то съдържа кода, документацията, приложението, тестовете и отчетите — не личните/големите данни.

## Важно за „hosting“

GitHub Pages е само за статични файлове. Това приложение е Python сървър + OCR + SQLite, така че
**не може да работи на GitHub Pages**. Кодът е hosted в GitHub; работещото приложение е локално
(`http://127.0.0.1:8765`). За публичен demo трябва Render/Railway/Fly.io/VPS + Docker, HTTPS и
само синтетични данни; с истински здравни данни — не публично.
