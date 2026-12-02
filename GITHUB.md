# GitHub — как да качиш този проект

Локалното repo вече е създадено и има commit. За да го качиш в твоя GitHub:

1. Отвори <https://github.com/new>, създай **празно** repository (без README, без .gitignore).
2. Копирай HTTPS адреса, напр. `https://github.com/Natali-Atanasova/medical-project.git`.
3. В `Medical Project`:

```
git remote add origin https://github.com/<твоя-потребител>/<repo>.git
git branch -M main
git push -u origin main
```

При `push` Git Credential Manager ще отвори прозорец за вход в GitHub (или поискай Personal Access Token с `repo` права).
**Не ми пращай парола/токен в чата.** Ако добавиш `origin` и си се удостоверил на тази машина, мога да пусна `git push` вместо теб.

## Какво НЕ влиза в repo

`.gitignore` пази извън git:

- `data/real_documents/` — истински здравни данни;
- `data/real_photos/` — снимки/тестове (големи);
- `data/synthetic/` — генерираният набор (регенерира се; ~2.3 GB);
- `archive/`, `models/`, `tessdata/`, `tools/PaddleOCR/`, `.venv-*/`, `output/`;
- `app/app.db`, `app/.hmac_key`, `app/storage/` — локална база/ключ/качени снимки.

Това е нарочно: repo-то съдържа кода, документацията, приложението, тестовете и отчетите, не личните/големите данни.
