# Дообучаване на PP-OCRv5 (кирилица) с нашите данни, на GTX 1650

> **Обновено 12.11.2026:** обучението е направено (10 епохи, 89 630 стъпки, ~58 ч, 98.01% синтетична точност), но моделът е **отхвърлен**. Подобрява общия CER (10.4% срещу 11.5%), но влошава критичните полета: ЕГН 80% срещу 82%, № лист 94% срещу 97%, пълен успех 75% срещу 81%, ключови полета на 6-те документа 83% срещу 93%. Причината е синтетично-реалната разлика, не недостиг на епохи.
> Междувременно pipeline-ът беше поправен (изключен text-line класификатор + точни полета) и **без ново обучение** дава 6.3% CER (с поправения GT), 87.1% ЕГН, 99.3% № лист на снимките и 93% полета на документите. Виж README.
> **Не пускай същото обучение отново.** Първо оправи генератора/данните и пази отделен held-out тест; едва тогава ново обучение (при нужда и на Kaggle с по-голям модел).
>
> **Решение 12.11.2026:** засега **без ново обучение и без Kaggle**. Base + без line-cls + второ мнение по ЕГН (същият дообучен четец) дава **83% автоматично свързване при 100% точност** (ЕГН auto 85%; виж README/FUSION.md). Като основен четец моделът е отхвърлен, но като второ мнение по ЕГН е полезен. Kaggle има смисъл само ако след поправяне на данните и field-specific re-OCR все още трябва по-голям/специализиран модел, обучен върху реални фото-кропове и проверен на отделен непокътнат тест.
>
> **Поправки в генераторите:** v2 долният ред „Лекар: …“ вече влиза в GT; v3 — seed на `np.random`, непрепокриващи се „дата/час“, непреливащ се епикризен ред, подпис под текста, `pii.uin`; export-ът пропуска частично извън-кадърни редове. **Единственият набор е `data/synthetic`** (3000 v3-fixed, 1.31 GB, с export). Старите v2/v3 копия са в `archive/legacy_data` и не се ползват. Остават content-realism забележки (advice pool за гастро/невро, алергия/терапия) — advice е поправен в кода за следващо генериране, но не в този набор.

Цел: по-добро четене на **цифри в квадратчета**, бланки МЗ-НЗОК и епикризи, и по-малко бъркане на
латиница с кирилица (сега моделът чете „прием“ като „priem“, „МКБ“ като „MK5“).
Проверката е винаги върху **истинските** снимки (`data/real_photos/test_set`) и документи (`data/real_documents`).

## Какво е готово и проверено (1.11.2026)

| Стъпка | Състояние |
|---|---|
| Данни `data/synthetic` (3000 v3-fixed документа, единственият набор) | ✅ |
| Експорт за PaddleOCR от `data/synthetic` | ✅ 173 217 реда за обучение, 19 146 за проверка; 17 446 дълги реда без сигурно рязане |
| Всички символи са в речника на модела (850 символа) | ✅ 0 липсващи |
| Редове над 25 символа срязани между думите (виж по-долу) | ✅ 0 реда над 25 |
| `configs/rec_bg_finetune.yml` | ✅ |
| Пробно обучение (CPU, 15 документа): зареждане на данните, стъпки, оценка, запис | ✅ работи |
| Износ → ONNX → зареждане в RapidOCR → `ocr_pipeline` → `evaluate_ocr` | ✅ цялата верига работи |
| Обучение на видеокартата | ✅ направено, моделът е **отхвърлен** (виж бележката горе) |

### Важна находка: дългите редове
Официалната конфигурация има `max_text_length: 25` и картинки 48×320. Редове с повече от 25 символа
PaddleOCR **ги изхвърля мълчаливо** — при нас това бяха около половината редове (медиана 27 символа).
`export_paddle_data.py` ги реже на парчета ≤ 25 символа точно между думите: интервалите се търсят на
**чистия** лист (там са точни), броят им трябва да съвпада точно с интервалите в текста, после парчетата се
пренасят върху снимката. Проверка с текущия модел: парчетата се четат с 3.2% грешка срещу 6.1% за целите
редове, т.е. срязването е вярно. 10% от дългите редове нямат сигурно място за рязане и не се ползват.

## 0. Подготовка (веднъж)

PaddleOCR трябва да е в `Medical Project\tools\PaddleOCR`. Най-лесно — свали го наново (сегашното копие в
`C:\WINDOWS\system32\PaddleOCR-3.5` е в системна папка и може да се изтрие):
```
cd "$HOME\Desktop\Medical Project"
git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git tools\PaddleOCR
```
(Проверено с версия dab3fe3 от 1.11.2026.)

Отделна среда за обучение (Python 3.12):
```
py -3.12 -m venv .venv-paddle
& ".\.venv-paddle\Scripts\python.exe" -m pip install setuptools
& ".\.venv-paddle\Scripts\python.exe" -m pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
& ".\.venv-paddle\Scripts\python.exe" -m pip install -r tools\PaddleOCR\requirements.txt
& ".\.venv-paddle\Scripts\python.exe" -m pip install "paddle2onnx>=2" onnx
& ".\.venv-paddle\Scripts\python.exe" -c "import paddle; paddle.utils.run_check()"
```
- `setuptools` е **задължителен**: без него `import paddle` гърми на Python 3.12 (проверено).
- Последният ред трябва да каже, че PaddlePaddle работи с видеокартата. CUDA 11.8 иска драйвер NVIDIA ≥ 452.39.

Предварително обучените тегла (официални):
```
mkdir models\pretrained
Invoke-WebRequest https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/cyrillic_PP-OCRv5_mobile_rec_pretrained.pdparams -OutFile models\pretrained\cyrillic_PP-OCRv5_mobile_rec_pretrained.pdparams
```

## 1. Данни — ГОТОВО

Вече са направени. Само ако смениш генератора и трябва наново:
```
& ".\.venv-ocr\Scripts\python.exe" export_paddle_data.py --data data/synthetic --budget 600
```
(`--budget` = секунди на порция; при код 3 го пусни пак — продължава откъдето е спрял.
За нов експорт първо изтрий `data/synthetic/rec_crops`.)

## 2. Обучение

```
& ".\.venv-paddle\Scripts\python.exe" tools\PaddleOCR\tools\train.py -c configs\rec_bg_finetune.yml
```
- 10 епохи, ~6 400 стъпки на епоха (партида 32). Времето на GTX 1650 не е измерено — очаквам няколко часа.
- В началото трябва да пише `load pretrain successful from ./models/pretrained/...`. Ако пише `train from scratch` —
  теглата не са намерени: **спри** (без тях обучението трае дни и резултатът е лош).
- `out of memory` → добави `-o Train.sampler.first_bs=16 Train.loader.batch_size_per_card=16`
- Зависва при старт (Windows) → добави `-o Train.loader.num_workers=0 Eval.loader.num_workers=0`
- Прекъснато → продължава с `-o Global.checkpoints=./output/rec_bg/latest`
- `acc` в лога е точно познати цели редове от синтетичната проверка. Важна е проверката в стъпка 4, не това число.

## 3. Превръщане в ONNX

```
& ".\.venv-paddle\Scripts\python.exe" tools\PaddleOCR\tools\export_model.py -c configs\rec_bg_finetune.yml -o Global.pretrained_model=./output/rec_bg/best_accuracy Global.save_inference_dir=./models/rec_bg_infer
& ".\.venv-paddle\Scripts\paddle2onnx.exe" --model_dir models\rec_bg_infer --model_filename inference.json --params_filename inference.pdiparams --save_file models\rec_bg.onnx
```
Предупреждението `Could not automatically install required module: onnx_graphsurgeon` е безобидно (файлът се записва).

## 4. Проверка (задължителна)

```
# 147-те истински снимки със стария и с новия четец
& ".\.venv-ocr\Scripts\python.exe" ocr_pipeline.py --test-set data/real_photos/test_set
& ".\.venv-ocr\Scripts\python.exe" ocr_pipeline.py --test-set data/real_photos/test_set --rec-model models/rec_bg.onnx
& ".\.venv-ocr\Scripts\python.exe" evaluate_ocr.py real
# 6-те истински документа
& ".\.venv-ocr\Scripts\python.exe" evaluate_real_documents.py --rec-model models/rec_bg.onnx
```
И двете могат да се прекъснат и пуснат пак. Резултатите: `results/ocr_evaluation/OCR_REAL.md` и
`data/real_documents/ocr_results/REAL_DOCUMENTS.md` (там има лични данни — остава локално).

Новият модел се приема **само ако** е по-добър от сегашния (`ocr_pipeline + сливане`: CER 11.5%, ЕГН 82%,
№ лист 97%, пълен успех 81%; документи: 93% полета) и на снимките, **и** на документите.
**Резултат 12.11.2026: не е приет** — ЕГН 80%, № лист 94%, пълен 75%, документи 83% (виж бележката горе).
Ако е по-добър на синтетичните, но по-лош на истинските, синтетичните данни го учат на грешни неща —
връщаме се към генератора, не пипаме тестовете.
