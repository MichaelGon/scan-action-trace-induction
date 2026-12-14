# От команды к последовательности действий

У команды `walk left twice` порядок действий можно записать индексами слов `2 1 2 1`. Эту последовательность можно перенести на `run right twice`, когда значения отдельных слов уже известны. Здесь разметка состоит из пар «команда → действия». Программа сама восстанавливает соответствия слов и действий, шаблоны и правила их объединения.

Полный разбор экспериментов находится в [отчёте](report/report.pdf). В репозитории есть код, данные, сохранённые веса и прогнозы.

## Быстрый запуск

Пример показывает, какие позиции команды модель использует для получения действий.

```bash
git clone https://github.com/MichaelGon/scan-action-trace-induction.git
cd scan-action-trace-induction
python3 explain.py --split mcd1 "jump around left thrice after run left"
```

## Результаты

- **34 752 совпадения из 34 752** на 11 официальных разбиениях SCAN. На MCD1 и MCD3 результат падает до 49,76% и 47,56% при отключении извлечения частей из составных обучающих примеров.
- **100% на всех трёх тестах MCD при 64 случайно выбранных парах**, десять отборов на сплит. Маски позиций позволяют восстановить порядок двух клауз из составной команды, даже если отдельно клаузы не встретились. На первых пяти отборах заново обучены грамматики NQG и CSL по авторскому коду. Из 15 парных сравнений модель выше границы NQG в 14 и границы CSL во всех 15. Для 418 пар, выбранных по покрытию, преимущество на MCD1 и MCD3 сохраняется даже при идеальном запасном декодере NQG. Полная сетка и условия в §6 отчёта.
- **Те же 1 000 тестовых строк на сплит, что у MC².** Модель с 64 парами получила 1 000/1 000 в каждом запуске. Лучшие опубликованные значения MC² на этих запросах — 82,4%, 94,9% и 67,1%. В MC² подсказки подбираются для каждого запроса, здесь одна модель обучается на сплит. [Таблица 3 Xu et al.](https://aclanthology.org/2025.findings-emnlp.406.pdf#page=6)
- **7 706 точных деревьев из 7 706 на восстановленном zero-shot тесте sDTM.** Редкий глагол целиком удержан до теста, а словарь действий общий со входом. Лучший опубликованный результат для того же формата LAUD — 98%. Исходные индексы валидации sDTM недоступны, подвыборка восстановлена по описанному в статье протоколу. [Таблица 3 Soulos et al.](https://proceedings.neurips.cc/paper_files/paper/2024/file/ccfa9ba5a84d0e4c620093d27102b7c5-Paper-Conference.pdf#page=10)
- **14 400 точных ответов из 14 400** в восьми сгенерированных языках. По цепочкам длины до трёх клауз модель определяет направление свёртки и применяет его на четырёх, пяти и шести клаузах.

Опубликованный максимум на полных тестах MCD — 100% exact match. Серия обучений показывает, как падает качество, когда указательная модель вместо плана действий получает только длину или сама предсказывает длину и распределения действий.

## Проверка готовых результатов

Проверено на ARM64 Mac с Python 3.9.6. Нейросети обучались на CPU, в один поток у гибрида и в два у остальных моделей. Суммарное время обучения моделей и индукции грамматик составило 59,2 минуты.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_package.py
python -m unittest discover -s tests -v
python verify_project.py
```

`verify_project.py` заново подбирает трассы отдельно для каждого train-файла и повторяет отбор при малом бюджете меток. Скрипт проверяет достижимость ответов у NQG и CSL, повторяет сравнения с MC² и sDTM и пересчитывает метрики нейросетей из сохранённых прогнозов. Команда ниже повторяет инференс из чекпойнта.

```bash
python neural_trace.py evaluate \
  --train data/mcd/mcd2_train.txt --test data/mcd/mcd2_test.txt \
  --checkpoint results/pointer/aligned/mcd2/seed-42/weights.pt \
  --output /tmp/scan-mcd2-replay
```

## Повторное обучение

Для полного прогона с нуля используй копию кода и данных с пустой папкой `results/`. `run_neural.py` подхватывает уже законченные обучения с тем же конфигом и теми же входными файлами. Повторный запуск обновляет время выполнения и сгенерированные артефакты. Манифест проверяет исходный комплект до переобучения.

```bash
python run_structural.py
python sample_efficiency.py
python sample_efficiency.py --part test --budgets 128 418 \
  --output results/label_budget_test.json
python sample_efficiency.py --part test --budgets 128 --learner trace \
  --policies coverage --output results/label_budget_base.json
python sample_efficiency.py --part test --policies uniform --budgets 64 \
  --output results/label_budget_uniform64.json
python sample_efficiency.py --learner masked_infix --output results/masked_infix_dev.json
python sample_efficiency.py --part test --learner masked_infix --budgets 64 128 418 \
  --output results/masked_infix_test.json
python sample_efficiency.py --part test --learner masked_infix --policies uniform \
  --budgets 64 128 --seeds 60 61 62 63 64 --output results/masked_infix_test_repeats.json
python compare_mc2.py
python compare_mc2.py --release data/mc2_release_scan.zip --matched-demonstrations --per-query
python zero_shot_study.py
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 40 41 42 43 44 --labels 128 418
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy length_matched
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy uniform
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 40 41 42 43 44 --labels 64 --policy uniform \
  --budget-file results/label_budget_uniform64.json
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 42 --labels 418 --policy uniform --splits mcd1
PYTHONHASHSEED=0 python baselines/nqg/run_matched.py --seeds 42 --labels 418 --policy uniform --splits mcd2 mcd3 --memoize
PYTHONHASHSEED=0 python baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 64 128
PYTHONHASHSEED=0 python baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy coverage
PYTHONHASHSEED=0 python baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy length_matched
PYTHONHASHSEED=0 python baselines/nqg/run_hybrid.py --coverage-418
PYTHONHASHSEED=0 python baselines/nqg/run_exact_hybrid.py
python scope_study.py
python run_scope_neural.py
python run_neural.py --stage fit
python run_neural.py --stage score
python run_transformer.py --extra-seeds always
python verify_project.py
```

Таблицы и графики строятся из сохранённых метрик. Аргумент `--repository` задаёт ссылку на код в аннотации PDF. Для компиляции нужен [Tectonic](https://tectonic-typesetting.github.io/).

```bash
python build_report.py --repository https://github.com/MichaelGon/scan-action-trace-induction
```

Основная модель находится в `src/trace.py`. В `src/sparse_trace.py` добавлены восстановление повторов по шаблонам и поиск порядка клауз по маскам. Модель с обучаемым выравниванием находится в `neural_trace.py`, а прямой Transformer в `neural_baseline.py`. Детали эксперимента с оригинальной индукцией NQG описаны рядом с [кодом сравнения](baselines/nqg/README.md). Источники и состав разбиений приведены в [описании данных](data/README.md).
