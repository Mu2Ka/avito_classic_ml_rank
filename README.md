# Ранжирование объявлений Авито

![Архитектура модели. YetiRank отбирает топ-30, CatBoost учитывает скор Cross-Encoder, Transformer корректирует скор CatBoost перед выбором топ-10.](docs/architecture.webp)

## Какие идеи я использовал

- В [статье Авито о ранжировании рекомендаций](https://habr.com/ru/companies/avito/articles/1090584/) подсмотрел идею объединить CatBoost и нейросеть. Обучил Transformer предсказывать ошибку CatBoost. К скору регрессора прибавляю 5% предсказанной поправки.
- Из [SetRank](https://arxiv.org/abs/1912.05891) взял идею совместной оценки кандидатов. Подаю в Transformer весь топ-30 от YetiRank. Благодаря self-attention скор каждого объявления зависит от того, какие ещё объявления попали в топ-30.
- При выборе функций потерь ориентировался на [allRank от Allegro](https://github.com/allegro/allRank). В [экспериментах](docs/EXPERIMENTS.md) сравнил RankNet, LambdaRank, ListNet и ListMLE. В итоге остановился на MSE для поправки к скору CatBoost.

**NDCG@10 на Stepik — 0.29875778** (L2 №37 + Transformer №26).

## Как запустить

В `data/` должны лежать `train.csv.gz`, `test.csv.gz` и `sample_submission.csv`.

Использую Python 3.12. Все команды запускаю из корня репозитория.

```bash
python -m pip install -r requirements.txt
python train.py
```

Дальше достаточно `python train.py`. Скрипт проверит модель на днях 3 и 4, построит графики и соберёт сабмит. Файл для Stepik — **`artifacts/submission-top10.txt`**.

| Что запустить отдельно | Команда |
| --- | --- |
| Валидация и графики | `python train.py --mode validate` |
| Сборка сабмита | `python train.py --mode submit` |
| Подбор параметров CatBoost RMSE | `python optim.py --stage l2` |
| Подбор параметров Transformer | `python optim.py --stage l3` |

[История экспериментов](docs/EXPERIMENTS.md) · [Описание признаков](docs/FEATURES.md) · [DagsHub](https://dagshub.com/Mu2Ka/avito_classic_ml_rank)

## MLflow

По умолчанию MLflow сохраняет параметры и метрики локально в `mlflow.db`. Аккаунт DagsHub не нужен.

Для DagsHub нужны права на запись в проект. Перед первым запуском нужно установить клиент и авторизоваться.

```bash
python -m pip install dagshub==0.7.3
dagshub login
```

Для записи метрик в DagsHub использую флаг `--dagshub`, например `python train.py --dagshub` или `python optim.py --stage l2 --dagshub`. В Optuna локальный и удалённый подбор ведутся отдельно.

## Обучение Transformer

![MSE на обучении и валидации и NDCG@10 на дне 3 по эпохам](docs/transformer-training.png)

| NDCG@10 | День 3 | День 4 |
| --- | ---: | ---: |
| CatBoost RMSE | 0.299718 | 0.301461 |
| CatBoost RMSE + Transformer | **0.300210** | **0.301807** |

[Метрики по эпохам](docs/transformer-training.csv) · [Запуск в MLflow](https://dagshub.com/Mu2Ka/avito_classic_ml_rank.mlflow/#/experiments/4/runs/3c254420675b4a9cb353d201ec48970d)
