# Ранжирование объявлений Авито

![Архитектура модели. YetiRank отбирает топ-30, CatBoost учитывает скор Cross-Encoder, Transformer корректирует скор CatBoost перед выбором топ-10.](docs/architecture.webp)

**NDCG@10 на Stepik — 0.29875778** (L2 №37 + Transformer №26).

## Как запустить

В `data/` кладём `train.csv.gz`, `test.csv.gz` и `sample_submission.csv`.

Используем Python 3.12. Из корня репозитория запускаем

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

Чтобы писать в DagsHub, нужны права на запись в проект. Один раз устанавливаем клиент и авторизуемся.

```bash
python -m pip install dagshub==0.7.3
dagshub login
```

Для удалённого запуска добавляем `--dagshub` к команде, например `python train.py --dagshub` или `python optim.py --stage l2 --dagshub`. В Optuna локальный и удалённый подбор ведутся отдельно.

## Обучение Transformer

![MSE на обучении и валидации и NDCG@10 на дне 3 по эпохам](docs/transformer-training.png)

| NDCG@10 | День 3 | День 4 |
| --- | ---: | ---: |
| CatBoost RMSE | 0.299718 | 0.301461 |
| CatBoost RMSE + Transformer | **0.300210** | **0.301807** |

[Метрики по эпохам](docs/transformer-training.csv) · [Запуск в MLflow](https://dagshub.com/Mu2Ka/avito_classic_ml_rank.mlflow/#/experiments/4/runs/3c254420675b4a9cb353d201ec48970d)
