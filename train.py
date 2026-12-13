"""Обучение YetiRank → CatBoost RMSE → Transformer и сборка ответа для Stepik."""

import argparse
from hashlib import sha256
from pathlib import Path

import mlflow
import pandas as pd
import torch

from src import features, rmse, tracking, transformer, yetirank
from src.pack_submission import CANDIDATE_KEY, align_predictions, pack_submission


DATA = Path('data')
TEST = 5  # Следующий блок после пяти размеченных дней.
KEY_TYPES = dict.fromkeys(CANDIDATE_KEY, 'string')


def add_data_args(parser):
    """Добавляет общие параметры запуска обучения и подбора гиперпараметров."""
    parser.add_argument('--dagshub', action='store_true', help='Писать метрики в DagsHub вместо локального mlflow.db')
    parser.add_argument('--cache', type=Path, default=Path('.cache'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--bi-model', default=features.BI_ENCODER_NAME)
    parser.add_argument('--cross-model', default=features.CROSS_ENCODER_NAME)


def cache_directory(args):
    """Выбирает каталог кеша по данным, коду моделей и настройкам запуска."""
    digest = sha256()
    for path in [DATA / 'train.csv.gz', DATA / 'test.csv.gz']:
        if path.exists():
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
    for module in (features, yetirank, rmse):
        digest.update(Path(module.__file__).read_bytes())
    settings = (args.bi_model, args.cross_model, args.device, args.threads, 'oof-v1')
    digest.update(repr(settings).encode())
    cache = args.cache / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def save_cache(data, path):
    """Заменяет файл кеша после успешной записи временного файла."""
    pending = path.with_suffix('.tmp')
    pd.to_pickle(data, pending)
    pending.replace(path)


def prepare_candidates(args, cache, last_day):
    """Сохраняет топ-30 по дням, обучая L1 только на прошлых днях."""
    missing = [i for i in range(1, last_day + 1) if not (cache / f'candidates-{i}.pkl').exists()]
    if not missing:
        return
    raw = pd.read_csv(DATA / 'train.csv.gz', dtype=dict(KEY_TYPES, day='int8', target='int8'))
    if set(raw.day.unique()) != set(range(5)) or raw.groupby('search_id').day.nunique().gt(1).any():
        raise ValueError('Ожидаются дни 0–4 и отдельные поисковые выдачи в каждом дне')

    # Общая база SVD нужна для сопоставимости компонент на всех днях.
    day_zero = raw.loc[raw.day.eq(0)].sort_values('search_id')
    tfidf = features.fit_tfidf(day_zero)
    bm25 = features.fit_bm25(day_zero)
    svd = features.fit_word_svd(day_zero)
    del day_zero
    bi = features.load_bi_encoder(args.bi_model, args.device)
    cross = features.load_cross_encoder(args.cross_model, args.device)
    for day in range(max(missing) + 1):
        path = cache / f'full-{day}.pkl'
        if day not in missing and path.exists():
            continue
        if day == TEST:
            rows = pd.read_csv(DATA / 'test.csv.gz', dtype=KEY_TYPES)
        else:
            rows = raw.loc[raw.day.eq(day)].sort_values('search_id').reset_index(drop=True)
        print(f'L1 · день {day} · {len(rows):,} показов', flush=True)
        if path.exists():
            _, matrix = pd.read_pickle(path)
        else:
            if day == 4:
                # Сохраняем исходную разбивку батчей E5 для активных и остальных выдач.
                active = rows.groupby('search_id').target.transform('max').gt(0)
                parts = [features.make_oof_features(part, tfidf, bm25, svd, bi)
                         for part in (rows.loc[active], rows.loc[~active]) if len(part)]
                matrix = pd.concat(parts).sort_index()
                del parts
            else:
                matrix = features.make_oof_features(rows, tfidf, bm25, svd, bi)
            if day != TEST:
                save_cache((rows[['search_id', 'target']], matrix), path)
        if day in missing:
            if day != TEST:
                # В L1 для следующих дней остаются и выдачи без действий.
                active = rows.groupby('search_id').target.transform('max').gt(0)
                rows = rows.loc[active].reset_index(drop=True)
                matrix = matrix.loc[active].reset_index(drop=True)
            ranker = yetirank.fit_on_previous_days(cache, day, args.threads)
            scores = ranker.predict(matrix, thread_count=args.threads)
            candidates = yetirank.select_candidates(rows, matrix, scores, cross)
            save_cache(candidates, cache / f'candidates-{day}.pkl')
            del candidates, ranker
        del rows, matrix


def load_candidates(args, cache, last_day):
    """Загружает кандидатов и проверяет состав топ-30 и порядок строк признаков."""
    prepare_candidates(args, cache, last_day)
    prepared = {}
    for day in range(1, last_day + 1):
        ranked, top, matrix = pd.read_pickle(cache / f'candidates-{day}.pkl')
        if not top.equals(ranked.loc[ranked.first_position < yetirank.TOP_K]):
            raise ValueError(f'День {day} — неверный топ L1')
        if not matrix.index.equals(top.index) or matrix.shape[1] != 90:
            raise ValueError(f'День {day} — неверный порядок строк или набор признаков')
        prepared[day] = ranked, top, matrix
    return prepared


def transformer_inputs(prepared, cache, threads):
    """Дополняет признаки L2 прогнозом CatBoost и рангом для Transformer."""
    inputs = {}
    for day in range(2, max(prepared) + 1):
        ranked, top, matrix = prepared[day]
        path = cache / f'l2-{day}.pkl'
        if path.exists():
            scores = pd.read_pickle(path)
            if not scores.index.equals(top.index):
                raise ValueError(f'День {day} — нарушен порядок прогнозов L2')
        else:
            scores = pd.Series(rmse.predict_day(prepared, day, threads), index=top.index)
            save_cache(scores, path)
        matrix = matrix.assign(first_rank=top['first_position'] + 1)
        inputs[day] = ranked, top, features.add_regression_score(top, matrix, 'catboost', scores.to_numpy())
    return inputs


def validate(inputs, device):
    """Сравнивает L2 и L3 на днях 3 и 4 и сохраняет графики обучения."""
    results = {}
    for day in (3, 4):
        base = inputs[day][2]['catboost_score'].to_numpy()
        baseline = rmse.score_slate(inputs[day], base)
        history = []
        epochs = transformer.residual_epochs(inputs, day, device, each_epoch=day == 3, curves=day == 3)
        for epoch, delta, train_mse, val_mse in epochs:
            score = rmse.score_slate(inputs[day], base + transformer.ALPHA * delta)
            print(f'День {day} · эпоха {epoch} · L2 {baseline:.9f} · L3 {score:.9f}', flush=True)
            if day == 3:
                metrics = dict(train_mse=train_mse, val_mse=val_mse, ndcg=score)
                history.append(dict(epoch=epoch, **metrics))
                mlflow.log_metrics(metrics, step=epoch)
        if day == 3:
            transformer.save_transformer_curves(history, baseline)
        results[f'l2_ndcg_day{day}'] = baseline
        results[f'ndcg_day{day}'] = score
    mlflow.log_metrics(results)
    return results


def make_submission(inputs, device, output):
    """Ранжирует тестовые объявления и сохраняет CSV и TXT для Stepik."""
    ranked, candidates, matrix = inputs[TEST]
    keys = pd.read_csv(DATA / 'test.csv.gz', usecols=CANDIDATE_KEY, dtype=KEY_TYPES, keep_default_na=False)
    if not ranked[CANDIDATE_KEY].sort_index().equals(keys):
        raise ValueError('Ключи кеша не совпадают с тестом')
    for epoch, delta, _, _ in transformer.residual_epochs(inputs, TEST, device):
        scores = matrix['catboost_score'].to_numpy() + transformer.ALPHA * delta
    order = rmse.reordered_scores(ranked, candidates.assign(score=scores), 'score')
    sample = pd.read_csv(DATA / 'sample_submission.csv', usecols=CANDIDATE_KEY, dtype=KEY_TYPES, keep_default_na=False)
    aligned = align_predictions(sample, keys.assign(score=order))
    packed = pack_submission(align_predictions(keys, aligned))
    output.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(output / 'submission.csv', index=False)
    txt = output / 'submission-top10.txt'
    txt.write_text(packed, encoding='ascii', newline='\n')
    print(f'{txt} · {len(aligned):,} строк · {keys.search_id.nunique():,} выдач', flush=True)
    mlflow.log_metrics(dict(test_rows=len(keys), test_searches=keys.search_id.nunique()))


def main():
    """Запускает валидацию, сборку сабмита или оба этапа."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--mode', choices=['all', 'validate', 'submit'], default='all')
    parser.add_argument('--output', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Число потоков должно быть положительным')
    tracking.setup('full_pipeline', dagshub=args.dagshub)
    with mlflow.start_run(run_name=f'L2 №37 + Transformer №26 · {args.mode}'):
        mlflow.log_params(dict(
            mode=args.mode, top_k=yetirank.TOP_K, l1_trees=yetirank.TREES, l2_trees=rmse.TREES,
            seed=42, l2_trial=37, l3_trial=26, epochs=transformer.EPOCHS, alpha=transformer.ALPHA,
            **{f'l2_{key}': value for key, value in rmse.PARAMS.items()}, **transformer.PARAMS,
        ))
        cache = cache_directory(args)
        print(f'Кеш {cache}', flush=True)
        device = torch.device(args.device)
        last_day = 4 if args.mode == 'validate' else TEST
        prepared = load_candidates(args, cache, last_day)
        inputs = transformer_inputs(prepared, cache, args.threads)
        del prepared
        if args.mode != 'submit':
            validate(inputs, device)
        if args.mode != 'validate':
            make_submission(inputs, device, args.output)


if __name__ == '__main__':
    main()
