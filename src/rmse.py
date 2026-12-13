"""L2. CatBoost RMSE на нормированном таргете, параметры Optuna №37."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from .metrics import mean_ndcg_at_10


TREES = 700
PARAMS = dict(
    depth=8,
    learning_rate=0.050781253527291105,
    l2_leaf_reg=64.91517054855547,
    random_strength=3.9864039217297718,
    bootstrap_type='Bayesian',
    bagging_temperature=0.7310582128677481,
    border_count=254,
    rsm=0.8372574223574281,
)


def dcg_by_search(ordered):
    """Считает DCG@10 каждой выдачи в текущем порядке строк."""
    position = ordered.groupby('search_id', sort=False).cumcount()
    best = ordered.loc[position.lt(10)]
    discounted_gain = best['target'] / np.log2(position.loc[best.index] + 2)
    return discounted_gain.groupby(best['search_id']).sum()


def normalized_candidate_targets(ranked, candidates):
    """Делит таргет кандидата на идеальный DCG@10 всей выдачи."""
    idcg = dcg_by_search(ranked.sort_values('target', ascending=False))
    denominator = candidates['search_id'].map(idcg)
    return candidates['target'].div(denominator.where(denominator.gt(0))).fillna(0.0)


def pointwise_training_data(prepared, days):
    """Собирает выборку L2 из выдач с разными метками в топ-30."""
    feature_parts = []
    labels = []
    for day in days:
        ranked, candidates, features = prepared[day]
        useful = candidates.groupby('search_id')['target'].transform('nunique').gt(1)
        candidates = candidates.loc[useful]
        feature_parts.append(features.loc[useful].assign(first_rank=candidates['first_position'] + 1))
        labels.append(candidates[['target']].assign(normalized_target=normalized_candidate_targets(ranked, candidates)))
    return pd.concat(feature_parts, ignore_index=True), pd.concat(labels, ignore_index=True)


def l2_split(prepared, day):
    """Готовит обучающую выборку L2 за прошлые дни и признаки для дня прогноза."""
    features, labels = pointwise_training_data(prepared, range(1, day))
    _, candidates, validation = prepared[day]
    validation = validation.assign(first_rank=candidates['first_position'] + 1)
    if features.shape[1] != 91 or not features.columns.equals(validation.columns):
        raise ValueError('Ожидается одинаковый порядок 91 признака L2')
    pool = Pool(features, labels['normalized_target'], cat_features=['category', 'location_id'])
    return pool, validation


def fit_l2(pool, params=PARAMS, trees=TREES, threads=6):
    """Обучает регрессор CatBoost на нормированных метках."""
    model = CatBoostRegressor(
        loss_function='RMSE', iterations=trees, random_seed=42, thread_count=threads,
        allow_writing_files=False, task_type='CPU', verbose=100, **params,
    )
    model.fit(pool)
    return model


def predict_day(prepared, day, threads=6):
    """Обучает L2 на предыдущих днях и прогнозирует скоры на выбранный день."""
    pool, inputs = l2_split(prepared, day)
    print(f'L2 → день {day}, обучение на {pool.num_row():,} кандидатах', flush=True)
    model = fit_l2(pool, threads=threads)
    return model.predict(inputs, thread_count=threads)


def reordered_scores(ranked, candidates, by):
    """Заменяет порядок внутри топ-K и возвращает скоры в порядке входных строк."""
    reordered = candidates.sort_values(['search_id', by, 'item_id'], ascending=[True, False, True])
    new_positions = reordered.groupby('search_id', sort=False).cumcount()
    positions = ranked['first_position'].copy()
    positions.loc[new_positions.index] = new_positions
    return -positions.sort_index().to_numpy()


def score_slate(day_data, scores):
    """Считает NDCG@10 по полной выдаче после перестановки кандидатов."""
    ranked, candidates, _ = day_data
    order = reordered_scores(ranked, candidates.assign(second_score=scores), 'second_score')
    return mean_ndcg_at_10(ranked.sort_index(), order)
