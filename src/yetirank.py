"""L1. Ранжирование полной выдачи и отбор кандидатов для L2."""

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from .features import add_pctr_price_inputs, cross_encoder_scores, price_features
from .pack_submission import CANDIDATE_KEY


TOP_K = 30
TREES = 150


def make_feature_pool(data, features):
    """Формирует CatBoost Pool с группировкой объявлений по search_id."""
    return Pool(
        features,
        label=data['target'],
        group_id=data['search_id'],
        cat_features=['category', 'location_id'],
    )


def fit_on_previous_days(cache, day, threads=6):
    """Обучает YetiRank на полных выдачах всех предыдущих дней."""
    groups, parts = [], []
    for previous in range(day):
        keys, features = pd.read_pickle(cache / f'full-{previous}.pkl')
        groups.append(keys)
        parts.append(features)
    pool = make_feature_pool(pd.concat(groups, ignore_index=True), pd.concat(parts, ignore_index=True))
    del groups, parts
    model = CatBoostRanker(
        iterations=TREES, learning_rate=0.05, depth=6, loss_function='YetiRank',
        eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
        random_seed=42, verbose=50, allow_writing_files=False, task_type='CPU', thread_count=threads,
    )
    model.fit(pool)
    return model


def select_candidates(data, features, first_scores, encoder):
    """Ранжирует полную выдачу и строит признаки второго этапа для топ-K."""
    prices = price_features(data)
    columns = [*CANDIDATE_KEY, 'target'] if 'target' in data else CANDIDATE_KEY
    ranked = data[columns].assign(first_score=first_scores)
    ranked = ranked.sort_values(['search_id', 'first_score', 'item_id'], ascending=[True, False, True])
    ranked['first_position'] = ranked.groupby('search_id', sort=False).cumcount()
    candidates = ranked.loc[ranked['first_position'] < TOP_K]
    texts = data.loc[candidates.index]
    candidate_features = features.loc[candidates.index].assign(
        first_score=candidates['first_score'].astype(np.float32),
        cross_score=cross_encoder_scores(texts, encoder),
    )
    inputs = add_pctr_price_inputs(candidates, candidate_features, prices.loc[candidates.index])
    return ranked, candidates, inputs
