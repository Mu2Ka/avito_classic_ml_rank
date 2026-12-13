import numpy as np









def ndcg_at_10(y_true, scores):
    """Считает NDCG@10 для одной выдачи с уже отсортированными прогнозами."""
    discount = np.log2(np.arange(2, 12))
    dcgn = []
    for i, prediction in enumerate(scores[:10]):
        pred_id = prediction['id']
        gain = y_true[pred_id]
        dcgn.append(gain / discount[i])
    dcg = sum(dcgn)
    ideal = sorted(y_true.values(), reverse=True)[:10]
    idcg = sum(
        y / discount[i]
        for i, y in enumerate(ideal)
    )
    NDCG = dcg / idcg if idcg != 0 else 0

    return NDCG


def mean_ndcg_at_10(data, scores):
    """Считает конкурсный NDCG@10 по выдачам с действием."""
    ranked = data[['search_id', 'item_id', 'target']].assign(
        item_id=data['item_id'].astype(str),
        score=np.asarray(scores),
    )
    ranked = ranked.sort_values(['score', 'item_id'], ascending=[False, True])
    results = []
    for _, group in ranked.groupby('search_id', sort=False):
        if group['target'].max() == 0:
            continue
        y_true = dict(zip(group['item_id'], group['target']))
        top = [{'id': item_id} for item_id in group['item_id'].head(10)]
        results.append(ndcg_at_10(y_true, top))
    return np.mean(results) if results else np.nan
