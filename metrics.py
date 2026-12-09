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
