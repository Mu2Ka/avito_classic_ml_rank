# Признаки

## L1. YetiRank, 80 признаков

Первые 15 полей берём из [исходных данных](../data/README.md).

- Объявление и выдача — `pctr`, `price`, `item_age_days`, `category`, `location_id`.
- Пользователь — `user_known`, `user_history_present`.
- Просмотры за 7 дней — `user_views_7d`, `user_item_views_7d`, `user_logcat_views_7d`, `user_logcat_view_share_7d`.
- Часы с последнего просмотра — `user_item_hours_since_view`, `user_logcat_hours_since_view`.
- Медианная цена в истории просмотров и логарифм отношения цены к медиане — `user_logcat_median_view_price_7d`, `price_vs_user_logcat_median_7d`.

### Запрос и заголовок

TF-IDF, BM25 и SVD обучаем один раз на дне 0.

| Признаки | Расчёт |
| --- | --- |
| `query_len`, `title_len`, `query_words`, `title_words` | Длина текста после токенизации в символах и словах |
| `query_in_title`, `query_word_coverage` | Число и доля уникальных слов запроса в заголовке |
| `query_exact_in_title` | Входит ли запрос в заголовок целиком с сохранением порядка слов |
| `word_number_coverage`, `number_unit_coverage` | Доля совпавших пар «слово + число» и «число + единица измерения». Для второго признака учитываем только общие единицы |
| `bm25`, `bm25_rank_pct`, `bm25_gap_to_best` | BM25, его процентиль в выдаче и `max(bm25) − bm25` |
| `tfidf_similarity` | Косинус между векторами TF-IDF по символьным n-граммам длины 3–5 |
| `query_svd_0` … `query_svd_19`, `title_svd_0` … `title_svd_19`, `word_svd_similarity` | По 20 компонент SVD на текст и косинус между векторами |
| `bi_encoder_similarity` | Косинус между эмбеддингами запроса и заголовка из `intfloat/multilingual-e5-small` |

### Цена и pCTR

Статистики считаем по всем объявлениям одного `search_id`.

| Признаки | Расчёт |
| --- | --- |
| `log_price` | `ln(1 + price)` |
| `search_price_mean`, `search_price_std`, `search_price_min`, `search_price_max` | Среднее, стандартное отклонение, минимум и максимум цены |
| `price_vs_search_mean`, `price_vs_search_min` | `price / (mean(price) + 1)` и `price / (min(price) + 1)` |
| `search_pctr_mean`, `search_pctr_std`, `search_size` | Среднее и стандартное отклонение pCTR, размер выдачи |

## L2. CatBoost RMSE, 91 признак

Для топ-30 к признакам L1 добавляем скоры и ранги.

| Признаки | Расчёт |
| --- | --- |
| `first_score`, `first_rank` | Скор YetiRank и позиция в выдаче, начиная с 1 |
| `cross_score` | Скор пары «запрос — заголовок» от `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `pctr_cross_rank_gap` | `rank(cross_score) − rank(pctr)`. Оба ранга считаем по убыванию внутри топ-30 |

Семь ценовых признаков считаем до отбора топ-30. Внутри выдачи сравниваем цены в двух группах.

- `head` — одинаковое первое слово заголовка.
- `matched_peer` — одинаковая доля совпавших слов запроса и одинаковая доля совпавших чисел.

| Признаки | Расчёт |
| --- | --- |
| `head_count`, `matched_peer_count` | Число объявлений в группе |
| `head_price_gap`, `matched_peer_price_gap` | `log_price − median(log_price)` по группе |
| `head_price_percentile`, `matched_peer_price_percentile` | Процентиль цены в группе |
| `budget_gap_rank` | Процентиль `abs(log_price − log1p(user_logcat_median_view_price_7d))` по всей выдаче |

Таргет [регрессора](../src/rmse.py) — `target / IDCG@10`. IDCG считаем по полной выдаче.

## L3. Transformer, 93 признака

К признакам L2 добавляем прогноз регрессора `catboost_score` и его ранг в топ-30 `catboost_rank`.

Вход [Transformer](../src/transformer.py) — 91 числовой признак и эмбеддинги `category` (4) и `location_id` (8). После линейного слоя (103 → 128) добавляем эмбеддинг позиции L1.

```text
Таргет для MSE = target / IDCG@10 − catboost_score
Итоговый скор  = catboost_score + 0.05 × прогноз Transformer
```

[Код расчёта признаков](../src/features.py) · [Эксперименты](EXPERIMENTS.md)
