import re
from collections import Counter
from functools import lru_cache
from math import log1p

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


BI_ENCODER_NAME = 'intfloat/multilingual-e5-small'
CROSS_ENCODER_NAME = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
PRICE_WORDS = re.compile(r'[a-zа-яё]+|\d+(?:[.,]\d+)?', re.I)
WORDS = re.compile(r'[^\W_]+')
NUMBER_TOKENS = re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[^\s]')
UNIT_ALIASES = {
    'гб': 'gb', 'gb': 'gb', 'мб': 'mb', 'mb': 'mb', 'тб': 'tb', 'tb': 'tb',
    'мм': 'mm', 'mm': 'mm', 'см': 'cm', 'cm': 'cm', 'кг': 'kg', 'kg': 'kg',
    'гц': 'hz', 'hz': 'hz', 'вт': 'w', 'w': 'w',
}


def sample_titles(train):
    """Отбирает до 100 тысяч уникальных заголовков для обучения текстовых моделей."""
    titles = train['title'].dropna().drop_duplicates()
    if len(titles) > 100_000:
        titles = titles.sample(n=100_000, random_state=42)
    return titles


def fit_tfidf(train):
    """Обучает TF-IDF на заголовках из train."""
    vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(3, 5),
        max_features=100_000,
        dtype=np.float32,
    )
    vectorizer.fit(sample_titles(train))
    return vectorizer


def tokenize(text):
    """Разбивает текст на слова и числа, пропуская метку скрытых данных."""
    return WORDS.findall(text.lower().replace('[скрыто]', ' '))


def fit_word_svd(train):
    """Обучает TF-IDF по словам и SVD на запросах и заголовках."""
    queries = train['query'].dropna().drop_duplicates()
    if len(queries) > 100_000:
        queries = queries.sample(n=100_000, random_state=42)
    texts = pd.concat([sample_titles(train), queries], ignore_index=True)
    words = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=20_000,
        dtype=np.float32,
    )
    train_vectors = words.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(20, *train_vectors.shape), random_state=42)
    return words, svd.fit(train_vectors)


def word_svd_features(queries, titles, word_svd, batch_size):
    """Возвращает компоненты SVD запроса и заголовка и косинус между векторами."""
    words, svd = word_svd
    query_codes, unique_queries = pd.factorize(queries)
    query_vectors = svd.transform(words.transform(unique_queries))
    columns = ['word_svd_similarity']
    for i in range(svd.n_components):
        columns.extend([f'query_svd_{i}', f'title_svd_{i}'])
    values = np.empty((len(queries), len(columns)), dtype=np.float32)
    for start in range(0, len(titles), batch_size):
        stop = start + batch_size
        query_batch = query_vectors[query_codes[start:stop]]
        title_batch = svd.transform(words.transform(titles.iloc[start:stop]))
        dot_products = np.einsum('ij,ij->i', query_batch, title_batch)
        norms = np.linalg.norm(query_batch, axis=1) * np.linalg.norm(title_batch, axis=1)
        batch = values[start:stop]
        batch[:, 0] = np.divide(
            dot_products, norms, out=np.full_like(dot_products, np.nan), where=norms > 0,
        )
        batch[:, 1::2] = query_batch
        batch[:, 2::2] = title_batch
    return pd.DataFrame(values, index=queries.index, columns=columns)


def bi_encoder_scores(data, encoder, batch_size=128, title_block_size=20_000):
    """Кодирует уникальные тексты и считает косинус для каждой пары."""
    queries = data['query'].fillna('').str.strip()
    titles = data['title'].fillna('').str.strip()
    scores = np.full(len(data), np.nan, dtype=np.float32)
    valid_rows = np.flatnonzero(queries.ne('') & titles.ne(''))
    if not len(valid_rows):
        return scores

    query_codes, unique_queries = pd.factorize(queries.iloc[valid_rows])
    title_codes, unique_titles = pd.factorize(titles.iloc[valid_rows])
    query_vectors = encoder.encode(
        ['query: ' + query for query in unique_queries],
        batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32, copy=False)

    # Обрабатываем все строки с одним заголовком вместе и освобождаем его вектор после блока.
    by_title = np.argsort(title_codes, kind='stable')
    boundaries = np.arange(0, len(unique_titles), title_block_size)
    offsets = np.searchsorted(title_codes[by_title], np.append(boundaries, len(unique_titles)))
    for i, start in enumerate(boundaries):
        titles_batch = unique_titles[start:start + title_block_size]
        title_vectors = encoder.encode(
            ['passage: ' + title for title in titles_batch],
            batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
        ).astype(np.float32, copy=False)
        rows = by_title[offsets[i]:offsets[i + 1]]
        for block_start in range(0, len(rows), title_block_size):
            block = rows[block_start:block_start + title_block_size]
            scores[valid_rows[block]] = np.einsum(
                'ij,ij->i', query_vectors[query_codes[block]], title_vectors[title_codes[block] - start],
            )
        if (i + 1) % 10 == 0:
            print(f'  Bi-encoder: {min(start + title_block_size, len(unique_titles)):,}/{len(unique_titles):,} заголовков', flush=True)
    return scores


def number_pairs(text):
    """Выделяет пары «слово + число» и «единица измерения + значение»."""
    tokens = NUMBER_TOKENS.findall(text.casefold().replace('[скрыто]', '|'))
    word_pairs = set()
    unit_pairs = set()
    for i, token in enumerate(tokens):
        if not token[0].isdecimal():
            continue
        number = token.replace(',', '.')
        next_token = tokens[i + 1] if i + 1 < len(tokens) else ''
        if next_token in UNIT_ALIASES:
            unit_pairs.add((UNIT_ALIASES[next_token], number))
            continue

        left = i - 1
        if left >= 0 and tokens[left] in ('-', '‑', '–'):
            left -= 1
        if left >= 0 and tokens[left].isalpha() and tokens[left] not in UNIT_ALIASES:
            word_pairs.add((tokens[left], number))
    return word_pairs, unit_pairs


def add_number_features(features, queries, titles):
    """Добавляет доли совпавших чисел в парах со словами и единицами измерения."""
    query_pairs = {query: number_pairs(query) for query in queries.unique()}
    word_coverage = np.full(len(queries), np.nan, dtype=np.float32)
    unit_coverage = np.full(len(queries), np.nan, dtype=np.float32)
    for i, (query, title) in enumerate(zip(queries, titles)):
        query_words, query_units = query_pairs[query]
        if not query_words and not query_units:
            continue
        title_words, title_units = number_pairs(title)
        if query_words and title_words:
            word_coverage[i] = len(query_words & title_words) / len(query_words)
        if query_units and title_units:
            units = {unit for unit, _ in title_units}
            comparable = {pair for pair in query_units if pair[0] in units}
            if comparable:
                unit_coverage[i] = len(comparable & title_units) / len(comparable)
    features['word_number_coverage'] = word_coverage
    features['number_unit_coverage'] = unit_coverage


def fit_bm25(train):
    """Считает IDF слов и среднюю длину заголовка по train."""
    document_frequency = Counter()
    total_length = 0
    title_count = 0
    for title in sample_titles(train):
        words = tokenize(title)
        if not words:
            continue
        document_frequency.update(set(words))
        total_length += len(words)
        title_count += 1

    if title_count == 0:
        raise ValueError('Для BM25 нужен хотя бы один заголовок со словами')

    idf = {
        word: log1p((title_count - count + 0.5) / (count + 0.5))
        for word, count in document_frequency.items()
    }
    return idf, total_length / title_count


def word_match_features(queries, titles, bm25):
    """Считает BM25, длины текстов и совпадения слов и фраз."""
    idf, avg_length = bm25
    k1, b = 1.2, 0.75
    query_tokens = {query: tokenize(query) for query in queries.unique()}
    unique_words = {query: dict.fromkeys(words) for query, words in query_tokens.items()}
    names = [
        'bm25', 'query_len', 'title_len', 'query_words', 'title_words',
        'query_in_title', 'query_word_coverage', 'query_exact_in_title',
    ]
    query_phrases = {query: ' '.join(words) for query, words in query_tokens.items()}
    values = {name: np.full(len(queries), np.nan, dtype=np.float32) for name in names}

    for i, (query, title) in enumerate(zip(queries, titles)):
        words = unique_words[query]
        title_words = tokenize(title)
        query_phrase = query_phrases[query]
        title_phrase = ' '.join(title_words)
        values['query_len'][i] = len(query_phrase)
        values['title_len'][i] = len(title_phrase)
        values['query_words'][i] = len(query_tokens[query])
        values['title_words'][i] = len(title_words)

        if words and title_words:
            counts = Counter(title_words)
            norm = k1 * (1 - b + b * len(title_words) / avg_length)
            score = 0.0
            for word in words:
                count = counts[word]
                if count > 0:
                    score += idf.get(word, 0.0) * count * (k1 + 1) / (count + norm)
            values['bm25'][i] = score
            matched = len(words.keys() & counts.keys())
            values['query_in_title'][i] = matched
            values['query_word_coverage'][i] = matched / len(words)
            values['query_exact_in_title'][i] = f' {query_phrase} ' in f' {title_phrase} '

    return values


def add_search_features(features, search_id):
    """Сравнивает объявление с другими кандидатами в его выдаче."""
    bm25 = features.groupby(search_id, sort=False)['bm25']
    features['bm25_rank_pct'] = bm25.rank(pct=True).astype('float32')
    features['bm25_gap_to_best'] = bm25.transform('max') - features['bm25']

    price = features['price']
    price_group = features.groupby(search_id, sort=False)['price']
    features['log_price'] = np.log1p(price.where(price >= 0)).astype('float32')
    for stat in ['mean', 'std', 'min', 'max']:
        features[f'search_price_{stat}'] = price_group.transform(stat).astype('float32')
    features['price_vs_search_mean'] = (price / (features['search_price_mean'] + 1)).astype('float32')
    features['price_vs_search_min'] = (price / (features['search_price_min'] + 1)).astype('float32')


def add_pctr_features(features, search_id):
    """Добавляет средний pctr, его разброс и размер выдачи."""
    group = features.groupby(search_id, sort=False)['pctr']
    features['search_pctr_mean'] = group.transform('mean').astype('float32')
    features['search_pctr_std'] = group.transform('std').astype('float32')
    features['search_size'] = group.transform('size').astype('int32')


def make_features(data, vectorizer, batch_size=20_000, *, bm25, word_svd=None):
    """Собирает исходные поля, текстовые признаки и статистику выдачи."""
    excluded = ['search_id', 'item_id', 'day', 'target', 'query', 'title']
    features = data.drop(columns=excluded, errors='ignore')
    queries = data['query'].fillna('')
    titles = data['title'].fillna('')
    for name, values in word_match_features(queries, titles, bm25).items():
        features[name] = values
    add_search_features(features, data['search_id'])
    add_pctr_features(features, data['search_id'])

    similarity = np.empty(len(data), dtype=np.float32)
    # У одинаковых запросов один вектор. query_codes указывает, какой брать для строки.
    query_codes, unique_queries = pd.factorize(queries)
    if len(unique_queries):
        query_vectors = vectorizer.transform(unique_queries)

    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        title_vectors = vectorizer.transform(titles.iloc[start:stop])
        query_batch = query_vectors[query_codes[start:stop]]
        # У нормированных векторов скалярное произведение равно косинусному сходству.
        batch_similarity = query_batch.multiply(title_vectors).sum(axis=1)
        similarity[start:stop] = np.asarray(batch_similarity).ravel()

    features['tfidf_similarity'] = similarity
    add_number_features(features, queries, titles)
    if word_svd is not None:
        features = pd.concat([features, word_svd_features(queries, titles, word_svd, batch_size)], axis=1)
    return features


def load_bi_encoder(bi_model, device=None):
    """Загружает модель для раздельного кодирования запросов и заголовков."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    model_kwargs = {'dtype': dtype, 'attn_implementation': 'eager'}
    bi_encoder = SentenceTransformer(bi_model, device=device, model_kwargs=model_kwargs)
    bi_encoder.max_seq_length = 96
    return bi_encoder


def load_cross_encoder(cross_model, device=None):
    """Загружает Cross-Encoder для оценки пары «запрос — заголовок»."""
    import torch
    from sentence_transformers import CrossEncoder

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    return CrossEncoder(
        cross_model,
        max_length=128,
        device=device,
        activation_fn=torch.nn.Identity(),
        model_kwargs={'dtype': dtype, 'attn_implementation': 'eager'},
    )


def cross_encoder_scores(candidates, encoder):
    """Оценивает уникальные пары текстов и возвращает скоры в порядке кандидатов."""
    texts = candidates[['query', 'title']].fillna('').apply(lambda col: col.str.strip())
    valid = texts['query'].ne('') & texts['title'].ne('')
    scores = np.full(len(candidates), np.nan, dtype=np.float32)
    if not valid.any():
        return scores

    codes, unique_pairs = pd.factorize(pd.MultiIndex.from_frame(texts.loc[valid]))
    unique_scores = np.empty(len(unique_pairs), dtype=np.float32)
    for start in range(0, len(unique_pairs), 20_000):
        stop = min(start + 20_000, len(unique_pairs))
        pairs = list(unique_pairs[start:stop])
        unique_scores[start:stop] = encoder.predict(pairs, batch_size=32, show_progress_bar=False)
        if stop == len(unique_pairs) or stop % 100_000 == 0:
            print(f'  Cross-encoder: {stop:,}/{len(unique_pairs):,} пар', flush=True)
    scores[valid.to_numpy()] = unique_scores[codes]
    return scores


def make_oof_features(rows, tfidf, bm25, word_svd, bi_encoder):
    """Собирает признаки L1 для одного дня и приводит числовые поля к float32."""
    features = make_features(rows, tfidf, bm25=bm25, word_svd=word_svd)
    features['bi_encoder_similarity'] = bi_encoder_scores(rows, bi_encoder)
    numeric = features.drop(columns=['category', 'location_id']).select_dtypes('number').columns
    return features.astype(dict.fromkeys(numeric, np.float32))


def price_text_tokens(text):
    """Выделяет слова, числа и первое слово для расчёта ценовых признаков."""
    tokens = PRICE_WORDS.findall(text.lower().replace('ё', 'е'))
    words = [token for token in tokens if token.isalpha()]
    numbers = {token.replace(',', '.') for token in tokens if token[0].isdigit()}
    return set(words), numbers, words[0] if words else ''


def price_features(rows):
    """Считает семь ценовых признаков по полной выдаче."""
    counts = np.empty((len(rows), 2), dtype=np.float32)
    queries = rows['query'].fillna('')
    titles = rows['title'].fillna('')
    cached_tokens = lru_cache(maxsize=24000)(price_text_tokens)
    query_tokens = {query: cached_tokens(query) for query in queries.unique()}
    title_heads = []
    for i, (query, title) in enumerate(zip(queries, titles)):
        query_words, query_numbers, _ = query_tokens[query]
        title_words, title_numbers, head = cached_tokens(title)
        counts[i] = (
            len(query_words & title_words) / len(query_words) if query_words else -1,
            len(query_numbers & title_numbers) / len(query_numbers) if query_numbers else -1,
        )
        title_heads.append(head)
    log_price = np.log1p(rows['price'].clip(lower=0))
    search_id = rows['search_id']
    groups = {
        'head': [search_id, pd.Series(title_heads, index=rows.index)],
        'matched_peer': [search_id, counts[:, 0], counts[:, 1]],
    }
    features = {}
    for name, keys in groups.items():
        peers = log_price.groupby(keys, sort=False)
        features[f'{name}_count'] = peers.transform('size')
        features[f'{name}_price_gap'] = log_price - peers.transform('median')
        features[f'{name}_price_percentile'] = peers.rank(pct=True)
    budget = np.log1p(rows['user_logcat_median_view_price_7d'].clip(lower=0))
    gap = (budget - log_price).abs()
    features['budget_gap_rank'] = gap.groupby(search_id, sort=False).rank(pct=True)
    return pd.DataFrame(features).astype('float32')


def pctr_disagreement(features, search_id, cross_rank):
    """Вычитает ранг по pCTR из ранга по Cross-Encoder."""
    pctr_rank = features['pctr'].groupby(search_id).rank(ascending=False)
    return (cross_rank - pctr_rank).to_frame('pctr_cross_rank_gap')


def add_pctr_price_inputs(candidates, features, prices):
    """Добавляет ценовые признаки и разницу рангов Cross-Encoder и pCTR."""
    search_id = candidates['search_id']
    cross_rank = features['cross_score'].groupby(search_id).rank(ascending=False)
    gap = pctr_disagreement(features, search_id, cross_rank)
    return pd.concat([features, prices, gap], axis=1)


def add_regression_score(candidates, features, name, scores):
    """Добавляет прогноз регрессора и место объявления по этому прогнозу."""
    if not np.isfinite(scores).all():
        raise ValueError(f'Некорректный прогноз {name}')
    ordered = candidates.assign(score=scores).sort_values(['score', 'item_id'], ascending=[False, True])
    ranks = ordered.groupby('search_id', sort=False).cumcount() + 1
    return features.assign(**{f'{name}_score': scores, f'{name}_rank': ranks})
