"""Подбор L2 или L3 на дне 3. День 4 используется только после выбора параметров."""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch

from src import tracking
from src.rmse import dcg_by_search, fit_l2, l2_split, score_slate
from src.transformer import residual_epochs
from train import add_data_args, cache_directory, load_candidates, transformer_inputs


ALPHAS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0)
BASE_TRANSFORMER = dict(d_model=96, num_layers=2, num_heads=2, dim_feedforward=192,
                        dropout=0.1, learning_rate=0.001, weight_decay=0.0, batch_size=128)


def update_table(prefix, row):
    """Добавляет строку в журнал экспериментов или обновляет её по префиксу."""
    path = Path(__file__).parent / 'docs' / 'EXPERIMENTS.md'
    text = path.read_text(encoding='utf-8')
    previous = next((line for line in text.splitlines() if line.startswith(prefix)), None)
    if previous:
        text = text.replace(previous, row)
    else:
        text = text.rstrip() + '\n' + row + '\n'
    path.write_text(text, encoding='utf-8')


def suggest_params(trial):
    """Возвращает базовые параметры L2 для первой попытки и выбор Optuna для остальных."""
    if trial.number == 0:
        return dict(depth=6, learning_rate=0.05)
    return dict(
        depth=trial.suggest_int('depth', 4, 10),
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 0.1, 100, log=True),
        random_strength=trial.suggest_float('random_strength', 0, 10),
        bootstrap_type='Bayesian',
        bagging_temperature=trial.suggest_float('bagging_temperature', 0, 5),
        border_count=trial.suggest_categorical('border_count', [64, 128, 254]),
        rsm=trial.suggest_float('rsm', 0.5, 1),
    )


def transformer_params(trial):
    """Подбирает параметры архитектуры и обучения Transformer для одной попытки Optuna."""
    return dict(
        d_model=trial.suggest_categorical('d_model', [32, 64, 96, 128, 192]),
        num_layers=trial.suggest_int('num_layers', 1, 4),
        num_heads=trial.suggest_categorical('num_heads', [2, 4, 8]),
        dim_feedforward=trial.suggest_categorical('dim_feedforward', [128, 192, 256, 384, 512]),
        dropout=trial.suggest_float('dropout', 0.05, 0.5),
        learning_rate=trial.suggest_float('learning_rate', 1e-5, 0.005, log=True),
        weight_decay=trial.suggest_float('weight_decay', 0.0, 0.01),
        batch_size=trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
    )


def validation_metric(day_data):
    """Готовит индексы для многократного расчёта NDCG@10 на одних и тех же выдачах."""
    ranked, candidates, _ = day_data
    ideal = dcg_by_search(ranked.sort_values('target', ascending=False))
    ideal = ideal[ideal > 0]
    rows = candidates.reset_index(drop=True)
    rows = rows[rows.search_id.isin(ideal.index)].sort_values('item_id', key=lambda s: s.astype(str))
    groups = ideal.index.get_indexer(rows.search_id)
    positions = rows.groupby('search_id', sort=False).cumcount().to_numpy()
    indices = np.full((len(ideal), 30), len(candidates), dtype=np.int64)
    indices[groups, positions] = rows.index
    gains = np.zeros_like(indices, dtype=float)
    gains[groups, positions] = rows.target.to_numpy()
    discount = 1 / np.log2(np.arange(2, 12))

    def ndcg(scores):
        """Считает средний NDCG@10 по заранее подготовленным индексам кандидатов."""
        slate = np.append(scores, -np.inf)[indices]
        order = np.argsort(-slate, axis=1, kind='stable')[:, :10]
        dcg = (np.take_along_axis(gains, order, axis=1) * discount).sum(axis=1)
        return float(np.mean(dcg / ideal.to_numpy()))

    return ndcg


def record_trial(trial, status, day4=None):
    """Записывает параметры и результаты попытки Optuna в журнал экспериментов."""
    attrs = trial.user_attrs
    prefix = f"| {attrs['name']} — "
    if 'trees' in attrs:
        params = attrs['model_params']
        details = f"RMSE, depth={params['depth']}, lr={params['learning_rate']:.6g}, {attrs['trees']} деревьев"
    else:
        p = trial.params
        details = (f"L2 №37 + Transformer, ширина {p['d_model']}, слои {p['num_layers']}, "
                   f"головы {p['num_heads']}, эпоха {attrs['epoch']}, α = {attrs['alpha']}")
    test = '—' if day4 is None else f'{day4:.6f}'
    update_table(prefix, f"{prefix}{details}, {status} | {attrs['day3']:.6f} | {test} | — |")


def evaluate_l2(trial, pool, validation, metric, threads):
    """Выбирает число деревьев CatBoost по NDCG@10 на дне 3."""
    params = suggest_params(trial)
    trial.set_user_attr('model_params', params)
    mlflow.log_params(dict(loss='RMSE', features=91, **params))
    checkpoints = [300] if trial.number == 0 else [100, 200, 300]
    for limit in (300, 1500):
        model = fit_l2(pool, params, limit, threads)
        scores = {}
        for trees in checkpoints:
            prediction = model.predict(validation, ntree_end=trees, thread_count=threads)
            scores[trees] = metric(prediction)
        trees = max(scores, key=scores.get)
        trial.report(scores[trees], step=limit)
        pruned = limit == 300 and trial.number > 0 and trial.should_prune()
        if trial.number == 0 or pruned:
            break
        checkpoints = range(100, 1501, 100)
    trial.set_user_attr('trees', trees)
    mlflow.log_metric('best_trees', trees)
    return scores[trees], pruned


def evaluate_l3(trial, inputs, metric, device):
    """Выбирает эпоху и вес поправки Transformer по NDCG@10 на дне 3."""
    params = transformer_params(trial)
    mlflow.log_params(dict(l2_trial=37, features=93, loss='residual-mse', max_epochs=15, alphas=ALPHAS, **params))
    base = inputs[3][2]['catboost_score'].to_numpy()
    best = -np.inf
    for epoch, delta, _, _ in residual_epochs(inputs, 3, device, params, 15, each_epoch=True):
        scores = {a: metric(base + a * delta) for a in ALPHAS}
        alpha = max(scores, key=scores.get)
        if scores[alpha] > best:
            best, best_epoch, best_alpha = scores[alpha], epoch, alpha
            best_scores = base + alpha * delta
        trial.report(scores[alpha], step=epoch)
        if epoch < 15 and trial.should_prune():
            break
    if not np.isclose(score_slate(inputs[3], best_scores), best, rtol=0, atol=1e-10):
        raise ValueError('Расхождение с конкурсной метрикой')
    trial.set_user_attr('epoch', best_epoch)
    trial.set_user_attr('alpha', best_alpha)
    mlflow.log_metrics(dict(best_epoch=best_epoch, best_alpha=best_alpha, epochs=epoch))
    return best, epoch < 15


def fixed_score(inputs, day, device, trial, seed, alpha):
    """Оценивает Transformer с заданными параметрами, эпохой и весом поправки."""
    epochs = trial.user_attrs['epoch']
    for _, delta, _, _ in residual_epochs(inputs, day, device, trial.params, epochs, seed):
        base = inputs[day][2]['catboost_score'].to_numpy()
        return score_slate(inputs[day], base + alpha * delta)


def confirm_l3(study, inputs, device, baseline):
    # Проверяем те же эпоху и α на двух дополнительных seed без повторного подбора.
    """Сравнивает финалистов по среднему NDCG@10 на трёх значениях seed."""
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    finalists = sorted(complete, key=lambda t: t.value, reverse=True)[:3]
    means = {}
    for trial in finalists:
        attrs = trial.user_attrs
        key = f'mean_{trial.number}'
        if key in study.user_attrs:
            means[trial.number] = study.user_attrs[key]
            continue
        scores = [trial.value]
        with mlflow.start_run(run_id=attrs['run_id']):
            for seed in (43, 44):
                score = fixed_score(inputs, 3, device, trial, seed, attrs['alpha'])
                print(f'CHECK #{trial.number} seed={seed} day3={score:.9f}', flush=True)
                scores.append(score)
            mean = float(np.mean(scores))
            mlflow.log_metrics(dict(ndcg_day3_seed43=scores[1], ndcg_day3_seed44=scores[2], ndcg_day3_mean=mean))
            record_trial(trial, f'seed 42, среднее по 3 seed {mean:.6f}')
            means[trial.number] = mean
            study.set_user_attr(key, mean)
    winner = max(finalists, key=lambda t: means[t.number])
    mean = means[winner.number]
    alpha = winner.user_attrs['alpha'] if mean > baseline else 0.0
    return winner, mean, alpha


def tune(args):
    """Подбирает параметры на дне 3 и проверяет выбранную модель на дне 4."""
    l3 = args.stage == 'l3'
    tracking.setup('L3_transformer' if l3 else 'L2_reranking', dagshub=args.dagshub)
    cache = cache_directory(args)
    storage = args.storage or cache / f'{args.stage}.db'
    storage.parent.mkdir(parents=True, exist_ok=True)
    # У прежних исследований run_id ссылаются на DagsHub.
    study_name = f'{args.stage}-{cache.name}'
    if not args.dagshub:
        study_name += '-local'
    study = optuna.create_study(
        study_name=study_name, storage='sqlite:///' + storage.resolve().as_posix(),
        direction='maximize', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5 if l3 else 0),
    )
    if 'day4' in study.user_attrs:
        print('Оценка завершена', study.user_attrs)
        return
    if study.trials:
        study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials))
    elif l3:
        study.enqueue_trial(BASE_TRANSFORMER)

    device = torch.device(args.device)
    with mlflow.start_run(run_name=f'{args.stage} · подготовка OOF'):
        mlflow.log_params(dict(top_k=30, last_day=3, stage=args.stage))
        prepared = load_candidates(args, cache, 3)
        metric = validation_metric(prepared[3])
        if l3:
            inputs = transformer_inputs(prepared, cache, args.threads)
            baseline = metric(inputs[3][2]['catboost_score'].to_numpy())
            mlflow.log_metric('l2_ndcg_day3', baseline)
        else:
            pool, validation = l2_split(prepared, 3)

    def objective(trial):
        """Оценивает одну конфигурацию L2 или L3 и передаёт результат в Optuna."""
        name = f'Optuna {args.stage.upper()} #{trial.number:02d} · {study.study_name}'
        with mlflow.start_run(run_name=name) as run:
            trial.set_user_attr('name', f'{name} · {run.info.run_id[:8]}')
            trial.set_user_attr('run_id', run.info.run_id)
            mlflow.log_params(dict(seed=42, top_k=30, trial=trial.number))
            if l3:
                score, pruned = evaluate_l3(trial, inputs, metric, device)
            else:
                score, pruned = evaluate_l2(trial, pool, validation, metric, args.threads)
            trial.set_user_attr('day3', score)
            mlflow.log_metrics(dict(ndcg_day3=score, pruned=int(pruned)))
            record_trial(trial, 'отсев' if pruned else 'seed 42')
        if pruned:
            raise optuna.TrialPruned()
        return score

    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    if done < args.trials:
        study.optimize(objective, n_trials=args.trials - done)
    if l3:
        best, mean, alpha = confirm_l3(study, inputs, device, baseline)
        status = f'среднее по 3 seed {mean:.6f}, итоговый α = {alpha}'
        study.set_user_attr('selected', [best.number, best.user_attrs['epoch'], alpha])
    else:
        best = study.best_trial
        status = 'выбор по дню 3'
        study.set_user_attr('selected', [best.number, best.user_attrs['trees']])
    attrs = best.user_attrs
    with mlflow.start_run(run_id=attrs['run_id']):
        final = load_candidates(args, cache, 4)
        if l3:
            final_inputs = transformer_inputs(final, cache, args.threads)
            score = fixed_score(final_inputs, 4, device, best, 42, alpha)
            mlflow.log_metric('final_alpha', alpha)
        else:
            final_pool, test = l2_split(final, 4)
            model = fit_l2(final_pool, attrs['model_params'], attrs['trees'], args.threads)
            score = score_slate(final[4], model.predict(test, thread_count=args.threads))
        mlflow.log_metric('ndcg_day4', score)
        record_trial(best, status, score)
        study.set_user_attr('day4', score)
        print(f'Лучший #{best.number} · день 3 {best.value:.9f} · день 4 {score:.9f}', best.params)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--stage', choices=['l2', 'l3'], required=True)
    parser.add_argument('--storage', type=Path)
    parser.add_argument('--trials', type=int)
    args = parser.parse_args()
    if args.trials is None:
        args.trials = 30 if args.stage == 'l3' else 50
    if args.trials < 1 or args.threads < 1:
        parser.error('Число запусков и потоков должно быть положительным')
    tune(args)
