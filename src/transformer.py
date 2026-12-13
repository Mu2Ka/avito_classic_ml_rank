"""L3. Поправка к прогнозу CatBoost для каждого объявления в топ-30."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .rmse import normalized_candidate_targets
from .yetirank import TOP_K


# Optuna №26
EPOCHS = 4
ALPHA = 0.05
PARAMS = dict(
    d_model=128, num_layers=2, num_heads=4, dim_feedforward=192,
    dropout=0.3584698864057321, learning_rate=0.0016618096697724584,
    weight_decay=0.009991647057423829, batch_size=64,
)


def transformer_examples(prepared, days, *, training):
    """Объединяет признаки кандидатов и вычисляет остаток для размеченных выдач."""
    parts = []
    for day in days:
        ranked, candidates, features = prepared[day]
        keys = candidates[['search_id', 'first_position']].copy()
        if 'target' in candidates:
            mixed = candidates.groupby('search_id')['target'].transform('nunique').gt(1)
            if training:
                keys = keys.loc[mixed]
            target = normalized_candidate_targets(ranked, candidates.loc[keys.index])
            keys['residual'] = target - features.loc[keys.index, 'catboost_score']
            keys['use_in_loss'] = mixed.loc[keys.index]
        else:
            keys['residual'] = 0.0
            keys['use_in_loss'] = False
        parts.append(pd.concat([keys, features.loc[keys.index]], axis=1))
    return pd.concat(parts, ignore_index=True)


def transformer_batches(examples, preprocessing=None, *, top_k=TOP_K):
    """Нормирует признаки и собирает тензоры выдач с масками пустых позиций."""
    categorical = ['category', 'location_id']
    numeric = examples.drop(columns=[
        'search_id', 'first_position', 'residual', 'use_in_loss', *categorical,
    ]).replace([np.inf, -np.inf], np.nan)
    if preprocessing is None:
        means = numeric.mean().fillna(0).to_numpy(dtype=np.float32)
        scales = numeric.std(ddof=0).replace(0, 1).fillna(1).to_numpy(dtype=np.float32)
        vocabularies = [pd.Index(examples[column].dropna().unique()) for column in categorical]
        preprocessing = means, scales, vocabularies
    means, scales, vocabularies = preprocessing

    values = numeric.to_numpy(dtype=np.float32, copy=True)
    values -= means
    values /= scales
    np.nan_to_num(values, copy=False, nan=0, posinf=0, neginf=0)
    np.clip(values, -10, 10, out=values)
    category_ids = np.column_stack([
        vocab.get_indexer(examples[column]) + 1 for column, vocab in zip(categorical, vocabularies)
    ])

    group, searches = pd.factorize(examples['search_id'], sort=False)
    position = examples['first_position'].to_numpy()
    shape = (len(searches), top_k)
    numeric_slates = np.zeros((*shape, values.shape[1]), dtype=np.float32)
    categorical_slates = np.zeros((*shape, category_ids.shape[1]), dtype=np.int64)
    valid = np.zeros(shape, dtype=bool)
    residuals = np.zeros(shape, dtype=np.float32)
    loss_mask = np.zeros(shape, dtype=bool)
    numeric_slates[group, position] = values
    categorical_slates[group, position] = category_ids
    valid[group, position] = True
    residuals[group, position] = examples['residual'].to_numpy(dtype=np.float32)
    loss_mask[group, position] = examples['use_in_loss'].to_numpy()
    arrays = [numeric_slates, categorical_slates, valid, residuals, loss_mask]
    dataset = torch.utils.data.TensorDataset(*map(torch.from_numpy, arrays))
    return dataset, preprocessing, (group, position)


class SlateTransformer(nn.Module):
    def __init__(self, numeric_features, vocabularies, d_model, num_layers, num_heads, dim_feedforward, dropout):
        """Создаёт эмбеддинги, слои внимания и выходной слой с нулевыми весами."""
        super().__init__()
        self.category = nn.Embedding(len(vocabularies[0]) + 1, 4, padding_idx=0)
        self.location = nn.Embedding(len(vocabularies[1]) + 1, 8, padding_idx=0)
        self.position = nn.Embedding(TOP_K + 1, d_model, padding_idx=0)
        self.project = nn.Linear(numeric_features + 12, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.score = nn.Linear(d_model, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, numeric, categorical, valid):
        """Предсказывает поправку к скору L2 для каждого объявления в выдаче."""
        inputs = torch.cat([
            numeric, self.category(categorical[..., 0]), self.location(categorical[..., 1]),
        ], dim=-1)
        positions = torch.arange(1, valid.shape[1] + 1, device=valid.device) * valid
        hidden = self.project(inputs) + self.position(positions)
        hidden = self.encoder(hidden, src_key_padding_mask=~valid)
        return self.score(hidden).squeeze(-1)


def run_epoch(model, loader, device, optimizer=None):
    """Выполняет эпоху обучения или возвращает MSE и прогнозы без обновления весов."""
    training = optimizer is not None
    model.train(training)
    total_loss, count = 0.0, 0
    predictions = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            numeric, categorical, valid, residual, mask = [tensor.to(device) for tensor in batch]
            delta = model(numeric, categorical, valid)
            squared = (delta - residual).square().masked_fill(~mask, 0).sum()
            if training:
                optimizer.zero_grad(set_to_none=True)
                (squared / mask.sum().clamp_min(1)).backward()
                optimizer.step()
            else:
                total_loss += squared.item()
                count += mask.sum().item()
                predictions.append(delta.cpu().numpy())
    if not training:
        return total_loss / count if count else np.nan, np.concatenate(predictions)


def residual_epochs(inputs, day, device, params=PARAMS, epochs=EPOCHS, seed=42, *, each_epoch=False, curves=False):
    """Обучает Transformer и возвращает поправки и ошибки на выбранных эпохах."""
    if any(not inputs[i][2].columns.equals(inputs[day][2].columns) for i in range(2, day)):
        raise ValueError('Признаки Transformer на обучении и прогнозе различаются')
    if device.type == 'cuda':
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(seed)
    options = params.copy()
    batch_size = options.pop('batch_size')
    lr = options.pop('learning_rate')
    decay = options.pop('weight_decay')
    examples = transformer_examples(inputs, range(2, day), training=True)
    data, prep, _ = transformer_batches(examples)
    model = SlateTransformer(data.tensors[0].shape[-1], prep[2], **options).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5], gamma=0.1)
    train_loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    if curves:
        # Отдельный генератор сохраняет перестановку батчей исходного обучения.
        train_eval = DataLoader(data, batch_size=batch_size, generator=torch.Generator())
    examples = transformer_examples(inputs, [day], training=False)
    validation, _, positions = transformer_batches(examples, prep)
    val_loader = DataLoader(validation, batch_size=batch_size)
    for epoch in range(1, epochs + 1):
        run_epoch(model, train_loader, device, optimizer)
        schedule.step()
        if epoch < epochs and not each_epoch:
            continue
        train_mse = run_epoch(model, train_eval, device)[0] if curves else None
        val_mse, predictions = run_epoch(model, val_loader, device)
        delta = predictions[positions]
        if not np.isfinite(delta).all():
            raise ValueError('Некорректная поправка Transformer')
        yield epoch, delta, train_mse, val_mse


def save_transformer_curves(history, baseline, directory=Path('docs')):
    """Сохраняет MSE и NDCG@10 по эпохам в CSV и строит графики."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(history)
    frame['l2_ndcg'] = baseline
    frame.to_csv(directory / 'transformer-training.csv', index=False)
    figure = Figure(figsize=(12, 4.2), layout='constrained')
    loss, quality = figure.subplots(1, 2)
    epochs = frame['epoch']
    for axis in (loss, quality):
        axis.set_xticks(epochs)
        axis.set_xlabel('Эпоха')
        axis.grid(axis='y', color='#e1e6eb')
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.tick_params(length=0, pad=7)
        axis.yaxis.set_major_formatter(FormatStrFormatter('%.5f'))
        axis.margins(x=0.08, y=0.22)
    loss.set_title('MSE для поправки к скору L2', loc='left', weight='bold', pad=12)
    loss.plot(epochs, frame['train_mse'], 'o-', color='#2558b9', label='Обучение · день 2')
    loss.plot(epochs, frame['val_mse'], 's-', color='#bf5817', label='Валидация · день 3')
    quality.set_title('NDCG@10 на дне 3', loc='left', weight='bold', pad=12)
    quality.plot(epochs, frame['ndcg'], 'o-', color='#007867', label=f'L2 + Transformer · α = {ALPHA}')
    quality.axhline(baseline, color='#56647a', ls='--', label=f'L2 · {baseline:.6f}')
    for axis in (loss, quality):
        axis.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)
    figure.savefig(directory / 'transformer-training.png', dpi=160)
