"""Model fitting, streaming inference and held-out monotone calibration."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier

from .graph import Snapshot, tabular
from .models import TransactionGNN

Blocks = Callable[[], Iterable[Snapshot]]
MODEL_NAMES = ('event_logistic', 'event_xgb', 'history_xgb', 'sage', 'gin')


def tensors(block: Snapshot, device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(torch.as_tensor(value, device=device) for value in
                 (block.node_features, block.edges, block.endpoints, block.event_features))


def fit_models(blocks: Blocks, labels: np.ndarray, epochs: int, seed: int,
               device: torch.device, weight_cap: float, tune_history: bool = False) -> dict:
    """Use training labels only; retain tabular features, not entire graph snapshots."""
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    features, targets = [], []
    for block in blocks():
        features.append(tabular(block))
        targets.append(labels[block.indices])
    boundaries = np.cumsum([len(t) for t in targets])
    x, y = np.concatenate(features), np.concatenate(targets)
    del features, targets
    weight = min(float((y == 0).sum() / (y == 1).sum()), weight_cap)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500,
                                  class_weight={0: 1., 1: weight}, random_state=seed))
    logistic.fit(x[:, :2], y)
    models = {'event_logistic': logistic}
    for name, values in [('event_xgb', x[:, :2]), ('history_xgb', x)]:
        estimator = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.1,
            n_jobs=2, random_state=seed, scale_pos_weight=weight, eval_metric='logloss',
            tree_method='hist')
        estimator.fit(values, y)
        models[name] = estimator
    if tune_history:
        models['tuned_history_xgb'], models['_tuning'] = tune_history_model(
            x,y,boundaries,weight_cap,seed,models['history_xgb'])
    del x, y
    # Train each GNN in a separate pass; graph windows are regenerated lazily.
    for kind in ('sage', 'gin'):
        model = TransactionGNN(kind).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
        for epoch in range(epochs):
            model.train()
            total, count = 0., 0
            for block in blocks():
                optimizer.zero_grad(set_to_none=True)
                target = torch.as_tensor(labels[block.indices], dtype=torch.float32, device=device)
                loss = criterion(model(*tensors(block, device)), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite {kind} loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                total += float(loss.detach()) * len(target)
                count += len(target)
            print(f'  {kind} epoch {epoch+1}/{epochs}: loss={total/count:.5f}', flush=True)
        models[kind] = model
    return models



def tune_history_model(x, y, boundaries, weight_cap, seed, default):
    """Small chronological inner-training search; no calibration/test labels.

    All candidates see the same earlier training prefix. Refit the winner on
    the full training partition. The original XGBoost remains CARE's anchor.
    """
    from sklearn.metrics import average_precision_score
    eligible=boundaries[boundaries<len(y)]
    if len(eligible)==0:
        return default,dict(fallback=True,reason='No inner training boundary',candidates=[])
    split=int(eligible[np.argmin(np.abs(eligible-.8*len(y)))])
    if len(np.unique(y[:split]))<2 or len(np.unique(y[split:]))<2:
        return default,dict(fallback=True,reason='Missing inner-split class',candidates=[])
    configurations=[dict(max_depth=4,n_estimators=100,learning_rate=.1,weight_power=1.),
                    dict(max_depth=6,n_estimators=120,learning_rate=.08,weight_power=1.),
                    dict(max_depth=4,n_estimators=120,learning_rate=.08,weight_power=.5)]

    def estimator(config, target):
        values=dict(config)
        power=values.pop('weight_power')
        ratio=min(float((target==0).sum()/(target==1).sum())**power,weight_cap)
        return XGBClassifier(**values,n_jobs=2,random_state=seed,scale_pos_weight=ratio,
                             eval_metric='logloss',tree_method='hist')

    rows=[]
    for config in configurations:
        model=estimator(config,y[:split]).fit(x[:split],y[:split])
        ap=float(average_precision_score(y[split:],model.predict(x[split:],output_margin=True)))
        rows.append(dict(**config,inner_ap=ap))
    chosen=max(range(len(rows)),key=lambda i:rows[i]['inner_ap'])
    final=default if chosen==0 else estimator(configurations[chosen],y).fit(x,y)
    return final,dict(fallback=False,inner_rows=split,inner_validation_positives=int(y[split:].sum()),
                      selected=chosen,candidates=rows)


def predict(models: dict, blocks: Iterable[Snapshot], device: torch.device,
            ablation: str | None = None, capture_context: bool = False):
    output = {name: [] for name in MODEL_NAMES}
    if 'tuned_history_xgb' in models:
        output['tuned_history_xgb'] = []
    total_history, total_events = 0, 0
    event_indices = []
    contexts = []
    for kind in ('sage', 'gin'):
        models[kind].eval()
    with torch.inference_mode():
        for block in blocks:
            event_indices.append(block.indices)
            total_history += block.historical_events * len(block.indices)
            total_events += len(block.indices)
            if ablation:
                block = block.ablate(ablation)
            x = tabular(block)
            if capture_context:
                # Per-event local evidence; never use hidden reference counts.
                a, b = block.endpoints
                degree = np.bincount(block.edges[1], minlength=len(block.node_features))
                contexts.append(np.column_stack([
                    np.full(len(a), np.log1p(block.historical_events)),
                    block.node_features[a, 1:3], block.node_features[b, 1:3],
                    np.log1p(degree[a]), np.log1p(degree[b]),
                ]).astype(np.float32))
            output['event_logistic'].append(models['event_logistic'].decision_function(x[:, :2]))
            output['event_xgb'].append(models['event_xgb'].predict(x[:, :2], output_margin=True))
            output['history_xgb'].append(models['history_xgb'].predict(x, output_margin=True))
            if 'tuned_history_xgb' in models:
                output['tuned_history_xgb'].append(models['tuned_history_xgb'].predict(x, output_margin=True))
            graph_inputs = tensors(block, device)
            for kind in ('sage', 'gin'):
                output[kind].append(models[kind](*graph_inputs).cpu().numpy())
    indices = np.concatenate(event_indices)
    order = np.argsort(indices, kind='stable')
    if not np.array_equal(indices[order], np.arange(indices.min(), indices.max() + 1)):
        raise AssertionError('Inference lost or duplicated target events')
    scores = {name: np.concatenate(parts)[order] for name, parts in output.items()}
    if capture_context:
        return scores, np.concatenate(contexts)[order]
    return scores, total_history / total_events


@dataclass(frozen=True)
class Calibrator:
    center: float
    scale: float
    slope: float
    intercept: float
    fallback: bool

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        z = np.clip(self.slope * (logits.astype(float) - self.center) / self.scale + self.intercept, -50, 50)
        return 1 / (1 + np.exp(-z))


def calibrate(logits: np.ndarray, labels: np.ndarray) -> Calibrator:
    """Fit Platt scaling on untouched natural-prevalence data.

    A negative fitted slope is not silently allowed to reverse a ranking.
    In that case use a constant prevalence predictor and flag the failure.
    Ranking metrics always use raw margins, not calibrated probabilities.
    """
    center, scale = float(logits.mean()), max(float(logits.std()), 1e-8)
    model = LogisticRegression(C=1., max_iter=1000).fit(((logits-center)/scale)[:, None], labels)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        prevalence = float(labels.mean())
        return Calibrator(center, scale, 0., float(np.log(prevalence/(1-prevalence))), True)
    return Calibrator(center, scale, slope, float(model.intercept_[0]), False)
