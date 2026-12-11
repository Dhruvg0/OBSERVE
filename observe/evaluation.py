"""Rare-event metrics, tie-aware review budgets and paired block bootstrap."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def budget_cutoff(scores: np.ndarray, fraction: float) -> float:
    """Validation-only threshold; ties can exceed nominal capacity on test."""
    count = max(1, int(np.ceil(len(scores) * fraction)))
    return float(np.partition(scores, len(scores)-count)[len(scores)-count])


def expected_budget_hits(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    """Expected hits at exact review capacity under uniform boundary tie breaking."""
    count = max(1, int(np.ceil(len(scores)*fraction)))
    cutoff = budget_cutoff(scores, fraction)
    above, tied = scores > cutoff, scores == cutoff
    remaining = count - int(above.sum())
    return float(labels[above].sum() + remaining * labels[tied].mean())


def metrics(labels: np.ndarray, logits: np.ndarray, probabilities: np.ndarray,
            threshold: float, budget: float) -> dict:
    if not (np.isfinite(logits).all() and np.isfinite(probabilities).all()):
        raise ValueError('Nonfinite prediction detected.')
    positive = labels == 1
    review = logits >= threshold
    count = max(1, int(np.ceil(len(labels)*budget)))
    hits = expected_budget_hits(labels, logits, budget)
    prevalence = float(labels.mean())
    unique, frequencies = np.unique(logits, return_counts=True)
    # Equal-width ECE is descriptive only; rare-class reliability also exported.
    bins = np.minimum((probabilities * 10).astype(int), 9)
    ece = 0.
    for index in range(10):
        selected = bins == index
        if selected.any():
            ece += selected.mean() * abs(probabilities[selected].mean()-labels[selected].mean())
    return dict(ap=average_precision_score(labels, logits), auc=roc_auc_score(labels, logits),
        ap_lift=average_precision_score(labels, logits)/prevalence,
        calibrated_ap=average_precision_score(labels, probabilities),
        rounded_ap=average_precision_score(labels, np.round(logits.astype(float), 5)),
        brier=brier_score_loss(labels, probabilities), prevalence_brier=prevalence*(1-prevalence),
        ece=ece, mean_probability=float(probabilities.mean()), prevalence=prevalence,
        threshold_recall=float(review[positive].mean()), threshold_review_rate=float(review.mean()),
        budget_recall=hits/positive.sum(), budget_precision=hits/count,
        positive_probability_mean=float(probabilities[positive].mean()),
        negative_probability_mean=float(probabilities[~positive].mean()),
        unique_scores=int(len(unique)), largest_tie_fraction=float(frequencies.max()/len(labels)),
        logit_std=float(logits.std()), logit_min=float(logits.min()), logit_max=float(logits.max()))


class RankedAP:
    """Weighted AP with fixed score ties and resampled temporal blocks.

    AP changes only at thresholds containing positive examples. For rare-event
    datasets, cache cumulative counts at those thresholds by temporal block.
    Fall back to the sorted-event representation when that cache is too large.
    """

    def __init__(self, labels: np.ndarray, scores: np.ndarray, blocks: np.ndarray):
        self.positive_prefix = None
        self.total_prefix = None
        thresholds = -np.unique(scores[labels == 1])[::-1]
        block_count = int(blocks.max()) + 1
        if len(thresholds) * block_count <= 2_000_000:
            shape = (block_count, len(thresholds))
            self.positive_prefix = np.zeros(shape, dtype=np.float64)
            self.total_prefix = np.zeros(shape, dtype=np.float64)
            order = np.argsort(blocks, kind='stable')
            boundaries = np.searchsorted(blocks[order], np.arange(block_count + 1))
            for block in range(block_count):
                indices = order[boundaries[block]:boundaries[block + 1]]
                values = np.sort(-scores[indices])
                positive = np.sort(-scores[indices[labels[indices] == 1]])
                self.total_prefix[block] = np.searchsorted(values, thresholds, side='right')
                self.positive_prefix[block] = np.searchsorted(positive, thresholds, side='right')
        else:
            order = np.argsort(-scores, kind='stable')
            self.labels = labels[order].astype(float)
            self.blocks = blocks[order]
            sorted_scores = scores[order]
            self.ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores)-1]

    @staticmethod
    def _integrate(true: np.ndarray, total: np.ndarray) -> float:
        if not len(true) or true[-1] == 0:
            return np.nan
        recall_step = np.diff(np.r_[0., true]) / true[-1]
        precision = np.divide(true, total, out=np.zeros_like(true), where=total > 0)
        return float(np.sum(recall_step * precision))

    def __call__(self, multiplicities: np.ndarray) -> float:
        if self.positive_prefix is not None:
            true = multiplicities @ self.positive_prefix
            total = multiplicities @ self.total_prefix
        else:
            weights = multiplicities[self.blocks]
            true = np.cumsum(weights*self.labels)[self.ends]
            total = np.cumsum(weights)[self.ends]
        return self._integrate(true, total)


def paired_block_bootstrap(labels: np.ndarray, observed: np.ndarray, reference: np.ndarray,
                           blocks: np.ndarray, count: int, seed: int) -> tuple[float, float, int]:
    """Resample contiguous blocks jointly; conditional on fitted models and view.

    Temporal blocks do not capture all account/network dependencies. Intervals
    are exploratory, not formal population guarantees or multi-seed intervals.
    """
    if count == 0:
        return np.nan, np.nan, 0
    n = int(blocks.max())+1
    if n < 2:
        return np.nan, np.nan, 0
    if np.array_equal(observed, reference):
        return 0., 0., count
    left, right = RankedAP(labels, observed, blocks), RankedAP(labels, reference, blocks)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(count):
        multiplicity = rng.multinomial(n, np.full(n, 1/n))
        delta = left(multiplicity)-right(multiplicity)
        if np.isfinite(delta):
            differences.append(delta)
    if len(differences) < max(2, int(.8*count)):
        return np.nan, np.nan, len(differences)
    low, high = np.quantile(differences, [.025, .975])
    return float(low), float(high), len(differences)


def reliability(labels: np.ndarray, probabilities: np.ndarray) -> list[dict]:
    """Equal-count bins, useful when predicted risks are very small."""
    order = np.argsort(probabilities, kind='stable')
    return [dict(bin=i, count=len(ix), positives=int(labels[ix].sum()),
                 mean_probability=float(probabilities[ix].mean()), empirical_rate=float(labels[ix].mean()))
            for i, ix in enumerate(np.array_split(order, min(10,len(order)))) if len(ix)]
