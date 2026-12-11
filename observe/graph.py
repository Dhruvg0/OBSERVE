"""Causal, bounded graph snapshots and explicitly named observation proxies."""
from dataclasses import dataclass, replace
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Snapshot:
    indices: np.ndarray
    node_features: np.ndarray
    edges: np.ndarray
    endpoints: np.ndarray
    event_features: np.ndarray
    historical_events: int

    def ablate(self, kind: str) -> 'Snapshot':
        """Change inputs at inference, without changing targets or retraining."""
        if kind == 'no_topology':
            return replace(self, edges=np.empty((2, 0), dtype=np.int64))
        if kind == 'no_statistics':
            features = np.zeros_like(self.node_features)
            features[:, 0] = 1
            return replace(self, node_features=features)
        if kind == 'no_history':
            return self.ablate('no_topology').ablate('no_statistics')
        raise ValueError(f'Unknown ablation: {kind}')


def visibility(frame: pd.DataFrame, mode: str, level: float, seed: int) -> np.ndarray:
    """A global history mask, not a claim of real per-bank observability.

    The cross_bank proxy preferentially removes interbank events. The bank_silo
    proxy groups banks into synthetic silos and hides cross-silo events. All
    target events remain visible to the classifier by experimental design.
    """
    if not 0 <= level <= 1:
        raise ValueError('Removal level must be in [0, 1].')
    rng = np.random.default_rng(seed)
    draws = rng.random(len(frame))
    if mode == 'full':
        return np.ones(len(frame), dtype=bool)
    if mode == 'random':
        return draws >= level
    if mode == 'cross_bank':
        return (frame.source_bank == frame.target_bank).to_numpy() | (draws >= level)
    if mode == 'bank_silo':
        banks = pd.Index(pd.concat([frame.source_bank, frame.target_bank]).unique())
        groups = rng.integers(0, 8, size=len(banks))
        same = groups[banks.get_indexer(frame.source_bank)] == groups[banks.get_indexer(frame.target_bank)]
        return same | (draws >= level)
    raise ValueError(f'Unknown mask: {mode}')


class TemporalGraph:
    """Cache immutable encodings; build snapshots lazily for bounded memory."""

    def __init__(self, frame: pd.DataFrame, batch_size: int, history_size: int,
                 partitions: dict[str, np.ndarray]):
        self.source = frame.source.to_numpy(np.int64)
        self.target = frame.target.to_numpy(np.int64)
        self.amount = np.log1p(frame.amount.to_numpy(float)).astype(np.float32)
        self.same_bank = (frame.source_bank == frame.target_bank).to_numpy(np.float32)
        self.times = frame.time.to_numpy()
        self.history_size = history_size
        self.ranges: dict[str, list[tuple[int, int]]] = {}
        for name, indices in partitions.items():
            start, stop = int(indices[0]), int(indices[-1]) + 1
            ranges = []
            while start < stop:
                end = min(start + batch_size, stop)
                if end < stop:
                    end = min(int(np.searchsorted(self.times, self.times[end - 1], side='right')), stop)
                ranges.append((start, end))
                start = end
            self.ranges[name] = ranges

    def snapshots(
        self,
        partition: str,
        mask: np.ndarray,
        delay: float = 0.,
        silo_groups: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Iterator[Snapshot]:
        """Freeze historical evidence before each target block.

        A local silo sees historical transactions incident to that silo. Each
        current transaction is evaluated once, from its sending silo's view.
        The experiment is synthetic fragmentation, not a reconstruction of
        real interbank information-sharing or reporting arrangements.
        """
        for start, end in self.ranges[partition]:
            indices = np.arange(start, end)
            left = max(0, start - self.history_size)
            right = max(left, start - int(self.history_size * delay))
            old = np.flatnonzero(mask[left:right]) + left
            if silo_groups is None:
                yield self._snapshot(indices, old)
                continue

            sending, receiving = silo_groups
            for group in np.unique(sending[indices]):
                target_events = indices[sending[indices] == group]
                local_history = old[(sending[old] == group) | (receiving[old] == group)]
                yield self._snapshot(target_events, local_history)

    def _snapshot(self, indices: np.ndarray, old: np.ndarray) -> Snapshot:
        """Build one graph, using current endpoints but never current edges."""
        nodes = np.unique(np.concatenate([
            self.source[old], self.target[old],
            self.source[indices], self.target[indices],
        ]))
        u = np.searchsorted(nodes, self.source[old])
        v = np.searchsorted(nodes, self.target[old])
        a = np.searchsorted(nodes, self.source[indices])
        b = np.searchsorted(nodes, self.target[indices])
        out_degree = np.bincount(u, minlength=len(nodes))
        in_degree = np.bincount(v, minlength=len(nodes))
        amount_sum = np.bincount(u, weights=self.amount[old], minlength=len(nodes))
        features = np.column_stack([
            np.ones(len(nodes)),
            np.log1p(out_degree),
            np.log1p(in_degree),
            amount_sum / np.maximum(out_degree, 1),
        ]).astype(np.float32)
        # Direction remains in statistics; baseline topology is undirected.
        edges = np.unique(np.column_stack([np.r_[u, v], np.r_[v, u]]), axis=0).T
        edges = edges[:, edges[0] != edges[1]]
        events = np.column_stack([self.amount[indices], self.same_bank[indices]])
        return Snapshot(indices, features, edges, np.stack([a, b]), events, len(old))


def silo_assignment(
    frame: pd.DataFrame, level: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Nested synthetic partitions: levels .25/.5/.75/1 map to 2/4/8/16 silos."""
    if not 0 < level <= 1:
        raise ValueError('Silo level must be in (0, 1].')
    banks = pd.Index(pd.concat([frame.source_bank, frame.target_bank]).unique())
    finest = np.random.default_rng(seed).integers(0, 16, size=len(banks))
    count = 2 ** int(np.ceil(4 * level))
    groups = finest // (16 // count)
    return groups[banks.get_indexer(frame.source_bank)], groups[banks.get_indexer(frame.target_bank)]


def tabular(snapshot: Snapshot) -> np.ndarray:
    """Current event plus causal endpoint statistics (no account IDs)."""
    return np.column_stack([snapshot.event_features,
        snapshot.node_features[snapshot.endpoints[0]],
        snapshot.node_features[snapshot.endpoints[1]]])
