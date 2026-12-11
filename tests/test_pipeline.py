"""Regression tests for causal inputs, graph models, and rare-event metrics."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from observe.data import load_transactions, chronological_splits
from observe.graph import TemporalGraph, visibility, tabular
from observe.models import MessagePassing, TransactionGNN
from observe.training import calibrate, tensors
from observe.evaluation import RankedAP, paired_block_bootstrap, expected_budget_hits


def fixture():
    frame = load_transactions(None, 3000, 42)
    frame['time'] = frame.time // 10
    splits = chronological_splits(frame)
    return frame, splits, TemporalGraph(frame, 113, 200, splits)


def test_chronology_and_ties():
    frame, splits, graph = fixture()
    for left, right in zip(list(splits.values()), list(splits.values())[1:]):
        assert frame.time.iloc[left[-1]] < frame.time.iloc[right[0]]
    for ranges in graph.ranges.values():
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            assert frame.time.iloc[end - 1] < frame.time.iloc[start]


def test_first_snapshot_no_history():
    frame, _, graph = fixture()
    block = next(graph.snapshots('train', np.ones(len(frame), bool)))
    assert block.edges.shape == (2, 0)
    assert np.all(block.node_features[:, 1:] == 0)


def test_future_mask_does_not_change_earlier_snapshot():
    frame, _, graph = fixture()
    mask = np.ones(len(frame), bool)
    reference = list(graph.snapshots('train', mask))[1]
    mask[reference.indices[0]:] = False
    candidate = list(graph.snapshots('train', mask))[1]
    assert np.array_equal(reference.edges, candidate.edges)
    assert np.array_equal(tabular(reference), tabular(candidate))


def test_nested_masks_and_same_bank():
    frame, _, _ = fixture()
    for mode in ('random', 'cross_bank', 'bank_silo'):
        assert np.all(visibility(frame, mode, .75, 3) <= visibility(frame, mode, .25, 3))
    assert np.array_equal(visibility(frame, 'cross_bank', 1., 3), frame.source_bank == frame.target_bank)


def test_zero_history_and_ablation_equivalent():
    frame, _, graph = fixture()
    full = next(graph.snapshots('test', np.ones(len(frame), bool))).ablate('no_history')
    empty = next(graph.snapshots('test', np.zeros(len(frame), bool)))
    assert np.array_equal(tabular(full), tabular(empty))
    for kind in ('sage', 'gin'):
        model = TransactionGNN(kind).eval()
        assert torch.allclose(model(*tensors(full, torch.device('cpu'))),
                              model(*tensors(empty, torch.device('cpu'))), atol=1e-6)


def test_delay_zero_history():
    frame, _, graph = fixture()
    assert all(block.historical_events == 0 for block in graph.snapshots('test', np.ones(len(frame), bool), 1.))


def test_message_passing_and_gradient():
    features = torch.tensor([[1., 2.], [3., 4.]])
    for kind in ('sage', 'gin'):
        layer = MessagePassing(2, kind)
        edge = torch.tensor([[0], [1]])
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.fill_(0.5)
        assert not torch.allclose(layer(features, edge), layer(features, torch.empty((2, 0), dtype=torch.long)))
        layer(features, edge).sum().backward()
        assert all(parameter.grad is not None for parameter in layer.parameters())


def test_tie_aware_review():
    assert expected_budget_hits(np.array([0, 1, 0, 1]), np.ones(4), .5) == 1.


def test_weighted_ap_matches_sklearn():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([.1, .8, .8, .7, .2, .4])
    blocks = np.array([0, 0, 1, 1, 2, 2])
    counts = np.array([2, 0, 1])
    assert np.isclose(RankedAP(y, p, blocks)(counts), average_precision_score(y, p, sample_weight=counts[blocks]))


def test_bootstrap_identity():
    y = np.array([0, 1, 0, 1])
    p = np.array([.1, .8, .3, .7])
    blocks = np.array([0, 0, 1, 1])
    assert paired_block_bootstrap(y, p, p, blocks, 20, 42) == (0., 0., 20)


def test_calibration_does_not_reverse_rank():
    y = np.array([0, 0, 1, 1])
    x = np.array([4., 3., 2., 1.])
    cal = calibrate(x, y)
    assert cal.fallback and np.allclose(cal(x), .5)


def test_local_silo_visibility_and_target_pairing():
    from observe.graph import silo_assignment
    frame, splits, graph = fixture()
    sending, receiving = silo_assignment(frame, 1., 42)
    mask = np.ones(len(frame), bool)
    blocks = list(graph.snapshots('test', mask, silo_groups=(sending, receiving)))
    assert np.array_equal(np.sort(np.concatenate([b.indices for b in blocks])), splits['test'])
    for block in blocks:
        group = sending[block.indices[0]]
        assert np.all(sending[block.indices] == group)
        start = next(s for s, e in graph.ranges['test'] if s <= block.indices[0] < e)
        old = np.arange(max(0, start - graph.history_size), start)
        visible = (sending[old] == group) | (receiving[old] == group)
        assert block.historical_events == int(visible.sum())


def test_aml_csv_adapter(tmp_path):
    import pandas as pd
    frame = load_transactions(None, 3000, 42)
    data = pd.DataFrame({
        'Timestamp': pd.date_range('2026-01-01', periods=len(frame), freq='min'),
        'From Bank': frame.source_bank,
        'To Bank': frame.target_bank,
        'Account': frame.source,
        'Account.1': frame.target,
        'Amount Received': frame.amount,
        'Is Laundering': frame.label,
    }).iloc[::-1]
    path = tmp_path / 'transactions.csv'
    data.to_csv(path, index=False)
    loaded = load_transactions(path, 2000, 42)
    assert len(loaded) == 2000 and loaded.time.is_monotonic_increasing
    assert np.array_equal(loaded.label.to_numpy(), frame.label.iloc[:2000].to_numpy())
    chronological_splits(loaded)


def test_weighted_ap_randomized():
    rng = np.random.default_rng(42)
    for _ in range(20):
        y = rng.integers(0, 2, 100)
        p = rng.integers(0, 5, 100).astype(float)
        blocks = np.arange(100) // 10
        counts = rng.multinomial(10, np.full(10, .1))
        result = RankedAP(y, p, blocks)(counts)
        expected = average_precision_score(y, p, sample_weight=counts[blocks])
        assert np.isclose(result, expected)
