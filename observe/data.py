"""Input validation and chronological partitions for transaction classification."""
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ('Timestamp', 'From Bank', 'To Bank', 'Account', 'Account.1',
           'Amount Received', 'Is Laundering')


def load_transactions(path: Path | None, max_rows: int, seed: int) -> pd.DataFrame:
    """Read only required columns; sort the entire input before taking a prefix.

    A prefix is deliberately not a random sample. Real input is held in RAM,
    so very large AMLworld variants may require more memory than HI-Small.
    """
    if path is None:
        rng = np.random.default_rng(seed)
        n = max_rows or 6000
        source, target = rng.integers(0, 300, size=(2, n))
        labels = ((source % 17 == 0) & (target % 3 == 0)) | (rng.random(n) < .025)
        frame = pd.DataFrame(dict(time=np.arange(n), source=source.astype(str),
            target=target.astype(str), source_bank=source % 8, target_bank=target % 8,
            amount=rng.lognormal(4 + labels * .7, 1), label=labels.astype(np.int8)))
    else:
        raw = pd.read_csv(path, usecols=list(COLUMNS),
                          dtype={c: 'string' for c in COLUMNS[1:5]})
        frame = pd.DataFrame(dict(time=pd.to_datetime(raw['Timestamp'], errors='raise'),
            source=raw['From Bank'] + ':' + raw['Account'],
            target=raw['To Bank'] + ':' + raw['Account.1'],
            source_bank=raw['From Bank'], target_bank=raw['To Bank'],
            amount=pd.to_numeric(raw['Amount Received']), label=pd.to_numeric(raw['Is Laundering'])))
        del raw
    if frame.isna().any().any() or not frame.label.isin([0, 1]).all():
        raise ValueError('Missing input values or non-binary labels.')
    if not np.isfinite(frame.amount.to_numpy(float)).all() or (frame.amount < 0).any():
        raise ValueError('Amounts must be finite and nonnegative.')
    frame = frame.sort_values('time', kind='stable').reset_index(drop=True)
    if max_rows:
        frame = frame.iloc[:max_rows].copy()
    # Shared integer account IDs avoid repeatedly encoding strings per condition.
    accounts = pd.Index(pd.concat([frame.source, frame.target]).unique())
    frame['source'] = accounts.get_indexer(frame.source).astype(np.int32)
    frame['target'] = accounts.get_indexer(frame.target).astype(np.int32)
    frame['label'] = frame.label.astype(np.int8)
    return frame


def chronological_splits(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    if len(frame) < 20:
        raise ValueError('At least 20 events are required.')
    times = frame.time.to_numpy()
    cuts = [int(np.searchsorted(times, times[int(len(times) * f)], side='left'))
            for f in (.5, .65, .8)]
    partitions = dict(zip(('train', 'calibration', 'validation', 'test'),
                          np.split(np.arange(len(frame)), cuts)))
    for name, indices in partitions.items():
        counts = frame.label.iloc[indices].value_counts().to_dict()
        if len(counts) != 2:
            raise ValueError(f'{name}: {counts}; use a larger chronological dataset.')
    return partitions
