"""Aggregate completed runs and produce diagnostic figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def summarize(output: Path) -> None:
    files = sorted(output.glob('seed-*/metrics.csv'))
    metrics = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    metrics.to_csv(output / 'metrics.csv', index=False)
    by_seed = metrics.groupby(['seed','model','mode','level','ablation'], dropna=False, as_index=False).ap.mean()
    by_seed.groupby(['model','mode','level','ablation'], dropna=False).ap.agg(['mean','std','count']).to_csv(output/'summary.csv')
    for filename in ('selection_regret.csv','calibration.csv','invariants.csv','validation.csv'):
        pd.concat([pd.read_csv(path.parent/filename) for path in files], ignore_index=True).to_csv(output/filename,index=False)
    for mode in sorted(set(metrics['mode'])-{'full','ablation'}):
        fig, ax = plt.subplots(figsize=(8,5))
        for model, group in by_seed.groupby('model'):
            mean = group[group['mode'].isin(['full',mode])].groupby('level').ap.mean().sort_index()
            ax.plot(mean.index,mean.values,marker='o',label=model)
        ax.set(xlabel='History removal / lag parameter',ylabel='Average precision (raw score)',title=mode)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output/f'{mode}.png',dpi=150)
        plt.close(fig)
    metrics[(metrics['mode']=='random') & (metrics['level']==1)].to_csv(output/'zero_history_diagnostics.csv',index=False)
    selected = pd.read_csv(output/'selection_regret.csv')
    selected.groupby(['mode','level','ablation','policy'],dropna=False).regret.agg(['mean','std','count']).to_csv(output/'regret_summary.csv')


def ranking_reversals(metrics: pd.DataFrame) -> pd.DataFrame:
    """Pairwise AP reversals relative to each seed's full-history test ranking."""
    from itertools import combinations
    records = []
    for seed, table in metrics.groupby('seed'):
        baseline = table[table['mode'] == 'full'].set_index('model').ap
        for key, condition in table.groupby(['mode', 'level', 'repeat', 'ablation'], dropna=False):
            values = condition.set_index('model').ap
            mode, level, repeat, ablation = key
            for first, second in combinations(sorted(values.index), 2):
                before = float(baseline[first] - baseline[second])
                after = float(values[first] - values[second])
                records.append(dict(seed=seed, mode=mode, level=level, repeat=repeat,
                    ablation=ablation, model_a=first, model_b=second,
                    reference_ap_gap=before, observed_ap_gap=after,
                    reversed=bool(before * after < 0), tied=bool(before == 0 or after == 0)))
    return pd.DataFrame(records)


def archive_report(output: Path) -> None:
    """Create an upload-friendly summary; retain large score archives locally."""
    from zipfile import ZipFile, ZIP_DEFLATED
    metrics = pd.read_csv(output / 'metrics.csv')
    reversals = ranking_reversals(metrics)
    reversals.to_csv(output / 'ranking_reversals.csv', index=False)
    reversals.groupby(['mode', 'level', 'ablation'], dropna=False).reversed.agg(
        ['sum', 'count', 'mean']).to_csv(output / 'ranking_reversal_summary.csv')
    with ZipFile(output / 'report.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file() and path.suffix in {'.csv', '.json', '.png'}:
                archive.write(path, path.name)
        for seed in sorted(output.glob('seed-*')):
            for filename in ('positive_cases.csv', 'calibrators.json'):
                path = seed / filename
                archive.write(path, str(path.relative_to(output)))
