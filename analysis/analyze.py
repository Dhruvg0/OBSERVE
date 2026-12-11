"""Reproduce manuscript's post-hoc diagnostics from the two uploaded reports.
Usage: python analyze.py /path/to/report.zip '/path/to/report(1).zip'
No model fitting or transaction-level raw data is required.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(archive, name):
    with archive.open(name) as file:
        return pd.read_csv(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v03', type=Path)
    parser.add_argument('v04', type=Path)
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    (out / 'figures').mkdir(exist_ok=True)
    (out / 'derived').mkdir(exist_ok=True)
    with ZipFile(args.v03) as old, ZipFile(args.v04) as new:
        summary = read_csv(old, 'summary.csv')
        alerts = read_csv(new, 'primary/alert_metrics.csv')
        oracle = read_csv(new, 'primary/oracle_complementarity.csv')
        diagnostic = read_csv(new, 'primary/pair_diagnostics.csv')
        policies = {seed: json.loads(new.read(f'primary/seed-{seed}/policies.json')) for seed in (42,43,44)}
    keys = ['seed','mode','level','repeat','unseen_mode','budget']
    pair = diagnostic.groupby(keys, as_index=False).agg(pair_oracle=('beneficial','sum'), n_pairs=('count','sum'), harmful=('harmful','sum'), selected=('selected','sum'))
    pair = pair.merge(alerts.loc[alerts.method.eq('care_pair_gain'), keys+['net_gain','alerts','swaps']], on=keys, validate='one_to_one').merge(oracle[keys+['oracle_max_gain']], on=keys, validate='one_to_one')
    assert (pair.selected == pair.swaps).all()
    pair['cap'] = pair.apply(lambda row: int(row.alerts * policies[row.seed][f'pair_gain:{row.budget}']['fraction']), axis=1)
    pair['cap_oracle'] = pair[['pair_oracle','cap']].min(axis=1)
    assert (pair.net_gain <= pair.cap_oracle).all()
    pair.to_csv(out/'derived'/'pair_oracles.csv',index=False)
    means = pair.groupby('budget')[['oracle_max_gain','pair_oracle','cap_oracle','net_gain']].mean()
    means.to_csv(out/'derived'/'oracle_summary.csv')
    alerts.groupby(['budget','method']).net_gain.mean().unstack().to_csv(out/'derived'/'method_gains.csv')
    diagnostic = diagnostic[diagnostic.budget.eq(.05)].copy()
    diagnostic['pred_sum'] = diagnostic.predicted_mean * diagnostic['count']
    diagnostic['act_sum'] = diagnostic.actual_mean * diagnostic['count']
    bins = diagnostic.groupby('bin')[['pred_sum','act_sum','count','beneficial','harmful','selected']].sum()
    bins['predicted'] = bins.pred_sum / bins['count']
    bins['observed'] = bins.act_sum / bins['count']
    bins.to_csv(out/'derived'/'pair_score_bins.csv')
    plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors=['#16465b','#b06c2f','#536d4b','#7a506b']
    fig, ax = plt.subplots(figsize=(3.45,2.45))
    for (model,label), color, marker in zip([('history_xgb','Historical XGB'),('event_xgb','Event XGB'),('sage','GraphSAGE'),('gin','GIN')],colors,['o','s','^','D']):
        rows=summary[(summary.model==model)&summary['mode'].isin(['full','random'])].sort_values('level')
        ax.plot(rows.level*100, rows['mean'], marker=marker, color=color, label=label, markersize=3.6, linewidth=1.4)
    ax.set(xlabel='Random history removal (%)',ylabel='Average precision',xticks=[0,25,50,75,100]); ax.grid(axis='y',alpha=.18); ax.legend(fontsize=7,frameon=False,loc='upper right'); fig.tight_layout(pad=.65); fig.savefig(out/'figures'/'visibility.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,2.55)); x=np.arange(3); w=.2
    for i,(key,label) in enumerate([('oracle_max_gain','Graph-union oracle'),('pair_oracle','Fixed-pair oracle'),('cap_oracle','Cap-only pair oracle'),('net_gain','CARE')]):
        ax.bar(x+(i-1.5)*w,means[key],w,label=label,color=colors[i],edgecolor='white',linewidth=.4)
    ax.set(xticks=x,xticklabels=['0.5%','1%','5%'],xlabel='Review capacity',ylabel='Additional positives'); ax.legend(fontsize=7,frameon=False); ax.grid(axis='y',alpha=.18); fig.tight_layout(pad=.65);fig.savefig(out/'figures'/'oracles.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,2.35)); ax.plot(bins.index+1,bins.predicted*1000,'o-',label='Predicted',color=colors[0],markersize=3.5);ax.plot(bins.index+1,bins.observed*1000,'s--',label='Observed',color=colors[1],markersize=3.5);ax.axhline(0,color='gray',linewidth=.8);ax.set(xlabel='Predicted-gain decile (1 = highest)',ylabel='Net positives / 1,000 pairs',xticks=[1,2,4,6,8,10]);ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.18);fig.tight_layout(pad=.65);fig.savefig(out/'figures'/'pair_gain.pdf');plt.close(fig)
    print(means.round(3))

if __name__ == '__main__':
    main()
