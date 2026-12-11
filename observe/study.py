"""Run the complete study once; optionally replicate on other compatible CSVs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from .care import topk


def prior_complementarity(path: Path, budgets: list[float], destination: Path):
    """Read v0.3 score archives without fitting any model; diagnostics only."""
    rows=[]
    for seed_path in sorted(path.glob('seed-*')):
        target=seed_path/'targets.npz'
        if not target.exists():
            continue
        seed=int(seed_path.name.split('-')[-1])
        with np.load(target,allow_pickle=False) as saved:
            y=saved['label']
        tie=np.random.default_rng(seed).permutation(len(y))
        for path in sorted(seed_path.glob('scores-*.npz')):
            if 'ablation' in path.name:
                continue
            with np.load(path,allow_pickle=False) as saved:
                scores={name:saved[name] for name in ('history_xgb','sage','gin')}
            if any(len(s)!=len(y) for s in scores.values()):
                raise ValueError(f'Prior cache length mismatch: {path}')
            for budget in budgets:
                k=max(1,int(np.ceil(len(y)*budget)))
                base,sage,gin=[topk(scores[name],k,tie) for name in ('history_xgb','sage','gin')]
                union=np.unique(np.r_[base,sage,gin])
                hits=int(y[base].sum())
                rows.append(dict(seed=seed,condition=path.stem,budget=budget,baseline_hits=hits,
                    graph_exclusive_positive_count=int(y[np.setdiff1d(union,base)].sum()),
                    oracle_gain=min(k,int(y[union].sum()))-hits))
    if not rows:
        raise ValueError('No paired v0.3 prediction archives found in --prior-results')
    pd.DataFrame(rows).to_csv(destination,index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results/aml-v04'))
    parser.add_argument('--external-csv',type=Path,action='append',default=[],
                        help='Optional independent compatible labelled dataset (separately trained replication)')
    parser.add_argument('--prior-results',type=Path,help='Optional v0.3 results directory with original .npz archives')
    parser.add_argument('--budgets',nargs='+',type=float,default=[.005,.01,.05])
    parser.add_argument('--resume',action='store_true',help='Resume is enabled by default; this option is accepted for compatibility')
    args,other=parser.parse_known_args()
    datasets=[args.csv,*args.external_csv]
    paths=[p.resolve() for p in datasets if p is not None]
    if len(set(paths))!=len(paths):
        parser.error('Use distinct dataset files for independent replication')
    for path in paths:
        if not path.is_file():
            parser.error(f'Dataset does not exist: {path}')
    if any(not 0<b<=1 for b in args.budgets) or len(set(args.budgets))!=len(args.budgets):
        parser.error('Invalid or duplicate budgets')
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=dict(datasets=[str(p.resolve()) if p is not None else None for p in datasets],
                  prior_results=str(args.prior_results.resolve()) if args.prior_results else None,
                  budgets=args.budgets,options=other)
    manifest_path=args.out/'study_configuration.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        parser.error('Study settings changed; use a new --out directory')
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest,indent=2))
    prior_path=args.out/'prior_complementarity.csv'
    if args.prior_results and not prior_path.exists():
        prior_complementarity(args.prior_results,args.budgets,prior_path)
    reports=[]
    for index,dataset in enumerate(datasets):
        name='primary' if index==0 else f'external-{index}'
        target=args.out/name
        command=[sys.executable,'-m','observe.care_run','--out',str(target),'--resume',
                 '--budgets',*map(str,args.budgets),*other]
        if dataset is not None:
            command.extend(['--csv',str(dataset.resolve())])
        print(f'Running {name}: {dataset or "synthetic"}',flush=True)
        subprocess.run(command,check=True)
        reports.append((name,target/'report.zip'))
    temp=args.out/'report.tmp.zip'
    final=args.out/'report.zip'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(manifest_path,manifest_path.name)
        if prior_path.exists():
            archive.write(prior_path,prior_path.name)
        for name,path in reports:
            with zipfile.ZipFile(path) as child:
                for member in child.namelist():
                    archive.writestr(f'{name}/{member}',child.read(member))
    os.replace(temp,final)
    print(f'\nCOMPLETE — upload only {final}',flush=True)


if __name__=='__main__':
    main()
