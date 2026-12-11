"""One-command paired temporal visibility experiments."""
import argparse
import hashlib
import json
import platform
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

from . import __version__
from .data import load_transactions, chronological_splits
from .evaluation import budget_cutoff, metrics, paired_block_bootstrap, reliability
from .graph import TemporalGraph, visibility, silo_assignment
from .reporting import summarize, archive_report
from .training import fit_models, predict, calibrate


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path)
    p.add_argument('--out', type=Path, default=Path('results/pilot'))
    p.add_argument('--max-rows', type=int, default=0, help='0 uses all rows')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--levels', type=float, nargs='+', default=[.25,.5,.75,1.])
    p.add_argument('--modes', nargs='+', choices=['random','cross_bank','bank_silo','local_silo','delay'],
                   default=['random','cross_bank','bank_silo','local_silo','delay'])
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--history-size', type=int, default=8192)
    p.add_argument('--bootstrap', type=int, default=30)
    p.add_argument('--bootstrap-block', type=int, default=4096)
    p.add_argument('--budget', type=float, default=.05)
    p.add_argument('--weight-cap', type=float, default=1000.)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--no-pairs', action='store_true')
    p.add_argument('--resume', action='store_true')
    return p


def fingerprint(path: Path | None) -> str:
    if path is None:
        return 'synthetic'
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def conditions(args):
    yield 'full', 0., 0, None
    for mode in args.modes:
        for level in args.levels:
            repeats = 1 if mode=='delay' or (mode=='random' and level==1) else args.repeats
            for repeat in range(repeats):
                yield mode, level, repeat, None
    for ablation in ('no_topology','no_statistics','no_history'):
        yield 'ablation', 0., 0, ablation


def view_seed(seed: int, repeat: int, stage: int) -> int:
    return int(np.random.SeedSequence([seed,repeat,stage]).generate_state(1)[0])


def infer(models, graph, frame, partition, mode, level, seed, device, ablation=None):
    mask = (np.ones(len(frame),dtype=bool) if mode in ('full','delay','ablation','local_silo')
            else visibility(frame,mode,level,seed))
    groups = silo_assignment(frame, level, seed) if mode == 'local_silo' else None
    delay = level if mode == 'delay' else 0.
    logits, history = predict(models, graph.snapshots(partition, mask, delay, groups), device, ablation)
    # A local view has a different mask for each sender, so no global mask fraction exists.
    fraction = float(mask.mean()) if mode != 'local_silo' else float('nan')
    return logits, fraction, history


def execute_seed(args, seed, frame, splits, graph, device, destination):
    destination.mkdir(parents=True)
    labels = frame.label.to_numpy()
    full = np.ones(len(frame),dtype=bool)
    models = fit_models(lambda: graph.snapshots('train',full),labels,args.epochs,seed,device,args.weight_cap)
    calibration,_,_ = infer(models,graph,frame,'calibration','full',0,seed,device)
    calibrators = {name:calibrate(score,labels[splits['calibration']]) for name,score in calibration.items()}
    (destination/'calibrators.json').write_text(json.dumps({k:asdict(v) for k,v in calibrators.items()},indent=2))
    validation,_,_ = infer(models,graph,frame,'validation','full',0,seed,device)
    y_val = labels[splits['validation']]
    thresholds = {name:budget_cutoff(score,args.budget) for name,score in validation.items()}
    val_rows = [dict(seed=seed,model=name,mode='full',ap=average_precision_score(y_val,score)) for name,score in validation.items()]
    # Selection uses validation labels only; test masks have independent seeds.
    for mode in ('random','cross_bank'):
        score_map,_,_ = infer(models,graph,frame,'validation',mode,.5,view_seed(seed,0,1),device)
        val_rows.extend(dict(seed=seed,model=name,mode=mode,ap=average_precision_score(y_val,score)) for name,score in score_map.items())
    val_table = pd.DataFrame(val_rows)
    val_table.to_csv(destination/'validation.csv',index=False)
    full_selection = val_table[val_table['mode']=='full'].set_index('model').ap.idxmax()
    robust_selection = val_table.groupby('model').ap.mean().idxmax()
    y = labels[splits['test']]
    block_ids = np.empty(len(y),dtype=np.int32)
    first = int(splits['test'][0])
    current,accumulated = 0,0
    # Keep tied timestamps together by grouping complete snapshot blocks.
    for start,end in graph.ranges['test']:
        if accumulated>=args.bootstrap_block:
            current+=1
            accumulated=0
        block_ids[start-first:end-first]=current
        accumulated+=end-start
    reference,_,reference_history = infer(models,graph,frame,'test','full',0,seed,device)
    rows,regrets,calibration_rows,invariants,positive_rows = [],[],[],[],[]
    zero_history = None
    if not args.no_pairs:
        np.savez_compressed(destination/'targets.npz',event=splits['test'],label=y,block=block_ids)
    for mode,level,repeat,ablation in conditions(args):
        tag = ablation or f'{level:g}'
        if mode=='full':
            observed,fraction,history = reference,1.,reference_history
        else:
            observed,fraction,history = infer(models,graph,frame,'test',mode,level,view_seed(seed,repeat,2),device,ablation)
        if mode=='random' and level==1:
            zero_history=observed
        if ablation=='no_history' and zero_history is None:
            zero_history,_,_=infer(models,graph,frame,'test','random',1.,view_seed(seed,0,2),device)
        condition_rows=[]
        for name,score in observed.items():
            delta=float(average_precision_score(y,score)-average_precision_score(y,reference[name]))
            lo,hi,n=paired_block_bootstrap(y,score,reference[name],block_ids,args.bootstrap,seed)
            probabilities=calibrators[name](score)
            cutoff=thresholds[name]
            missed=(y==1)&(score<cutoff)&(reference[name]>=cutoff)
            positive_indices = np.flatnonzero(y == 1)
            positive_rows.extend(dict(
                seed=seed, model=name, mode=mode, level=level, repeat=repeat,
                ablation=ablation or '', event=int(splits['test'][index]),
                reference_score=float(reference[name][index]), observed_score=float(score[index]),
                probability=float(probabilities[index]), below_validation_cutoff=bool(score[index] < cutoff),
                reversal=bool(missed[index]),
            ) for index in positive_indices)
            row=dict(seed=seed,model=name,mode=mode,level=level,repeat=repeat,ablation=ablation or '',
                visible_fraction=fraction,mean_history_events=history if not ablation else np.nan,
                relative_history=history/reference_history if reference_history and not ablation else np.nan,
                threshold=cutoff,calibration_fallback=calibrators[name].fallback,
                **metrics(y,score,probabilities,cutoff,args.budget),ap_delta=delta,ap_delta_ci_low=lo,
                ap_delta_ci_high=hi,bootstrap_valid=n,positive_reversal_count=int(missed.sum()),
                positive_reversal_rate=float(missed.sum()/y.sum()))
            rows.append(row)
            condition_rows.append(row)
            calibration_rows.extend(dict(seed=seed,model=name,mode=mode,level=level,repeat=repeat,
                ablation=ablation or '',**record) for record in reliability(y,probabilities))
            checks={}
            if name.startswith('event_'):
                checks['event_only_invariance']=np.allclose(score,reference[name],rtol=1e-6,atol=1e-6)
            if ablation=='no_history':
                checks['zero_history_equivalence']=np.allclose(score,zero_history[name],rtol=1e-4,atol=1e-5)
            for check,passed in checks.items():
                invariants.append(dict(seed=seed,mode=mode,level=level,repeat=repeat,model=name,check=check,passed=bool(passed)))
                if not passed:
                    raise AssertionError(f'{check} failed for {name}')
        for policy,chosen in [('full_validation',full_selection),('robust_validation',robust_selection)]:
            best=max(condition_rows,key=lambda row:row['ap'])
            selected=next(row for row in condition_rows if row['model']==chosen)
            regrets.append(dict(seed=seed,mode=mode,level=level,repeat=repeat,ablation=ablation or '',policy=policy,
                chosen=chosen,oracle=best['model'],chosen_ap=selected['ap'],oracle_ap=best['ap'],regret=best['ap']-selected['ap']))
        if not args.no_pairs:
            np.savez_compressed(destination/f'scores-{mode}-{tag}-r{repeat}.npz',**observed)
        print(f'Seed {seed}: {mode} {tag}, repeat {repeat+1} complete',flush=True)
    for name,records in [('metrics',rows),('selection_regret',regrets),('calibration',calibration_rows),('invariants',invariants),('positive_cases',positive_rows)]:
        pd.DataFrame(records).to_csv(destination/f'{name}.csv',index=False)
    (destination/'DONE').write_text('complete\n')


def main():
    p=parser()
    args=p.parse_args()
    if min(args.epochs,args.repeats,args.batch_size,args.history_size,args.bootstrap_block)<=0 or args.max_rows<0 or args.bootstrap<0:
        p.error('Invalid counts or window sizes')
    if not 0<args.budget<=1 or args.weight_cap<=0 or any(not 0<x<=1 for x in args.levels):
        p.error('Invalid budget, weight cap or levels')
    if any(len(set(values))!=len(values) for values in (args.seeds,args.levels,args.modes)):
        p.error('Duplicate seeds, levels or modes')
    if any(seed<0 for seed in [args.data_seed,*args.seeds]):
        p.error('Seeds must be nonnegative')
    start=time.monotonic()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items() if key not in ('resume','out')}
    config.update(version=__version__,input_sha256=fingerprint(args.csv),device=str(device),python=platform.python_version(),
                  torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
    path=args.out/'configuration.json'
    if path.exists():
        if not args.resume or json.loads(path.read_text())!=config:
            p.error('Output exists: choose a new output folder or resume with identical configuration')
    else:
        if any(args.out.iterdir()):
            p.error('Output folder is not empty')
        path.write_text(json.dumps(config,indent=2))
    frame=load_transactions(args.csv,args.max_rows,args.data_seed)
    splits=chronological_splits(frame)
    counts={name:dict(rows=len(ix),positives=int(frame.label.iloc[ix].sum()),start=str(frame.time.iloc[ix[0]]),end=str(frame.time.iloc[ix[-1]])) for name,ix in splits.items()}
    print('Partition audit:',counts,flush=True)
    if min(entry['positives'] for entry in counts.values())<100:
        print('WARNING: fewer than 100 positives in a split. Exploratory evidence only.',flush=True)
    graph=TemporalGraph(frame,args.batch_size,args.history_size,splits)
    for seed in args.seeds:
        final=args.out/f'seed-{seed}'
        staging=args.out/f'.seed-{seed}-partial'
        if final.exists() and (final/'DONE').exists():
            print(f'Seed {seed}: already complete',flush=True)
            continue
        if staging.exists():
            shutil.rmtree(staging)
        with threadpool_limits(limits=2):
            execute_seed(args,seed,frame,splits,graph,device,staging)
        staging.rename(final)
    summarize(args.out)
    (args.out/'audit.json').write_text(json.dumps(dict(rows=len(frame),partitions=counts,synthetic=args.csv is None,
        seconds_this_invocation=time.monotonic()-start,interpretation='Transaction classification under synthetic global and sender-local history views; not validated bank deployment.'),indent=2))
    archive_report(args.out)
    print(f'Complete: {args.out}',flush=True)
    print(f'Upload report: {args.out / "report.zip"}',flush=True)


if __name__=='__main__':
    main()
