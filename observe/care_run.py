"""Single-command CARE study with atomic prediction caches and frozen test rules."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits

from .care import (EXPERTS, choose_policy, design, fit_stack,
                   ranks, reallocate, topk, fit_pair_gain,
                   choose_pair_policy, pair_candidates, select_pairs, Policy, QueueBootstrap, fit_reliability_gate, fit_nonlinear_stack)
from .data import chronological_splits, load_transactions
from .graph import TemporalGraph, silo_assignment, visibility
from .run import fingerprint, view_seed
from .training import fit_models, predict, calibrate


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path)
    p.add_argument('--out', type=Path, default=Path('results/care'))
    p.add_argument('--max-rows', type=int, default=0)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--seeds', nargs='+', type=int, default=[42,43,44])
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--bootstrap', type=int, default=200)
    p.add_argument('--budgets', nargs='+', type=float, default=[.005,.01,.05])
    p.add_argument('--primary-budget', type=float, default=.05)
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--history-size', type=int, default=8192)
    p.add_argument('--bootstrap-block', type=int, default=8192)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--quick', action='store_true', help='Synthetic smoke testing only')
    p.add_argument('--no-augmented', action='store_true', help='Skip matched mixed-visibility training comparator')
    p.add_argument('--resume', action='store_true')
    return p


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp,path)


def observation_blocks(graph, frame, split, mode, level, seed):
    mask = np.ones(len(frame), dtype=bool) if mode in ('full','delay','local_silo') else visibility(frame,mode,level,seed)
    groups = silo_assignment(frame,level,seed) if mode == 'local_silo' else None
    return graph.snapshots(split,mask,level if mode=='delay' else 0.,groups)


def fit_or_load(args, root, graph, frame, labels, seed, device, augmented=False):
    path = root / ('augmented.joblib' if augmented else 'reference.joblib')
    if path.exists():
        # Only load checkpoints created in this local, trusted output folder.
        models = joblib.load(path)
        for kind in ('sage','gin'):
            models[kind].to(device)
        return models
    full = np.ones(len(frame), bool)
    if augmented:
        rng = np.random.default_rng(seed + 719)
        # A fixed, heterogeneous observation schedule shared by all experts.
        levels = rng.choice([0.,.25,.5,.75,1.], size=int(np.ceil(len(frame)/args.batch_size)))
        mask = rng.random(len(frame)) >= np.repeat(levels,args.batch_size)[:len(frame)]
    else:
        mask = full
    models = fit_models(lambda:graph.snapshots('train',mask),labels,args.epochs,seed,device,1000.,tune_history=not augmented)
    for kind in ('sage','gin'):
        models[kind].cpu()
    temp = path.with_suffix('.tmp')
    joblib.dump(models,temp)
    os.replace(temp,path)
    for kind in ('sage','gin'):
        models[kind].to(device)
    return models


def cached_view(root, models, graph, frame, partition, mode, level, repeat, seed, device, family='reference'):
    path = root/f'{family}-{partition}-{mode}-{level:g}-{repeat}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            names=EXPERTS+('tuned_history_xgb',) if 'tuned_history_xgb' in f.files else EXPERTS
            return {name:f[name] for name in names}, f['context']
    stage = {'calibration':11,'validation':12,'test':13}[partition]
    scores, context = predict(models,observation_blocks(graph,frame,partition,mode,level,view_seed(seed,repeat,stage)),device,capture_context=True)
    names=EXPERTS+('tuned_history_xgb',) if 'tuned_history_xgb' in scores else EXPERTS
    scores = {name: scores[name].astype(np.float32) for name in names}
    atomic_npz(path,context=context,**scores)
    print(f'{seed} {family} {partition} {mode} {level:g} r{repeat}: cached',flush=True)
    return scores,context


def training_views(quick):
    return [('full',0.,0),('random',.5,0)] if quick else [
        ('full',0.,0),('random',.25,0),('random',.75,0),('cross_bank',.5,0)]


def testing_views(args):
    yield 'full',0.,0
    modes = ('random','delay') if args.quick else ('random','cross_bank','bank_silo','local_silo','delay')
    for mode in modes:
        levels = (.5,1.) if args.quick else ((.25,.5,.75,1.) if mode=='random' else (.5,1.))
        for level in levels:
            for repeat in range(1 if mode=='delay' or (mode=='random' and level==1) else args.repeats):
                yield mode,level,repeat


def block_ids(graph, splits, size):
    result = np.empty(len(splits['test']),np.int32)
    first = splits['test'][0]
    block, used = 0,0
    for start,end in graph.ranges['test']:
        if used >= size:
            block,used = block+1,0
        result[start-first:end-first] = block
        used += end-start
    return result


def fit_meta(args, root, models, augmented, graph, frame, splits, labels, seed, device):
    """Fit and persist the validation-only decision system before seeing test labels."""
    checkpoint = root / 'meta.joblib'
    if checkpoint.exists():
        return joblib.load(checkpoint)
    # Meta-fit and policy tuning use distinct chronological partitions.
    fit_views = []
    pair_fit_views = []
    for mode,level,repeat in training_views(args.quick):
        scores,context = cached_view(root,models,graph,frame,'calibration',mode,level,repeat,seed,device)
        ranked = ranks(scores)
        fit_views.append((ranked,context,labels[splits['calibration']]))
        pair_fit_views.append((scores['history_xgb'],ranked,context,labels[splits['calibration']]))
    stacks = {kind:fit_stack(fit_views,kind,seed) for kind in ('scores','no_interaction','context')}
    gate=fit_reliability_gate(fit_views,seed)
    nonlinear=fit_nonlinear_stack(fit_views,seed)
    atomic_json(root/'gate_training.json',dict(converged=gate.converged))
    pair_models, pair_counts = {},{}
    for budget in args.budgets:
        pair_models[budget],pair_counts[str(budget)] = fit_pair_gain(pair_fit_views,budget,seed)
    del fit_views,pair_fit_views
    atomic_json(root/'pair_training.json',pair_counts)
    pair_tuning = []
    blend_validation = []
    calibration_scores = {}
    tuning = {kind:[] for kind in stacks}
    for mode,level,repeat in training_views(args.quick):
        scores,context = cached_view(root,models,graph,frame,'validation',mode,level,repeat,seed,device)
        ranked = ranks(scores)
        pair_tuning.append((scores['history_xgb'],ranked,context,labels[splits['validation']]))
        blend_validation.append((ranked,labels[splits['validation']]))
        if mode == 'full':
            calibration_scores.update(scores)
            calibration_scores['rank_average'] = ranked.mean(axis=1)
            calibration_scores['graph_average'] = ranked[:,2:].mean(axis=1)
            calibration_scores['adaptive_gate']=gate.decision_function(ranked,context)
            calibration_scores['nonlinear_stack']=nonlinear.decision_function(design(ranked,context,'context'))
        for kind,model in stacks.items():
            utility = model.decision_function(design(ranked,context,kind))
            tuning[kind].append((scores['history_xgb'],utility,labels[splits['validation']]))
            if mode == 'full':
                calibration_scores['stack_'+kind] = utility
    policies, tuning_rows = {},[]
    for kind in stacks:
        for budget in args.budgets:
            policy,rows = choose_policy(tuning[kind],budget,seed)
            policies[kind,budget] = policy
            tuning_rows.extend(dict(kind=kind,budget=budget,**row) for row in rows)
    for budget in args.budgets:
        policy,rows=choose_pair_policy(pair_tuning,budget,seed,pair_models[budget])
        policies['pair_gain',budget]=policy
        tuning_rows.extend(dict(kind='pair_gain',budget=budget,**row) for row in rows)
    # Static fusion tuned only on validation, using AP as a conventional objective.
    blend_weights = [0.,.25,.5,.75,1.]
    blend_rows = [dict(weight=w,mean_ap=float(np.mean([
        average_precision_score(y,(1-w)*r[:,1]+w*r[:,2:].mean(axis=1))
        for r,y in blend_validation]))) for w in blend_weights]
    blend_weight=max(blend_rows,key=lambda row:(row['mean_ap'],-row['weight']))['weight']
    pd.DataFrame(blend_rows).to_csv(root/'blend_validation.csv',index=False)
    r=blend_validation[0][0]
    calibration_scores['static_fusion']=(1-blend_weight)*r[:,1]+blend_weight*r[:,2:].mean(axis=1)
    if augmented is not None:
        aug_val,_=cached_view(root,augmented,graph,frame,'validation','full',0.,0,seed,device,'augmented')
        calibration_scores.update({'aug_'+name:values for name,values in aug_val.items()})
    calibrators={name:calibrate(score,labels[splits['validation']]) for name,score in calibration_scores.items()}
    del tuning,pair_tuning,blend_validation,calibration_scores
    atomic_json(root/'policies.json',{f'{kind}:{budget}':vars(p) for (kind,budget),p in policies.items()})
    pd.DataFrame(tuning_rows).to_csv(root/'policy_validation.csv',index=False)
    fitted = (stacks, gate, nonlinear, pair_models, policies, blend_weight, calibrators)
    temporary = checkpoint.with_suffix('.tmp')
    joblib.dump(fitted, temporary)
    os.replace(temporary, checkpoint)
    return fitted


def evaluate_seed(args, frame, splits, graph, labels, seed, device):
    root = args.out/f'seed-{seed}'
    root.mkdir(exist_ok=True)
    if (root/'DONE').exists():
        return
    models = fit_or_load(args,root,graph,frame,labels,seed,device)
    atomic_json(root/'xgb_tuning.json',models['_tuning'])
    augmented = None if args.no_augmented else fit_or_load(args,root,graph,frame,labels,seed,device,True)
    stacks, gate, nonlinear, pair_models, policies, blend_weight, calibrators = fit_meta(
        args, root, models, augmented, graph, frame, splits, labels, seed, device
    )
    y = labels[splits['test']]
    blocks = block_ids(graph,splits,args.bootstrap_block)
    atomic_npz(root/'targets.npz',event=splits['test'],label=y,block=blocks)
    tie = np.random.default_rng(seed).permutation(len(y))
    all_metrics, all_alerts, all_oracles, all_comparisons, all_block_alerts, checks = [],[],[],[],[],[]
    pair_diagnostics, positive_cases = [],[]
    bootstrap=QueueBootstrap(y,blocks,args.bootstrap,seed)
    reference_scores,_=cached_view(root,models,graph,frame,'test','full',0.,0,seed,device)
    reference_event=reference_scores['event_xgb']
    del reference_scores
    view_directory=root/'evaluations'
    view_directory.mkdir(exist_ok=True)
    collections={'ranking_metrics':all_metrics,'alert_metrics':all_alerts,'oracle_complementarity':all_oracles,
                 'care_comparisons':all_comparisons,'block_alert_metrics':all_block_alerts,
                 'invariants':checks,'pair_diagnostics':pair_diagnostics}
    for mode,level,repeat in testing_views(args):
        checkpoint=view_directory/f'{mode}-{level:g}-{repeat}.json'
        case_path=view_directory/f'{mode}-{level:g}-{repeat}.csv.gz'
        if checkpoint.exists() and case_path.exists():
            saved=json.loads(checkpoint.read_text())
            for name,records in collections.items():
                records.extend(saved[name])
            positive_cases.append(pd.read_csv(case_path))
            print(f'{seed} {mode} {level:g} r{repeat}: evaluation reused',flush=True)
            continue
        offsets={name:len(records) for name,records in collections.items()}
        scores,context = cached_view(root,models,graph,frame,'test',mode,level,repeat,seed,device)
        event_invariant=bool(np.allclose(reference_event,scores['event_xgb'],atol=1e-6,rtol=1e-6))
        checks.append(dict(seed=seed,mode=mode,level=level,repeat=repeat,check='transaction_only_invariance',passed=event_invariant))
        if not event_invariant:
            raise AssertionError('Transaction-only scores changed with history')
        if mode=='delay' and level==1.:
            zero_history,_=cached_view(root,models,graph,frame,'test','random',1.,0,seed,device)
            equivalent=all(np.allclose(zero_history[name],values,atol=1e-5,rtol=1e-4) for name,values in scores.items())
            checks.append(dict(seed=seed,mode=mode,level=level,repeat=repeat,check='zero_history_equivalence',passed=bool(equivalent)))
            if not equivalent:
                raise AssertionError('Zero-history views differ')
            del zero_history
        ranked = ranks(scores)
        ranking = dict(scores)
        ranking['rank_average'] = ranked.mean(axis=1)
        ranking['graph_average'] = ranked[:,2:].mean(axis=1)
        ranking['static_fusion'] = (1-blend_weight)*ranked[:,1]+blend_weight*ranking['graph_average']
        ranking['adaptive_gate']=gate.decision_function(ranked,context)
        ranking['nonlinear_stack']=nonlinear.decision_function(design(ranked,context,'context'))
        for kind,model in stacks.items():
            ranking['stack_'+kind] = model.decision_function(design(ranked,context,kind))
        if augmented is not None:
            aug_scores,_ = cached_view(root,augmented,graph,frame,'test',mode,level,repeat,seed,device,'augmented')
            ranking.update({'aug_'+name:values for name,values in aug_scores.items()})
        meta = dict(seed=seed,mode=mode,level=level,repeat=repeat,unseen_mode=mode in ('bank_silo','local_silo','delay'))
        for name,score in ranking.items():
            probability=calibrators[name](score)
            all_metrics.append(dict(**meta,method=name,ap=average_precision_score(y,score),auc=roc_auc_score(y,score),
                brier=brier_score_loss(y,probability),mean_probability=float(probability.mean()),prevalence=float(y.mean()),
                calibration_fallback=calibrators[name].fallback))
        for budget in args.budgets:
            count = max(1,int(np.ceil(len(y)*budget)))
            baseline = topk(scores['history_xgb'],count,tie)
            queues = {name:topk(score,count,tie) for name,score in ranking.items()}
            for kind in stacks:
                policy = policies[kind,budget]
                queues['care_'+kind] = reallocate(scores['history_xgb'],ranking['stack_'+kind],count,tie,policy.fraction,policy.margin)
            pairs=pair_candidates(pair_models[budget],scores['history_xgb'],ranked,context,count,tie)
            queues['care_pair_gain']=select_pairs(pairs,policies['pair_gain',budget])
            queues['pair_gain_unguarded']=select_pairs(pairs,Policy(1.,0.))
            _,add,drop,predicted_gain=pairs
            realized=y[add].astype(int)-y[drop].astype(int)
            selected_count=min(int(count*policies['pair_gain',budget].fraction),int((predicted_gain>policies['pair_gain',budget].margin).sum()))
            for bin_id,indices in enumerate(np.array_split(np.arange(len(add)),10)):
                if len(indices):
                    pair_diagnostics.append(dict(**meta,budget=budget,bin=bin_id,count=len(indices),
                        predicted_mean=float(predicted_gain[indices].mean()),actual_mean=float(realized[indices].mean()),
                        beneficial=int((realized[indices]>0).sum()),harmful=int((realized[indices]<0).sum()),
                        selected=int((indices<selected_count).sum())))
            # Unrestricted positive-utility swap cap comparator (no guard tuning).
            queues['care_fixed_25'] = reallocate(scores['history_xgb'],ranking['stack_context'],count,tie,.25,0.)
            baseline_mask=np.zeros(len(y),bool)
            baseline_mask[baseline]=True
            for name,queue in queues.items():
                row = bootstrap.compare(baseline,queue,baseline_mask)
                all_alerts.append(dict(**meta,budget=budget,method=name,**row))
            if budget==args.primary_budget:
                positive=np.flatnonzero(y==1)
                cases=pd.DataFrame(dict(event=splits['test'][positive],history_log=context[positive,0],
                    source_out_log=context[positive,1],source_in_log=context[positive,2],
                    target_out_log=context[positive,3],target_in_log=context[positive,4]))
                for key,value in meta.items():
                    cases[key]=value
                for name in ('history_xgb','sage','gin','static_fusion','stack_context','adaptive_gate','care_pair_gain','care_context'):
                    cases[name+'_alert']=np.isin(positive,queues[name])
                positive_cases.append(cases)
                for rival in ('history_xgb','tuned_history_xgb','static_fusion','stack_scores','stack_context','adaptive_gate','nonlinear_stack','care_context','pair_gain_unguarded','aug_history_xgb'):
                    if rival in queues:
                        row=bootstrap.compare(queues[rival],queues['care_pair_gain'])
                        all_comparisons.append(dict(**meta,budget=budget,method='care_pair_gain',rival=rival,**row))
                # Sensitivity: local review capacity per completed temporal block,
                # rather than one queue across the whole test partition.
                local_queues={name:[] for name in ('history_xgb','static_fusion','stack_context','care_pair_gain')}
                starts=np.r_[0,np.flatnonzero(np.diff(blocks))+1,len(blocks)]
                for left,right in zip(starts[:-1],starts[1:]):
                    part=slice(left,right)
                    size=max(1,int(np.ceil((right-left)*budget)))
                    local_tie=tie[part]
                    local_scores={name:values[part] for name,values in scores.items()}
                    local_rank=ranks(local_scores)
                    local_utility=stacks['context'].decision_function(design(local_rank,context[part],'context'))
                    local_blend=(1-blend_weight)*local_rank[:,1]+blend_weight*local_rank[:,2:].mean(axis=1)
                    local_queues['history_xgb'].append(left+topk(local_scores['history_xgb'],size,local_tie))
                    local_queues['static_fusion'].append(left+topk(local_blend,size,local_tie))
                    local_queues['stack_context'].append(left+topk(local_utility,size,local_tie))
                    local_pairs=pair_candidates(pair_models[budget],local_scores['history_xgb'],local_rank,context[part],size,local_tie)
                    local_queues['care_pair_gain'].append(left+select_pairs(local_pairs,policies['pair_gain',budget]))
                local_queues={name:np.concatenate(parts) for name,parts in local_queues.items()}
                for name,queue in local_queues.items():
                    all_block_alerts.append(dict(**meta,budget=budget,method=name,**bootstrap.compare(local_queues['history_xgb'],queue)))
            # Oracle union only diagnoses complementarity; never trains or selects a policy.
            union = np.unique(np.concatenate([baseline,queues['sage'],queues['gin']]))
            base_hits = int(y[baseline].sum())
            oracle_hits = min(count,int(y[union].sum()))
            all_oracles.append(dict(**meta,budget=budget,baseline_hits=base_hits,
                union_positive_count=int(y[union].sum()),oracle_max_gain=oracle_hits-base_hits,
                sage_exclusive_hits=int(y[np.setdiff1d(queues['sage'],baseline)].sum()),
                gin_exclusive_hits=int(y[np.setdiff1d(queues['gin'],baseline)].sum())))
        # Commit the completed condition last, so interrupted writes are retried.
        temp_cases=case_path.with_suffix('.tmp.gz')
        positive_cases[-1].to_csv(temp_cases,index=False,compression='gzip')
        os.replace(temp_cases,case_path)
        atomic_json(checkpoint,{name:records[offsets[name]:] for name,records in collections.items()})
    for filename,rows in collections.items():
        pd.DataFrame(rows).to_csv(root/f'{filename}.csv',index=False)
    pd.concat(positive_cases,ignore_index=True).to_csv(root/'positive_cases.csv.gz',index=False,compression='gzip')
    (root/'DONE').write_text('complete\n')


def report(args, splits, frame, elapsed):
    import zipfile
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = args.out
    names = ('ranking_metrics','alert_metrics','oracle_complementarity','policy_validation','blend_validation','care_comparisons','block_alert_metrics','invariants','pair_diagnostics')
    for name in names:
        pd.concat([pd.read_csv(root/f'seed-{seed}'/f'{name}.csv').assign(seed=seed) for seed in args.seeds],ignore_index=True).to_csv(root/f'{name}.csv',index=False)
    alerts = pd.read_csv(root/'alert_metrics.csv')
    summary = alerts.groupby(['mode','level','budget','method'],as_index=False).agg(
        mean_recall=('recall','mean'),mean_precision=('precision','mean'),mean_gain=('net_gain','mean'),
        worst_gain=('net_gain','min'),harm_rate=('net_gain',lambda x:float((x<0).mean())),mean_swaps=('swaps','mean'),runs=('seed','size'))
    summary.to_csv(root/'alert_summary.csv',index=False)
    primary = alerts[alerts.budget==args.primary_budget]
    unseen = primary[primary.unseen_mode]
    decision_rows=[]
    for subset,table in [('all',primary),('unseen_modes',unseen)]:
        for method,group in table.groupby('method'):
            decision_rows.append(dict(subset=subset,method=method,mean_gain=float(group.net_gain.mean()),
                worst_gain=int(group.net_gain.min()),harm_rate=float((group.net_gain<0).mean()),
                mean_recall=float(group.recall.mean()),n=len(group)))
    pd.DataFrame(decision_rows).to_csv(root/'decision_summary.csv',index=False)
    comparison=pd.read_csv(root/'care_comparisons.csv')
    comparison=comparison[comparison.unseen_mode]
    by_mode=comparison.groupby(['rival','mode'],as_index=False).agg(mean_gain=('net_gain','mean'),harm_rate=('net_gain',lambda x:float((x<0).mean())))
    by_mode.to_csv(root/'unseen_comparisons.csv',index=False)
    by_seed=comparison.groupby(['rival','seed'],as_index=False).net_gain.mean()
    rivals=['history_xgb','tuned_history_xgb','static_fusion','stack_scores','stack_context','adaptive_gate','nonlinear_stack','care_context']
    if not args.no_augmented:
        rivals.append('aug_history_xgb')
    relevant=by_mode[by_mode.rival.isin(rivals)]
    verdict=bool(len(relevant)>0 and set(relevant.rival)==set(rivals) and
        (relevant.groupby('rival').mean_gain.mean()>0).all() and
        (relevant.mean_gain>=0).all() and
        (by_seed[by_seed.rival=='history_xgb'].net_gain>0).all())
    atomic_json(root/'research_decision.json',dict(
        primary_budget=args.primary_budget,
        primary_scope='retrospective test queues under unseen observation mechanisms',
        criterion='positive mean gain versus every named rival, no negative mean per unseen mode versus those rivals, positive baseline-relative mean in every seed',
        candidate_supported=verdict, synthetic=args.csv is None,
        note='Exploratory criterion fixed before this run; not a significance test, proof of novelty, or safety guarantee. The primary AMLworld test partition has been inspected in prior project versions.'))
    plot=primary.groupby('method').net_gain.mean().sort_values()
    fig,ax=plt.subplots(figsize=(8,7));plot.plot.barh(ax=ax);ax.axvline(0,color='black',linewidth=.8)
    ax.set(xlabel='Mean additional benchmark-positive transactions',title='Fixed-budget net gain versus historical XGBoost')
    fig.tight_layout();fig.savefig(root/'net_gain.png',dpi=130);plt.close(fig)
    for mode in summary['mode'].unique():
        table = summary[(summary['mode']==mode)&(summary.budget==args.primary_budget)]
        fig,ax=plt.subplots(figsize=(8,5))
        for name in ('history_xgb','sage','gin','stack_scores','stack_context','care_context','care_pair_gain','aug_history_xgb'):
            group=table[table.method==name].sort_values('level')
            if not group.empty:
                ax.plot(group.level,group.mean_recall,marker='o',label=name)
        ax.set(xlabel='Observation severity (mode-specific)',ylabel='Recall at fixed capacity',title=mode)
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/f'care-{mode}.png',dpi=130);plt.close(fig)
    atomic_json(root/'audit.json',dict(rows=len(frame),synthetic=args.csv is None,seconds_this_invocation=elapsed,
        partitions={key:dict(rows=len(ix),positives=int(frame.label.iloc[ix].sum())) for key,ix in splits.items()},
        limitations=['retrospective queue ranking, not streaming deployment','conditional block intervals, not formal safety guarantees','synthetic bank visibility proxies','no claim of algorithmic novelty','external validation requires another compatible labelled CSV']))
    with zipfile.ZipFile(root/'report.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            if path.is_file() and path.suffix in ('.csv','.json','.png'):
                z.write(path,path.name)
        for seed in args.seeds:
            
            for name in ('policies.json','pair_training.json','gate_training.json','xgb_tuning.json','positive_cases.csv.gz'):
                path=root/f'seed-{seed}'/name;z.write(path,f'seed-{seed}/{name}')


def main():
    args=arguments().parse_args()
    if args.quick and args.csv is not None:
        raise ValueError('--quick is reserved for synthetic tests')
    if not args.budgets or args.primary_budget not in args.budgets or min(args.epochs,args.repeats,args.batch_size,args.history_size,args.bootstrap_block)<1 or args.max_rows<0 or args.bootstrap<0 or any(not 0<b<=1 for b in args.budgets) or len(set(args.seeds))!=len(args.seeds) or len(set(args.budgets))!=len(args.budgets) or any(seed<0 for seed in args.seeds):
        raise ValueError('Invalid experiment configuration')
    start=time.monotonic()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','out')}
    source=hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        source.update(path.read_bytes())
    config.update(input_sha256=fingerprint(args.csv),code_sha256=source.hexdigest(),device=str(device),python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
    manifest=args.out/'configuration.json'
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text())!=config:
            raise ValueError('Resume requires identical configuration and environment; otherwise choose a new output folder')
    elif any(args.out.iterdir()):
        raise ValueError('Output folder is not empty')
    else:
        atomic_json(manifest,config)
    frame=load_transactions(args.csv,args.max_rows,42)
    splits=chronological_splits(frame)
    labels=frame.label.to_numpy()
    if min(int(labels[ix].sum()) for ix in splits.values())<100:
        print('WARNING: fewer than 100 positives in a split; exploratory only.',flush=True)
    graph=TemporalGraph(frame,args.batch_size,args.history_size,splits)
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            evaluate_seed(args,frame,splits,graph,labels,seed,device)
    report(args,splits,frame,time.monotonic()-start)
    print(f'Upload only {args.out / "report.zip"}',flush=True)


if __name__=='__main__':
    main()
