"""Budget-preserving alert reallocation, trained on earlier observed views.

The word counterfactual refers to controlled observation views, not causal
identification of crime or the effect of an investigation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXPERTS = ('event_xgb', 'history_xgb', 'sage', 'gin')


def ranks(scores: dict[str, np.ndarray]) -> np.ndarray:
    """Midranks avoid arbitrary score scales; a completed queue is assumed."""
    return np.column_stack([rankdata(scores[name], method='average') / len(scores[name])
                            for name in EXPERTS]).astype(np.float32)


def design(ranked: np.ndarray, context: np.ndarray, kind: str) -> np.ndarray:
    """Use observable evidence only; no true removal fraction or hidden view."""
    if kind == 'scores':
        return ranked
    if kind == 'no_interaction':
        return np.column_stack([ranked, context])
    # Interaction terms let expert reliability depend on available evidence.
    interactions = (ranked[:, :, None] * context[:, None, :]).reshape(len(ranked), ranked.shape[1]*context.shape[1])
    return np.column_stack([ranked, context, interactions])


def topk(score: np.ndarray, count: int, tie: np.ndarray) -> np.ndarray:
    """Deterministic exact capacity; tie keys are generated without labels."""
    if not 0 <= count <= len(score):
        raise ValueError('Invalid alert capacity')
    if count == 0:
        return np.empty(0, dtype=np.int64)
    cutoff = np.partition(score, len(score) - count)[len(score) - count]
    above = np.flatnonzero(score > cutoff)
    tied = np.flatnonzero(score == cutoff)
    remaining = count - len(above)
    return np.r_[above, tied[np.argsort(tie[tied], kind='stable')[:remaining]]]


def reallocate(baseline: np.ndarray, utility: np.ndarray, count: int,
               tie: np.ndarray, fraction: float, margin: float) -> np.ndarray:
    """Greedy optimal swaps for additive estimated utility and a swap cap.

    All candidate transactions are eligible. The utility difference is a
    predictive score difference, not a guaranteed true gain.
    """
    original = topk(baseline, count, tie)
    cap = int(count * fraction)
    if cap == 0 or count == len(baseline):
        return original
    selected = np.zeros(len(baseline), dtype=bool)
    selected[original] = True
    outside = np.flatnonzero(~selected)
    cap = min(cap, len(outside))
    add = outside[topk(utility[outside], cap, tie[outside])]
    drop = original[topk(-utility[original], cap, tie[original])]
    add = add[np.lexsort((tie[add], -utility[add]))]
    drop = drop[np.lexsort((tie[drop], utility[drop]))]
    accept = utility[add] - utility[drop] > margin
    selected[drop[accept]] = False
    selected[add[accept]] = True
    result = np.flatnonzero(selected)
    if len(result) != count:
        raise AssertionError('CARE changed the review capacity')
    return result


@dataclass(frozen=True)
class Policy:
    fraction: float
    margin: float


def sample_meta(views, seed, negative_cap=100_000):
    """Keep all positives, sample negatives only in meta-training, reweight.

    Evaluation always uses complete natural-prevalence partitions. Equal view
    weighting and inverse sampling weights approximate the full fit objective.
    """
    rng=np.random.default_rng(seed)
    rank_parts,context_parts,label_parts,weight_parts=[],[],[],[]
    for ranked,context,y in views:
        positive=np.flatnonzero(y==1)
        negative=np.flatnonzero(y==0)
        selected=negative if len(negative)<=negative_cap else rng.choice(negative,negative_cap,replace=False)
        indices=np.sort(np.r_[positive,selected])
        weight=np.where(y[indices]==1,1.,len(negative)/max(1,len(selected)))/len(y)
        rank_parts.append(ranked[indices]);context_parts.append(context[indices]);label_parts.append(y[indices]);weight_parts.append(weight)
    weights=np.concatenate(weight_parts)
    weights*=len(weights)/weights.sum()
    return np.concatenate(rank_parts),np.concatenate(context_parts),np.concatenate(label_parts),weights


def fit_stack(views: list[tuple[np.ndarray, np.ndarray, np.ndarray]], kind: str, seed=42):
    """Fit a conventional stack on earlier data; no test-conditioned weights."""
    ranked,context,y,weights=sample_meta(views,seed)
    if len(np.unique(y)) != 2:
        raise ValueError('Meta-training requires both classes')
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
    model.fit(design(ranked,context,kind),y,logisticregression__sample_weight=weights)
    return model


def fit_nonlinear_stack(views, seed):
    """Strong nonlinear stack; imbalance weighting followed by later calibration."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    ranked,context,y,weights=sample_meta(views,seed)
    ratio=min(100.,weights[y==0].sum()/weights[y==1].sum())
    weights=weights*np.where(y==1,ratio,1.)
    model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,
        min_samples_leaf=30,l2_regularization=1.,random_state=seed,early_stopping=False)
    model.fit(design(ranked,context,'context'),y,sample_weight=weights)
    return model


@dataclass
class ReliabilityGate:
    """Conventional softmax mixture of calibrated expert ranks."""
    experts: list
    scaler: StandardScaler
    parameters: np.ndarray
    converged: bool

    def decision_function(self, ranked, context):
        from scipy.special import softmax,logit
        x=np.column_stack([np.ones(len(context)),self.scaler.transform(context)])
        probability=np.column_stack([model.predict_proba(ranked[:,i:i+1])[:,1]
                                     for i,model in enumerate(self.experts)])
        mixture=(softmax(x@self.parameters,axis=1)*probability).sum(axis=1)
        return logit(np.clip(mixture,1e-8,1-1e-8))


def fit_reliability_gate(views, seed):
    """Context-only mixture weights fitted on natural-prevalence weighted loss."""
    from scipy.optimize import minimize
    from scipy.special import softmax
    ranked,context,y,weights=sample_meta(views,seed)
    experts=[]
    for i in range(ranked.shape[1]):
        expert=LogisticRegression(C=1.,max_iter=300).fit(ranked[:,i:i+1],y,sample_weight=weights)
        experts.append(expert)
    probabilities=np.column_stack([model.predict_proba(ranked[:,i:i+1])[:,1]
                                  for i,model in enumerate(experts)])
    scaler=StandardScaler().fit(context,sample_weight=weights)
    x=np.column_stack([np.ones(len(context)),scaler.transform(context)])
    shape=(x.shape[1],ranked.shape[1])
    scale=max(.001,float(np.average(y,weights=weights)))
    weight=weights/(weights.sum()*scale)
    regularizer=.001

    def objective(vector):
        matrix=vector.reshape(shape)
        gate=softmax(x@matrix,axis=1)
        mixture=np.clip((gate*probabilities).sum(axis=1),1e-8,1-1e-8)
        loss=-np.sum(weight*(y*np.log(mixture)+(1-y)*np.log1p(-mixture)))+regularizer*np.sum(matrix**2)
        derivative=weight*(mixture-y)/(mixture*(1-mixture))
        gradient=x.T@((derivative[:,None]*gate)*(probabilities-mixture[:,None]))+2*regularizer*matrix
        return float(loss),gradient.ravel()

    result=minimize(objective,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',
                    bounds=[(-8.,8.)]*np.prod(shape),options={'maxiter':60,'ftol':1e-8})
    # Retain a finite fitted iterate even when the iteration cap is reached.
    parameters=result.x.reshape(shape) if np.isfinite(result.x).all() else np.zeros(shape)
    return ReliabilityGate(experts,scaler,parameters,bool(result.success))


def choose_policy(views: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                  budget: float, seed: int) -> tuple[Policy, list[dict]]:
    """Tune on separate earlier observations; choose zero swaps if none help.

    Maximize mean gain subject to nonnegative observed gain in every tuning
    view. This is an empirical guard, not a distribution-free safety bound.
    """
    prepared = []
    for baseline, utility, y in views:
        k = max(1, int(np.ceil(len(y) * budget)))
        tie = np.random.default_rng(seed).permutation(len(y))
        original = topk(baseline,k,tie)
        mask = np.ones(len(y),bool)
        mask[original] = False
        outside = np.flatnonzero(mask)
        cap = min(k,len(outside))
        add = outside[topk(utility[outside],cap,tie[outside])]
        drop = original[topk(-utility[original],cap,tie[original])]
        add = add[np.lexsort((tie[add],-utility[add]))]
        drop = drop[np.lexsort((tie[drop],utility[drop]))]
        # Nested swap prefixes give exactly the same result as repeated top-k.
        difference = utility[add]-utility[drop]
        cumulative = np.r_[0,np.cumsum(y[add].astype(int)-y[drop].astype(int))]
        prepared.append((k,difference,cumulative))
    rows = []
    for fraction in (0., .05, .1, .25, .5, 1.):
        for margin in (0., .1, .25, .5):
            gains = [int(cumulative[min(int(k*fraction),int((difference>margin).sum()))])
                     for k,difference,cumulative in prepared]
            rows.append(dict(fraction=fraction,margin=margin,mean_gain=float(np.mean(gains)),
                             worst_gain=min(gains),eligible=min(gains)>=0))
    best = max((r for r in rows if r['eligible']),
               key=lambda r:(r['mean_gain'], -r['fraction'], r['margin']))
    return Policy(best['fraction'],best['margin']), rows


def compare_alerts(y: np.ndarray, baseline: np.ndarray, chosen: np.ndarray) -> dict:
    """Separate recovered positives from positives displaced by reallocation."""
    if len(baseline) != len(chosen) or len(np.unique(chosen)) != len(chosen):
        raise ValueError('Alert sets must have equal unique capacity')
    added = np.setdiff1d(chosen, baseline, assume_unique=True)
    removed = np.setdiff1d(baseline, chosen, assume_unique=True)
    recovered, lost = int(y[added].sum()), int(y[removed].sum())
    hits = int(y[chosen].sum())
    return dict(alerts=len(chosen), swaps=len(added), recovered=recovered, lost=lost,
                net_gain=recovered-lost, hits=hits, precision=hits/len(chosen),
                recall=hits/int(y.sum()) if y.sum() else np.nan)


def fixed_queue_interval(y: np.ndarray, baseline: np.ndarray, chosen: np.ndarray,
                         blocks: np.ndarray, count: int, seed: int) -> tuple[float,float]:
    """Paired block bootstrap of recall difference for already frozen queues.

    This is conditional on fitted models and queues; it does not re-rank a
    resampled population and does not establish network-independent inference.
    """
    if count < 2 or len(np.unique(blocks)) < 2:
        return np.nan, np.nan
    delta = np.zeros(len(y), dtype=np.int8)
    delta[chosen] += 1
    delta[baseline] -= 1
    _, group = np.unique(blocks, return_inverse=True)
    positive = np.bincount(group, weights=y)
    gain = np.bincount(group, weights=y*delta)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(positive), np.full(len(positive),1/len(positive)), size=count)
    denominator = weights @ positive
    valid = denominator > 0
    if valid.sum() < max(2, int(.8*count)):
        return np.nan, np.nan
    low, high = np.quantile((weights @ gain)[valid]/denominator[valid], [.025,.975])
    return float(low),float(high)


def candidate_pairs(baseline: np.ndarray, ranked: np.ndarray, count: int,
                    tie: np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Disjoint, label-free candidate replacements from graph–tabular disagreement."""
    original = topk(baseline,count,tie)
    mask = np.ones(len(baseline),bool)
    mask[original] = False
    outside = np.flatnonzero(mask)
    cap = min(count,len(outside))
    priority = .5*ranked[:,1] + .5*ranked[:,2:].mean(axis=1)
    add = outside[topk(priority[outside],cap,tie[outside])]
    drop = original[topk(-priority[original],cap,tie[original])]
    return original, add[np.lexsort((tie[add],-priority[add]))], drop[np.lexsort((tie[drop],priority[drop]))]


def pair_features(ranked, context, add, drop):
    left = design(ranked[add],context[add],'context')
    right = design(ranked[drop],context[drop],'context')
    return np.column_stack([left,right,left-right])


def fit_pair_gain(views, budget, seed):
    """Predict +1 / 0 / −1 net labels for disjoint candidate alert swaps.

    Training pairs use base-model scores only, not a model fitted to these
    labels. Views of the same event are paired diagnostics, not independent data.
    """
    features, labels = [], []
    for baseline,ranked,context,y in views:
        k = max(1,int(np.ceil(len(y)*budget)))
        tie = np.random.default_rng(seed).permutation(len(y))
        _,add,drop = candidate_pairs(baseline,ranked,k,tie)
        features.append(pair_features(ranked,context,add,drop))
        labels.append(y[add].astype(int)-y[drop].astype(int))
    y = np.concatenate(labels)
    counts = {str(k):int((y==k).sum()) for k in (-1,0,1)}
    # A sparse or one-sided gain sample cannot justify a learned swap policy.
    if min(counts['-1'],counts['1']) < 5:
        return None,counts
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
    model.fit(np.concatenate(features),y)
    return model,counts


def pair_candidates(model, baseline, ranked, context, k, tie):
    original,add,drop = candidate_pairs(baseline,ranked,k,tie)
    if model is None or not len(add):
        gain = np.zeros(len(add))
    else:
        probability = model.predict_proba(pair_features(ranked,context,add,drop))
        gain = probability @ model.classes_.astype(float)
    order = np.lexsort((tie[add],-gain))
    return original,add[order],drop[order],gain[order]


def select_pairs(prepared, policy: Policy) -> np.ndarray:
    original,add,drop,gain = prepared
    count = min(len(add),int(len(original)*policy.fraction))
    keep = gain[:count] > policy.margin
    return np.r_[np.setdiff1d(original,drop[:count][keep],assume_unique=True),add[:count][keep]]


def choose_pair_policy(views, budget, seed, model):
    prepared = []
    for baseline,ranked,context,y in views:
        k = max(1,int(np.ceil(len(y)*budget)))
        tie = np.random.default_rng(seed).permutation(len(y))
        _,add,drop,gain = pair_candidates(model,baseline,ranked,context,k,tie)
        cumulative=np.r_[0,np.cumsum(y[add].astype(int)-y[drop].astype(int))]
        prepared.append((k,gain,cumulative))
    rows=[]
    for fraction in (0.,.05,.1,.25,.5,1.):
        for margin in (0.,.0005,.001,.005,.01):
            gains=[int(cumulative[min(int(k*fraction),int((gain>margin).sum()))])
                   for k,gain,cumulative in prepared]
            rows.append(dict(fraction=fraction,margin=margin,mean_gain=float(np.mean(gains)),
                             worst_gain=min(gains),eligible=min(gains)>=0))
    best=max((r for r in rows if r['eligible']),key=lambda r:(r['mean_gain'],-r['fraction'],r['margin']))
    return Policy(best['fraction'],best['margin']),rows


class QueueBootstrap:
    """Cache paired resampling weights and calculate intervals using positives only."""
    def __init__(self, labels, blocks, count, seed):
        self.labels = labels
        self.blocks = blocks
        self.n = int(blocks.max())+1
        self.positives = np.bincount(blocks,weights=labels,minlength=self.n)
        self.weights = None
        if count >= 2 and self.n >= 2:
            rng = np.random.default_rng(seed)
            self.weights = rng.multinomial(self.n,np.full(self.n,1/self.n),size=count)
            self.denominator = self.weights @ self.positives
            self.valid = self.denominator > 0

    def compare(self, baseline, chosen, baseline_mask=None):
        y=self.labels
        if len(chosen)!=len(baseline):
            raise ValueError('Unequal review capacities')
        if baseline_mask is None:
            baseline_mask=np.zeros(len(y),bool)
            baseline_mask[baseline]=True
        positive_chosen=chosen[y[chosen]==1]
        positive_base=baseline[y[baseline]==1]
        gained=positive_chosen[~baseline_mask[positive_chosen]]
        lost=np.setdiff1d(positive_base,positive_chosen,assume_unique=True)
        hits=len(positive_chosen)
        row=dict(alerts=len(chosen),swaps=int((~baseline_mask[chosen]).sum()),
                 recovered=len(gained),lost=len(lost),net_gain=len(gained)-len(lost),
                 hits=hits,precision=hits/len(chosen),recall=hits/float(self.positives.sum()),
                 recall_delta_ci_low=np.nan,recall_delta_ci_high=np.nan)
        if self.weights is not None and self.valid.sum()>=max(2,int(.8*len(self.weights))):
            gains=np.bincount(self.blocks[gained],minlength=self.n)-np.bincount(self.blocks[lost],minlength=self.n)
            distribution=(self.weights@gains)[self.valid]/self.denominator[self.valid]
            row['recall_delta_ci_low'],row['recall_delta_ci_high']=map(float,np.quantile(distribution,[.025,.975]))
        return row
