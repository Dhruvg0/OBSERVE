"""Tests for exact budgets, pairwise utility, and reproducible validation."""
import numpy as np
from observe.care import (topk,reallocate,choose_policy,compare_alerts,QueueBootstrap,
    fixed_queue_interval,candidate_pairs,fit_pair_gain,pair_candidates,select_pairs,
    choose_pair_policy,Policy,sample_meta,fit_reliability_gate)


def test_topk_ties_exact_capacity():
    score=np.ones(10)
    tie=np.arange(10)[::-1]
    assert set(topk(score,3,tie))=={7,8,9}
    assert len(topk(score,0,tie))==0
    assert len(topk(score,10,tie))==10


def test_reallocate_exact_and_optimal_for_additive_scores():
    base=np.array([.9,.8,.7,.4,.3,.2])
    utility=np.array([.1,.2,.3,.9,.8,.7])
    tie=np.arange(6)
    assert set(reallocate(base,utility,3,tie,0.,0.))=={0,1,2}
    assert set(reallocate(base,utility,3,tie,1.,0.))=={3,4,5}
    assert set(reallocate(base,utility,3,tie,.34,0.))=={1,2,3}
    assert set(reallocate(base,utility,6,tie,1.,0.))==set(range(6))


def test_optimized_policy_matches_brute_force():
    rng=np.random.default_rng(7)
    views=[(rng.integers(0,5,200).astype(float),rng.integers(0,5,200).astype(float),rng.integers(0,2,200)) for _ in range(3)]
    _,rows=choose_policy(views,.2,42)
    for row in rows:
        gains=[]
        for b,u,y in views:
            tie=np.random.default_rng(42).permutation(len(y));k=40
            gains.append(y[reallocate(b,u,k,tie,row['fraction'],row['margin'])].sum()-y[topk(b,k,tie)].sum())
        assert row['mean_gain']==np.mean(gains)
        assert row['worst_gain']==min(gains)


def test_queue_bootstrap_matches_original():
    y=np.array([0,1,0,1,1,0,0,1])
    block=np.repeat(np.arange(4),2)
    b=np.array([0,1,2,4]);c=np.array([1,3,5,7])
    q=QueueBootstrap(y,block,100,42).compare(b,c)
    for key,value in compare_alerts(y,b,c).items():
        assert q[key]==value
    lo,hi=fixed_queue_interval(y,b,c,block,100,42)
    assert np.allclose([q['recall_delta_ci_low'],q['recall_delta_ci_high']],[lo,hi])


def test_pair_model_and_disjoint_swaps():
    rng=np.random.default_rng(8)
    n=2000
    ranked=rng.random((n,4)).astype(np.float32)
    context=rng.normal(size=(n,7)).astype(np.float32)
    y=rng.integers(0,2,n)
    baseline=ranked[:,1]
    views=[(baseline,ranked,context,y)]
    model,counts=fit_pair_gain(views,.2,42)
    assert model is not None and min(counts['-1'],counts['1'])>=5
    tie=np.random.default_rng(42).permutation(n)
    original,add,drop=candidate_pairs(baseline,ranked,400,tie)
    assert len(set(add)&set(original))==0
    assert set(drop)<=set(original)
    assert len(np.unique(add))==len(add)==len(np.unique(drop))
    prepared=pair_candidates(model,baseline,ranked,context,400,tie)
    for fraction in (0.,.25,1.):
        queue=select_pairs(prepared,Policy(fraction,0.))
        assert len(queue)==len(np.unique(queue))==400
        assert len(set(queue)-set(original))<=int(400*fraction)
    policy,rows=choose_pair_policy(views,.2,42,model)
    for row in rows:
        chosen=select_pairs(prepared,Policy(row['fraction'],row['margin']))
        assert row['mean_gain']==y[chosen].sum()-y[original].sum()
    assert y[select_pairs(prepared,policy)].sum()>=y[original].sum()


def test_sparse_pair_model_falls_back():
    y=np.zeros(20,dtype=np.int8);y[0]=1
    ranked=np.random.default_rng(1).random((20,4))
    context=np.zeros((20,7));base=ranked[:,1];tie=np.arange(20)
    model,_=fit_pair_gain([(base,ranked,context,y)],.1,42)
    assert model is None
    p=pair_candidates(model,base,ranked,context,2,tie)
    assert set(select_pairs(p,Policy(1.,0.)))==set(topk(base,2,tie))
    p=pair_candidates(model,base,ranked,context,20,tie)
    assert len(select_pairs(p,Policy(1.,0.)))==20


def test_meta_weights_recover_prevalence():
    y=np.r_[np.ones(10),np.zeros(990)]
    ranked=np.zeros((1000,4));context=np.zeros((1000,7))
    _,_,labels,weights=sample_meta([(ranked,context,y)],42,negative_cap=100)
    assert labels.sum()==10 and len(labels)==110
    assert np.isclose(np.average(labels,weights=weights),.01)


def test_gate_predictions_finite():
    rng=np.random.default_rng(3)
    r=rng.random((600,4));c=rng.normal(size=(600,7));y=(r[:,0]>.8).astype(int)
    model=fit_reliability_gate([(r,c,y)],42)
    assert np.isfinite(model.decision_function(r,c)).all()
