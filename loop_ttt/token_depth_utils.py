"""Amazon metrics with user-paired uncertainty and portable atomic checkpoint helpers."""
import json
import math

import numpy as np
import torch
from scipy.special import expit

import train_amazon as native


def dump(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def config(seed, depth):
    cfg = native.amazon_config()
    cfg.seed, cfg.model.loop_count = seed, depth
    assert cfg.training.batch_size == 2048 and native.MICRO == 256
    assert cfg.training.optimizer == 'adamw' and cfg.training.lr_scheduler == 'none'
    assert cfg.model.moe_balance_mode == 'masked' and not cfg.training.use_amp
    return cfg


def metrics(y, p, users):
    """Global AUC, impression-weighted GAUC, and centered cluster contributions."""
    keys, group, size = np.unique(users, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    pos = y == 1
    assert pos.any() and (~pos).any()
    npos = np.bincount(group, weights=pos)
    nneg = size - npos
    assert np.all((npos > 0) & (nneg > 0))
    auc = native.compute_auc(y, p)
    def place(a, b):
        ref = np.sort(b)
        return (np.searchsorted(ref, a, 'left')+np.searchsorted(ref, a, 'right'))/(2*len(b))
    vpos, vneg = place(p[pos], p[~pos]), 1-place(p[~pos], p[pos])
    np.testing.assert_allclose([vpos.mean(), vneg.mean()], auc, atol=1e-12, rtol=0)
    inf = np.empty(len(y), dtype=float)
    inf[pos] = (vpos-auc)/len(vpos)
    inf[~pos] = (vneg-auc)/len(vneg)
    clusters = np.bincount(group, weights=inf)
    # Label ordering within a user is not assumed. Subtract global rank offsets.
    order = np.lexsort((p, group))
    starts = np.r_[0, np.flatnonzero((np.diff(group[order]) != 0) | (np.diff(p[order]) != 0))+1, len(y)]
    ranks = np.empty(len(y), float)
    ranks[order] = np.repeat((starts[:-1]+1+starts[1:])/2, np.diff(starts))
    ranks -= (np.cumsum(size)-size)[group]
    rank_sum = np.bincount(group, weights=pos*ranks)
    gauc = np.average((rank_sum-npos*(npos+1)/2)/(npos*nneg), weights=size)
    return dict(auc=auc, gauc=float(gauc)), keys, clusters


def interval(delta, clusters):
    assert abs(clusters.sum()) < 1e-10
    radius = 1.96*float(np.linalg.norm(clusters))*math.sqrt(len(clusters)/(len(clusters)-1))
    return [delta-radius, delta+radius]


def logloss(y, z):
    return float(np.logaddexp(0., (1. - 2.*y)*z.astype(float)).mean())


def secondary_influence(y, z, group, counts, scores):
    """Clustered influence for row-weighted GAUC and log loss, with fixed weights."""
    p = expit(z)
    # Most users have one positive and one negative. Handle longer groups separately.
    pos = y == 1
    positive = np.bincount(group, weights=p*pos)
    negative = np.bincount(group, weights=p*(~pos))
    per_user = 0.5*(1.+np.sign(positive-negative))
    for j in np.flatnonzero(counts != 2):
        loc = group == j
        per_user[j] = metrics(y[loc], p[loc], group[loc])[0]['auc']
    np.testing.assert_allclose(np.average(per_user, weights=counts), scores['gauc'], atol=1e-12)
    loss = np.logaddexp(0., (1. - 2.*y)*z.astype(float))
    return dict(gauc=(per_user-scores['gauc'])*counts/len(y),
                bce=np.bincount(group, weights=(loss-scores['bce'])/len(y)))
