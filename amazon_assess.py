"""Evaluate an already selected LoopCTR checkpoint and replay predeclared exit rules."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import kendalltau
import torch

from amazon_data import Amazon, CACHE
from train_amazon import new_model, amazon_config, log, RUN, compute_auc, release_cache
from src.utils.metrics import compute_logloss


@torch.no_grad()
def collect(model, data, idx, batch_size, progress=None):
    """Record full-state changes only over non-padding positions and per-exit scores."""
    model.eval()
    order = np.argsort(data.lengths[idx], kind='stable')
    z = np.empty((len(idx),4), np.float32)
    probabilities = np.empty_like(z)
    state = np.empty((len(idx),3,3), np.float32)
    changes = []

    def capture(module, args, kwargs, out):
        x = args[0]
        valid = (~kwargs['key_padding_mask']).unsqueeze(-1).unsqueeze(-1)
        x0, x1 = x * valid, out * valid
        axes = (1,2,3)
        a = (x0*x0).sum(axes).clamp_min(1e-12)
        b = (x1*x1).sum(axes).clamp_min(1e-12)
        relative = ((x1-x0).square().sum(axes)/a).sqrt()
        cosine = (x0*x1).sum(axes)/(a*b).sqrt()
        # Match Trainer's diagnostic of the stream-summed global tokens.
        g0,g1 = (s[:,-3:].sum(-2).flatten(1) for s in (x,out))
        global_cosine = torch.nn.functional.cosine_similarity(g0,g1,dim=1)
        changes.append(torch.stack((relative,cosine,global_cosine),1))

    handle = model.loop_block.register_forward_hook(capture, with_kwargs=True)
    try:
        for i in range(0,len(idx),batch_size):
            loc = order[i:i+batch_size]
            changes.clear()
            batch = data.batch(idx[loc])
            outputs = model.predict_all_loops(batch)
            z[loc] = torch.stack(outputs,1).cpu().numpy()
            probabilities[loc] = torch.stack([v.sigmoid() for v in outputs],1).cpu().numpy()
            state[loc] = torch.stack(changes,1).cpu().numpy()
            if progress and (i//batch_size+1)%50==0:
                progress(i+len(loc))
    finally:
        handle.remove()
    assert np.isfinite(z).all() and np.isfinite(state).all()
    x = data.x[idx]
    return dict(index=idx, labels=x[:,3], users=x[:,0], items=x[:,1], lengths=x[:,4],
                logits=z, probabilities=probabilities, relative_change=state[:,:,0],cosine=state[:,:,1],global_cosine=state[:,:,2])


def scores(y,p):
    return dict(auc=compute_auc(y,p),logloss=compute_logloss(y,p))


def oracle(y,p):
    # Match the reference evaluator's clipped loss, including the first tie.
    c = np.clip(p,1e-7,1-1e-7)
    target = y.astype(np.float32)[:,None]
    losses = -(target*np.log(c)+(1-target)*np.log(1-c))
    d = losses.argmin(axis=1)
    pred = p[np.arange(len(y)),d]
    hist = lambda a: np.bincount(a,minlength=4).tolist()
    ties = ((losses==losses.min(1,keepdims=True)).sum(1)>1).sum()
    return dict(**scores(y,pred),counts=hist(d),positive_counts=hist(d[y==1]),
                negative_counts=hist(d[y==0]),tied_best=int(ties)),d


def calibrate(y,z):
    """A positive slope per exit preserves that exit's ranking."""
    def fun(w):
        q = w[0]*z + w[1]
        error = expit(q)-y
        return (np.logaddexp(0,q)-y*q).mean(), np.array([(error*z).mean(),error.mean()])
    res = minimize(fun,[1.,0.],method='L-BFGS-B',jac=True,bounds=[(.0001,None),(None,None)])
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def fit_rules(val):
    z = val['logits'].astype(np.float64)
    y = val['labels']
    p = val.get('probabilities',expit(z))
    weights = np.array([calibrate(y,a) for a in z.T])
    # Label-free thresholds for single decision point experiments.
    return dict(platt=weights.tolist(),mean_offsets=(z-z[:,:1]).mean(0).tolist(),
                movement_bins=np.quantile(val['relative_change'][:,0],[.2,.4,.6,.8]).tolist(),
                confidence0=float(np.median(np.abs(z[:,0]))),
                movement1=float(np.median(val['relative_change'][:,0])),
                delta_p1=float(np.median(np.abs(p[:,1]-p[:,0]))))


def pair_count(v):
    n = np.unique(v,return_counts=True)[1]
    return int(n @ (n-1))//2


def signed_pairs(a,b):
    # Kendall's tau-b recovers sum_{i<j} sign(a_i-a_j) sign(b_i-b_j).
    n = len(a)*(len(a)-1)//2
    norm = float(n-pair_count(a))*float(n-pair_count(b))
    return round(float(kendalltau(a,b).statistic)*np.sqrt(norm)) if norm else 0


def turnover(y,a,b):
    """Exact positive-negative pair changes without a quadratic pair matrix."""
    pos = y==1
    neg = ~pos
    n = int(pos.sum())*int(neg.sum())
    same_minus_reversed = signed_pairs(a,b)-signed_pairs(a[pos],b[pos])-signed_pairs(a[neg],b[neg])
    _, g = np.unique(np.stack([a,b],1),axis=0,return_inverse=True)
    g = g.reshape(-1)
    both_ties = int(np.bincount(g[pos],minlength=g.max()+1) @ np.bincount(g[neg],minlength=g.max()+1))
    total = (n-same_minus_reversed-both_ties)/(2*n)
    diff = compute_auc(y,b)-compute_auc(y,a)
    return dict(fixed=(total+diff)/2,broken=(total-diff)/2,delta_auc=diff)


def pair_influence(y,score):
    """Sum the positive and negative AUC placements for each two-row user."""
    def placement(a,b):
        other = np.sort(b)
        return (np.searchsorted(other,a,'left')+np.searchsorted(other,a,'right'))/(2*len(other))
    pos,neg = score[y==1],score[y==0]
    return placement(pos,neg) + (1.-placement(neg,pos))


def paired_interval(diff):
    """Pointwise normal CI for AUC difference, clustering the two rows by user."""
    center = float(diff.mean()/2)
    radius = float(1.96*diff.std(ddof=1)/np.sqrt(len(diff)))
    return [center-radius,center+radius]


def analyze(rows,rules,paired=False):
    z = rows['logits'].astype(np.float64)
    y = rows['labels']
    p = rows.get('probabilities',expit(z))
    result = dict(rows=len(y),fixed=[scores(y,v) for v in p.T])
    result['oracle'],opt = oracle(y,p)
    # Counterfactual: swap the two labels of each candidate pair with probability
    # one half. Each row has equal marginal probability of either label.
    low,high = p.argmin(1),p.argmax(1)
    uniform = np.bincount(np.concatenate([low,high]),minlength=4)/(2*len(y))
    steps = np.diff(z,axis=1)
    result['depth_control'] = dict(
        strictly_monotone_share=float(((steps>0).all(1)|(steps<0).all(1)).mean()),
        expected_share_if_random_label=uniform.tolist(),
        random_label_endpoint_share=float(uniform[0]+uniform[3]),
        actual_endpoint_share=float(((opt==0)|(opt==3)).mean()))
    result['oracle_gain'] = result['oracle']['auc'] - max(a['auc'] for a in result['fixed'])
    w = np.array(rules['platt'])
    calibrated = z*w[:,0]+w[:,1]
    result['calibrated_oracle'] = oracle(y,expit(calibrated))[0]
    result['bias_only_oracle'] = oracle(y,expit(z[:,:1]+np.array(rules['mean_offsets'])))[0]
    result['ranking'] = [turnover(y,p[:,i],p[:,i+1]) for i in range(3)]
    delta = rows['relative_change']
    least = delta.argmin(1)+1
    bce = np.logaddexp(0,z)-y[:,None]*z
    gains = bce[:,1]-bce[:,3]
    bins = np.searchsorted(rules['movement_bins'],delta[:,0])
    result['movement_bins'] = [
        dict(bin=i+1,count=int((bins==i).sum()),mean_bce_gain=float(gains[bins==i].mean()),
             share_improved=float((gains[bins==i]>0).mean()))
        for i in range(5) if (bins==i).any()]
    result['state'] = dict(mean_relative_change=delta.mean(0).tolist(),
                           mean_cosine=rows['cosine'].mean(0,dtype=np.float64).tolist(),
                           mean_global_cosine=rows['global_cosine'].mean(0,dtype=np.float64).tolist(),
                           smallest_change_counts=np.bincount(least,minlength=4).tolist(),
                           smallest_change_matches_oracle=float(np.mean(least==opt)),
                           loss_by_depth=[m['logloss'] for m in result['fixed']])
    # Compare fixed-depth policies to adaptive allocations with the same
    # empirical depth counts shuffled across rows, never using labels to route.
    assignments = {
        'confidence_0_or_1':(np.abs(z[:,0])<rules['confidence0']).astype(int),
        'movement_1_or_3':1+2*(delta[:,0]>rules['movement1']).astype(int),
        'score_change_1_or_3':1+2*(np.abs(p[:,1]-p[:,0])>rules['delta_p1']).astype(int),
    }
    selection = np.arange(len(y))
    result['adaptive'] = {}
    for name,d in assignments.items():
        rng = np.random.default_rng(42)
        v = scores(y,p[selection,d])
        random_auc = [compute_auc(y,p[selection,rng.permutation(d)]) for _ in range(10)]
        v.update(mean_depth=float(d.mean()),random_auc_mean=float(np.mean(random_auc)),
                 random_auc_std=float(np.std(random_auc)),auc_gain_over_random=float(v['auc']-np.mean(random_auc)),
                 calibrated_auc=compute_auc(y,calibrated[selection,d]))
        result['adaptive'][name] = v
    if paired:
        uid = rows['users']
        assert (uid[::2]==uid[1::2]).all() and len(np.unique(uid))==len(y)//2
        assert (y[::2]+y[1::2]==1).all()
        # One positive and one negative candidate per user. Each correct pair
        # contributes 1, a tied pair contributes 1/2.
        def wins(s):
            direction = 2*y[::2]-1
            return .5+.5*np.sign((s[::2]-s[1::2])*direction[:,None])
        correct = wins(p)
        changes = np.diff(correct,axis=1)
        placements = [pair_influence(y,s) for s in p.T]
        for i,change in enumerate(result['ranking']):
            delta = placements[i+1]-placements[i]
            assert abs(delta.mean()/2-change['delta_auc'])<1e-10
            change['auc_delta_ci95'] = paired_interval(delta)
        result['pairs'] = dict(users=len(correct),gauc=correct.mean(0).tolist(),
                               fixed=np.maximum(changes,0).sum(0).tolist(),
                               broken=np.maximum(-changes,0).sum(0).tolist(),
                               oracle_gauc=float(wins(p[selection,opt,None]).mean()))
        for name,d in assignments.items():
            result['adaptive'][name]['gauc']=float(wins(p[selection,d,None]).mean())
            # The random reference preserves how many examples used each exit.
            rng = np.random.default_rng(42)
            shuffled = np.mean([pair_influence(y,p[selection,rng.permutation(d)]) for _ in range(10)],axis=0)
            gap = pair_influence(y,p[selection,d])-shuffled
            assert abs(gap.mean()/2-result['adaptive'][name]['auc_gain_over_random'])<1e-10
            result['adaptive'][name]['gain_ci95'] = paired_interval(gap)
        # Truncation at 100 may make very long histories identical. Repeat on shorter inputs.
        sel = rows['lengths']<100
        result['without_capped_histories'] = dict(rows=int(sel.sum()),fixed_auc=[compute_auc(y[sel],v[sel]) for v in p.T],
                                                   oracle_auc=oracle(y[sel],p[sel])[0]['auc'])
    return result


def report(run,best,metrics):
    d = metrics['test']
    fixed = d['fixed']
    count = d['rows']
    pairs = d['pairs']
    lines = [
        '# Amazon 上的 LoopCTR 深度实验','',
        f"验证集按深度 3 的 AUC 选中第 {best} 轮。测试集共 {count:,} 条，包含 {pairs['users']:,} 对同用户候选。所有深度共用一份 masked 模型权重。",'',
        '| 推理深度 | AUC | GAUC | LogLoss | 该深度为逐条最优的比例 |',
        '|---|---:|---:|---:|---:|']
    for i,m in enumerate(fixed):
        lines.append(f"| {i} | {m['auc']:.6f} | {pairs['gauc'][i]:.6f} | {m['logloss']:.6f} | {d['oracle']['counts'][i]/count:.2%} |")
    o = d['oracle']
    control = d['depth_control']
    lines.extend([f"| 标签 Oracle | {o['auc']:.6f} | {pairs['oracle_gauc']:.6f} | {o['logloss']:.6f} | — |",'',
        f"Oracle 比最佳固定深度高 {d['oracle_gain']:.6f} AUC。它读取真实点击标签，平局时选最浅层。用验证集校准四个出口后，Oracle AUC 为 {d['calibrated_oracle']['auc']:.6f}。只给深度 0 加上各深度的平均 logit 偏移，标签 Oracle 也可得到 {d['bias_only_oracle']['auc']:.6f}。",'',
        '## 为什么两个端点更常被选中','',
        f"四个 logit 严格单调的样本占 {control['strictly_monotone_share']:.2%}。正例最优出口取分数最大处，负例取最小处。对于严格单调的分数序列，这两个位置必然在端点。",'',
        f"在真实标签下，深度 0 和 3 合计占 {control['actual_endpoint_share']:.2%}。保持分数不变，在每个用户的两个候选间随机交换正负标签，两端合计的期望占比为 {control['random_label_endpoint_share']:.2%}。这里直接对每行的最高分和最低分出口各计一半。双峰本身不足以证明上线时能预测最优深度。",'',
        '## 多算一步的收益和代价','',
        '| 深度 | 全局 AUC 差及 95% 区间 | 全局纠正比例 | 全局破坏比例 | 用户内纠正对数 | 用户内破坏对数 | 全状态平均相对变化 | 全局 token 平均余弦 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for i,r in enumerate(d['ranking']):
        lo,hi = r['auc_delta_ci95']
        lines.append(f"| {i} → {i+1} | {r['delta_auc']:+.6f} [ {lo:+.6f}, {hi:+.6f} ] | {r['fixed']:.4%} | {r['broken']:.4%} | {pairs['fixed'][i]:,.1f} | {pairs['broken'][i]:,.1f} | {d['state']['mean_relative_change'][i]:.4f} | {d['state']['mean_global_cosine'][i]:.4f} |")
    lines.extend(['','全局比例以全体正负例对为分母，用户内对数仅比较同一用户的两个候选。平局计半分。状态变化按有效 token 计算，取前后状态差的范数除以前一状态的范数。三个变化量中最小的一步与最优出口相同的比例为 '+f"{d['state']['smallest_change_matches_oracle']:.2%}。该事后统计不能选择深度 0。",'',
                  '## 无标签退出规则回放','',
                  '| 分配策略 | 平均循环数 | AUC | 同预算随机 AUC | 差值及 95% 区间 | GAUC | 校准后 AUC |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for name,title in [('confidence_0_or_1','零循环低置信度再算 1 次'),('movement_1_or_3','首步表征变化大则算到 3'),('score_change_1_or_3','首步分数变化大则算到 3')]:
        m = d['adaptive'][name]
        lo,hi = m['gain_ci95']
        lines.append(f"| {title} | {m['mean_depth']:.3f} | {m['auc']:.6f} | {m['random_auc_mean']:.6f} | {m['auc_gain_over_random']:+.6f} [ {lo:+.6f}, {hi:+.6f} ] | {m['gauc']:.6f} | {m['calibrated_auc']:.6f} |")
    lines.extend(['','区间使用同一批测试用户的配对 AUC 影响函数和正态近似。每位用户的正例和负例合并为一个统计单位。区间针对各项单独比较，未校正多重比较，也不包含重新训练的波动。'])
    lines.extend(['','## 首步表征变化与继续循环的关系','',
                  '分组边界取验证集首步相对变化的五分位数，第一组变化最小。正的平均收益表示从深度 1 继续至 3 降低了 BCE。','',
                  '| 组别 | 样本数 | 继续循环后 BCE 下降的比例 | 平均 BCE 收益 |','|---|---:|---:|---:|'])
    for m in d['movement_bins']:
        lines.append(f"| {m['bin']} | {m['count']:,} | {m['share_improved']:.2%} | {m['mean_bce_gain']:+.6f} |")
    lines.extend(['','阈值在验证集取各信号的中位数。第一条规则使用零循环 logit 的绝对值。两条深度 1 或 3 的规则只看首步状态变化和点击概率变化，各自独立选择是否继续。随机对照保留深度用量并打乱分配，重复 10 次取均值。表中平均循环数来自离线回放。深度 0 或 1 的真实分流计时另见[验证集微基准](latency.md)。','',
                  '训练使用 RecZoo AmazonElectronics_x1 的 2,539,380 条记录，验证集按用户最长历史分组留出 69,384 条。以原始测试集做一次最终评估。统一截取前 100 个行为，长历史可能重复，去除达到截断长度的对照见 [metrics.json](metrics.json)。单次训练无法量化跨随机种子的波动。'])
    lines.extend(['','[模型、数据与代码](README.md) · [真实分流耗时](latency.md) · [测试集逐条结果](test_trajectories.npz)'])
    (run/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    best = torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)
    cfg = amazon_config()
    assert best['config']==cfg.to_dict() and cfg.model.moe_balance_mode=='masked'
    model = new_model(cfg)
    model.load_state_dict(best['model'])
    epoch = best['epoch']
    idx = np.load(CACHE/'valid_idx.npy')
    log(RUN,'validation_trajectories',epoch=epoch)
    val = collect(model,Amazon(),idx,cfg.training.test_batch_size)
    ref = np.load(RUN/f'valid_epoch{epoch}.npz')
    np.testing.assert_array_equal(val['index'],ref['index'])
    np.testing.assert_allclose(val['logits'],ref['logits'],rtol=1e-4,atol=5e-5)
    np.savez(RUN/'validation_trajectories.npz',**val)
    rules = fit_rules(val)
    val_result = analyze(val,rules)
    (RUN/'frozen_rules.json').write_text(json.dumps(rules,indent=2,allow_nan=False)+'\n')
    del val
    release_cache()
    log(RUN,'test_trajectories',epoch=epoch,processed=0)
    data = Amazon('test')
    test = collect(model,data,np.arange(len(data.x)),cfg.training.test_batch_size,
                   lambda n:log(RUN,'test_trajectories',epoch=epoch,processed=n))
    np.savez(RUN/'test_trajectories.npz',**test)
    log(RUN,'computing_metrics',epoch=epoch)
    metrics = dict(best_epoch=epoch,rules=rules,valid=val_result,test=analyze(test,rules,paired=True))
    (RUN/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    report(RUN,epoch,metrics)
    log(RUN,'complete',epoch=epoch,test_auc=[m['auc'] for m in metrics['test']['fixed']],
        oracle_auc=metrics['test']['oracle']['auc'],oracle_gain=metrics['test']['oracle_gain'])


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        log(RUN,'evaluation_error',reason=repr(e))
        raise
