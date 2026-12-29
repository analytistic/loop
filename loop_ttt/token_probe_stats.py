"""Paired ranking effects, grouped only AFTER intervening on every position."""
import numpy as np
from scipy.special import expit

from loop_ttt.token_depth_utils import metrics, logloss, interval


def correct(z):
    prob = expit(z)
    return (1. + np.sign(prob[:,0]-prob[:,1]).astype(float))/2


def measure(hi, lo):
    """Positive signed changes favor allowing the extra update."""
    a = hi[:,0].astype(float)-hi[:,1]
    b = lo[:,0].astype(float)-lo[:,1]
    delta = correct(hi)-correct(lo)
    return dict(n=len(a),abs_margin_change=float(abs(a-b).mean()),
                margin_gain=float((a-b).mean()),pair_gain=float(delta.mean()),
                repaired=int((delta>0).sum()),broken=int((delta<0).sum()),
                flips=int((delta!=0).sum()),flip_rate=float((delta!=0).mean()))


def cases(z):
    """Counts by actual pair-order trajectory. No assignment of oracle labels."""
    code = np.zeros(len(z[0]),np.int32)
    for scores in z:
        code = 10*code+(correct(scores)*2).astype(np.int32)
    keys,n = np.unique(code,return_counts=True)
    return {str(k).zfill(len(z)):int(v) for k,v in zip(keys,n)}


def remove_user_and_position(x, uid, pos, lengths):
    """Exact two-way within projection: one complete rectangle per history length."""
    x = x.astype(float)
    y = x-np.bincount(uid,weights=x)[uid]/lengths[uid]
    key = lengths[uid].astype(np.int64)*(int(lengths.max())+1)+pos
    return y-np.bincount(key,weights=y)[key]/np.bincount(key)[key]


def within(counts, uid, pos, lengths, hi, lo, scale):
    """Univariate partial slopes per doubling of 1+count, no causal interpretation."""
    dm = (hi[:,0].astype(float)-hi[:,1])-(lo[:,0].astype(float)-lo[:,1])
    signals = dict(abs_change=abs(dm)/scale, signed_change=dm/scale,
                   pair_gain=correct(hi)-correct(lo))
    slopes = {name:{} for name in counts}
    for name, frequency in counts.items():
        x = remove_user_and_position(np.log2(1.+frequency),uid,pos,lengths)
        den = float(x@x)
        if den<1.e-10 or len(lengths)<2:
            slopes[name] = None
            continue
        for label,y in signals.items():
            y = remove_user_and_position(y,uid,pos,lengths)
            beta = float(x@y)/den
            infl = np.bincount(uid,weights=x*(y-beta*x))/den
            slopes[name][label] = dict(slope=beta,ci95_user=interval(beta,infl))
    return slopes


def by_frequency(count, hi, lo, scale):
    buckets = {}
    for low,high in [(0,10),(10,50),(50,100),(100,500),(500,1000),(1000,np.inf)]:
        k = (count>=low)&(count<high)
        if k.any():
            name = f'{low}-{high-1}' if high!=np.inf else '1000+'
            info = measure(hi[k],lo[k])
            info['abs_change_normalized'] = info['abs_margin_change']/scale
            buckets[name] = info
    return buckets


def matched_items(hist_id, item_ids, hist_delta, item_delta, scale, nitems):
    """Compare the same item IDs in two roles, with the same target-label stratum."""
    result = {}
    for j,side in enumerate(('positive','negative')):
        h,c = hist_delta[:,j].astype(float)/scale,item_delta[:,j].astype(float)/scale
        cand = item_ids[:,j]
        nh = np.bincount(hist_id,minlength=nitems)
        nc = np.bincount(cand,minlength=nitems)
        overlap = (nh>0)&(nc>0)
        def avg(ids, count, values):
            return np.bincount(ids,weights=values,minlength=nitems)[overlap]/count[overlap]
        if not overlap.any():
            result[side] = {'items':0}
            continue
        hz,cz = avg(hist_id,nh,abs(h)),avg(cand,nc,abs(c))
        orient = 1 if j==0 else -1
        result[side] = dict(items=int(overlap.sum()),
            history_abs=float(hz.mean()),candidate_abs=float(cz.mean()),
            candidate_minus_history_abs=float((cz-hz).mean()),
            history_signed=float(avg(hist_id,nh,h*orient).mean()),
            candidate_signed=float(avg(cand,nc,c*orient).mean()))
    return result


def repeated(ids, signal, nitems):
    """Within-item variation across users. Collapse repeats in a user's history first upstream."""
    n = np.bincount(ids,minlength=nitems)
    take = n>=2
    if not take.any():
        return dict(items=0)
    sums = np.bincount(ids,weights=signal,minlength=nitems)
    q = np.bincount(ids,weights=signal**2,minlength=nitems)
    ss = np.maximum(q[take]-sums[take]**2/n[take],0.)
    all_obs = signal[take[ids]]
    tot = float(np.sum((all_obs-all_obs.mean())**2))
    return dict(items=int(take.sum()),contexts=len(all_obs),
                within_item_var_share=float(ss.sum()/tot) if tot>0 else None)


def analyze(data,pairs,starts,ref,z,freq):
    n = len(pairs)
    lengths = data.lengths[pairs[:,0]]
    assert len(starts)==n+1 and len(z)==starts[-1] and z.shape[2]==2
    uid = np.repeat(np.arange(n),lengths)
    pos = np.arange(len(uid))-np.repeat(np.cumsum(lengths)-lengths,lengths)
    hist = starts[uid]+1+pos
    slots = dict(BOS=starts[:-1],EOS=starts[1:]-6,User=starts[1:]-5,
                 Item=starts[1:]-4,Category=starts[1:]-3,
                 Sequence_all=starts[1:]-2,Global_all=starts[1:]-1,
                 History_first=starts[:-1]+1,History_last=starts[1:]-7)
    hist_ids = data.h[pairs[uid,0],0,pos].astype(np.int64)
    target_ids = data.x[pairs,1]
    nitems = freq.shape[1]
    counts = dict(history=freq[0,hist_ids],positive=freq[1,hist_ids],
                  negative=freq[2,hist_ids],all=freq.sum(0)[hist_ids])
    # One context per (item,user) when measuring repeated-item variability.
    _,group = np.unique(hist_ids*n+uid,return_inverse=True)
    group = group.reshape(-1)
    group_n = np.bincount(group)
    group_item = np.empty(len(group_n),dtype=np.int64)
    group_item[group] = hist_ids
    scale = max(float(np.std(ref[:,0].astype(float)-ref[:,1])),1e-12)
    y = np.tile([1,0],n)
    users = np.repeat(pairs[:,0],2)
    def scores(values):
        sc,_,influence = metrics(y,expit(values.ravel()),users)
        sc['bce'] = logloss(y,values.ravel())
        np.testing.assert_allclose(sc['gauc'],correct(values).mean(),atol=1e-12,rtol=0)
        return sc,influence
    native,_ = scores(ref)
    result = dict(native=native,margin_sd=scale,transitions={},pair_patterns={})
    for role,indices in {'History':hist,**slots}.items():
        full = ref[uid] if role=='History' else ref
        result['pair_patterns'][role] = cases([z[indices,d,:] for d in range(z.shape[1])]+[full])
    for d in range(z.shape[1]):
        def level(loc, step, full):
            return z[loc,step,:] if step<z.shape[1] else full
        lo,hi = (level(hist,step,ref[uid]) for step in (d,d+1))
        row = dict(history=measure(hi,lo),roles={},frequency={},within=within(
            counts,uid,pos,lengths,hi,lo,scale))
        for name,count in counts.items():
            row['frequency'][name] = by_frequency(count,hi,lo,scale)
        dm = ((hi[:,0].astype(float)-hi[:,1])-(lo[:,0].astype(float)-lo[:,1]))/scale
        row['history_context'] = repeated(group_item,np.bincount(
            group,weights=dm)/group_n,nitems)
        for role,loc in slots.items():
            low,high = (level(loc,step,ref) for step in (d,d+1))
            a,ia = scores(high)
            b,ib = scores(low)
            change = {name:float(a[name]-b[name]) for name in a}
            if n>1:
                change['auc_ci95_user'] = interval(change['auc'],ia-ib)
                dp = correct(high)-correct(low)
                change['gauc_ci95_user'] = interval(change['gauc'],(dp-dp.mean())/n)
            row['roles'][role] = dict(low=b,high=a,gain=change,**measure(high,low))
            if role=='Item':
                row['matched'] = matched_items(hist_ids,target_ids,hi-lo,high-low,scale,nitems)
                row['candidate_context'] = {
                    side:repeated(target_ids[:,j],(high[:,j].astype(float)-low[:,j])/scale,nitems)
                    for j,side in enumerate(['positive','negative'])}
        result['transitions'][f'{d+1}->{d+2}'] = row
    return result


def report(data):
    lines = [f"# Amazon 逐位置干预 · seed {data['seed']} · {data['users']:,} 位用户",
             '', '正差值代表保留额外更新时指标升高。每次仅改变所列位置，其余位置继续计算。',
             'Sequence_all 和 Global_all 是整组干预对照。History 逐个位置统计，长序列贡献更多观测。','']
    for name,panel in data['checkpoints'].items():
        m = panel['native']
        lines.extend([f"## {name} 原生 AUC {m['auc']:.6f} · GAUC {m['gauc']:.6f} · BCE {m['bce']:.6f}",''])
        for step,row in panel['transitions'].items():
            lines.extend([f'### 停止深度 {step}', '',
                          '| 位置 | ΔAUC | ΔGAUC | ΔBCE | 改善对数 | 变差对数 |',
                          '|---|---:|---:|---:|---:|---:|'])
            for role,r in row['roles'].items():
                v = r['gain']
                lines.append(f"| {role} | {v['auc']:+.6f} | {v['gauc']:+.6f} | {v['bce']:+.6f} | {r['repaired']} | {r['broken']} |")
            lines.extend(['','| 历史商品训练出现次数（合计） | 位置数 | 排序变化率 | 净正确率变化 | 归一化分差变化绝对值均值 |',
                          '|---|---:|---:|---:|---:|'])
            for bucket,r in row['frequency']['all'].items():
                lines.append(f"| {bucket} | {r['n']} | {r['flip_rate']:.4%} | {r['pair_gain']:+.6f} | {r['abs_change_normalized']:.6f} |")
            lines.append('')
            w = row['within']['all']
            if w:
                s = w['abs_change']
                lines.append(f"控制用户和同长度下的位置后，1+出现次数每翻倍，归一化分差变化幅度的斜率为 {s['slope']:+.6f}，用户聚类近似 95% 区间 [{s['ci95_user'][0]:+.6f}, {s['ci95_user'][1]:+.6f}]。净正确率斜率 {w['pair_gain']['slope']:+.6f}。")
            for side,v in row['matched'].items():
                if v['items']:
                    lines.append(f"同商品跨角色（{side}，{v['items']} 个商品），归一化分数绝对变化，历史 {v['history_abs']:.6f}，候选 {v['candidate_abs']:.6f}。")
            lines.append('')
    lines.extend(['## 训练阶段对照','',
                  '| 统一深度 | 停止深度 | epoch 1 历史排序变化率 | epoch 2 历史排序变化率 | epoch 1 净正确率变化 | epoch 2 净正确率变化 |',
                  '|---|---|---:|---:|---:|---:|'])
    for arm in ('22','33'):
        a,b = (data['checkpoints'].get(f'{arm}_e{e}') for e in (1,2))
        if a and b:
            for step,t in a['transitions'].items():
                x,y=t['history'],b['transitions'][step]['history']
                lines.append(f"| {arm} | {step} | {x['flip_rate']:.4%} | {y['flip_rate']:.4%} | {x['pair_gain']:+.6f} | {y['pair_gain']:+.6f} |")
    lines.extend(['','固定模型的推理诊断。出现次数不等于实际梯度，也不能据此推断重训效果。详见实验说明与 summary.json。',''])
    return '\n'.join(lines)
