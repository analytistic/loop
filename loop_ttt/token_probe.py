"""Single-position freeze interventions on frozen uniform-depth Amazon checkpoints."""
import argparse
import fcntl
import hashlib
import time

import numpy as np
import torch

from amazon_data import Amazon, CACHE, ROOT
import train_amazon as tr
from loop_ttt.token_depth_utils import config, dump, load, read


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_npz(path, **kw):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **kw)
    tmp.replace(path)


def exposures(data, fit, nitems):
    """One pass over actual fit rows. Count roles separately, with repeated prefixes."""
    counts = np.zeros((3,nitems), np.int64)
    for start in range(0,len(fit),16384):
        rows = fit[start:start+16384]
        x = data.x[rows]
        hist = data.h[rows,0]
        valid = np.arange(hist.shape[1]) < x[:,4:5]
        counts[0] += np.bincount(hist[valid], minlength=nitems)
        for k, y in enumerate([1,0],1):
            counts[k] += np.bincount(x[x[:,3]==y,1], minlength=nitems)
    assert not counts[:,0].any()
    assert counts[0].sum() == data.lengths[fit].sum() and counts[1:].sum() == len(fit)
    return counts


def paired_rows(data):
    """Match by user and verify identical raw prefixes. Columns are positive and negative."""
    x = data.x
    pairs = np.lexsort((-x[:,3], x[:,0])).reshape(-1,2)
    a,b = pairs.T
    assert len(np.unique(x[a,0])) == len(a)
    assert (x[a,3]==1).all() and (x[b,3]==0).all()
    assert (x[a,1]!=x[b,1]).all()
    np.testing.assert_array_equal(x[a,0], x[b,0])
    np.testing.assert_array_equal(data.lengths[a], data.lengths[b])
    for start in range(0,len(a),8192):
        rows = pairs[start:start+8192]
        np.testing.assert_array_equal(data.h[rows[:,0]], data.h[rows[:,1]])
    return pairs[np.argsort(data.lengths[a],kind='stable')]


def flags(width, device):
    """Actual positions first, then two joint controls. No pad slots in length buckets."""
    pos = torch.arange(width,device=device)
    mask = pos[:,None] == pos[None,:]
    history = pos<width-3
    return torch.cat((mask,history[None],~history[None]))


@torch.inference_mode()
def intervene(model, batch, token_budget):
    """Return full logits and all one-at-a-time stops for equal-length rows.

    At a stop after d, call d+1 has unchanged inputs. Restore the stopped
    position in its output. Rerun later shared calls, restoring the state after
    each one. Its retained K/V remain visible. Never mix different examples.
    """
    assert not model.training and 'labels' not in batch
    states = []
    def collect(module, args, result):
        states.append(result)
    handle = model.loop_block.register_forward_hook(collect)
    try:
        full = model(batch)
    finally:
        handle.remove()
    depth = len(states)
    n, width = states[0].shape[:2]
    assert depth == model.loop_count and depth in (2,3)
    assert width == batch['seq_values_0'].shape[-1]+5
    assert bool((batch['seq_lengths_0']==width-5).all())
    select = flags(width,full.device)
    per_row = len(select)
    structural = select.new_zeros((width,width))
    structural[:-3,-3:] = True
    parts = []
    chunk = max(1,token_budget//width)
    for start in range(0,n*per_row,chunk):
        r = torch.arange(start,min(start+chunk,n*per_row),device=full.device)
        samples = r//per_row
        frozen = select.index_select(0,r%per_row)[:,:,None,None]
        valid = select.new_ones((len(r),width))
        stopped = []
        for d in range(1,depth):
            keep = states[d-1].index_select(0,samples)
            h = torch.where(frozen,keep,states[d].index_select(0,samples))
            for _ in range(d+1,depth):
                h = model.loop_block(h,key_padding_mask=~valid,attn_mask=structural)
                h = torch.where(frozen,keep,h)
            stopped.append(model._exit_and_predict(h,valid,~valid,3))
        parts.append(torch.stack(stopped,1))
    return full, torch.cat(parts,0).reshape(n,per_row,depth-1)


def collect(model, data, pairs, out, budget, chunk_users):
    """Save bounded, restartable files in length order. No logits enter tracked files."""
    lengths = data.lengths[pairs[:,0]]
    cuts = np.r_[0,np.flatnonzero(np.diff(lengths))+1,len(pairs)]
    chunks = []
    tic = time.monotonic()
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        width = int(lengths[lo])+5
        for start in range(lo,hi,chunk_users):
            stop = min(start+chunk_users,hi)
            path = out/f'part_{start:06d}_{stop:06d}.npz'
            chunks.append(path)
            if path.exists():
                continue
            buf, ablations = [], []
            # Bound both the original forward and expanded counterfactual forwards.
            size = min(1024,max(1,budget//(2*width)))
            for base in range(start,stop,size):
                ids = pairs[base:min(stop,base+size)].ravel()
                batch = data.batch(ids,device=tr.DEVICE)
                del batch['labels']
                full, changed = intervene(model,batch,budget)
                buf.append(full.cpu().numpy().reshape(-1,2))
                ablations.append(changed.cpu().numpy().reshape(len(ids)//2,2,width+2,-1))
            ref, z = np.concatenate(buf), np.concatenate(ablations)
            assert np.isfinite(ref).all() and np.isfinite(z).all()
            save_npz(path,rows=pairs[start:stop],full=ref,stopped=z)
            if len(chunks)%10==1 or stop==len(pairs):
                print(out.name,stop,'/',len(pairs),'users',round(time.monotonic()-tic,1),'s',flush=True)
    return chunks


def load_scores(parts, pairs, lengths, depth):
    """Pack ragged [BOS, history..., EOS, user, item, category, all-S, all-G] arrays."""
    starts = np.r_[0,np.cumsum(lengths.astype(np.int64)+7)]
    base = np.empty((len(pairs),2),np.float32)
    variant = np.empty((starts[-1],depth-1,2),np.float32)
    pos = 0
    for file in parts:
        with np.load(file) as d:
            end = pos+len(d['rows'])
            np.testing.assert_array_equal(d['rows'],pairs[pos:end])
            base[pos:end] = d['full']
            z = d['stopped']
            assert z.shape == (end-pos,2,int(lengths[pos])+7,depth-1)
            variant[starts[pos]:starts[end]] = z.transpose(0,2,3,1).reshape(-1,depth-1,2)
            pos = end
    assert pos==len(pairs)
    return starts,base,variant


def run(args, root):
    from loop_ttt.token_probe_stats import analyze, report
    data, train = Amazon('test'),Amazon()
    valid = np.load(CACHE/'valid_idx.npy')
    keep = np.ones(len(train.x),bool)
    keep[valid] = False
    fit = np.flatnonzero(keep)
    assert (len(fit),len(valid),len(data.x)) == (2539380,69384,384806)
    pairs = paired_rows(data)
    if args.limit:
        picks = np.random.default_rng(2026).choice(len(pairs),size=args.limit,replace=False)
        pairs = pairs[np.sort(picks)]
    lengths = data.lengths[pairs[:,0]]
    source = ROOT/'runs/token_depth'/f'seed{args.seed}'
    manifest = read(CACHE/'manifest.json')
    panel = dict(seed=args.seed,users=len(pairs),split='test',manifest=manifest,version=1,
                 torch=str(torch.__version__),device=tr.DEVICE,
                 rows_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
                 valid_sha256=hashlib.sha256(valid.tobytes()).hexdigest())
    jobs = [(a,e,source/a/f'epoch{e}.pt') for a in args.arms for e in args.epochs]
    missing = [str(p) for _,_,p in jobs if not p.exists()]
    if missing:
        raise FileNotFoundError('Run in the existing GPU training checkout. Missing '+', '.join(missing))
    print('Device:',tr.DEVICE,'users:',len(pairs),'checkpoints:',[(a,e) for a,e,_ in jobs],flush=True)
    freq = exposures(train,fit,tr.VOCAB['item_count'])
    save_npz(root/'fit_item_counts.npz',history=freq[0],positive=freq[1],negative=freq[2])
    panel['frequency_sha256'] = hashlib.sha256(freq.tobytes()).hexdigest()
    summary = dict(**panel,checkpoints={})
    for arm,epoch,path in jobs:
        depth = int(arm[0])
        name = f'{arm}_e{epoch}'
        out = root/name
        out.mkdir(exist_ok=True)
        ck = load(path)
        meta = ck['meta']
        assert ck['epoch']==epoch and (meta['sequence'],meta['global_depth'])==(depth,depth)
        assert meta['seed']==args.seed and meta['data']==manifest and meta['loss']=='single_exit_masked'
        assert meta['valid_sha256']==panel['valid_sha256']
        spec = dict(**panel,checkpoint_sha256=sha(path),depth=depth,epoch=epoch)
        if (out/'identity.json').exists() and read(out/'identity.json') != spec:
            raise RuntimeError(f'Different saved run in {out}. Select a new --tag to avoid stale results.')
        dump(out/'identity.json',spec)
        model = tr.new_model(config(args.seed,depth))
        model.load_state_dict(ck['model'],strict=True)
        del ck
        model.eval()
        parts = collect(model,data,pairs,out,args.token_budget,4096)
        del model
        tr.release_cache()
        starts,ref,z = load_scores(parts,pairs,lengths,depth)
        values = analyze(data,pairs,starts,ref,z,freq)
        del starts,ref,z
        values['checkpoint_sha256'] = spec['checkpoint_sha256']
        summary['checkpoints'][name] = values
        dump(root/'summary.json',summary)
        (root/'summary.md').write_text(report(summary))
        print(name,values['native'],flush=True)
    print((root/'summary.md').read_text(),flush=True)
    print('Completed:',root/'summary.json',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--arms',nargs='+',choices=['22','33'],default=['22','33'])
    p.add_argument('--epochs',nargs='+',type=int,choices=[1,2],default=[1,2])
    p.add_argument('--limit',type=int,default=0,help='0 = all test users, otherwise fixed pilot')
    p.add_argument('--token-budget',type=int,default=24576,help='Bound expanded tokens per GPU forward')
    p.add_argument('--tag',default='main')
    args = p.parse_args()
    if not args.tag.isalnum() or not 0<=args.limit<=192403 or args.token_budget<128:
        p.error('Invalid tag, user limit or token budget')
    root = ROOT/'runs/token_probe'/f'seed{args.seed}'/args.tag/('full' if not args.limit else f'n{args.limit}')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'probe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,root)


if __name__=='__main__':
    main()
