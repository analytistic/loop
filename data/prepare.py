"""Convert verified RecZoo archives to the pinned official LoopCTR pickle schema."""
import argparse
import csv
import io
import json
from pathlib import Path
import pickle
import shutil
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ZIP = {'amazon':'AmazonElectronics_x1.zip', 'taobaoads':'TaobaoAd_x1.zip', 'kuaivideo':'KuaiVideo_x1.zip'}
VERS = 1
HIST = ['btag_his','cate_his','brand_his']
STATIC = ['userid','cms_segid','cms_group_id','final_gender_code','age_level',
          'pvalue_level','shopping_level','occupation','new_user_class_level',
          'adgroup_id','cate_id','campaign_id','customer_id','brand','price','pid','btag']


def seq(field, cap):
    return [int(t)+1 for t in field.split('^')[:cap]] if field else []


def records(src,name,counts):
    reader = csv.reader(io.TextIOWrapper(src,encoding='utf-8',newline=''))
    header = next(reader)
    if name == 'amazon':
        assert header == ['label','user_id','item_id','cate_id','item_history','cate_history']
        for y,u,i,c,h,g in reader:
            a,b=seq(h,100),seq(g,100)
            if len(a)!=len(b):
                raise ValueError('Amazon history lengths do not match')
            u,i,c=int(u)+1,int(i)+1,int(c)+1
            counts['user_count']=max(counts.get('user_count',1),u+1)
            counts['item_count']=max(counts.get('item_count',1),max(a,default=0)+1,i+1)
            counts['cate_count']=max(counts.get('cate_count',1),max(b,default=0)+1,c+1)
            yield dict(label=int(y),user_id=u,target_item_id=i,target_item_category=c,
                       hist_item_ids=a,hist_categories=b)
    elif name == 'taobaoads':
        assert header == ['clk']+HIST+['customer' if k=='customer_id' else k for k in STATIC]
        counts.update(seq_cols=HIST,non_seq_cols=STATIC,dense_cols=['price'],max_seq_len=50)
        maxid = [counts.get(k+'_count',1)-1 for k in HIST+STATIC]
        for row in reader:
            seqs=[seq(s,50) for s in row[1:4]]
            if not len(seqs[0])==len(seqs[1])==len(seqs[2]):
                raise ValueError('Taobao history lengths do not match')
            vals=[int(s)+1 if j!=14 else float(s) for j,s in enumerate(row[4:])]
            if len(vals)!=len(STATIC):
                raise ValueError('Unexpected Taobao schema')
            for j,v in enumerate(seqs):
                maxid[j]=max(maxid[j],max(v,default=0))
            for j,v in enumerate(vals,3):
                if v>maxid[j]:
                    maxid[j]=v
            yield dict(zip(HIST+STATIC,seqs+vals),label=int(row[0]))
        for k,v in zip(HIST+STATIC,maxid):
            if k!='price':
                counts[k+'_count']=int(v)+1
    else:
        assert header == ['timestamp','user_id','item_id','is_click','is_like','is_follow','pos_items','neg_items']
        for _,u,i,y,_,_,p,n in reader:
            u,i=int(u)+1,int(i)+1
            a,b=seq(p,100),seq(n,100)
            counts['user_count']=max(counts.get('user_count',1),u+1)
            counts['item_count']=max(counts.get('item_count',1),max(a,default=0)+1,max(b,default=0)+1,i+1)
            yield dict(label=int(y),user_id=u,item_id=i,pos_items=a,neg_items=b)


def visual(archive, counts, dest):
    import numpy as np
    import h5py
    with tempfile.TemporaryFile(dir=dest) as f:
        with archive.open('item_visual_emb_dim64.h5') as raw:
            shutil.copyfileobj(raw,f,4*1024**2)
        f.seek(0)
        with h5py.File(f,'r') as emb:
            keys=emb['key'][:].astype('int64')+1
            assert keys.min()>0 and len(keys)==len(np.unique(keys))
            size=max(int(keys.max())+1,counts['item_count'])
            matrix=np.zeros((size,64),dtype='float32')
            for start in range(0,len(keys),65536):
                sl=slice(start,start+65536)
                matrix[keys[sl]]=emb['value'][sl]
            counts.update(item_count=size,item_emb_matrix=matrix)
            return dict(visual_rows=len(keys),missing_visual_ids=size-1-len(keys))


def convert(name,limit=0):
    root=HERE/('smoke' if limit else 'processed')
    root.mkdir(exist_ok=True)
    dest=root/name
    done=dest/'manifest.json'
    if done.exists() and all((dest/f'{s}.pkl').exists() for s in ('vocab','train','test')):
        meta=json.loads(done.read_text())
        if meta.get('version')==VERS and meta.get('limit')==limit:
            print('Already prepared',dest)
            return
    if dest.exists():
        raise FileExistsError(f'Move existing incompatible directory aside first: {dest}')
    with tempfile.TemporaryDirectory(prefix=f'.{name}-',dir=root) as tmp, ZipFile(HERE/ZIP[name]) as archive:
        work=Path(tmp)/name
        work.mkdir()
        vocab={}
        extra={}
        for split in ('train','test'):
            batch=[]
            n=0
            with archive.open(split+'.csv') as src,(work/(split+'.pkl')).open('wb') as out:
                for rec in records(src,name,vocab):
                    batch.append(rec)
                    n+=1
                    if len(batch)==8192:
                        pickle.dump(batch,out,protocol=4)
                        batch=[]
                    if n%1000000==0:
                        print(name,split,n,flush=True)
                    if limit and n>=limit:
                        # Exhaustion is needed for final Taobao counts. The smoke reader
                        # supplies only the header and requested records instead.
                        break
                if batch:
                    pickle.dump(batch,out,protocol=4)
            if limit and name=='taobaoads':
                with archive.open(split+'.csv') as src:
                    import itertools
                    data=io.BytesIO(b''.join(itertools.islice(src,n+1)))
                    for _ in records(data,name,vocab): pass
            print(name,split,n,flush=True)
            vocab[split+'_count']=n
        if name=='kuaivideo':
            extra=visual(archive,vocab,work)
        with (work/'vocab.pkl').open('wb') as out:
            pickle.dump(vocab,out,protocol=4)
        meta={k:v for k,v in vocab.items() if k!='item_emb_matrix'}
        meta.update(extra,version=VERS,source=ZIP[name],limit=limit)
        (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
        work.rename(dest)
        print('Prepared',dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=ZIP.keys())
    parser.add_argument('--limit',type=int,default=0,help='Small smoke run under data/smoke only')
    args=parser.parse_args()
    convert(args.name,args.limit)
