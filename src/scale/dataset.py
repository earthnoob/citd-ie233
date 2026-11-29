"""Disk-backed dataset and frozen group split. No whole-corpus graph list."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib
import numpy as np
import pandas as pd
from src.model.prepare import grouped_split, words, PAD, UNK, edge_pairs, pad_tokens, NAME_WIDTH, DOC_WIDTH
from .collect import CLASSES, atomic_json, digest, dumps

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


@contextmanager
def readonly(run):
    db=sqlite3.connect((Path(run)/'corpus.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def records(run):
    with readonly(run) as db:
        out=[]
        for r in db.execute('SELECT sample_id,repo_id,source_sha256,function,target,label,scope,num_nodes,num_edges,graph_sha256,doc,length(doc)>0 AS doc_retained FROM samples ORDER BY sample_id'):
            d=dict(r); d['doc_sha256']=digest(d.pop('doc').encode()); out.append(d)
        return out


def graph_for(db,sid):
    r=db.execute('SELECT graph,graph_sha256,doc,snippet FROM samples WHERE sample_id=?',(sid,)).fetchone()
    if r is None: raise ValueError(f'Missing sample {sid}')
    raw=zlib.decompress(r['graph'])
    if digest(raw)!=r['graph_sha256']: raise ValueError(f'Graph checksum failed: {sid}')
    return json.loads(raw),r['doc'],r['snippet']


def corpus_fingerprint(rs):
    h=hashlib.sha256()
    for r in sorted(rs,key=lambda x:x['sample_id']): h.update((dumps(r)+'\n').encode())
    return h.hexdigest()


def freeze(run, min_samples=50001, seed=42, trials=4000, min_eval_support=20):
    run=Path(run); rs=records(run); fingerprint=corpus_fingerprint(rs)
    path=run/'frozen.json'; split_path=run/'split.csv'
    if path.exists():
        config=json.loads(path.read_text());
        if config['corpus_sha256']!=fingerprint or config['split_sha256']!=digest(split_path.read_bytes()): raise ValueError('Frozen corpus/split changed')
        return config,pd.read_csv(split_path,dtype={'sample_id':str}, keep_default_na=False)
    if len(rs)<min_samples: raise ValueError(f'Only {len(rs)} valid graphs; need {min_samples}. Do not silently lower the gate.')
    if set(r['label'] for r in rs)!=set(CLASSES): raise ValueError('Fixed 6-class protocol not covered')
    split=grouped_split(rs,list(CLASSES),seed=seed,trials=trials)
    out=[]
    for part,inds in split.items():
        for i in inds: out.append({**rs[i],'split':part})
    df=pd.DataFrame(out).sort_values(['split','sample_id']).reset_index(drop=True)
    table=pd.crosstab(df.label,df.split)
    if (table[['val','test']]<min_eval_support).any().any(): raise ValueError(f'Insufficient evaluation support (minimum {min_eval_support} per class):\n{table}\nCollect more before freeze.')
    # Check independent pilot exclusion, also catches cross-repo exact copies.
    with readonly(run) as db:
        old_repos={r[0] for r in db.execute('SELECT repo FROM pilot_repo')}; old_hashes={r[0] for r in db.execute('SELECT hash FROM pilot_hash')}
    if set(df.repo_id)&old_repos or set(df.source_sha256)&old_hashes: raise ValueError('Pilot overlap')
    df.to_csv(split_path,index=False)
    config={'corpus_sha256':fingerprint,'split_sha256':digest(split_path.read_bytes()),'seed':seed,'classes':list(CLASSES),'counts':df.split.value_counts().to_dict(),'class_counts':{k:dict(v) for k,v in table.to_dict().items()},'min_eval_support':min_eval_support}
    atomic_json(path,config); return config,df


def load_frozen(run):
    run=Path(run); config=json.loads((run/'frozen.json').read_text()); df=pd.read_csv(run/'split.csv',dtype={'sample_id':str}, keep_default_na=False)
    if digest((run/'split.csv').read_bytes())!=config['split_sha256'] or corpus_fingerprint(records(run))!=config['corpus_sha256']: raise ValueError('Frozen data changed')
    return config,df


def nested_train(df, n, seed=42):
    """Deterministic stratified nested prefixes, never touch val/test."""
    train=df[df.split=='train']; sizes=train.label.value_counts().to_dict()
    if n is None or n>=len(train): return train.sort_values('sample_id').reset_index(drop=True)
    if n<len(sizes): raise ValueError('Training budget too small')
    # Weighted fair scheduling: one sample per class first, then use next
    # smallest fractional rank in each class; prefixes are nested by design.
    groups={c:sorted(g.sample_id,key=lambda sid:digest(f'{seed}:{sid}'.encode())) for c,g in train.groupby('label')}
    keys=sorted(groups); ordered=[groups[c][0] for c in keys]
    rest=sorted((i/len(groups[c]),c,sid) for c in keys for i,sid in enumerate(groups[c][1:],start=1))
    ordered.extend(sid for _,_,sid in rest)
    return train.set_index('sample_id').loc[ordered[:n]].reset_index()


def fit_stream_vocab(run,train):
    counts={k:Counter() for k in ('name','doc','kind','syntax')}
    with readonly(run) as db:
        for sid in train.sample_id:
            g,doc,_=graph_for(db,sid)
            counts['doc'].update(words(doc))
            for node in g['nodes']:
                counts['name'].update(words(node['name'] or node['token'])); counts['kind'][node['kind']]+=1; counts['syntax'][node['syntax_type']]+=1
    result={}
    for k,c in counts.items():
        entries=sorted((t for t in c if t not in (PAD,UNK)),key=lambda t:(-c[t],t))[:15998]
        result[k]={t:i for i,t in enumerate([PAD,UNK]+entries)}
    return result


def pack(run,df,vocab,classes,dest):
    """Compact memmap-friendly arrays. Each graph encoded once, no pickle."""
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    ids=list(df.sample_id); fingerprint=digest(dumps({'ids':ids,'vocab':vocab,'classes':classes,'graphs':list(df.graph_sha256),'docs':list(df.doc_sha256),'labels':list(df.label)}).encode())
    manifest=dest/'packed.json'
    if manifest.exists():
        config=json.loads(manifest.read_text())
        if config['fingerprint']!=fingerprint: raise ValueError('Packed data changed; use new experiment directory')
        return config
    ci={c:i for i,c in enumerate(classes)}; index=[]; offset=base=semantic=0
    with readonly(run) as db, (dest/'nodes.bin').open('wb') as nf, (dest/'base.bin').open('wb') as bf, (dest/'semantic.bin').open('wb') as sf, (dest/'docs.bin').open('wb') as docf:
        for i,row in enumerate(df.itertuples(index=False)):
            g,doc,_=graph_for(db,row.sample_id); nodes=g['nodes']; n=len(nodes)
            if n!=row.num_nodes or len(g['edges'])!=row.num_edges or nodes[g['target_node_id']]['name']!=row.target or digest(doc.encode())!=row.doc_sha256 or [v['id'] for v in nodes]!=list(range(n)): raise ValueError('Graph metadata changed')
            arr=np.asarray([pad_tokens(words(x['name'] or x['token']),vocab['name'],NAME_WIDTH)+[vocab['kind'].get(x['kind'],1),vocab['syntax'].get(x['syntax_type'],1)] for x in nodes],dtype='<u2')
            e1=np.asarray(edge_pairs(g,False),dtype='<i4').reshape(-1,2); e2=np.asarray(edge_pairs(g,True),dtype='<i4').reshape(-1,2)
            arr.tofile(nf); e1.tofile(bf); e2.tofile(sf); np.asarray(pad_tokens(words(doc),vocab['doc'],DOC_WIDTH),dtype='<u2').tofile(docf)
            index.append((offset,n,base,len(e1),semantic,len(e2),g['target_node_id'],ci[row.label])); offset+=n; base+=len(e1); semantic+=len(e2)
            if (i+1)%5000==0: print(f'Packed {i+1}/{len(ids)}',flush=True)
    np.save(dest/'index.npy',np.asarray(index,dtype=np.int64)); atomic_json(dest/'ids.json',ids)
    config={'fingerprint':fingerprint,'n':len(ids),'nodes':offset,'base':base,'semantic':semantic,'files_sha256':{p:file_sha(dest/p) for p in ['nodes.bin','base.bin','semantic.bin','docs.bin','index.npy','ids.json']}}; atomic_json(manifest,config); return config


class PackedDataset:
    def __init__(self,path):
        self.path=Path(path); c=json.loads((self.path/'packed.json').read_text());
        for filename,expected in c['files_sha256'].items():
            if file_sha(self.path/filename)!=expected: raise ValueError(f'Packed array changed: {filename}')
        self.index=np.load(self.path/'index.npy',mmap_mode='r'); self.ids=json.loads((self.path/'ids.json').read_text())
        self.nodes=np.memmap(self.path/'nodes.bin',mode='r',dtype='<u2',shape=(c['nodes'],NAME_WIDTH+2)); self.docs=np.memmap(self.path/'docs.bin',mode='r',dtype='<u2',shape=(c['n'],DOC_WIDTH))
        self.base=np.memmap(self.path/'base.bin',mode='r',dtype='<i4',shape=(c['base'],2)); self.semantic=np.memmap(self.path/'semantic.bin',mode='r',dtype='<i4',shape=(c['semantic'],2))
        if len(self.index)!=c['n'] or len(self.ids)!=c['n']: raise ValueError('Pack index length mismatch')
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        import torch
        from torch_geometric.data import Data
        off,n,b,nb,s,ns,t,y=map(int,self.index[i]); a=torch.tensor(self.nodes[off:off+n].astype(np.int64)); docs=torch.zeros((n,DOC_WIDTH),dtype=torch.long); docs[t]=torch.tensor(self.docs[i].astype(np.int64)); mask=torch.zeros(n,dtype=torch.bool); mask[t]=True
        return Data(num_nodes=n,name_ids=a[:,:NAME_WIDTH].contiguous(),doc_ids=docs,kind_ids=a[:,NAME_WIDTH].contiguous(),syntax_ids=a[:,NAME_WIDTH+1].contiguous(),target_mask=mask,edge_index=torch.tensor(self.base[b:b+nb].astype(np.int64)).t().contiguous(),semantic_edge_index=torch.tensor(self.semantic[s:s+ns].astype(np.int64)).t().contiguous(),y=torch.tensor([y]))
