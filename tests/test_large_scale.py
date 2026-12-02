"""Synthetic fixtures: no network or external dataset required."""
import ast
from collections import Counter
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zlib
import pandas as pd
from src.scale.collect import CLASSES,aligned,candidate_functions,preflight,connect,digest,dumps,summary
from src.scale.dataset import records,freeze,load_frozen,fit_stream_vocab,pack,PackedDataset,nested_train,readonly,graph_for


def fn(q,params,occ=None):
    return {'q_name':q,'params':params,'params_occur':{k:[] for k in (occ if occ is not None else params)}}


def fixture_graph(target='value'):
    return {'schema_version':1,'target_node_id':1,'nodes':[{'id':0,'kind':'function','syntax_type':'FunctionDef','name':'f','token':'f'}, {'id':1,'kind':'parameter','syntax_type':'Symbol','name':target,'token':target}, {'id':2,'kind':'syntax','syntax_type':'Param','name':target,'token':target}], 'edges':[{'source':0,'target':2,'type':'SYNTAX_CHILD'},{'source':1,'target':2,'type':'DECLARES'},{'source':1,'target':0,'type':'PARAM_OF'}],'extraction_notes':{}}


def fake_corpus(run):
    with connect(run) as db:
        for repo in range(12):
            jid=f'j{repo}'; db.execute('INSERT INTO jobs(id,repo,commit_sha,path,candidates,priority,status) VALUES(?,?,?,?,?,?,?)',(jid,f'r/{repo}','a'*40,'f.py','[]',jid,'done'))
            for c in CLASSES:
                sid=digest(f'{repo}:{c}'.encode()); graph=fixture_graph(); raw=dumps(graph).encode(); db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(sid,jid,f'r/{repo}',digest(jid.encode()),f'f_{c}','value',c,zlib.compress(raw),'Normalize content.','def f(value): pass',3,3,'module',digest(raw)))
        db.commit()


class IndexTests(unittest.TestCase):
    def test_align_module_and_method(self):
        rec={'funcs':[fn('f',{'x':'builtins.str'})], 'classes':[{'name':'A','funcs':[fn('A.f',{'self':'','n':'builtins.int'})]}]}
        source=b'def f(x: str):\n return x\nclass A:\n def f(self,n:int):\n  return n\n'
        self.assertEqual(list(aligned(source,candidate_functions(rec),Counter())),[('f','x','str'),('A.f','n','int')])
    def test_ambiguity_and_raw_identifier(self):
        rec={'funcs':[fn('f',{'x':'int'}),fn('f',{'x':'int'}),fn('g',{'x':'int'},[])]}
        self.assertEqual(list(aligned(b'def f(x:int):pass\ndef g(x:int):pass',candidate_functions(rec),Counter())),[])
    def test_preflight_subset_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); archive=root/'data.tar.gz'; spec=root/'dataset.spec'; run=root/'run'
            spec.write_text('https://github.com/a/old '+ 'a'*40+'\nhttps://github.com/a/new '+ 'b'*40+'\n')
            rec={'a/old':{'src_files':{'repos/a/old/x.py':{'funcs':[fn('f',{'x':'str'})]}}}, 'a/new':{'src_files':{'repos/a/new/x.py':{'funcs':[fn('f',{'x':'str','y':'int'})]}}}}
            with tarfile.open(archive,'w:gz') as tar:
                for name in ('clean','complete'):
                    raw=dumps(rec).encode(); item=tarfile.TarInfo(f'dataset/processed_projects_{name}/data.json'); item.size=len(raw); tar.addfile(item,io.BytesIO(raw))
            s=preflight(run,archive,spec); self.assertEqual(s['candidate_labels_upper_bound'],3); self.assertEqual(s['candidate_repos'],2); self.assertEqual(preflight(run,archive,spec),s)
            spec.write_text(spec.read_text()+'\n'); self.assertRaises(ValueError,preflight,run,archive,spec)
    def test_source_target_dedup(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp); fake_corpus(run)
            with connect(run) as db:
                row=list(db.execute('SELECT * FROM samples LIMIT 1').fetchone()); row[0]='new'; self.assertEqual(db.execute('INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',row).rowcount,0)


class StorageTests(unittest.TestCase):
    def test_freeze_nested_and_vocab(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp); fake_corpus(run); self.assertRaises(ValueError,freeze,run,50001)
            cfg,df=freeze(run,min_samples=60,min_eval_support=1,trials=100)
            self.assertEqual(len(df),72); self.assertEqual(load_frozen(run)[0],cfg)
            for a,b in [('train','val'),('train','test'),('val','test')]: self.assertFalse(set(df[df.split==a].repo_id)&set(df[df.split==b].repo_id))
            small=nested_train(df,6); large=nested_train(df,18); self.assertTrue(set(small.sample_id)<=set(large.sample_id)); self.assertEqual(set(small.label),set(CLASSES))
            vocab=fit_stream_vocab(run,large)
            self.assertIn('value', vocab['name'])
            self.assertIn('normalize', vocab['doc'])
            packed=pack(run,large,vocab,list(CLASSES),run/'pack'); d=PackedDataset(run/'pack'); self.assertEqual(len(d),18); self.assertEqual(packed['nodes'],54)
            with (run/'pack/nodes.bin').open('ab') as f:f.write(b'x')
            self.assertRaises(ValueError,PackedDataset,run/'pack')
    def test_corrupted_graph(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp); fake_corpus(run); sid=records(run)[0]['sample_id']
            with connect(run) as db: db.execute('UPDATE samples SET graph_sha256=? WHERE sample_id=?',('bad',sid))
            with readonly(run) as db:self.assertRaises(ValueError,graph_for,db,sid)


@unittest.skipUnless(importlib.util.find_spec('libcst'),'LibCST unavailable')
class GraphTests(unittest.TestCase):
    def test_module_matches_original(self):
        from src.scale.qualified import make_sample
        from src.graph.build_program_graph import build_program_graph
        source=b'def calculate(price: float, quantity: int):\n    total = price * quantity\n    return total\n'
        g,_,_=make_sample(source,'calculate','quantity'); self.assertEqual(g,build_program_graph(source.replace(b'quantity: int', b'quantity'),'calculate','quantity'))
    def test_method_scope(self):
        from src.scale.qualified import make_sample
        source=b'class A:\n    def f(self, x: int):\n        y=x+1\n        return y\nclass B:\n    def f(self, x: str):\n        return x.lower()\n'
        g,_,snippet=make_sample(source,'A.f','x'); self.assertIn('def f(self, x)',snippet); self.assertEqual(g['nodes'][g['target_node_id']]['name'],'x'); self.assertTrue(any(e['type']=='ASSIGNED_FROM' for e in g['edges'])); self.assertFalse(any(n['name']=='lower' for n in g['nodes']))


@unittest.skipUnless(importlib.util.find_spec('torch_geometric'),'PyG unavailable')
class EncodingTests(unittest.TestCase):
    def test_packed_equals_original_and_batch_offsets(self):
        import torch
        from torch_geometric.loader import DataLoader
        from src.model.train import encode_sample, TypeClassifier
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp); fake_corpus(run); cfg,df=freeze(run,min_samples=60,min_eval_support=1,trials=100); train=nested_train(df,12); vocab=fit_stream_vocab(run,train); pack(run,train,vocab,list(CLASSES),run/'pack'); data=PackedDataset(run/'pack'); row=train.iloc[0]
            with readonly(run) as db:g,doc,_=graph_for(db,row.sample_id)
            orig=encode_sample({'graph':g,'doc':doc,'label':row.label},vocab,{c:i for i,c in enumerate(CLASSES)})
            for key in orig.keys():
                if torch.is_tensor(orig[key]): self.assertTrue(torch.equal(orig[key],data[0][key]),key)
            batch=next(iter(DataLoader(data,batch_size=2))); self.assertEqual(int(batch.target_mask.sum()),2); self.assertTrue((batch.semantic_edge_index[:,3:]>=0).all()); self.assertEqual(TypeClassifier('B2_semantic',vocab,6)(batch).shape,(2,6))

if __name__=='__main__': unittest.main()
