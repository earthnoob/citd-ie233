"""Streaming graph statistics, visual examples and held-out evaluation."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pandas as pd
from .collect import atomic_json,digest
from .dataset import readonly,graph_for,records,load_frozen,pack,PackedDataset


def graph_report(run,out,examples=3):
    import networkx as nx
    from src.graph.visualize_graph import to_dot
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]; kinds=Counter(); syntax=Counter(); edges=Counter(); presence=Counter(); choices=[]; notes=Counter(); all_records=records(run)
    # Show training examples only; aggregate EDA still covers all data.
    _,split=load_frozen(run); train_ids=set(split[split.split=='train'].sample_id)
    with readonly(run) as db:
        for r in all_records:
            g,doc,_=graph_for(db,r['sample_id']); target=g['target_node_id']; ec=Counter(e['type'] for e in g['edges']); edges.update(ec); presence.update(ec.keys()); kinds.update(n['kind'] for n in g['nodes']); syntax.update(n['syntax_type'] for n in g['nodes']); notes.update(g['extraction_notes'])
            dg=nx.DiGraph(); dg.add_nodes_from(range(len(g['nodes']))); dg.add_edges_from((e['source'],e['target']) for e in g['edges']); required=len(set(ec)&{'PARAM_OF','USED_AT','ASSIGNED_FROM'})
            rows.append({**r,'weak_components':nx.number_weakly_connected_components(dg),'target_out_neighbors':dg.out_degree(target),'target_read_occurrences':sum(e['type']=='USED_AT' and e['source']==target for e in g['edges']),'required_relations_present':required})
            key=(-required,len(g['nodes']),r['sample_id'])
            if r['sample_id'] in train_ids: choices=sorted([*choices,key])[:examples]
        for i,(_,_,sid) in enumerate(choices,1):
            g,doc,snippet=graph_for(db,sid); path=out/f'graph_example_{i}'
            atomic_json(path.with_suffix('.json'),g); path.with_suffix('.py.txt').write_text(snippet,encoding='utf-8'); path.with_suffix('.dot').write_text(to_dot(g,sid[:12]),encoding='utf-8')
            if shutil.which('dot'): subprocess.run(['dot','-Tpng',str(path.with_suffix('.dot')),'-o',str(path.with_suffix('.png'))],check=True)
    df=pd.DataFrame(rows); df.to_csv(out/'graph_metrics.csv',index=False)
    pd.DataFrame(kinds.most_common(),columns=['kind','count']).to_csv(out/'node_kind_distribution.csv',index=False)
    pd.DataFrame(syntax.most_common(),columns=['syntax_type','count']).to_csv(out/'syntax_type_distribution.csv',index=False)
    pd.DataFrame([{'type':k,'count':n,'graphs_with_type':presence[k]} for k,n in edges.most_common()]).to_csv(out/'edge_type_distribution.csv',index=False)
    if len(df): df.label.value_counts().rename_axis('label').reset_index(name='count').to_csv(out/'graph_class_distribution.csv',index=False)
    atomic_json(out/'graph_summary.json',{'samples':len(df),'node_kinds':dict(kinds),'edges':dict(edges),'extraction_notes':dict(notes)})
    return df


def export_jsonl(run,dest):
    """Optional teacher-facing export: label-free graph JSONL.gz + separate labels."""
    import gzip
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    rs=records(run); _,split=load_frozen(run)
    part=split.set_index('sample_id')['split'].to_dict()
    with readonly(run) as db, gzip.open(dest/'graphs.jsonl.gz','wt',encoding='utf-8') as f:
        for r in rs:
            graph,_,_=graph_for(db,r['sample_id']); f.write(json.dumps({'sample_id':r['sample_id'],'graph':graph},ensure_ascii=False,separators=(',',':'))+'\n')
    pd.DataFrame([{'sample_id':r['sample_id'],'label_normalized':r['label'],'split':part[r['sample_id']]} for r in rs]).to_csv(dest/'labels.csv',index=False)
    return len(rs)


def evaluate_experiment(run,experiment,out,device=None):
    import torch
    from torch_geometric.loader import DataLoader
    from src.model.train import predict
    from src.model.evaluate import restore_model,summarize_predictions,paired_outcomes
    from src.model.prepare import words
    from .training import sha_file,model_code_hashes
    experiment,out=Path(experiment),Path(out); out.mkdir(parents=True,exist_ok=True)
    frozen,df=load_frozen(run); config=json.loads((experiment/'run_config.json').read_text()); vocab=json.loads((experiment/'vocab.json').read_text()); summary=json.loads((experiment/'training_summary.json').read_text()); classes=config['classes']
    if config['corpus_sha256']!=frozen['corpus_sha256'] or config['split_sha256']!=frozen['split_sha256'] or config['code_sha256']!=model_code_hashes(): raise ValueError('Dataset or model code changed since training')
    if summary['vocab_sha256']!=sha_file(experiment/'vocab.json'): raise ValueError('Vocabulary changed')
    for variant,expected in summary['checkpoints'].items():
        if sha_file(experiment/f'{variant}.pt')!=expected: raise ValueError('Checkpoint changed')
    train=pd.read_csv(experiment/'train_manifest.csv',dtype={'sample_id':str}, keep_default_na=False); val=df[df.split=='val'].sort_values('sample_id').reset_index(drop=True); test=df[df.split=='test'].sort_values('sample_id').reset_index(drop=True)
    if digest(('\n'.join(train.sample_id)).encode())!=config['train_ids_sha256'] or digest(('\n'.join(val.sample_id)).encode())!=config['val_ids_sha256']: raise ValueError('Partition order changed')
    check=train.set_index('sample_id')['label']; ref=df[df.split=='train'].set_index('sample_id')['label'];
    if not check.index.is_unique or not set(check.index)<=set(ref.index) or not (check==ref.loc[check.index]).all(): raise ValueError('Training manifest labels changed')
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu'); counts=Counter(train.label)
    def evaluate(part,data):
        y=torch.tensor([config['class_id'][c] for c in part.label]); logits={'Majority':torch.tensor([counts[c] for c in classes],dtype=torch.float32).repeat(len(y),1)}
        if data.ids!=list(part.sample_id): raise ValueError('Pack ordering mismatch')
        loader=DataLoader(data,batch_size=config['batch_size'],shuffle=False)
        for variant in config['models']:
            model=restore_model(variant,vocab,config,experiment,device); pred,got=predict(model,loader,device)
            if not torch.equal(y,got) or not torch.isfinite(pred).all(): raise ValueError('Predictions/labels invalid')
            logits[variant]=pred; del model
        return logits,y
    val_logits,val_y=evaluate(val,PackedDataset(experiment/'packed_val')); actual,_,_=summarize_predictions(val_logits,val_y,classes); saved=pd.read_csv(experiment/'validation_metrics.csv'); cols=['top1','top3','top5','macro_f1']; saved=saved.set_index('model').loc[actual.model,cols];
    if not np.allclose(actual.set_index('model')[cols],saved,atol=1e-6,rtol=0): raise ValueError('Validation reproduction failed. Test not evaluated.')
    pack(run,test,vocab,classes,out/'packed_test'); logits,y=evaluate(test,PackedDataset(out/'packed_test')); metrics,per_class,matrices=summarize_predictions(logits,y,classes)
    metrics.to_csv(out/'test_metrics.csv',index=False); per_class.to_csv(out/'per_class_metrics.csv',index=False)
    for model,cm in matrices.items(): pd.DataFrame(cm,index=classes,columns=classes).rename_axis('actual').to_csv(out/f'confusion_{model}.csv')
    i,j=classes.index('int'),classes.index('float'); pd.DataFrame([{'model':m,'int_to_float':int(cm[i,j]),'float_to_int':int(cm[j,i]),'int_support':int(cm[i].sum()),'float_support':int(cm[j].sum())} for m,cm in matrices.items()]).to_csv(out/'int_float_confusion.csv',index=False)
    # Extract context once per graph (rather than once per model).
    context=[]
    with readonly(run) as db:
        for r in test.itertuples(index=False):
            g,doc,_=graph_for(db,r.sample_id); t=g['target_node_id']; ws=words(r.target)
            context.append({'doc_retained':bool(doc),'target_name_all_oov':bool(ws) and all(w not in vocab['name'] for w in ws),'target_read_occurrences':sum(e['type']=='USED_AT' and e['source']==t for e in g['edges'])})
    base=pd.concat([test[['sample_id','repo_id','function','target','label','scope']].reset_index(drop=True),pd.DataFrame(context)],axis=1); predictions=[]
    for model,out_logits in logits.items():
        rank=out_logits.argsort(1,descending=True); prob=out_logits.softmax(1) if model!='Majority' else out_logits/out_logits.sum(1,keepdim=True)
        frame=base.copy(); frame['model']=model; frame['prediction']=[classes[int(i)] for i in rank[:,0]]; frame['top5']=['|'.join(classes[int(i)] for i in row[:5]) for row in rank]; frame['score']=prob.gather(1,rank[:,:1]).squeeze(1).numpy(); frame['correct']=frame.label==frame.prediction; predictions.append(frame)
    pred=pd.concat(predictions,ignore_index=True); pred.to_csv(out/'test_predictions.csv',index=False)
    pairs=[('B0_name','B0_doc'),('B0_name','B2_semantic'),('B0_doc','B2_semantic'),('B1_syntax','B2_semantic')]; pd.DataFrame([paired_outcomes(pred,a,b) for a,b in pairs]).to_csv(out/'paired_outcomes.csv',index=False)
    contexts=[]
    for feature in ('doc_retained','target_name_all_oov','target_read_occurrences','scope'):
        t=pred.copy(); t['group']=t[feature].gt(0) if feature=='target_read_occurrences' else t[feature]; t=t.groupby(['model','group'],as_index=False).agg(n=('correct','size'),top1=('correct','mean')); t.insert(0,'feature',feature); contexts.append(t)
    pd.concat(contexts).to_csv(out/'context_subgroup_metrics.csv',index=False)
    over=pred.assign(wrong=~pred.correct,overconfident=(~pred.correct)&(pred.score>=.9)).groupby('model').agg(wrong=('wrong','sum'),high_score_errors=('overconfident','sum')); over.to_csv(out/'overconfidence.csv')
    # Paired cluster bootstrap of differences: resample repositories, not samples.
    # Exact-source duplicates are removed in collection; grouping by repo accounts
    # for within-repo dependence, not all possible code-clone dependencies.
    rng=np.random.default_rng(123); pivot=pred.pivot(index=['repo_id','sample_id'],columns='model',values='correct').astype(int); grouped=pivot.groupby(level=0); sizes=grouped.size().to_numpy(); ci=[]
    for a,b in pairs:
        dif=(pivot[b]-pivot[a]).groupby(level=0).sum().to_numpy(); draws=[]
        for _ in range(1000):
            ix=rng.integers(0,len(sizes),len(sizes)); draws.append(dif[ix].sum()/sizes[ix].sum())
        lo,hi=np.quantile(draws,[.025,.975]); ci.append({'left':a,'right':b,'right_minus_left_top1':dif.sum()/sizes.sum(),'ci_low':lo,'ci_high':hi,'bootstrap_repos':len(sizes),'replicates':1000})
    pd.DataFrame(ci).to_csv(out/'paired_accuracy_bootstrap.csv',index=False)
    # Representative (deterministic) examples: not proof of causal attribution.
    wide=pred.pivot(index='sample_id',columns='model',values='correct'); b2=pred[pred.model=='B2_semantic'].set_index('sample_id'); groups={'B2_only':sorted(wide.index[wide.B2_semantic & ~wide.B0_name])[:3],'B0_only':sorted(wide.index[wide.B0_name & ~wide.B2_semantic])[:3],'int_float':sorted(b2.index[((b2.label=='int')&(b2.prediction=='float'))|((b2.label=='float')&(b2.prediction=='int'))])[:3]}; examples=[]
    with readonly(run) as db:
        for group,sids in groups.items():
            for sid in sids:
                graph,_,snippet=graph_for(db,sid); examples.append({'group':group,'sample_id':sid,'target':b2.loc[sid,'target'],'label':b2.loc[sid,'label'],'prediction':b2.loc[sid,'prediction'],'masked_function':snippet,'read_occurrences':int(b2.loc[sid,'target_read_occurrences'])})
    pd.DataFrame(examples,columns=['group','sample_id','target','label','prediction','masked_function','read_occurrences']).to_csv(out/'qualitative_cases.csv',index=False)
    atomic_json(out/'evaluation_summary.json',{'test_evaluated':True,'test_samples':len(test),'repositories':test.repo_id.nunique(),'validation_reproduced':True,'training_budget':config['budget'],'seed':config['seed'],'metrics':metrics.to_dict(orient='records')})
    return metrics
