"""Large experiment runner; architecture and metrics come from src.model.train."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import pandas as pd
import torch
from torch import nn
from src.model.train import TypeClassifier, scores, predict, seed_everything
from .collect import atomic_json, digest
from .dataset import load_frozen,nested_train,fit_stream_vocab,pack,PackedDataset

MODELS=['B0_name','B0_doc','B1_syntax','B2_semantic']

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def save_pt(path,data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.part'); torch.save(data,tmp); tmp.replace(path)


def model_code_hashes():
    return {str(p):sha_file(p) for p in map(Path,['src/model/train.py','src/model/prepare.py','src/model/evaluate.py','src/data/audit_parameter_alignment.py','src/data/mask_annotations.py','src/scale/collect.py','src/scale/qualified.py','src/scale/dataset.py','src/scale/training.py','src/graph/build_program_graph.py'])}


def setup(run,output,budget,seed=42,split_seed=42,epochs=30,patience=7,batch_size=32,hidden=96,steps=4,lr=.002):
    import torch_geometric
    run,output=Path(run),Path(output); output.mkdir(parents=True,exist_ok=True)
    frozen,df=load_frozen(run); classes=frozen['classes']
    if split_seed!=frozen['seed']: raise ValueError('Different split seed')
    train=nested_train(df,budget,seed=split_seed); val=df[df.split=='val'].sort_values('sample_id').reset_index(drop=True)
    config={'corpus_sha256':frozen['corpus_sha256'],'split_sha256':frozen['split_sha256'],'classes':classes,'class_id':{c:i for i,c in enumerate(classes)},'budget':len(train),'seed':seed,'split_seed':split_seed,'epochs':epochs,'patience':patience,'batch_size':batch_size,'hidden':hidden,'steps':steps,'lr':lr,'models':MODELS,'torch':str(torch.__version__),'pyg':str(torch_geometric.__version__),'code_sha256':model_code_hashes(),'train_ids_sha256':digest(('\n'.join(train.sample_id)).encode()),'val_ids_sha256':digest(('\n'.join(val.sample_id)).encode())}
    cfg=output/'run_config.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config: raise ValueError('Experiment configuration changed: use a new output directory')
    else: atomic_json(cfg,config)
    vfile=output/'vocab.json'
    if vfile.exists(): vocab=json.loads(vfile.read_text())
    else: vocab=fit_stream_vocab(run,train); atomic_json(vfile,vocab)
    train.to_csv(output/'train_manifest.csv',index=False)
    # Test is not encoded or evaluated in this notebook.
    pack(run,train,vocab,classes,output/'packed_train'); pack(run,val,vocab,classes,output/'packed_val')
    return config,vocab,train,val


def fit_one(variant,vocab,config,train,val,output,device):
    from torch_geometric.loader import DataLoader
    output=Path(output); seed=config['seed']; seed_everything(seed)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(train,batch_size=config['batch_size'],shuffle=True,generator=generator)
    val_loader=DataLoader(val,batch_size=config['batch_size'],shuffle=False)
    model=TypeClassifier(variant,vocab,len(config['classes']),config['hidden'],config['steps']).to(device)
    counts=Counter(int(y) for y in train.index[:,-1]); weight=torch.tensor([counts[i]**(-.5) for i in range(len(config['classes']))],dtype=torch.float32,device=device); weight/=weight.mean()
    criterion=nn.CrossEntropyLoss(weight=weight)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=1e-4)
    progress=output/f'{variant}.resume.pt'; final=output/f'{variant}.pt'; histfile=output/f'{variant}.history.json'
    history=[]; best_epoch=0; best_score=-1.; best_state=None; start_epoch=1
    if progress.exists():
        # Only load trusted locally generated checkpoints. weights_only avoids
        # executing pickle globals from arbitrary files.
        state=torch.load(progress,map_location='cpu',weights_only=True)
        if state['config']!=config or state['vocab_sha256']!=sha_file(output/'vocab.json') or state['device']!=str(device): raise ValueError('Resume configuration or device changed')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); generator.set_state(state['generator']); torch.set_rng_state(state['rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        history=state['history']; best_epoch=state['best_epoch']; best_score=state['best_score']; best_state=state['best_state']; start_epoch=state['epoch']+1
        print(f'{variant}: resume at epoch {start_epoch}',flush=True)
    elif final.exists() or histfile.exists(): raise ValueError('Missing resume checkpoint; cannot safely continue')
    begin=time.monotonic()
    for epoch in range(start_epoch,config['epochs']+1):
        if epoch-1-best_epoch>=config['patience'] and best_epoch: break
        model.train(); loss_sum=0.
        for batch in loader:
            batch=batch.to(device); optimizer.zero_grad(set_to_none=True)
            logits=model(batch); loss=criterion(logits,batch.y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step(); loss_sum+=loss.item()*batch.y.numel()
        val_logits,val_y=predict(model,val_loader,device); met=scores(val_logits,val_y,len(config['classes'])); val_loss=nn.functional.cross_entropy(val_logits,val_y,weight=weight.cpu()).item()
        row={'model':variant,'epoch':epoch,'train_loss':loss_sum/len(train),'val_loss':val_loss,**{f'val_{k}':v for k,v in met.items()}}; history.append(row)
        if met['macro_f1']>best_score:
            best_epoch=epoch; best_score=met['macro_f1']; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        save_pt(progress,{'config':config,'vocab_sha256':sha_file(output/'vocab.json'),'device':str(device),'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'generator':generator.get_state(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'history':history,'best_epoch':best_epoch,'best_score':best_score,'best_state':best_state})
        atomic_json(histfile,history)
        print(f'{variant} epoch={epoch} train_loss={row["train_loss"]:.4f} val_macro_f1={met["macro_f1"]:.4f} best={best_score:.4f} elapsed_s={time.monotonic()-begin:.1f}',flush=True)
    if best_state is None: raise ValueError('No trained checkpoint')
    save_pt(final,best_state); atomic_json(histfile,history)
    best=next(r for r in history if r['epoch']==best_epoch)
    return history,{'model':variant,'best_epoch':best_epoch,**{k:best[f'val_{k}'] for k in ['top1','top3','top5','macro_f1']}}


def train_experiment(run,output,budget=None,seed=42,**kwargs):
    output=Path(output); config,vocab,train_df,val_df=setup(run,output,budget,seed,**kwargs)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu': print('WARNING: CPU training; large GGNN runs may be costly.')
    train=PackedDataset(output/'packed_train'); val=PackedDataset(output/'packed_val')
    counts=Counter(train_df.label); y=torch.tensor([config['class_id'][c] for c in val_df.label]); logits=torch.tensor([counts[c] for c in config['classes']],dtype=torch.float32).repeat(len(y),1)
    history=[]; result=[{'model':'Majority','best_epoch':None,**scores(logits,y,len(config['classes']))}]
    for variant in config['models']:
        hist,row=fit_one(variant,vocab,config,train,val,output,device); history.extend(hist); result.append(row)
        pd.DataFrame(history).to_csv(output/'training_history.csv',index=False); pd.DataFrame(result).to_csv(output/'validation_metrics.csv',index=False)
        if device.type=='cuda': torch.cuda.empty_cache()
    summary={'train_samples':len(train),'val_samples':len(val),'device':str(device),'test_evaluated':False,'checkpoints':{m:sha_file(output/f'{m}.pt') for m in config['models']},'vocab_sha256':sha_file(output/'vocab.json')}
    atomic_json(output/'training_summary.json',summary); return pd.DataFrame(result)
