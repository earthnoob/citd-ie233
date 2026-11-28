"""Reusable GGNN and textual baselines. PyG is required only for graph batches/models."""
from collections import Counter
import copy
import random

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score

from .prepare import NAME_WIDTH, DOC_WIDTH, words, pad_tokens, edge_pairs


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_sample(record, vocab, class_id):
    from torch_geometric.data import Data
    g = record['graph']
    ns = g['nodes']
    n = len(ns)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[g['target_node_id']] = True
    docs = torch.zeros((n, DOC_WIDTH), dtype=torch.long)
    docs[g['target_node_id']] = torch.tensor(pad_tokens(words(record['doc']), vocab['doc'], DOC_WIDTH))
    def edge_index(semantic):
        pairs = edge_pairs(g, semantic)
        return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).t().contiguous()
    return Data(
        num_nodes=n,
        name_ids=torch.tensor([pad_tokens(words(x['name'] or x['token']), vocab['name'], NAME_WIDTH) for x in ns]),
        doc_ids=docs,
        kind_ids=torch.tensor([vocab['kind'].get(x['kind'],1) for x in ns]),
        syntax_ids=torch.tensor([vocab['syntax'].get(x['syntax_type'],1) for x in ns]),
        target_mask=mask,
        edge_index=edge_index(False),
        semantic_edge_index=edge_index(True),
        y=torch.tensor([class_id[record['label']]],dtype=torch.long),
    )


def mean_embedding(embedding, ids):
    mask = ids.ne(0).unsqueeze(-1)
    return (embedding(ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


class TypeClassifier(nn.Module):
    def __init__(self, variant, vocab, num_classes, hidden=96, steps=4, dropout=.2):
        super().__init__()
        self.variant = variant
        if variant not in ('B0_name','B0_doc','B1_syntax','B2_semantic'):
            raise ValueError(variant)
        self.name = nn.Embedding(len(vocab['name']), 48, padding_idx=0)
        self.doc = nn.Embedding(len(vocab['doc']), 32, padding_idx=0)
        self.kind = nn.Embedding(len(vocab['kind']), 8, padding_idx=0)
        self.syntax = nn.Embedding(len(vocab['syntax']), 16, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        is_graph = variant.startswith(('B1','B2'))
        if is_graph:
            from torch_geometric.nn import GatedGraphConv
            self.project = nn.Linear(48+32+8+16, hidden)
            self.ggnn = GatedGraphConv(out_channels=hidden, num_layers=steps, aggr='mean')
        else:
            self.project = nn.Linear(48 if variant == 'B0_name' else 80, hidden)
        self.head = nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,num_classes))

    def forward(self, data):
        is_graph = self.variant.startswith(('B1','B2'))
        mask = slice(None) if is_graph else data.target_mask
        feats = [mean_embedding(self.name, data.name_ids[mask])]
        if self.variant != 'B0_name':
            feats.append(mean_embedding(self.doc, data.doc_ids[mask]))
        if is_graph:
            feats += [self.kind(data.kind_ids),self.syntax(data.syntax_ids)]
        h = self.dropout(torch.relu(self.project(torch.cat(feats,dim=-1))))
        if is_graph:
            edge = data.edge_index if self.variant == 'B1_syntax' else data.semantic_edge_index
            h = self.ggnn(h,edge)[data.target_mask]
        return self.head(h)


def scores(logits, y, num_classes):
    p = logits.argmax(1)
    ranking = logits.argsort(dim=1, descending=True)
    result = {'top1': float((p == y).float().mean()),
              'macro_f1': float(f1_score(y.numpy(),p.numpy(),labels=list(range(num_classes)),average='macro',zero_division=0))}
    for k in (3,5):
        result[f'top{k}'] = float((ranking[:,:min(k,num_classes)] == y[:,None]).any(1).float().mean())
    return result


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits.append(model(batch).cpu())
        labels.append(batch.y.cpu())
    return torch.cat(logits), torch.cat(labels)


def fit_model(variant, vocab, classes, train_data, val_data, device, *, seed=42, epochs=30, patience=7, batch_size=32, hidden=96, steps=4, lr=.002):
    from torch_geometric.loader import DataLoader
    seed_everything(seed)
    loader = DataLoader(train_data,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_data,batch_size=batch_size,shuffle=False)
    model = TypeClassifier(variant,vocab,len(classes),hidden,steps).to(device)
    counts = Counter(int(d.y.item()) for d in train_data)
    # Mild class balancing: inverse square root of training-only class counts.
    weight = torch.tensor([counts[i]**(-.5) for i in range(len(classes))], dtype=torch.float32,device=device)
    weight /= weight.mean()
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    best_score, best_epoch, best_state = -1., 0, None
    for epoch in range(1,epochs+1):
        model.train()
        loss_sum = 0.
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits,batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += loss.item()*batch.y.numel()
        val_logits, val_y = predict(model,val_loader,device)
        val = scores(val_logits,val_y,len(classes))
        val_loss = nn.functional.cross_entropy(val_logits,val_y,weight=weight.cpu()).item()
        record = {'model':variant,'epoch':epoch,'train_loss':loss_sum/len(train_data),'val_loss':val_loss,**{f'val_{k}':v for k,v in val.items()}}
        history.append(record)
        if val['macro_f1'] > best_score:
            best_score, best_epoch = val['macro_f1'], epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f'{variant} epoch {epoch}: loss={record["train_loss"]:.4f}, val macro-F1={val["macro_f1"]:.4f}')
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch
