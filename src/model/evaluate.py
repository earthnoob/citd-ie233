"""Reusable, held-out evaluation helpers for IE233 Notebook 03."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .prepare import fit_vocab, words
from .train import TypeClassifier, encode_sample, predict, scores


def restore_partition(root, records, config, vocab, split_df):
    """Recover EXACT saved split; do not generate a new split or fit on test."""
    root = Path(root)
    for rel, expected in config['manifest_sha256'].items():
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Manifest changed since training: {rel}')
    classes = config['classes']
    class_id = config['class_id']
    if class_id != {c: i for i, c in enumerate(classes)}:
        raise ValueError('Invalid saved class mapping')
    if split_df['sample_id'].duplicated().any():
        raise ValueError('Duplicate sample ID in saved split')
    eligible = {r['sample_id']: r for r in records if r['label'] in classes}
    if set(split_df['sample_id']) != set(eligible):
        raise ValueError('Saved split and eligible samples differ')
    if set(split_df['split']) != {'train', 'val', 'test'}:
        raise ValueError('Missing or unexpected split name')
    partition = {k: [] for k in ('train', 'val', 'test')}
    for row in split_df.itertuples(index=False):
        r = eligible[row.sample_id]
        if (row.repo_id != r['repo_id'] or row.label != r['label']
                or int(row.class_id) != class_id[r['label']]
                or bool(row.doc_retained) != bool(r['doc'])):
            raise ValueError(f'Saved split metadata mismatch: {row.sample_id}')
        partition[row.split].append(r)
    for a, b in [('train','val'), ('train','test'), ('val','test')]:
        for key in ('repo_id','source_sha256'):
            if {r[key] for r in partition[a]} & {r[key] for r in partition[b]}:
                raise ValueError(f'Cross-split overlap: {key}, {a}, {b}')
    for name, rs in partition.items():
        if set(r['label'] for r in rs) != set(classes):
            raise ValueError(f'Class coverage changed: {name}')
    if fit_vocab(partition['train']) != vocab:
        raise ValueError('Saved train vocabulary no longer reproducible')
    return partition


def restore_model(variant, vocab, config, checkpoint_dir, device):
    model = TypeClassifier(variant, vocab, len(config['classes']),
                           config['hidden'], config['steps']).to(device)
    state = torch.load(Path(checkpoint_dir) / f'{variant}.pt',
                       map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def evaluate_partition(records, train_records, vocab, config, checkpoint_dir, device):
    from torch_geometric.loader import DataLoader
    classes = config['classes']
    class_id = config['class_id']
    data = [encode_sample(r, vocab, class_id) for r in records]
    loader = DataLoader(data, batch_size=config['batch_size'], shuffle=False)
    y = torch.tensor([class_id[r['label']] for r in records], dtype=torch.long)
    counts = Counter(r['label'] for r in train_records)
    # Same frequency-ranking convention as Notebook 02.
    logits = {'Majority': torch.tensor([counts[c] for c in classes], dtype=torch.float32).repeat(len(y), 1)}
    for variant in config['models']:
        model = restore_model(variant, vocab, config, checkpoint_dir, device)
        out, got_y = predict(model, loader, device)
        if not torch.equal(got_y, y) or out.shape != (len(y), len(classes)) or not torch.isfinite(out).all():
            raise ValueError(f'Unexpected predictions: {variant}')
        logits[variant] = out
        del model
    return logits, y


def summarize_predictions(logits, y, classes):
    """Return macro metrics, class-wise metrics and confusion matrices."""
    overall, per_class, matrices = [], [], {}
    y_np = y.numpy()
    for name, out in logits.items():
        pred = out.argmax(1).numpy()
        precision, recall, f1, support = precision_recall_fscore_support(
            y_np, pred, labels=list(range(len(classes))), zero_division=0)
        overall.append({'model': name, **scores(out, y, len(classes)),
                        'correct': int((pred == y_np).sum()), 'n': len(y)})
        matrices[name] = confusion_matrix(y_np, pred, labels=list(range(len(classes))))
        per_class.extend({'model':name,'label':c,'precision':float(precision[i]),
                          'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i])}
                         for i,c in enumerate(classes))
    return pd.DataFrame(overall), pd.DataFrame(per_class), matrices


def prediction_rows(logits, records, classes, vocab):
    rows = []
    for model, out in logits.items():
        ranking = out.argsort(dim=1, descending=True)
        prob = out.softmax(dim=1) if model != 'Majority' else out / out.sum(1,keepdim=True)
        for i,r in enumerate(records):
            g = r['graph']
            t = g['target_node_id']
            target_words = words(r['target'])
            rows.append({'sample_id':r['sample_id'], 'repo_id':r['repo_id'],
                         'function':r['function'],'target':r['target'],
                         'label':r['label'], 'model':model,
                         'prediction':classes[int(ranking[i,0])],
                         'top5':'|'.join(classes[int(j)] for j in ranking[i,:5]),
                         'score':float(prob[i,ranking[i,0]]),
                         'correct':classes[int(ranking[i,0])] == r['label'],
                         'doc_retained':bool(r['doc']),
                         'target_name_all_oov':bool(target_words) and all(w not in vocab['name'] for w in target_words),
                         'target_read_occurrences':sum(e['type']=='USED_AT' and e['source']==t for e in g['edges']),
                         'nodes':len(g['nodes']), 'edges':len(g['edges'])})
    return pd.DataFrame(rows)


def paired_outcomes(predictions, left, right):
    a = predictions[predictions.model == left].set_index('sample_id')['correct']
    b = predictions[predictions.model == right].set_index('sample_id')['correct']
    if set(a.index) != set(b.index) or not a.index.is_unique or not b.index.is_unique:
        raise ValueError('Pairwise evaluation requires identical sample IDs')
    b = b.reindex(a.index)
    return {'left':left,'right':right,'both_correct':int((a & b).sum()),
            'left_only':int((a & ~b).sum()),'right_only':int((~a & b).sum()),
            'both_wrong':int((~a & ~b).sum())}


@torch.no_grad()
def demo_predict(source, function, target, vocab, config, checkpoint_dir, device):
    """Predict on unannotated Python code without executing it or requiring a label."""
    from src.graph.build_program_graph import build_program_graph
    from .prepare import safe_docstring
    graph = build_program_graph(source, function, target)
    record = {'graph':graph, 'doc':safe_docstring(source, function, target),
              'label':config['classes'][0]}  # dummy y; never read in model.forward
    data = encode_sample(record, vocab, config['class_id']).to(device)
    model = restore_model('B2_semantic', vocab, config, checkpoint_dir, device)
    prob = model(data).softmax(1).cpu()[0]
    return graph, pd.DataFrame({'label':config['classes'], 'softmax_score':prob.numpy()}).sort_values('softmax_score',ascending=False)
