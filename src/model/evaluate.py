"""Reusable, held-out evaluation helpers for IE233 Notebook 03."""
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .train import TypeClassifier, encode_sample, scores


def restore_model(variant, vocab, config, checkpoint_dir, device):
    model = TypeClassifier(variant, vocab, len(config['classes']),
                           config['hidden'], config['steps']).to(device)
    state = torch.load(Path(checkpoint_dir) / f'{variant}.pt',
                       map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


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
