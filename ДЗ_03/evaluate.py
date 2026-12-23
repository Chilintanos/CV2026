"""Закрытый тест A и модели, заранее выбранной по val mAP."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train import PetEncoder, DEVICE, OUTPUT, read_manifest, prepare_eval_cache, embed_cached, split_embedding
from retrieval import evaluate_faiss, retrieval_per_query


def load_trained(name):
    file = OUTPUT / ('A_baseline.pth' if name == 'A' else f'{name}_best.pth')
    checkpoint = torch.load(file, map_location='cpu', weights_only=True)
    model = PetEncoder(name, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model


def run_test():
    selection = json.loads((OUTPUT / 'selection.json').read_text())
    selected = selection['selected']
    assert selected in ('B', 'C', 'D')
    assert selected == max(selection['val_table'][1:], key=lambda row: row['mAP'])['name']
    rows = [r for r in read_manifest() if r['split'] == 'test']
    baseline = load_trained('A')
    h, p = prepare_eval_cache(baseline, rows, 'test')
    reports = {}
    per_query = {}
    for name in ('A', selected):
        model = baseline if name == 'A' else load_trained(name)
        z = embed_cached(model, h, p)
        q, g, qr, gr = split_embedding(z, rows)
        reports[name] = evaluate_faiss(q, g, [r['class_id'] for r in qr], [r['class_id'] for r in gr],
                                       [r['image_id'] for r in qr], [r['image_id'] for r in gr],
                                       [r['path'] for r in gr], OUTPUT / 'indices', name)
        arrays = np.load(OUTPUT / 'indices' / name / 'rankings.npz', allow_pickle=False)
        per_query[name] = retrieval_per_query(arrays['ip_indices'], [r['class_id'] for r in qr], [r['class_id'] for r in gr])
        print(name, reports[name]['metrics'], flush=True)
        print('Сверки поиска', json.dumps(reports[name]['checks'], ensure_ascii=False), flush=True)
    b, t = per_query['A'], per_query[selected]
    query_rows = []
    for i, row in enumerate(qr):
        query_rows.append({'image_id': row['image_id'], 'path': row['path'], 'class_id': row['class_id'],
                           'baseline_AP': float(b['AP'][i]), 'selected_AP': float(t['AP'][i]),
                           'baseline_hit1': bool(b['hit@1'][i]), 'selected_hit1': bool(t['hit@1'][i]),
                           'AP_difference': float(t['AP'][i] - b['AP'][i])})
    (OUTPUT / 'per_query.json').write_text(json.dumps(query_rows, indent=2), encoding='utf-8')
    result = {'selected': selected, 'reports': reports,
              'delta_pp': {key: 100 * (reports[selected]['metrics'][key] - reports['A']['metrics'][key]) for key in reports['A']['metrics']},
              'top1_regressions': int((b['hit@1'] & ~t['hit@1']).sum()),
              'top1_improvements': int((~b['hit@1'] & t['hit@1']).sum())}
    (OUTPUT / 'test_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Изменения относительно A, п.п.', result['delta_pp'], flush=True)
    return result


if __name__ == '__main__':
    run_test()
