import json
from pathlib import Path
import numpy as np
import torch
from metric_learning import run_metric_learning_checks, PKBatchSampler
from retrieval import run_retrieval_checks
from train import read_manifest, new_model, PetDataset, WEIGHTS, normalize_l2


def run_checks():
    results = {'triplet_and_sampler': run_metric_learning_checks(), 'retrieval': run_retrieval_checks()}
    rows = read_manifest()
    train_rows = [r for r in rows if r['split'] == 'train']
    sampler = PKBatchSampler([r['class_id'] for r in train_rows], p=8, k=4, steps_per_epoch=1, seed=42)
    batch = next(iter(sampler))
    classes, counts = np.unique([train_rows[i]['class_id'] for i in batch], return_counts=True)
    assert len(set(train_rows[i]['image_id'] for i in batch)) == 32
    assert len(classes) == 8 and np.all(counts == 4)
    results['actual_batch'] = {'classes': classes.tolist(), 'counts': counts.tolist(), 'unique_ids':32}
    model = new_model('D')
    dataset = PetDataset([r for r in rows if r['split'] == 'val'][:2], WEIGHTS.transforms())
    x = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(next(model.parameters()).device)
    with torch.no_grad():
        direct = model(x)
        pooled = model.pool(model.prefix(x))
        stage = normalize_l2(model.head(pooled))
    results['model'] = {'direct_vs_staged_max_error': float((direct-stage).abs().max()),
                        'l2_norm_max_error': float((direct.norm(dim=1)-1).abs().max()),
                        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    assert torch.allclose(direct,stage,atol=1e-6)
    assert results['model']['l2_norm_max_error']<1e-5
    Path('results/quality_checks.json').write_text(json.dumps(results, indent=2),encoding='utf-8')
    return results


if __name__ == '__main__':
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2))
