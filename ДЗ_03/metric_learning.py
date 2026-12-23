"""P×K-батчи и triplet loss, реализованные без библиотек metric learning."""

import random
from collections import Counter, defaultdict

import torch
from torch.utils.data import Sampler


class PKBatchSampler(Sampler):
    """В каждом батче P пород и K различных индексов каждой породы."""

    def __init__(self, labels, p=8, k=4, steps_per_epoch=60, seed=42):
        if p < 2 or k < 2 or steps_per_epoch < 1:
            raise ValueError("Нужны P >= 2, K >= 2 и положительное число шагов.")
        self.by_class = defaultdict(list)
        for index, label in enumerate(labels):
            self.by_class[int(label)].append(index)
        self.classes = sorted(self.by_class)
        if len(self.classes) < p or any(len(indices) < k for indices in self.by_class.values()):
            raise ValueError("Для P×K не хватает пород или разных изображений в породе.")
        self.p, self.k = p, k
        self.steps_per_epoch, self.seed = steps_per_epoch, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.steps_per_epoch):
            classes = rng.sample(self.classes, self.p)
            batch = []
            for label in classes:
                batch.extend(rng.sample(self.by_class[label], self.k))
            yield batch


def pairwise_squared_distances(embeddings):
    """Матрица ||zi-zj||² с сохранением градиента."""
    if embeddings.ndim != 2 or not embeddings.is_floating_point():
        raise ValueError("Ожидается вещественный тензор [batch, dim].")
    squared_norm = embeddings.square().sum(dim=1, keepdim=True)
    distance = (squared_norm + squared_norm.T - 2 * embeddings @ embeddings.T).clamp_min(0)
    diagonal = torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)
    return distance.masked_fill(diagonal, 0.0)


def mine_triplets(distance, labels, mode="random", generator=None):
    """Возвращает индексы anchor, positive, negative для валидных anchor.

    Для random используется отдельный CPU torch.Generator. Это позволяет
    повторить выбор независимо от устройства, на котором находится модель.
    """
    labels = torch.as_tensor(labels, device=distance.device)
    if labels.ndim != 1 or distance.shape != (len(labels), len(labels)):
        raise ValueError("Матрица расстояний и вектор классов должны иметь общий размер батча.")
    if mode not in {"random", "batch_hard"}:
        raise ValueError("mode должен быть random или batch_hard.")
    same_class = labels[:, None] == labels[None, :]
    identity = torch.eye(len(labels), dtype=torch.bool, device=distance.device)
    positives = same_class & ~identity
    negatives = ~same_class
    valid = positives.any(dim=1) & negatives.any(dim=1)
    anchors = valid.nonzero(as_tuple=True)[0]
    pos_mask, neg_mask = positives[valid], negatives[valid]

    if mode == "batch_hard":
        positive = distance[valid].masked_fill(~pos_mask, -torch.inf).argmax(dim=1)
        negative = distance[valid].masked_fill(~neg_mask, torch.inf).argmin(dim=1)
    else:
        # Максимум независимых равномерных чисел выбирает каждый допустимый индекс равновероятно.
        pos_random = torch.rand(pos_mask.shape, generator=generator, device="cpu").to(distance.device)
        neg_random = torch.rand(neg_mask.shape, generator=generator, device="cpu").to(distance.device)
        positive = pos_random.masked_fill(~pos_mask, -1.0).argmax(dim=1)
        negative = neg_random.masked_fill(~neg_mask, -1.0).argmax(dim=1)
    return anchors, positive, negative


def triplet_loss_from_distances(distance, labels, mode="random", margin=0.2, generator=None):
    """Среднее по всем валидным anchor, в том числе с нулевым loss."""
    if margin < 0:
        raise ValueError("margin должен быть неотрицательным.")
    anchors, positive, negative = mine_triplets(distance, labels, mode, generator)
    if len(anchors) == 0:
        return distance.sum() * 0.0, distance.new_tensor(0.0)
    losses = (distance[anchors, positive] - distance[anchors, negative] + margin).clamp_min(0)
    return losses.mean(), (losses.detach() > 0).float().mean()


def triplet_loss(embeddings, labels, mode="random", margin=0.2, generator=None):
    return triplet_loss_from_distances(
        pairwise_squared_distances(embeddings), labels, mode, margin, generator,
    )


def run_metric_learning_checks():
    """Проверки, требуемые заданием, на небольших известных примерах."""
    labels = [cls for cls in range(10) for _ in range(6)]
    sampler = PKBatchSampler(labels, p=8, k=4, steps_per_epoch=3, seed=42)
    first = list(sampler)
    assert first == list(sampler)
    for batch in first:
        assert len(batch) == len(set(batch)) == 32
        assert sorted(Counter(labels[index] for index in batch).values()) == [4] * 8
    sampler.set_epoch(1)
    assert list(sampler) != first

    z = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    distance = pairwise_squared_distances(z)
    expected = torch.tensor([[0., 2., 4., 2.], [2., 0., 2., 4.],
                             [4., 2., 0., 2.], [2., 4., 2., 0.]])
    assert torch.allclose(distance, expected)
    assert torch.allclose(distance, distance.T) and torch.count_nonzero(distance.diag()) == 0
    assert distance.min() >= 0

    # Единственный positive для каждого anchor. Hard losses: 0.2, 0, 0.6, 0.2.
    manual = torch.tensor([[0., .4, .4, .8], [.4, 0., .9, 1.0],
                           [.4, .9, 0., .8], [.8, 1.0, .8, 0.]])
    classes = torch.tensor([0, 0, 1, 1])
    loss, active = triplet_loss_from_distances(manual, classes, "batch_hard", margin=.2)
    assert abs(loss.item() - .25) < 1e-6 and abs(active.item() - .75) < 1e-6
    generator1 = torch.Generator().manual_seed(7)
    generator2 = torch.Generator().manual_seed(7)
    choices1 = mine_triplets(manual, classes, "random", generator1)
    choices2 = mine_triplets(manual, classes, "random", generator2)
    assert all(torch.equal(a, b) for a, b in zip(choices1, choices2))
    anchor, positive, negative = choices1
    assert torch.all(anchor != positive)
    assert torch.all(classes[anchor] == classes[positive])
    assert torch.all(classes[anchor] != classes[negative])
    chosen = [max(float(manual[a, p] - manual[a, n]) + .2, 0)
              for a, p, n in zip(anchor, positive, negative)]
    random_loss, _ = triplet_loss_from_distances(
        manual, classes, "random", .2, torch.Generator().manual_seed(7),
    )
    assert abs(random_loss.item() - sum(chosen) / 4) < 1e-6

    # При нескольких positives выбирается именно дальний, а negative — ближайший.
    three_each = torch.tensor([
        [0., .2, .6, .4, 1., 1.4], [.2, 0., .3, .5, .9, 1.2],
        [.6, .3, 0., .8, .7, .6], [.4, .5, .8, 0., .1, .3],
        [1., .9, .7, .1, 0., .5], [1.4, 1.2, .6, .3, .5, 0.],
    ])
    a, p, n = mine_triplets(three_each, torch.tensor([0, 0, 0, 1, 1, 1]), "batch_hard")
    assert p.tolist() == [2, 2, 0, 5, 5, 4]
    assert n.tolist() == [3, 3, 5, 0, 2, 2]

    # Отсутствие валидных триплетов даёт дифференцируемый ноль.
    empty = z.clone().requires_grad_()
    empty_loss, _ = triplet_loss(empty, torch.arange(4), mode="batch_hard")
    empty_loss.backward()
    assert empty.grad is not None and torch.isfinite(empty.grad).all()
    return {"PK_batch_size": 32, "PK_reproducible": True, "distance_checks": True,
            "manual_batch_hard_loss": loss.item(), "manual_active_fraction": active.item(),
            "random_reproducible": True, "manual_random_loss": random_loss.item()}


if __name__ == "__main__":
    import json
    print(json.dumps(run_metric_learning_checks(), ensure_ascii=False, indent=2))
