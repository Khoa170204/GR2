"""Trọng số cho câu synthetic: RLN (E3, E4) và RLN + G (E6, E7, E8)."""
import numpy as np
import pandas as pd
import torch
from transformers import TrainerCallback

from scoring import (assigned_label_probabilities, head_features, head_gradients,
                     release_gpu, student_probabilities)


METHODS = {
    'E1': 'seed only (M0)',
    'E2': 'uniform, continued from M0',
    'E3': 'static RLN',
    'E4': 'dynamic RLN',
    'E5': 'uniform, from pretrained DistilBERT (LREC-style)',
    'E6': 'static RLN + static G',
    'E7': 'dynamic RLN + static G',
    'E8': 'dynamic RLN + dynamic G',
}
USE_RLN = {'E3', 'E4', 'E6', 'E7', 'E8'}
USE_GRADIENT = {'E6', 'E7', 'E8'}
DYNAMIC_L = {'E4', 'E7', 'E8'}      # L tính lại ở mỗi epoch; riêng E8 tính lại cả G


def gradient_scores(model, tokenizer, synthetic, reference, batch_size, config):
    def unit_gradients(frame):
        h, logits = head_features(model, tokenizer, frame, batch_size, config['max_length'])
        labels = torch.tensor(frame.label.tolist(), dtype=torch.long)
        gradients = head_gradients(h, logits, labels, config['label_smoothing'])
        return torch.nn.functional.normalize(gradients, dim=1)

    # Mean of pairwise cosines. Renormalizing the reference mean changes the score.
    reference_mean = unit_gradients(reference).mean(dim=0)
    scores = (unit_gradients(synthetic) @ reference_mean).numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite gradient scores.')
    return np.clip(scores, -1, 1)


def initial_scores(experiments, model, tokenizer, frames, synthetic, batch_size, config):
    scores = {}
    if USE_RLN.intersection(experiments):
        from sentence_transformers import SentenceTransformer
        scores['R'] = assigned_label_probabilities('ProsusAI/finbert', synthetic,
                        config['dataset'], batch_size, config['max_length'])
        encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        seed = encoder.encode(frames['seed'].sentence.tolist(), normalize_embeddings=True,
                              batch_size=batch_size)
        syn = encoder.encode(synthetic.sentence.tolist(), normalize_embeddings=True,
                             batch_size=batch_size)
        scores['N'] = 1 - np.clip(syn @ seed.T, -1, 1).max(axis=1)
        del encoder
        release_gpu()
        scores['L'] = 1 - student_probabilities(model, tokenizer, synthetic, config['dataset'],
                                                 batch_size, config['max_length'])
    if USE_GRADIENT.intersection(experiments):
        scores['G'] = gradient_scores(model, tokenizer, synthetic, frames['meta'], batch_size, config)
    return scores


def minmax(x):
    low, high = x.min(), x.max()
    return np.ones_like(x) if high == low else (x - low) / (high - low)


def zscore(x):
    return (x - x.mean()) / x.std()


BLENDS = {   # r = Q / mean(Q), g = G, s = gradient strength
    'zscore': lambda r, g, s: (1 - s) * zscore(r) + s * zscore(g),
    'relative': lambda r, g, s: r * (1 + s * g),
    'rlng': lambda r, g, s: r * (1 - s + s * minmax(g)),   # s = 1: r * min-max(G)
    'add': lambda r, g, s: r + s * g,
    'convex': lambda r, g, s: (1 - s) * r + s * g,
    'th1': lambda r, g, s: 1 - s * r + s * g,
    'th2': lambda r, g, s: 1 - (s * r + s * g),
}

def scale(combined, mode):
    """minmax: đưa về [0, 1]. raw: giữ nguyên rồi chia trung bình (trung bình 1); điểm âm đặt bằng 0."""
    if mode == 'minmax':
        return minmax(combined)
    combined = np.maximum(combined, 0)
    return combined / combined.mean()


def weight_table(experiment, scores, strength, blend='zscore', mode='minmax'):
    """Q = R*L*N, r = Q / mean(Q).
    E3, E4: weight = scale(r).  E6, E7, E8: weight = scale(BLENDS[blend](r, G, s))."""
    table = pd.DataFrame({key: scores[key] for key in 'RLN'})
    table.index.name = 'synthetic_index'
    table['Q'] = table.R * table.L * table.N
    combined = table.Q.to_numpy() / table.Q.mean()
    if experiment in USE_GRADIENT:
        table['G'] = scores['G']
        combined = BLENDS[blend](combined, table.G.to_numpy(), strength)
    weight = scale(combined, mode)
    if not np.isfinite(weight).all():
        raise ValueError('Non-finite weights.')
    table['weight'] = weight
    return table

class MutableWeights(torch.utils.data.Dataset):
    """Read current weights at fetch time, not a stale Arrow/Pandas copy."""
    def __init__(self, base, seed_count, synthetic_count):
        self.base = base
        self.seed_count = seed_count
        self.weights = np.ones(len(base), dtype=np.float64)
        if len(base) != seed_count + synthetic_count:
            raise ValueError('Expected seed rows first, then synthetic rows.')

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        row = dict(self.base[int(index)])
        row['weight'] = float(self.weights[int(index)])
        return row

    def __getitems__(self, indices):
        return [self[index] for index in indices]

    def update(self, synthetic_weights):
        values = np.asarray(synthetic_weights, dtype=np.float64)
        if values.shape != self.weights[self.seed_count:].shape or not np.isfinite(values).all():
            raise ValueError('Invalid synthetic weight vector.')
        self.weights[:self.seed_count] = 1.0
        self.weights[self.seed_count:] = values


class BoundedWeights(TrainerCallback):
    def __init__(self, experiment, data, scores, tokenizer, synthetic, meta, config,
                 batch_size, stage):
        self.experiment, self.data = experiment, data
        # Reassignments of dynamic L/G stay local to this branch.
        self.scores = dict(scores)
        self.tokenizer, self.synthetic, self.meta = tokenizer, synthetic, meta
        self.config, self.batch_size = config, batch_size
        self.folder = stage / 'weights'
        self.folder.mkdir()
        self.last_epoch = 0

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        epoch = int(round(state.epoch or 0)) + 1
        if epoch == self.last_epoch or (epoch > 1 and self.experiment not in DYNAMIC_L):
            return control
        if epoch > 1:   # từ epoch 2, tính lại bằng model hiện tại
            p = student_probabilities(model, self.tokenizer, self.synthetic,
                self.config['dataset'], self.batch_size, self.config['max_length'])
            self.scores['L'] = 1 - p
            if self.experiment == 'E8':
                self.scores['G'] = gradient_scores(model, self.tokenizer, self.synthetic,
                    self.meta, self.batch_size, self.config)
        table = weight_table(self.experiment, self.scores, self.config['gradient_strength'], self.config['blend'], self.config['weight_mode'])
        self.data.update(table.weight.to_numpy())
        table.to_csv(self.folder / f'epoch_{epoch:03}.csv')
        self.last_epoch = epoch
        return control