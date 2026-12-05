"""Step 0: which signal predicts the value of a synthetic sentence? (run_bounded.py --diagnose)

Value of sentence i ("gain") = drop of the loss on held-out real sentences after ONE small SGD
step of M0 on sentence i. Every signal is compared with that gain. The test split is never used.
  G_old    cosine,      last layer,      all meta sentences   (current pipeline)
  Jh_all   dot product, last layer,      all meta sentences
  Cf_all   cosine,      all parameters,  all meta sentences
  Jf_all   dot product, all parameters,  all meta sentences   (the proposed J)
  Jf_same  dot product, all parameters,  meta sentences of the same class only
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scoring import make_weights

SIGNALS = ['G_old', 'Jh_all', 'Cf_all', 'Jf_all', 'Jf_same', 'r', 'R', 'L', 'N']
SPLIT = ['G_old', 'Jh_all', 'Jf_all', 'Jf_same']  # signals recomputed on two halves of meta


def encode(tokenizer, texts, device, config):
    return tokenizer(list(texts), padding=True, truncation=True, max_length=config['max_length'],
                     return_tensors='pt').to(device)


def sentence_gradient(model, params, tokenizer, text, label, device, config):
    """Flat gradient of the training loss (label-smoothed CE) of one sentence."""
    logits = model(**encode(tokenizer, [text], device, config)).logits.float()
    loss = F.cross_entropy(logits, torch.tensor([label], device=device),
                           label_smoothing=config['label_smoothing'])
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(grads, params)])


def make_batches(tokenizer, frame, device, config, size=32):
    return [(encode(tokenizer, frame.sentence.iloc[s:s + size], device, config),
             torch.tensor(frame.label.iloc[s:s + size].tolist(), device=device))
            for s in range(0, len(frame), size)]


@torch.no_grad()
def loss_on(model, batches, smoothing):
    total = sum(F.cross_entropy(model(**x).logits.float(), y, label_smoothing=smoothing,
                                reduction='sum').item() for x, y in batches)
    return total / sum(len(y) for _, y in batches)


def mean_reference(d, count, labels):
    """d[i, c, h] = dot of sentence i with the gradient SUM of meta class c, half h.
    Returns dot with the mean meta gradient: all / half A / half B / same class / same class A / B."""
    i = np.arange(len(d))
    return dict(all=d.sum((1, 2)) / count.sum(),
                A=d[:, :, 0].sum(1) / count[:, 0].sum(), B=d[:, :, 1].sum(1) / count[:, 1].sum(),
                same=d[i, labels].sum(1) / count[labels].sum(1),
                same_A=d[i, labels, 0] / count[labels, 0], same_B=d[i, labels, 1] / count[labels, 1])


def rank(x):
    return pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()


def class_spearman(x, y, labels, rng=None, perms=0):
    """Spearman inside each class, averaged. With perms: p-value from shuffling x inside classes."""
    ok = np.isfinite(x) & np.isfinite(y)
    pairs = [(rank(x[ok & (labels == c)]), rank(y[ok & (labels == c)])) for c in range(3)]
    mean = lambda ps: np.mean([np.corrcoef(a, b)[0, 1] for a, b in ps])
    observed = mean(pairs)
    if not perms:
        return observed, np.nan
    null = [mean([(rng.permutation(a), b) for a, b in pairs]) for _ in range(perms)]
    return observed, (1 + sum(abs(v) >= abs(observed) for v in null)) / (perms + 1)


def run_diagnosis(args, dataset, folder, model, tokenizer, frames, syn, scores, config):
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng([0, args.train_seed])
    meta, val = frames['meta'], frames['validation']
    if len(val) > args.val_cap:  # held-out real sentences used to measure the gain
        val = val.iloc[np.sort(rng.choice(len(val), args.val_cap, replace=False))]
    params = [p for p in model.parameters() if p.requires_grad]
    assert params[-2] is model.classifier.weight and params[-1] is model.classifier.bias
    head = params[-2].numel() + params[-1].numel()  # last-layer gradient = last `head` entries
    size = sum(p.numel() for p in params)
    n = len(syn)
    y, ym = syn.label.to_numpy().astype(int), meta.label.to_numpy().astype(int)
    half = np.zeros(len(meta), dtype=int)  # two halves of meta, every class in both
    for c in range(3):
        members = rng.permutation(np.flatnonzero(ym == c))
        half[members[len(members) // 2:]] = 1
    count = np.array([[((ym == c) & (half == h)).sum() for h in range(2)] for c in range(3)], float)
    grad = lambda text, label: sentence_gradient(model, params, tokenizer, text, int(label), device, config)

    # 1. Meta gradients: sum per (class, half), plus unit last-layer gradients for G_old.
    sums = torch.zeros(3, 2, size, device=device)
    unit = torch.zeros(len(meta), head, device=device)
    for j in range(len(meta)):
        g = grad(meta.sentence.iloc[j], ym[j])
        sums[ym[j], half[j]] += g
        unit[j] = F.normalize(g[-head:], dim=0)
    flat, flat_head = sums.reshape(6, size), sums[:, :, -head:].reshape(6, head)
    mean_norm = (sums.sum((0, 1)) / count.sum()).norm().item()
    side = torch.from_numpy(half).to(device)
    unit_mean = [unit.mean(0), unit[side == 0].mean(0), unit[side == 1].mean(0)]

    # 2. Real-data loss before any step, and which synthetic sentences get a lookahead probe.
    probes = set()
    for c in range(3):
        pool = np.flatnonzero(y == c)
        probes.update(rng.choice(pool, min(args.lookahead_n // 3, len(pool)), replace=False).tolist())
    meta_batches, val_batches = make_batches(tokenizer, meta, device, config), make_batches(tokenizer, val, device, config)
    smoothing = config['label_smoothing']
    base_meta, base_val = loss_on(model, meta_batches, smoothing), loss_on(model, val_batches, 0.0)
    saved = [p.detach().clone() for p in params]
    names = [f'{a:g}' for a in args.lookahead_lrs]
    gain = {f'{kind}_{a}': np.full(n, np.nan) for kind in ('gain_val', 'gain_meta') for a in names}

    # 3. One pass over the synthetic sentences: signals for all, lookahead gain for the probes.
    dots, head_dots, g_old, norm = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((n, 3)), np.zeros(n)
    for i in range(n):
        g = grad(syn.sentence.iloc[i], y[i])
        dots[i], head_dots[i] = (flat @ g).cpu().numpy(), (flat_head @ g[-head:]).cpu().numpy()
        g_old[i] = [(F.normalize(g[-head:], dim=0) @ u).item() for u in unit_mean]
        norm[i] = g.norm().item()
        if i in probes:
            for a, name in zip(args.lookahead_lrs, names):
                with torch.no_grad():
                    offset = 0
                    for p in params:  # one SGD step on this sentence only
                        p.sub_(a * g[offset:offset + p.numel()].view_as(p))
                        offset += p.numel()
                    gain[f'gain_meta_{name}'][i] = base_meta - loss_on(model, meta_batches, smoothing)
                    gain[f'gain_val_{name}'][i] = base_val - loss_on(model, val_batches, 0.0)
                    for p, original in zip(params, saved):  # undo the step
                        p.copy_(original)
        if (i + 1) % 200 == 0:
            print(f'[diag] {i + 1}/{n} synthetic sentences', flush=True)

    # 4. Assemble signals (all, and the two meta halves) and the RLN signals for comparison.
    full = mean_reference(dots.reshape(n, 3, 2), count, y)
    last = mean_reference(head_dots.reshape(n, 3, 2), count, y)
    _, r = make_weights(scores['R'], scores['L'], scores['N'], 0.5, 2.0, mode='raw')
    table = pd.DataFrame({'label': y, 'G_old': g_old[:, 0], 'G_old_A': g_old[:, 1], 'G_old_B': g_old[:, 2],
                          'Jh_all': last['all'], 'Jh_all_A': last['A'], 'Jh_all_B': last['B'],
                          'Jf_all': full['all'], 'Jf_all_A': full['A'], 'Jf_all_B': full['B'],
                          'Jf_same': full['same'], 'Jf_same_A': full['same_A'], 'Jf_same_B': full['same_B'],
                          'Cf_all': full['all'] / (norm * mean_norm + 1e-12),
                          'r': r, 'R': scores['R'], 'L': scores['L'], 'N': scores['N'], **gain})
    table.to_csv(folder / 'diag_signals.csv', index=False)

    # 5. Score every signal against the gain; check stability across meta halves.
    rows = []
    for signal in SIGNALS:
        for target in gain:
            keep = np.isfinite(table[target].to_numpy())
            perms = 1000 if target.startswith('gain_val') else 0
            rho, p = class_spearman(table[signal].to_numpy()[keep], table[target].to_numpy()[keep],
                                    y[keep], rng, perms)
            rows.append(dict(signal=signal, target=target, spearman=rho, p=p))
    for signal in SPLIT:
        rho, _ = class_spearman(table[signal + '_A'].to_numpy(), table[signal + '_B'].to_numpy(), y)
        rows.append(dict(signal=signal, target='split_half', spearman=rho, p=np.nan))
    drift = float(np.abs(table['G_old'] - scores['G']).max())
    pd.DataFrame(rows).assign(dataset=dataset, train_seed=args.train_seed).to_csv(
        folder / 'diag_summary.csv', index=False)
    print(f'[diag] {dataset} seed {args.train_seed} done; G_old vs pipeline G, max diff {drift:.1e}', flush=True)


def report(root):
    files = sorted(root.glob('*/train_seed_*/diag_summary.csv'))
    if not files:
        return
    s = pd.concat([pd.read_csv(f) for f in files])
    runs = len(files)
    gain = s[s.target.str.startswith('gain_val')]
    print(f'\n=== Spearman (inside each class) with the real gain, mean of {runs} runs ===')
    print(gain.pivot_table(index='signal', columns='target', values='spearman').round(3))
    print('\n=== Share of runs where the shuffle test gives p < 0.05 ===')
    print(gain.assign(sig=gain.p < 0.05).pivot_table(index='signal', columns='target', values='sig').round(2))
    print('\n=== Sanity: Jf_all vs gain on the meta set itself (should be close to 1) ===')
    print(s[(s.signal == 'Jf_all') & s.target.str.startswith('gain_meta')].groupby('target').spearman.mean().round(3))
    print('\n=== Stability: meta half A vs half B (1 = same ranking) ===')
    print(s[s.target == 'split_half'].groupby('signal').spearman.mean().round(3))