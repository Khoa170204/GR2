"""Train the shared seed model; keep only its metrics and fingerprint on disk."""
import hashlib
from types import SimpleNamespace

import torch

from evaluation import fit_in_ram
from run_io import frame_sha256, write_json
from scoring import release_gpu
from training import build_seed_trainer

CACHED = ('dataset', 'train_seed', 'learning_rate', 'num_epochs', 'early_stopping_patience',
          'freeze_layers', 'weight_decay', 'label_smoothing')


def train_m0(config, frames, folder, cache_dir=None):
    """cache_dir: lưu M0 một lần cho mỗi (dataset, train_seed), mọi output-root dùng lại cùng M0."""
    print(f'[M0] Training on {len(frames["seed"])} seed rows: {config["dataset"]}', flush=True)
    trainer, tokenizer = build_seed_trainer(SimpleNamespace(**config), folder, frames)
    key = {**{name: config[name] for name in CACHED},
           'seed': frame_sha256(frames['seed']), 'validation': frame_sha256(frames['validation'])}
    path = cache_dir and cache_dir / f'{config["dataset"]}_seed{config["train_seed"]}.pt'
    if path and path.exists():
        saved = torch.load(path, map_location='cpu')
        if saved['key'] != key:
            raise ValueError(f'{path}: M0 was saved with a different config or data.')
        trainer.model.load_state_dict(saved['weights'])
        selection = saved['selection']
    else:
        selection = fit_in_ram(trainer, config['early_stopping_patience'])
        write_json(folder / 'm0_training_history.json', trainer.state.log_history)
    model = trainer.model.cpu()
    if path and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'key': key, 'weights': model.state_dict(), 'selection': selection}, path)
    del trainer
    release_gpu()

    # Identify this initialization across runs without serializing the parameters.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(memoryview(tensor.detach().contiguous().numpy()).cast('B'))
    return model, tokenizer, selection, digest.hexdigest()