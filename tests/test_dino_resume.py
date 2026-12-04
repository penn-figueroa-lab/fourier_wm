"""DINO's implicit scheduler must not initialize the loader before recovery."""
import hashlib

import pytest
import torch

from fourier.baselines import train_dinowm
from fourier.checkpoints import Recovery
from fourier.configuration import compose, training_config
from tests.test_training import fixture_manifest


def recipe(manifest, root, name, workers, resume=None):
    cfg = compose(overrides=[
        'training_profile=project', 'model_family=dinowm',
        f'dataset.manifest={manifest}', f'machine.runs_root={root}', f'run_name={name}',
    ])
    cfg.resume_from = str(resume) if resume else None
    cfg.training_overrides = [
        'image_size=28', f'num_workers={workers}', 'batch_size=4',
        'trainer.accelerator=cpu', 'trainer.devices=1', 'trainer.strategy=auto',
        'trainer.precision=32-true', 'trainer.max_epochs=2', '+trainer.max_steps=4',
        '+trainer.limit_val_batches=1', '+trainer.enable_progress_bar=false',
        '+trainer.enable_model_summary=false', 'predictor.depth=1', 'predictor.heads=2',
        'predictor.dim_head=16', 'predictor.mlp_dim=32',
        '++execution.dino_frame_block_attention=true',
    ]
    return training_config(cfg)


@pytest.mark.parametrize('workers', [0, 2])
def test_dino_resume_continues_batches_and_optimizer_exactly(tmp_path, monkeypatch, workers):
    manifest = fixture_manifest(tmp_path)
    traces = {'continuous': [], 'continued': []}

    def observe(self, trainer, module, batch, batch_idx):
        value = batch['action'].detach().cpu().contiguous().numpy().tobytes()
        traces[self.directory.name].append(hashlib.sha256(value).hexdigest())

    monkeypatch.setattr(Recovery, 'on_train_batch_start', observe, raising=False)
    train_dinowm(recipe(manifest, tmp_path, 'continuous', workers))
    original = Recovery.on_train_batch_end

    def interrupt(self, trainer, *args):
        if trainer.global_step == 2:
            self.interrupted = True
        return original(self, trainer, *args)

    monkeypatch.setattr(Recovery, 'on_train_batch_end', interrupt)
    with pytest.raises(SystemExit) as error:
        train_dinowm(recipe(manifest, tmp_path, 'continued', workers))
    assert error.value.code == 75
    monkeypatch.setattr(Recovery, 'on_train_batch_end', original)
    path = tmp_path / 'continued/resume/last.ckpt'
    train_dinowm(recipe(manifest, tmp_path, 'continued', workers, path))

    assert traces['continuous'] == traces['continued']
    a = torch.load(tmp_path / 'continuous/resume/last.ckpt', weights_only=False)
    b = torch.load(path, weights_only=False)
    assert a['global_step'] == b['global_step'] == 4
    assert a['lr_schedulers'] == b['lr_schedulers']
    for key, value in a['state_dict'].items():
        assert torch.equal(value, b['state_dict'][key]), key
    for key, state in a['optimizer_states'][0]['state'].items():
        for field, value in state.items():
            other = b['optimizer_states'][0]['state'][key][field]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
