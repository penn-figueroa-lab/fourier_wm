"""Reader parity and training equivalence; independent of performance timings."""
import pickle

import h5py
import numpy as np
import pytest
import torch
import stable_worldmodel as swm
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
from fourier.loading import load_dataset, SelectedFrameDataset
from fourier.data import command_dataset


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'clips.h5'
    rng = np.random.default_rng(17)
    with h5py.File(path, 'w') as f:
        f['ep_len'] = [33, 41]
        f['ep_offset'] = [0, 33]
        f.create_dataset('pixels', data=rng.integers(0, 256, (74, 28, 28, 3), dtype=np.uint8),
                         chunks=(1, 28, 28, 3), compression='lzf')
        actions = rng.normal(size=(74, 2)).astype('float32')
        actions[[32, 73]] = np.nan
        f['action'] = actions
        f['proprio'] = rng.normal(size=(74, 2)).astype('float32')
        f['state'] = np.arange(74)[:, None].astype('float32')
        f.create_dataset('label', data=np.array(['episode'] * 74, dtype=object), dtype=h5py.string_dtype())
    return path


def equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], (str, bytes)):
            assert a[key] == b[key]
        else:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0, equal_nan=True, msg=key)


@pytest.mark.parametrize('stride', [1, 5])
@pytest.mark.parametrize('cached', [False, True])
def test_upstream_samples_and_full_episode_are_identical(source, stride, cached):
    args = dict(frameskip=stride, num_steps=4,
                keys_to_cache=['pixels', 'action', 'label'] if cached else ['action'],
                keys_to_merge={'merged': ['state', 'proprio']})
    old = swm.data.load_dataset(str(source), **args)
    new = load_dataset(str(source), **args)
    assert isinstance(new, SelectedFrameDataset)
    assert old.clip_indices == new.clip_indices
    for i in range(len(old)):
        equal(old[i], new[i])
    for ep in range(2):
        equal(old.load_episode(ep), new.load_episode(ep))
        equal(old._load_slice(ep, 4, 4), new._load_slice(ep, 4, 4))
    for col in old.column_names:
        np.testing.assert_array_equal(old.get_col_data(col), new.get_col_data(col))
        assert old.get_dim(col) == new.get_dim(col)
    # Upstream row access does not expose synthetic merged columns.
    plain = load_dataset(str(source))
    equal(plain.raw.get_row_data(5), plain.get_row_data(5))
    equal(old.load_chunk([0], [3], [3 + stride * 4])[0],
          new.load_chunk([0], [3], [3 + stride * 4])[0])
    restored = pickle.loads(pickle.dumps(new))
    assert restored.raw.h5_file is None
    equal(old[0], restored[0])


@pytest.mark.parametrize('workers', [0, 2])
def test_worker_batches_with_original_transform(source, workers):
    from fourier.runtime import upstream_module
    transform = upstream_module('train.lewm').get_img_preprocessor('pixels', 'pixels', 28)
    old = swm.data.load_dataset(str(source), frameskip=5, num_steps=4, keys_to_load=['pixels', 'action'])
    new = load_dataset(str(source), frameskip=5, num_steps=4, keys_to_load=['pixels', 'action'])
    old.transform = new.transform = transform
    kwargs = dict(batch_size=4, num_workers=workers, shuffle=False)
    if workers:
        kwargs['multiprocessing_context'] = 'spawn'
    for a, b in zip(torch.utils.data.DataLoader(old, **kwargs), torch.utils.data.DataLoader(new, **kwargs)):
        equal(a, b)


@pytest.mark.parametrize('history', [1, 3])
@pytest.mark.parametrize('kind', ['position', 'delta', 'force'])
def test_command_conversion_and_adjacent_padding_match_dense_reader(source, monkeypatch, history, kind):
    import fourier.loading as loading
    spec = dict(kinds=[kind, kind], scale=[1., 1.], dt=.1, units=['native', 'native'],
                low=[-10., -10.], high=[10., 10.], position_key='proprio', position_indices=[0, 1])
    args = dict(frameskip=5, num_steps=4, history_frames=history,
                keys_to_load=['pixels', 'action', 'proprio', 'state'], keys_to_cache=['action'])
    fast = command_dataset(str(source), spec, **args)
    monkeypatch.setattr(loading, 'load_dataset', swm.data.load_dataset)
    dense = command_dataset(str(source), spec, **args)
    assert fast.clip_indices == dense.clip_indices
    for i in range(len(fast)):
        equal(dense[i], fast[i])
    np.testing.assert_array_equal(fast.get_col_data('action'), dense.get_col_data('action'))


def test_no_discarded_images_are_read(source):
    ds = load_dataset(str(source), frameskip=5, num_steps=4)
    class CountRows:
        def __init__(self, data):
            self.data, self.indices = data, []
        def __getitem__(self, index):
            self.indices.append(index)
            return self.data[index]
    ds.raw._open()
    pixels = CountRows(ds.raw.h5_file['pixels'][:])
    ds.raw._cache['pixels'] = pixels
    ds[0]
    assert pixels.indices == [0, 5, 10, 15]
    pixels.indices.clear()
    sample = ds._load_slice(1, 0, 20, pixel_indices=[0, 0, 1, 5, 6, 10, 15])
    assert pixels.indices == [33, 33, 34, 38, 39, 43, 48]
    assert sample['action'].shape == (20, 2)


def test_non_hdf5_stays_upstream(monkeypatch):
    reader = object()
    monkeypatch.setattr(swm.data, 'load_dataset', lambda *a, **kw: reader)
    assert load_dataset('custom://data') is reader


@pytest.mark.parametrize('family', ['fourier', 'lewm'])
def test_reader_change_preserves_training_weights(tmp_path, monkeypatch, family):
    from .test_training import config, fixture_manifest
    from fourier.training import run
    import fourier.loading as loading
    manifest = fixture_manifest(tmp_path)
    run(config(manifest, tmp_path, 'selected', family=family))
    monkeypatch.setattr(loading, 'load_dataset', swm.data.load_dataset)
    run(config(manifest, tmp_path, 'dense', family=family))
    a = torch.load(tmp_path/'selected/weights.pt', weights_only=True)
    b = torch.load(tmp_path/'dense/weights.pt', weights_only=True)
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)


def test_dinowm_reader_change_preserves_training_weights(tmp_path, monkeypatch):
    from .test_training import fixture_manifest
    from fourier.baselines import train_dinowm
    from fourier.configuration import compose, training_config
    import fourier.loading as loading
    manifest = fixture_manifest(tmp_path)
    for name in ['selected', 'dense']:
        if name == 'dense':
            monkeypatch.setattr(loading, 'load_dataset', swm.data.load_dataset)
        cfg = compose(overrides=['training_profile=project', 'model_family=dinowm',
            f'dataset.manifest={manifest}', f'machine.runs_root={tmp_path}', f'run_name={name}'])
        cfg.training_overrides = ['image_size=28', 'num_workers=0', 'batch_size=4',
            'trainer.accelerator=cpu', 'trainer.devices=1', 'trainer.strategy=auto',
            'trainer.precision=32-true', 'trainer.max_epochs=1', '+trainer.max_steps=2',
            '+trainer.limit_val_batches=1', '+trainer.enable_progress_bar=false',
            '+trainer.enable_model_summary=false', 'predictor.depth=1', 'predictor.heads=2',
            'predictor.dim_head=16', 'predictor.mlp_dim=32']
        train_dinowm(training_config(cfg))
    a = torch.load(tmp_path/'selected/weights.pt', weights_only=True)
    b = torch.load(tmp_path/'dense/weights.pt', weights_only=True)
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)
