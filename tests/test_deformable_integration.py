"""Portable integration contracts for native pushes and dense primitive replay."""
import json
import shutil

import numpy as np
from omegaconf import OmegaConf
import pytest

from fourier.actions import ActionAdapter
from fourier.configuration import compose


@pytest.mark.parametrize('task', ['rope', 'granular'])
def test_native_push_presets_do_not_reinterpret_pushes_as_velocity(task):
    cfg = compose(overrides=[f'environment={task}'])
    assert cfg.protocol.name == 'deformable_dataset_goal'
    assert cfg.dataset.frameskip == cfg.history_len == 1
    assert cfg.training_profile == 'project'
    adapter = ActionAdapter(OmegaConf.to_container(cfg.environment.action))
    with pytest.raises(ValueError, match='not a primitive rate'):
        adapter.to_model(np.zeros((2, 4), np.float32))
    with pytest.raises(ValueError, match='no primitive-rate inverse'):
        adapter.to_native(np.zeros((2, 4), np.float32))


@pytest.mark.parametrize('task', ['rope_dense', 'granular_dense'])
def test_dense_presets_keep_primitive_timing_and_explicit_execution_gate(task):
    from fourier.environments import make_env

    cfg = compose(overrides=[f'environment={task}'])
    spec = OmegaConf.to_container(cfg.environment)
    assert cfg.dataset.frameskip == 5 and cfg.training_profile == 'project'
    adapter = ActionAdapter(spec['action'])
    command = np.array([[0.01, -0.02, 0]], np.float32)
    np.testing.assert_allclose(adapter.to_model(command), command * 60)
    np.testing.assert_allclose(adapter.to_native(adapter.to_model(command)), command)
    with pytest.raises(NotImplementedError, match='separately validated primitive'):
        make_env(spec, 25)


@pytest.mark.parametrize('kind', ['robotics', 'deformable_dense', 'dinowm_deformable'])
def test_relocated_manifests_keep_origin_and_composite_dependency_checks(tmp_path, monkeypatch, kind):
    from fourier import data
    from fourier.deformable import episode_split
    from fourier.runtime import file_hash, fingerprint

    root = tmp_path / 'original'
    root.mkdir()
    dataset = root / 'dataset.h5'
    dataset.write_bytes(b'synthetic content-addressed dataset')
    source = root / 'source.bin'
    source.write_bytes(b'synthetic pinned source')
    dependency = root / 'dependency.bin'
    dependency.write_bytes(b'required composite dependency')
    origin = dict(format=kind, path='source.bin', sha256=file_hash(source),
                  dependencies=[dict(path='dependency.bin', sha256=file_hash(dependency))])
    extra = {}
    if kind == 'dinowm_deformable':
        part = root / 'release.z01'
        part.write_bytes(b'synthetic pinned archive part')
        entry = dict(files={part.name: file_hash(part)}, released_episodes=4,
                     split_fraction=0.5, split_seed=42, environment='rope', code_revision='pinned')
        monkeypatch.setattr(data, 'dataset_catalog', lambda: {'synthetic': entry})
        origin.update(episode_indices=episode_split(4, 0.5, 42)['train'],
                      object='rope', code_revision='pinned')
        extra = dict(catalog={'id': 'synthetic'}, split='train', episodes=2)
    record = dict(schema_version=2, path='dataset.h5', sha256=file_hash(dataset), origin=origin, **extra)
    record['identity'] = fingerprint({k: v for k, v in record.items() if k != 'path'})
    (root / 'manifest.json').write_text(json.dumps(record))
    relocated = tmp_path / 'relocated'
    shutil.move(root, relocated)
    loaded = data.read_manifest(relocated / 'manifest.json')
    assert loaded['identity'] == record['identity']
    assert loaded['path'] == str(relocated / 'dataset.h5')
    (relocated / 'dependency.bin').write_bytes(b'changed dependency')
    with pytest.raises(ValueError, match='Composite dataset dependency'):
        data.read_manifest(relocated / 'manifest.json')
    (relocated / 'dependency.bin').write_bytes(b'required composite dependency')
    (relocated / 'source.bin').write_bytes(b'changed origin')
    with pytest.raises(ValueError, match='source|receipt'):
        data.read_manifest(relocated / 'manifest.json')


def test_native_push_bridge_restores_particles_and_counts_whole_pushes():
    from fourier.deformable_env import DeformableEnv
    from fourier.environments import restore, state_info, success

    class Simulator:
        camera_view = 0

        def __init__(self):
            self.states = np.array([[0., 0., 0., 1.], [1., 0., 0., 1.]])
            self.steps = 0
            self.image = np.zeros((224, 224, 3), np.uint8)
            self.image[:] = [10, 20, 30]  # Native BGR.

        def seed(self, value):
            self.seed_value = value

        def data(self):
            return [self.image[None]], [self.states.copy()], []

        def reset(self, save_data):
            return self.data()

        def set_states(self, states):
            self.states = states.copy()

        def get_one_view_img(self):
            return self.image

        def step(self, action, save_data, data):
            self.steps += 1
            self.states[:, 0] += action[2] - action[0]
            return None, self.data()

        def close(self):
            pass

    spec = OmegaConf.to_container(compose(overrides=['environment=rope']).environment)
    native = Simulator()
    env = DeformableEnv(spec, 1, simulator=native)
    start = native.states.copy()
    goal = start.copy()
    goal[:, 0] += 0.5
    restore(env, spec, {'state': start}, {'state': goal}, seed=43)
    assert native.seed_value == 43 and native.steps == 0
    np.testing.assert_array_equal(env.render()[0, 0], [30, 20, 10])
    np.testing.assert_array_equal(state_info(env, 'deformable')['state'], start.ravel())
    assert not success(env, 'deformable')
    _, _, solved, truncated, metrics = env.step([0, 0, 0.5, 0])
    assert native.steps == 1 and solved and truncated
    assert metrics['chamfer_distance'] == 0 and success(env, 'deformable')
