"""Scene uses native discrete lock state and immutable author-backed views."""
import itertools
import io
import numpy as np
import pyarrow as pa
import lance
import pytest
from PIL import Image
from omegaconf import OmegaConf
from fourier.configuration import compose
from fourier.download import prepare_download
from fourier.data import read_manifest
from fourier.environments import button_state
from fourier.runtime import file_hash,tree_hash


@pytest.mark.parametrize('value',[0.0,1.0])
def test_scene_button_state_accepts_release_float_indices(value):
    assert type(button_state({'privileged_button_0_state':[value]},0)) is int


@pytest.mark.parametrize('value',[0.5,-1,np.nan,2])
def test_scene_button_state_rejects_invalid_indices(value):
    with pytest.raises(ValueError):button_state({'privileged_button_0_state':[value]},0)


def test_scene_release_views_preserve_values_and_disjoint_episodes(tmp_path,monkeypatch):
    server=tmp_path/'server';raw=server/'resolve/revision/mini.lance'
    raw.parent.mkdir(parents=True)
    image=io.BytesIO();Image.fromarray(np.zeros((8,8,3),np.uint8)).save(image,format='JPEG')
    n=20*21
    table=pa.table({'episode_idx':np.repeat(np.arange(20),21).astype(np.int32),
        'step_idx':np.tile(np.arange(21),20).astype(np.int32),
        'action':pa.array(np.zeros((n,5)).tolist(),type=pa.list_(pa.float32(),5)),
        'pixels':[image.getvalue()]*n,'privileged_target_task':['cube']*n})
    lance.write_dataset(table,raw)
    entry={'environment':'scene','format':'lance','artifact':'mini.lance','source':server.as_uri(),
        'revision':'revision','tree_sha256':tree_hash(raw),'collection_policy':'test fixture',
        'files':{str(p.relative_to(raw)):file_hash(p) for p in raw.rglob('*') if p.is_file()},
        'excluded_columns':['privileged_target_task'],'split_seed':42,'split_fractions':[.9,.05,.05]}
    monkeypatch.setattr('fourier.data.dataset_catalog',lambda:{'swm_scene':entry})
    env=OmegaConf.to_container(compose(overrides=['environment=scene']).environment,resolve=True)
    output=tmp_path/'prepared'
    result=prepare_download(env,output)
    values=[read_manifest(result[k]['manifest']) for k in ['train','validation','test']]
    assert [m['episodes'] for m in values]==[18,1,1]
    sets=[set(m['origin']['episode_indices']) for m in values]
    assert not any(a&b for a,b in itertools.combinations(sets,2))
    assert set.union(*sets)==set(range(20))
    for m in values:
        view=lance.dataset(m['path']);ids=m['origin']['episode_indices']
        expected=table.filter(pa.compute.is_in(table['episode_idx'],value_set=pa.array(ids,type=pa.int32()))).drop(['privileged_target_task'])
        assert view.to_table().equals(expected)
        assert not (output/(m['split']+'.lance')/'data').exists()
    assert prepare_download(env,output)==result
    original=output/'raw/mini.lance'
    assert tree_hash(original)==entry['tree_sha256']
    next((original/'data').glob('*.lance')).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='source content'):read_manifest(output/'train.json')
