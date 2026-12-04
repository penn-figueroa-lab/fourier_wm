import copy
import numpy as np
import pytest
from fourier.motion_tasks import (object_motion_tasks,free_joint_state_index,
    validate_motion_tasks,validate_motion_source)


def fixture():
    # Static source windows cannot enter;8cm+ translations begin after settling.
    xyz=np.c_[np.linspace(-.3,.3,151),np.zeros(151),np.ones(151)*.85]
    return dict(identity='held-out',split='validation',lengths=[151]*20),[xyz.copy() for _ in range(20)]


def test_motion_tasks_are_fixed_balanced_and_do_not_count_static_windows():
    m,positions=fixture();positions[0][:]=[0,0,.85]
    a=object_motion_tasks(m,positions,groups=['a']*10+['b']*10)
    assert a==object_motion_tasks(m,positions,groups=['a']*10+['b']*10)
    assert len(a['tasks'])==50 and len({(r['episode'],r['start']) for r in a['tasks']})==50
    assert all(r['episode']!=0 and r['start']>=25 and r['goal_index']==r['start']+25 and r['reference_object_displacement_m']>=.08 for r in a['tasks'])
    assert sum(t['group']=='a' for t in a['tasks'])==25
    assert 'model' in a['sampling'] and a['selected_unique_episodes']==19


def test_off_table_falls_static_data_and_training_split_cannot_supply_tasks():
    m,positions=fixture()
    for xyz in positions:xyz[:,2]=.05
    with pytest.raises(ValueError,match='no padding'):object_motion_tasks(m,positions)
    m,positions=fixture();m['split']='train'
    with pytest.raises(ValueError,match='Held-out'):object_motion_tasks(m,positions)
    m,positions=fixture();positions[0][2,0]=np.nan
    with pytest.raises(ValueError,match='Finite'):object_motion_tasks(m,positions)


def test_mjcf_object_mapping_ignores_defaults_and_accounts_for_free_and_ball_joints():
    xml='<mujoco><default><joint name="ignored"/></default><worldbody><body><joint name="arm"/><body><joint name="ball" type="ball"/><freejoint name="object"/></body></body></worldbody></mujoco>'
    assert free_joint_state_index(xml,'object')==6
    with pytest.raises(ValueError):free_joint_state_index(xml,'missing')


def test_motion_eligibility_is_verified_against_states_and_cannot_be_weakened():
    manifest,positions=fixture();document=object_motion_tasks(manifest,positions)
    validate_motion_tasks(document,manifest)
    task=document['tasks'][0]
    source=positions[task['episode']][task['start']:task['goal_index']+1]
    assert validate_motion_source(task,source)>=.08
    with pytest.raises(ValueError,match='Source object motion'):
        validate_motion_source(task,np.tile([0,0,.85],(26,1)))
    for key,value in [('minimum_reference_object_displacement_m',.04),('minimum_start_commands',0)]:
        bad=copy.deepcopy(document);bad[key]=value
        with pytest.raises(ValueError,match='contract'):validate_motion_tasks(bad,manifest)
    bad=copy.deepcopy(document);bad['tasks'][1]=bad['tasks'][0]
    with pytest.raises(ValueError,match='duplicate'):validate_motion_tasks(bad,manifest)
    bad=copy.deepcopy(document);bad['selected_unique_episodes']=50
    with pytest.raises(ValueError,match='episode count'):validate_motion_tasks(bad,manifest)


def test_portable_builder_reads_source_joint_positions_and_refuses_overwrite(tmp_path,monkeypatch):
    import h5py,json
    from fourier import data
    from fourier.motion_tasks import prepare_motion_tasks
    from fourier.runtime import file_hash
    manifest,positions=fixture();length=manifest['lengths'][0]
    path=tmp_path/'validation.h5';xml='<mujoco><worldbody><body><freejoint name="Can_joint0"/></body></worldbody></mujoco>'
    states=np.zeros((20*length,8));states[:,1:4]=np.concatenate(positions);states[:,4]=1.
    with h5py.File(path,'w') as f:
        f['state']=states;f['ep_offset']=np.arange(20)*length
        f['model_xml']=np.full(20*length,xml,dtype=h5py.string_dtype())
    manifest.update(path=str(path),sha256=file_hash(path),environment=dict(kwargs=dict(task='PickPlaceCan')))
    manifest_file=tmp_path/'validation.json';manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(data,'read_manifest',lambda path:manifest)
    output=tmp_path/'motion50.json';result=prepare_motion_tasks(manifest_file,output,source_group='MH')
    assert len(result['tasks'])==50 and all(t['group']=='MH' for t in result['tasks'])
    receipt=json.loads(output.with_suffix('.provenance.json').read_text())
    assert receipt['task_file_sha256']==file_hash(output) and not receipt['model_results_read']
    with pytest.raises(FileExistsError):prepare_motion_tasks(manifest_file,output,source_group='MH')
