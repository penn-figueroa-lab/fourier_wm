"""Robotics import contracts, causal commands, holdout and task identity."""
import copy
import json
from types import SimpleNamespace
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from fourier.actions import ActionAdapter
from fourier.configuration import compose, training_config
from fourier.data import read_manifest
from fourier.evaluation import task_list
from fourier.robotics import prepare_release, episode_splits, validate_controller
from fourier.runtime import file_hash, verify_upstream


def test_recorded_reset_refreshes_controller_cache_and_nullspace():
    from fourier.robotics_env import reset_controller_reference
    calls=[]
    class Controller:
        def update(self,force=False):calls.append(('update',force))
        def update_initial_joints(self,q):calls.append(('joints',q));q[0]=99
        def reset_goal(self):calls.append(('goal',))
    q=np.array([1.,2.,3.]);robot=SimpleNamespace(controller=Controller(),_joint_positions=q)
    reset_controller_reference(SimpleNamespace(robots=[robot]))
    assert calls[0]==('update',True) and calls[-1]==('goal',)
    assert calls[1][0]=='joints' and np.array_equal(q,[1.,2.,3.])


def test_compact_robotics_storage_is_lossless_and_refuses_truncation(tmp_path):
    from fourier.robotics import compact_writer
    text='<mujoco><!-- préservé -->'+('x'*40000)+'</mujoco>'
    pixels=np.arange(4*3*8*8,dtype=np.uint8).reshape(4,8,8,3)
    Writer=compact_writer({'model_xml':len(text.encode('utf-8'))})
    with Writer(tmp_path/'compact.h5') as writer:
        writer.write_episode(dict(pixels=pixels,model_xml=[text]*4,action=np.zeros((4,7),np.float32)))
        with pytest.raises(ValueError,match='truncation'):
            writer.write_episode(dict(model_xml=[text+'too long']))
    with h5py.File(tmp_path/'compact.h5') as f:
        np.testing.assert_array_equal(f['pixels'][:],pixels)
        assert f['model_xml'][0].decode('utf-8')==text
        assert f['pixels'].compression=='lzf' and f['model_xml'].compression=='gzip'


@pytest.mark.parametrize('kind',['mimicgen','robomimic_mg'])
def test_unmasked_releases_hold_out_whole_demos_without_changing_ph_masks(tmp_path,kind):
    with h5py.File(tmp_path/'release.h5','w') as f:
        for i in range(100):f.create_group('data/demo_'+str(i))
        split=episode_splits(f,kind)
        assert list(map(len,split.values()))==[90,5,5]
        assert split==episode_splits(f,kind)
        assert len(set(sum(split.values(),[])))==100
        with pytest.raises(ValueError,match='train/valid'):episode_splits(f,'robomimic')


def env():
    return OmegaConf.to_container(compose(overrides=['environment=libero']).environment)


def metadata():
    return dict(env_name='Libero_Tabletop_Manipulation',env_kwargs=dict(control_freq=20,robots=['Panda'],
      controller_configs=dict(type='OSC_POSE',control_delta=True,impedance_mode='fixed',
      input_min=-1,input_max=1,output_max=[.05]*3+[.5]*3,output_min=[-.05]*3+[-.5]*3)))


def test_pose_rate_gripper_native_and_jacobian():
    a=ActionAdapter(env()['action'])
    x=torch.tensor([.4,-.8,.1,.3,-.6,.2,-1.],dtype=torch.float64,requires_grad=True)
    u=a.to_model(x)
    torch.testing.assert_close(u,x*x.new_tensor([1,1,1,10,10,10,1]))
    torch.testing.assert_close(a.to_native(u),x)
    torch.autograd.gradcheck(a.to_model,(x,))
    jac=torch.autograd.functional.jacobian(a.to_model,x)
    torch.testing.assert_close(jac,torch.diag(x.new_tensor([1,1,1,10,10,10,1])))


@pytest.mark.parametrize('change',[{'control_delta':False},{'type':'JOINT_VELOCITY'},
  {'output_max':[1]*6},{'impedance_mode':'variable'}])
def test_reject_wrong_controller(change):
    m=metadata();m['env_kwargs']['controller_configs'].update(change)
    with pytest.raises(ValueError):validate_controller(m,env())


@pytest.mark.parametrize('task,native',[('lift','Lift'),('can','PickPlaceCan'),('square','NutAssemblySquare')])
def test_robomimic_task_and_version_are_not_interchangeable(task,native):
    spec=OmegaConf.to_container(compose(overrides=['environment=robomimic_'+task]).environment)
    m=metadata();m.update(env_name=native,env_version='1.4.1')
    validate_controller(m,spec)
    m['env_name']='WrongTask'
    with pytest.raises(ValueError,match='configured task'):validate_controller(m,spec)
    m.update(env_name=native,env_version='1.5.1')
    with pytest.raises(ValueError,match='1.4.1'):validate_controller(m,spec)


def test_h50_filters_cannot_leak_validation_or_drop_missing_training_demos(tmp_path):
    path=tmp_path/'h50.hdf5'
    with h5py.File(path,'w') as f:
        for i in range(54):f.create_group('data/demo_'+str(i))
        f['mask/50_demos']=np.array(['demo_'+str(i) for i in range(50)],dtype='S')
        # Legacy filters can overlap H50 and refer to an absent episode. They
        # must never define validation for the separate official H50 subset.
        f['mask/train']=np.array(['demo_55'],dtype='S')
        f['mask/valid']=np.array(['demo_0'],dtype='S')
        splits=episode_splits(f,'robocasa')
        assert list(map(len,splits.values()))==[50,2,2]
        assert not set(splits['train'])&set(splits['validation']+splits['test'])
        f['mask/50_demos'][0]=b'demo_55'
        with pytest.raises(ValueError,match='existing episodes'):episode_splits(f,'robocasa')


def test_robocasa_native_commands_cannot_be_called_velocity():
    spec=OmegaConf.to_container(compose(overrides=['environment=robocasa_drawer']).environment)
    m=metadata();m.update(env_name='OpenDrawer',env_version='1.4.1')
    m['env_kwargs']['robots']='PandaMobile'
    validate_controller(m,spec)
    spec['action']['kinds']=['velocity']*12
    with pytest.raises(ValueError,match='native-action'):validate_controller(m,spec)


def test_vp2_virtual_rgb_masks_and_portable_source_dependency(tmp_path,monkeypatch):
    import shutil
    spec=OmegaConf.to_container(compose(overrides=['environment=robosuite_push']).environment)
    m=metadata();m['env_name']='PushCenterMulti';m['env_kwargs'].update(robots='Panda',control_freq=5)
    m['env_kwargs']['controller_configs'].update(type='OSC_POSITION',output_max=[.05]*3,output_min=[-.05]*3)
    bundle=tmp_path/'bundle';bundle.mkdir();source=bundle/'raw.hdf5'
    with h5py.File(source,'w') as f:
        f.create_group('data').attrs['env_args']=json.dumps(m)
        for i in range(6):
            demo=f.create_group('data/demo_'+str(i))
            demo['actions']=np.tile(np.array([i*.1,0.,0.,-1.]),(22,1))
            demo['states']=np.arange(22,dtype=np.float64)[:,None]
            demo.create_dataset('obs/agentview_shift_2_image',data=np.full((22,256,256,3),i+17,np.uint8),compression='gzip')
        f['mask/train']=np.array(['demo_'+str(i) for i in range(4)],dtype='S')
        f['mask/valid']=np.array(['demo_4','demo_5'],dtype='S')
    result=prepare_release(source,bundle/'swm',spec,source_url='project:vp2-fixture',
        revision='fixture-v1',expected_sha256=file_hash(source))
    assert read_manifest(result['train']['manifest'])['episodes']==4
    with h5py.File(bundle/'swm/train.h5') as f:
        assert f['pixels'].is_virtual
        np.testing.assert_array_equal(f['pixels'][22],np.full((256,256,3),18,np.uint8))
    moved=tmp_path/'moved';shutil.copytree(bundle,moved);shutil.rmtree(bundle)
    monkeypatch.chdir(tmp_path)
    manifest=read_manifest(moved/'swm/train.json')
    import stable_worldmodel as swm
    ds=swm.data.load_dataset(manifest['path'],num_steps=4,frameskip=5,keys_to_load=['pixels','action'])
    sample=ds[0];assert sample['pixels'].shape==(4,3,256,256)
    assert sample['action'].shape==(4,20)
    assert sample['pixels'].eq(17).all()
    (moved/'raw.hdf5').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):read_manifest(moved/'swm/train.json')


def raw_source(path):
    with h5py.File(path,'w') as f:
        g=f.create_group('data');g.attrs['env_args']=json.dumps(metadata())
        g.attrs['bddl_file_name']='libero_goal/turn_on_the_stove.bddl'
        for i in range(10):
            d=g.create_group('demo_'+str(i));d.attrs['model_file']='<mujoco/>'
            d['actions']=np.repeat((i*.05+np.arange(20)*.01).astype(np.float32)[:,None],7,axis=1)
            d['states']=np.repeat((i*100+np.arange(20)).astype(np.float64)[:,None],4,axis=1)
            d['obs/agentview_rgb']=np.full((20,128,128,3),i,np.uint8)


def test_real_format_import_provenance_and_resume(tmp_path):
    source=tmp_path/'raw.hdf5';raw_source(source)
    kwargs=dict(source_url='project:synthetic-libero',revision='fixture-v1',expected_sha256=file_hash(source))
    result=prepare_release(source,tmp_path/'swm',env(),**kwargs)
    splits={k:read_manifest(v['manifest']) for k,v in result.items()}
    assert [splits[k]['episodes'] for k in ['train','validation','test']]==[8,1,1]
    sets=[set(v['origin']['episode_ids']) for v in splits.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    import stable_worldmodel as swm
    dataset=swm.data.load_dataset(splits['train']['path'],num_steps=4,frameskip=5,keys_to_load=['pixels','action'])
    sample=dataset[0]
    assert sample['pixels'].shape==(4,3,128,128) and sample['action'].shape==(4,35)
    with h5py.File(source) as f,h5py.File(splits['train']['path']) as out:
        first=splits['train']['origin']['episode_ids'][0]
        np.testing.assert_array_equal(out['action'][:19],f['data'][first]['actions'][1:])
        assert np.isnan(out['action'][19]).all() and np.isnan(out['state'][19]).all()
        np.testing.assert_array_equal(out['state'][:19],f['data'][first]['states'][1:])
        np.testing.assert_array_equal(out['pixels'][:20],f['data'][first]['obs/agentview_rgb'][:])
    identities={k:v['identity'] for k,v in splits.items()}
    resumed=prepare_release(source,tmp_path/'swm',env(),resume=True,**kwargs)
    assert identities=={k:v['identity'] for k,v in resumed.items()}
    with pytest.raises(ValueError,match='checksum'):
        prepare_release(source,tmp_path/'bad',env(),**{**kwargs,'expected_sha256':'0'*64})
    for family in ['lewm','dinowm']:
        cfg=compose(overrides=['environment=libero','model_family='+family,
          'run_name=stove_'+family,'dataset.manifest='+result['train']['manifest'],
          'dataset.validation_manifest='+result['validation']['manifest']])
        recipe=training_config(cfg)
        assert recipe.model_family==family
        if family=='dinowm':assert set(recipe.wm.encoding)=={'action'}
    for variant in ['fourier','linear','bilinear','fourier_bilinear']:
        cfg=compose(overrides=['environment=libero','model_family=fourier',
          'dynamics_type='+variant,'run_name=blocked_'+variant,
          'dataset.manifest='+result['train']['manifest'],
          'dataset.validation_manifest='+result['validation']['manifest']])
        with pytest.raises(ValueError,match='gripper'):
            training_config(cfg)
    assert verify_upstream()['ok']


def test_smoke_not_accepted_as_full_training(tmp_path):
    source=tmp_path/'raw.hdf5';raw_source(source)
    paths=prepare_release(source,tmp_path/'smoke',env(),source_url='project:fixture',
      revision='fixture-v1',expected_sha256=file_hash(source),limit=1)
    cfg=compose(overrides=['environment=libero','run_name=bad',
      'dataset.manifest='+paths['train']['manifest'],
      'dataset.validation_manifest='+paths['validation']['manifest']])
    with pytest.raises(ValueError,match='full'):
        training_config(cfg)


def test_final_goals_and_duplicate_task_rejection(tmp_path):
    ds=SimpleNamespace(lengths=[21,27,39]);p={'goal_offset':25,'num_eval':3,'goal_source':'episode_final'}
    t=task_list(ds,'test-sha',p,42)
    assert [(x['start'],x['goal_index']) for x in t['tasks']]==[(0,20),(0,26),(0,38)]
    path=tmp_path/'tasks.json';path.write_text(json.dumps(t))
    assert task_list(ds,'test-sha',p,42,path)==t
    t['tasks'][0]['goal_index']=10;path.write_text(json.dumps(t))
    with pytest.raises(ValueError,match='final'):
        task_list(ds,'test-sha',p,42,path)


def test_portable_import_keeps_identity_after_move(tmp_path):
    import shutil
    source=tmp_path/'raw.hdf5';raw_source(source)
    result=prepare_release(source,tmp_path/'swm',env(),source_url='project:portability',
      revision='fixture-v1',expected_sha256=file_hash(source))
    moved=tmp_path/'moved';moved.mkdir()
    shutil.copy2(source,moved/'raw.hdf5');shutil.copytree(tmp_path/'swm',moved/'swm')
    for split,record in result.items():
        original=read_manifest(record['manifest'])
        relocated=read_manifest(moved/'swm'/f'{split}.json')
        assert original['identity']==relocated['identity']
        assert relocated['path']==str(moved/'swm'/f'{split}.h5')


def test_official_mg_string_robot_name_keeps_exact_pose_rate_contract():
    spec=OmegaConf.to_container(compose(overrides=['environment=robomimic_can']).environment)
    m=metadata();m.update(env_name='PickPlaceCan',env_version='1.4.1')
    m['env_kwargs']['robots']='Panda'
    validate_controller(m,spec)
    m['env_kwargs']['controller_configs']['control_delta']=False
    with pytest.raises(ValueError,match='relative OSC_POSE'):validate_controller(m,spec)
    m['env_kwargs']['controller_configs']['control_delta']=True
    m['env_kwargs']['robots']='PandaMobile'
    with pytest.raises(ValueError,match='Panda arm'):validate_controller(m,spec)


@pytest.mark.parametrize('split,role,accepted', [('test',None,True),('validation','validation_pilot',True),('validation',None,False),('test','validation_pilot',False),('train','validation_pilot',False),('test','misspelled',False)])
def test_explicit_validation_pilots_preserve_final_test_split(split,role,accepted):
    from fourier.robotics import validate_evaluation_split
    manifest=dict(split=split,origin={})
    protocol=dict(role=role,goal_source='episode_final')
    if accepted:validate_evaluation_split(manifest,protocol)
    else:
        with pytest.raises(ValueError):validate_evaluation_split(manifest,protocol)
