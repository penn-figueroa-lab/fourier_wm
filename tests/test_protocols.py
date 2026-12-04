"""Paper/data selection and released-checkpoint compatibility regression checks."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from fourier.configuration import compose,training_config
from fourier.data import prepare_manifest,require_paper_dataset
from .test_training import fixture_manifest


def test_release_row_counts_are_distinct_from_paper_transition_counts(tmp_path,monkeypatch):
    manifest=fixture_manifest(tmp_path)
    original=json.loads(manifest.read_text())
    entry={'environment':'pusht','source':original['source'],'revision':original['revision'],
        'approved_unpacked_sha256':[original['sha256']],'archive_sha256':'fixture',
        'released_episodes':3,'released_frames':120,'released_episode_length':40,
        'paper_episode_length':39,'collection_policy':'fixture'}
    monkeypatch.setattr('fourier.data.dataset_catalog',lambda:{'terminal_fixture':entry})
    args=dict(source_url=entry['source'],revision=entry['revision'],split='expert_train',catalog='terminal_fixture')
    result=prepare_manifest(original['path'],tmp_path/'released.json',original['environment'],**args)
    assert result['catalog']['verified'] and result['lengths']==[40,40,40]
    entry['released_episode_length']=39
    with pytest.raises(ValueError,match='inspected release'):
        prepare_manifest(original['path'],tmp_path/'incorrect.json',original['environment'],**args)


def test_pointmaze_models_share_image_only_inputs_and_project_budget(tmp_path):
    original=fixture_manifest(tmp_path)
    source=json.loads(original.read_text())["path"]
    environment=OmegaConf.to_container(compose(overrides=['environment=pointmaze']).environment)
    manifest=tmp_path/'pointmaze.json'
    prepare_manifest(source,manifest,environment,source_url='project:config-validation',revision='image-only-v2',split='project_train')
    assert environment['kwargs']['ob_type']=='pixels'
    assert environment['observation_keys']==['pixels']
    for family in ['fourier','lewm','dinowm']:
        cfg=compose(overrides=['environment=pointmaze',f'model_family={family}',f'dataset.manifest={manifest}'])
        assert cfg.dataset.regime=='official_navigate'
        cfg.dataset.regime='project_custom'  # This test uses a synthetic smoke fixture.
        resolved=training_config(cfg)
        assert resolved.trainer.max_epochs==10
        assert resolved.wm.history_size==3 and resolved.wm.num_preds==1
        if family=='dinowm':
            assert set(resolved.wm.encoding)=={'action'}
        cfg.training_overrides=['trainer.max_epochs=20']
        assert training_config(cfg).trainer.max_epochs==20


def test_image_only_planner_uses_training_normalization_and_rejects_proprio():
    from fourier.evaluation import make_policy
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.predictor=torch.nn.Identity()
            self.extra_encoders=torch.nn.ModuleDict({'action':torch.nn.Identity()})
    model=Model()
    cfg=compose(overrides=['environment=pointmaze','machine.device=cpu'])
    dataset=SimpleNamespace(get_col_data=lambda *a:pytest.fail('Evaluation statistics were fitted on test data'))
    metadata={'action_block':5,'action_mean':[1.,2.],'action_scale':[3.,4.],'model_family':'dinowm'}
    policy=make_policy(model,metadata,dataset,cfg)
    from fourier.actions import ActionNormalizer
    assert isinstance(policy.process['action'],ActionNormalizer)
    model.extra_encoders['proprio']=torch.nn.Identity()
    with pytest.raises(ValueError,match='consumes proprioception'):
        make_policy(model,metadata,dataset,cfg)


def test_pointmaze_observation_is_independent_of_task_goal():
    import mujoco
    from fourier.environments import make_env
    spec=OmegaConf.to_container(compose(overrides=['environment=pointmaze']).environment)
    env=make_env(spec,30)
    try:
        env.reset(seed=42,options={'variation':[]})
        base=env.unwrapped
        position,velocity=base.data.qpos.copy(),base.data.qvel.copy()
        before=env.render().copy()
        base.set_goal(goal_xy=base.get_xy()+np.array([1.,1.]))
        mujoco.mj_forward(base.model,base.data)
        np.testing.assert_array_equal(env.render(),before)
        np.testing.assert_array_equal(base.data.qpos,position)
        np.testing.assert_array_equal(base.data.qvel,velocity)
    finally:
        env.close()

@pytest.mark.parametrize('environment,iterations,offset,budget',[
    ('pusht',30,25,50),('cube',30,25,50),('tworoom',10,25,50)])
def test_paper_environment_settings(environment,iterations,offset,budget):
    cfg=compose(overrides=['environment='+environment])
    assert cfg.planner.n_steps==iterations
    assert (cfg.protocol.goal_offset,cfg.protocol.budget)==(offset,budget)
    from fourier.runtime import swm_root
    source=OmegaConf.load(swm_root()/f'scripts/plan/config/{environment}.yaml')
    assert (cfg.protocol.goal_offset,cfg.protocol.budget)==(source.eval.goal_offset_steps,source.eval.eval_budget)
    assert cfg.training_profile==('lewm_paper' if environment=='tworoom' else 'swm_paper')


def test_custom_data_cannot_be_relabelled_as_paper(tmp_path):
    manifest=fixture_manifest(tmp_path)
    cfg=compose(overrides=[f'dataset.manifest={manifest}','run_name=guard'])
    with pytest.raises(ValueError,match='verified'):
        training_config(cfg)
    data=json.loads(manifest.read_text())
    with pytest.raises(ValueError,match='Unverified paper data'):
        prepare_manifest(data['path'],tmp_path/'fake.json',data['environment'],
            catalog='lewm_pusht',source_url='https://huggingface.co/datasets/quentinll/lewm-pusht',
            revision='655cd446b9929369d7d406001da85c15d1457850',split='expert_train')
    cfg.training_profile='source'
    assert training_config(cfg).trainer.max_epochs==100
    cfg.training_profile='project';cfg.training_overrides=['trainer.max_epochs=20']
    assert training_config(cfg).trainer.max_epochs==20


def test_released_vit_parameter_names_preserve_weights(tmp_path):
    from hydra.utils import instantiate
    from fourier.checkpoints import load_pretrained
    cfg=compose('train/training',overrides=['img_size=28','fourier_model.predictor.num_frequencies=4','fourier_model.action_encoder.input_dim=10'])
    model=instantiate(cfg.model).eval()
    pairs=[('encoder.layers.','encoder.encoder.layer.'),('.attention.q_proj.','.attention.attention.query.'),
      ('.attention.k_proj.','.attention.attention.key.'),('.attention.v_proj.','.attention.attention.value.'),
      ('.attention.o_proj.','.attention.output.dense.'),('.mlp.fc1.','.intermediate.dense.'),('.mlp.fc2.','.output.dense.')]
    state={}
    for name,value in model.state_dict().items():
        old=name
        if name.startswith('encoder.layers.'):
            for new,previous in pairs:old=old.replace(new,previous)
        state[old]=value
    path=tmp_path/'weights.pt';torch.save(state,path)
    (tmp_path/'config.json').write_text(json.dumps(OmegaConf.to_container(cfg.model,resolve=True)))
    loaded=load_pretrained(path).eval()
    x=torch.randn(2,3,28,28)
    with torch.no_grad():
        torch.testing.assert_close(model.encoder(x).last_hidden_state,loaded.encoder(x).last_hidden_state,rtol=0,atol=0)
    state.pop(next(iter(state)));torch.save(state,path)
    with pytest.raises(RuntimeError,match='Missing key'):
        load_pretrained(path)


def test_upstream_paper_metrics_do_not_revive_terminated_envs(tmp_path,monkeypatch):
    import stable_worldmodel as swm
    from gymnasium.spaces import Box
    from fourier.evaluation import evaluate_paper
    class World:
        num_envs=2
        def __init__(self,*args,**kwargs):
            self.envs=SimpleNamespace(envs=[None,None],single_action_space=Box(-1,1,shape=(2,)))
            self.terminateds=np.zeros(2,bool);self.truncateds=np.zeros(2,bool)
        def set_policy(self,p):self.policy=p;p.set_env(self.envs)
        def evaluate(self,**kwargs):
            for term in [[False,False],[True,False],[False,False]]:
                self.terminateds=np.array(term);self.policy.get_action({'dead':term[0]})
            return {'success_rate':50.,'episode_successes':[True,False],'seeds':None}
        def close(self):pass
    monkeypatch.setattr(swm,'World',World)
    monkeypatch.setattr('fourier.evaluation.reset_callables',lambda *args:[])
    monkeypatch.setattr('fourier.environments.success',lambda *args:False)
    cfg=compose();policy=SimpleNamespace(set_env=lambda e:None,get_action=lambda info:np.array([[np.nan,np.nan],[0.,0.]]) if info.get('dead') else np.zeros((2,2)))
    result=evaluate_paper(None,{'tasks':[{'episode':0,'start':0,'reset_seed':42},{'episode':1,'start':0,'reset_seed':43}]},policy,cfg,tmp_path)
    rows=json.loads((tmp_path/'episodes.json').read_text())
    assert [row['steps'] for row in rows]==[1,3]
    assert result['evaluation_batch_size']==2
    assert [row['reset_seed'] for row in rows]==[42,43]


def test_private_workload_guard_precedes_training_dry_run(monkeypatch):
    import fourier.cli as cli
    calls=[]
    def guard(args,cfg):
        calls.append('guard')
        raise RuntimeError('allocation required')
    class Hook:
        def load(self):return guard
    monkeypatch.setattr(cli,'entry_points',lambda **kwargs:[Hook()])
    with pytest.raises(RuntimeError,match='allocation required'):
        cli.main(['train','--dry-run'])
    assert calls==['guard']


def test_native_cube_and_tworoom_reset_recipes():
    from fourier.evaluation import reset_callables
    cube=SimpleNamespace(column_names=['qpos','qvel','privileged/block_0_pos','privileged/block_0_quat'])
    recipe=reset_callables(cube,'cube')
    assert [call['method'] for call in recipe]==['set_state','set_target_pos']
    assert recipe[1]['args']['target_quat']['value']=='goal_privileged/block_0_quat'
    room=reset_callables(SimpleNamespace(column_names=['proprio']),'tworoom')
    assert room[0]['args']['state']['value']=='proprio'
    with pytest.raises(ValueError,match='reset column'):
        reset_callables(SimpleNamespace(column_names=['pixels']),'cube')
    with pytest.raises(ValueError,match='evaluation_batch_size=1'):
        reset_callables(SimpleNamespace(column_names=[]),'pointmaze')


def test_experiment_seed_and_machine_reach_all_source_configs(tmp_path):
    manifest=fixture_manifest(tmp_path)
    for family in ['fourier','lewm','dinowm']:
        cfg=compose(overrides=['training_profile=project',f'model_family={family}',
            f'dataset.manifest={manifest}','seed=43','machine.num_workers=0','machine.device=cpu'])
        source=training_config(cfg)
        assert source.seed==43 and source.num_workers==0 and source.trainer.accelerator=='cpu'
        cfg.training_overrides=['num_workers=2','trainer.accelerator=gpu']
        source=training_config(cfg)
        assert source.num_workers==2 and source.trainer.accelerator=='gpu'
    assert compose(overrides=['environment=cube']).protocol.name=='swm_table1'
    assert compose(overrides=['environment=cube','protocol=lewm_paper']).planner.n_steps==10


@pytest.mark.parametrize('name,authority,models',[
 ('pusht','swm',['fourier']),('cube','swm',['fourier']),('tworoom','lewm',['fourier']),
 ('reacher','lewm',['fourier']),('dinowm_pointmaze','dinowm',['fourier','lewm']),
 ('dinowm_wall','dinowm',['fourier','lewm']),('pointmaze','project',['fourier','lewm','dinowm']),
 ('scene','project',['fourier','lewm','dinowm'])])
def test_paper_priority_and_training_matrix(name,authority,models):
    from fourier.configuration import benchmark_policy
    policy=benchmark_policy(name)
    assert policy['authority']==authority and policy['train_models']==models
    if name in ['reacher','dinowm_wall']:
        with pytest.raises(NotImplementedError,match='not validated'):
            compose(overrides=['environment='+name])
    if name=='dinowm_pointmaze':
        cfg=compose(overrides=['environment='+name])
        assert cfg.environment.observation_keys==['pixels']
        assert cfg.environment.action.kinds==['force','force']
        assert cfg.planner.n_steps==10 and cfg.history_len==3


def test_twroom_history_and_pixels_only_reference(tmp_path,monkeypatch):
    import fourier.data as data
    manifest=fixture_manifest(tmp_path)
    actual=data.read_manifest(manifest)
    cfg=compose(overrides=['environment=tworoom',f'dataset.manifest={manifest}'])
    actual['environment']=OmegaConf.to_container(cfg.environment)
    monkeypatch.setattr(data,'read_manifest',lambda *a,**k:actual)
    monkeypatch.setattr(data,'require_paper_dataset',lambda *a,**k:None)
    for family in ['fourier','lewm','dinowm']:
        cfg.model_family=family
        source=training_config(cfg)
        assert source.wm.history_size==1 and source.trainer.max_epochs==10
        if family=='dinowm':assert set(source.wm.encoding)=={'action'}
    cfg.model_family='fourier'
    cfg.training_overrides=['loader.batch_size=4']
    with pytest.raises(ValueError,match='Modified paper training'):
        training_config(cfg)


def test_swm_paper_no_lower_priority_or_unverified_baseline_training(tmp_path,monkeypatch):
    import fourier.data as data
    manifest=fixture_manifest(tmp_path)
    monkeypatch.setattr(data,'require_paper_dataset',lambda *a,**k:None)
    cfg=compose(overrides=[f'dataset.manifest={manifest}'])
    assert training_config(cfg).trainer.max_epochs==10
    cfg.training_profile='lewm_paper'
    with pytest.raises(ValueError,match='priority'):
        training_config(cfg)
    cfg.training_profile='swm_paper';cfg.model_family='dinowm'
    with pytest.raises(ValueError,match='100'):
        training_config(cfg)


def test_force_training_cannot_silently_use_single_frame_fourier(tmp_path):
    original=fixture_manifest(tmp_path)
    source=json.loads(original.read_text())['path']
    cfg=compose(overrides=['environment=pointmaze','training_profile=project'])
    cfg.dataset.regime='project_custom'
    cfg.environment.action.kinds=['force','force']
    cfg.environment.action.scale=[1.,1.]
    cfg.environment.action.units=['native_motor_command','native_motor_command']
    manifest=tmp_path/'force.json'
    prepare_manifest(source,manifest,OmegaConf.to_container(cfg.environment),source_url='project:force-guard-fixture',revision='v1',split='project_train')
    cfg.dataset.manifest=str(manifest)
    with pytest.raises(ValueError,match='motion-history predictor'):
        training_config(cfg)


def test_default_pointmaze_rejects_retired_collection(tmp_path):
    original=fixture_manifest(tmp_path)
    source=json.loads(original.read_text())["path"]
    cfg=compose(overrides=["environment=pointmaze"])
    manifest=tmp_path/"retired.json"
    prepare_manifest(source,manifest,OmegaConf.to_container(cfg.environment),source_url="project:waypoint",revision="retired",split="project_train")
    cfg.dataset.manifest=str(manifest)
    with pytest.raises(ValueError,match="official OGBench navigate"):
        training_config(cfg)
    from fourier.environments import collect
    with pytest.raises(ValueError,match="checksum-verified official"):
        collect(OmegaConf.to_container(cfg.environment),tmp_path/"wrong.h5")
    assert not (tmp_path/"wrong.h5").exists()
    cfg.environment.collection.policy='waypoint'
    with pytest.raises(ValueError,match='Only explicit random'):
        collect(OmegaConf.to_container(cfg.environment),tmp_path/'retired.h5')
    assert not (tmp_path/'retired.h5').exists()
