import json
from pathlib import Path
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from fourier.configuration import compose, training_config
from fourier.data import prepare_manifest
from fourier.training import run
from fourier.checkpoints import Recovery


def fixture_manifest(tmp_path):
    rng=np.random.default_rng(4)
    raw=tmp_path/'train.h5'; n=120
    with h5py.File(raw,'w') as f:
        f['ep_len']=[40,40,40];f['ep_offset']=[0,40,80]
        f['pixels']=rng.integers(0,256,(n,28,28,3),dtype=np.uint8)
        f['action']=rng.uniform(-1,1,(n,2)).astype(np.float32)
        f['state']=rng.normal(size=(n,7)).astype(np.float32)
        f['proprio']=rng.normal(size=(n,4)).astype(np.float32)
    cfg=compose()
    manifest=tmp_path/'manifest.json'
    prepare_manifest(raw,manifest,OmegaConf.to_container(cfg.environment),source_url='project:validation',revision='v1',split='train')
    return manifest


def config(manifest, root, name, resume=None, family='fourier', workers=0):
    cfg=compose(overrides=['training_profile=project',f'model_family={family}',f'dataset.manifest={manifest}',f'machine.runs_root={root}',f'run_name={name}'])
    cfg.resume_from=str(resume) if resume else None
    cfg.training_overrides=['img_size=28',f'num_workers={workers}','loader.batch_size=4','trainer.accelerator=cpu',
      'trainer.devices=1','trainer.precision=32-true','trainer.max_epochs=2','+trainer.max_steps=6',
      '+trainer.limit_train_batches=4','+trainer.limit_val_batches=1','+trainer.enable_progress_bar=false',
      '+trainer.enable_model_summary=false',
      *(['fourier_model.predictor.num_frequencies=8','fourier_model.projector.hidden_dim=32'] if family=='fourier' else
        ['model.predictor.depth=1','model.predictor.heads=2','model.predictor.dim_head=16','model.predictor.mlp_dim=32','model.projector.hidden_dim=32','model.pred_proj.hidden_dim=32'])]
    return training_config(cfg)


@pytest.mark.parametrize('workers',[0,2,4])
def test_train_interruption_resume_exact(tmp_path, monkeypatch, workers):
    import hashlib
    traces={}
    def trace(self,trainer,module,batch,batch_idx):
        traces.setdefault(self.directory.name,[]).append((trainer.global_step,batch['action'].sum().item(),hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:8]))
    monkeypatch.setattr(Recovery,'on_train_batch_start',trace)
    manifest=fixture_manifest(tmp_path)
    run(config(manifest,tmp_path,'continuous',workers=workers))
    original=Recovery.on_train_batch_end
    def interrupt(self, trainer, *args):
        if trainer.global_step==2:
            self._signal()
        original(self,trainer,*args)
    monkeypatch.setattr(Recovery,'on_train_batch_end',interrupt)
    with pytest.raises(SystemExit) as error:
        run(config(manifest,tmp_path,'resumed',workers=workers))
    assert error.value.code==75
    monkeypatch.setattr(Recovery,'on_train_batch_end',original)
    checkpoint=tmp_path/'resumed/resume/last.ckpt'
    run(config(manifest,tmp_path,'resumed',checkpoint,workers=workers))
    a=torch.load(tmp_path/'continuous/weights.pt',weights_only=True)
    b=torch.load(tmp_path/'resumed/weights.pt',weights_only=True)
    assert traces['continuous']==traces['resumed']
    for key in a:
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0,msg=key)
    ca=torch.load(tmp_path/'continuous/resume/last.ckpt',weights_only=False)
    cb=torch.load(checkpoint,weights_only=False)
    assert ca['global_step']==cb['global_step']==6
    assert ca['lr_schedulers']==cb['lr_schedulers']
    for oa,ob in zip(ca['optimizer_states'],cb['optimizer_states']):
        for key, state in oa['state'].items():
            for k,v in state.items():
                torch.testing.assert_close(v,ob['state'][key][k],rtol=0,atol=0)


def test_lewm_train_native_actions(tmp_path):
    manifest=fixture_manifest(tmp_path)
    run(config(manifest,tmp_path,'lewm',family='lewm'))
    meta=json.loads((tmp_path/'lewm/training_metadata.json').read_text())
    assert meta['action_spec'] is None
    assert max(meta['action_scale']) < 1
    assert (tmp_path/'lewm/weights.pt').is_file()
    import stable_worldmodel as swm
    from fourier.evaluation import checkpoint_metadata
    (tmp_path/'lewm/training_metadata.json').unlink()
    loaded=swm.wm.utils.load_pretrained(str(tmp_path/'lewm/weights.pt'))
    adapted=checkpoint_metadata(loaded,tmp_path/'lewm/weights.pt',OmegaConf.to_container(compose().environment))
    assert adapted['action_block']==5 and adapted['metadata_source']=='upstream_config'


def test_dinowm_frozen_backbone_training(tmp_path):
    from fourier.baselines import train_dinowm
    manifest=fixture_manifest(tmp_path)
    cfg=compose(overrides=['training_profile=project','model_family=dinowm',f'dataset.manifest={manifest}',f'machine.runs_root={tmp_path}','run_name=dinowm'])
    cfg.training_overrides=['image_size=28','num_workers=0','batch_size=4','trainer.accelerator=cpu',
        'trainer.devices=1','trainer.strategy=auto','trainer.precision=32-true','trainer.max_epochs=1',
        '+trainer.max_steps=2','+trainer.limit_val_batches=1','+trainer.enable_progress_bar=false',
        '+trainer.enable_model_summary=false','predictor.depth=1','predictor.heads=2','predictor.dim_head=16','predictor.mlp_dim=32']
    train_dinowm(training_config(cfg))
    import stable_worldmodel as swm
    model=swm.wm.utils.load_pretrained(str(tmp_path/'dinowm/weights.pt'))
    assert set(model.extra_encoders)=={'action','proprio'}
    meta=json.loads((tmp_path/'dinowm/training_metadata.json').read_text())
    assert meta['action_spec'] is None
    assert (tmp_path/'dinowm/weights.pt').is_file()

    from fourier.evaluation import make_policy
    from types import SimpleNamespace
    from gymnasium.spaces import Box
    cfg.protocol=compose(overrides=['protocol=closed_loop']).protocol
    cfg.protocol.horizon_steps=5;cfg.protocol.replan_steps=1
    cfg.machine.device='cpu';cfg.planner.num_samples=4;cfg.planner.topk=2;cfg.planner.n_steps=1
    dataset=swm.data.load_dataset(json.loads(manifest.read_text())['path'],num_steps=1,frameskip=1)
    policy=make_policy(model.eval().requires_grad_(False),meta,dataset,cfg)
    policy.set_env(SimpleNamespace(num_envs=1,single_action_space=Box(-1,1,shape=(2,),dtype=np.float32),action_space=Box(-1,1,shape=(1,2),dtype=np.float32)))
    objective=policy.solver.cost.objective
    assert {term.pred_key for term in objective.objectives}=={'predicted_pixels_emb','predicted_proprio_emb'}
    previous=np.zeros((1,1,2),np.float32)
    for step in range(12):
        info={'pixels':np.zeros((1,1,28,28,3),np.uint8),'goal':np.ones((1,1,28,28,3),np.uint8),
              'proprio':np.zeros((1,1,4),np.float32),'goal_proprio':np.ones((1,1,4),np.float32),
              'action':previous,'terminated':np.array([False])}
        output=policy.get_action(info)
        assert np.isfinite(output).all() and (np.abs(output)<=1).all()
        previous=output[:,None]
