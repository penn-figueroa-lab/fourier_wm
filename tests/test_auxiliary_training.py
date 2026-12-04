"""Real training + exact-resume qualification for each new objective."""
import torch,pytest
from omegaconf import OmegaConf
from tests.test_training import config,fixture_manifest
from fourier.training import run
from fourier.checkpoints import Recovery

@pytest.mark.parametrize('kind',['matryoshka','masked_input'])
def test_objective_checkpoint_resume_matches_continuous_training(tmp_path,monkeypatch,kind):
 manifest=fixture_manifest(tmp_path)
 def make(name,resume=None):
  cfg=config(manifest,tmp_path,name,resume=resume,family='fourier',workers=0)
  cfg.model.predictor.dynamics_type='fourier_bilinear'
  OmegaConf.update(cfg,'encoder_gradient_checkpointing',True,force_add=True)
  OmegaConf.update(cfg,'loss.dynamics_objective',
   dict(kind=kind,weights=[1/3]*3) if kind=='matryoshka' else dict(kind=kind,weight=1.,mu=.001,eps=1e-8,normalized_low=[-5.,-5.],normalized_high=[5.,5.]),force_add=True)
  return cfg
 run(make('continuous'))
 original=Recovery.on_train_batch_end
 def interrupt(self,trainer,*args):
  if trainer.global_step==2:self._signal()
  original(self,trainer,*args)
 monkeypatch.setattr(Recovery,'on_train_batch_end',interrupt)
 with pytest.raises(SystemExit) as value:run(make('resumed'))
 assert value.value.code==75
 monkeypatch.setattr(Recovery,'on_train_batch_end',original)
 ckpt=tmp_path/'resumed/resume/last.ckpt'
 run(make('resumed',ckpt))
 left=torch.load(tmp_path/'continuous/weights.pt',weights_only=True)
 right=torch.load(tmp_path/'resumed/weights.pt',weights_only=True)
 for k in left:torch.testing.assert_close(left[k],right[k],rtol=0,atol=0,msg=k)
 a=torch.load(tmp_path/'continuous/resume/last.ckpt',weights_only=False)
 b=torch.load(ckpt,weights_only=False)
 assert a['global_step']==b['global_step']==6
 assert a['lr_schedulers']==b['lr_schedulers']
 for x,y in zip(a['optimizer_states'],b['optimizer_states']):
  for k,state in x['state'].items():
   for n,v in state.items():torch.testing.assert_close(v,y['state'][k][n],rtol=0,atol=0)
 assert a['fourier_training']['dynamics_objective']['kind']==kind
