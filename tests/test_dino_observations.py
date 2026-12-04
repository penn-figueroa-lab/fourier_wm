from pathlib import Path
import h5py,numpy as np,torch,pytest
from omegaconf import OmegaConf
from fourier.dino_observations import SCENE_FIELDS,load_dino_dataset,merge_measured_columns

def test_recorded_pose_merge_preserves_images_actions_and_dense_command_order(tmp_path):
 f=tmp_path/'recorded.h5';rng=np.random.default_rng(91);fields={k:rng.normal(size=(40,d)).astype('float32') for k,d in zip(SCENE_FIELDS,[3,1,1])};pixels=rng.integers(0,256,(40,8,8,3),dtype=np.uint8);action=rng.normal(size=(40,5)).astype('float32')
 with h5py.File(f,'w') as h:
  h['pixels']=pixels;h['action']=action;h['ep_len']=[20,20];h['ep_offset']=[0,20]
  for k,v in fields.items():h[k]=v
  h['privileged_target_block_pos']=np.ones((40,3))*999
 cfg=OmegaConf.create(dict(wm=dict(encoding={'action':10,'proprio':10}),n_steps=3,frameskip=5,observation_merges={'proprio':list(SCENE_FIELDS)}))
 ds=load_dino_dataset(cfg,str(f));sample=ds[0]
 assert set(sample)=={'pixels','action','proprio'} and ds.get_dim('proprio')==5
 np.testing.assert_array_equal(sample['pixels'].permute(0,2,3,1),pixels[[0,5,10]])
 np.testing.assert_array_equal(sample['action'],action[:15].reshape(3,25))
 expected=np.concatenate(list(fields.values()),-1)
 np.testing.assert_array_equal(sample['proprio'],expected[[0,5,10]])
 np.testing.assert_array_equal(ds.get_col_data('proprio'),expected)
 with pytest.raises(ValueError):merge_measured_columns(ds,{'proprio':['privileged_target_block_pos']})

def test_pixels_only_path_does_not_synthesize_robot_state(tmp_path):
 f=tmp_path/'plain.h5'
 with h5py.File(f,'w') as h:h['pixels']=np.zeros((20,8,8,3),np.uint8);h['action']=np.zeros((20,2),np.float32);h['ep_len']=[20];h['ep_offset']=[0]
 cfg=OmegaConf.create(dict(wm=dict(encoding={'action':10}),n_steps=2,frameskip=5))
 assert set(load_dino_dataset(cfg,str(f))[0])=={'pixels','action'}
